"""Recherche creuse de type BM25, et fusion avec la recherche dense (RECHERCHE=hybride).

Rien à télécharger : les termes sont hachés en indices, le poids d'un terme dans un chunk suit
la saturation de BM25, et Qdrant applique l'IDF lui-même (Modifier.IDF), d'après la collection.
La recherche vectorielle rate les termes exacts (codes, références, noms propres) : ici, un
chunk qui contient « 4246 » ou « 2026-14 » remonte si la question les cite.

Le filtre de droits est passé par LlamaIndex à la requête creuse comme à la dense : un chunk
interdit ne remonte jamais, même par un terme exact. L'IDF, lui, est calculé par Qdrant sur
toute la collection, documents interdits compris : il influe très peu sur le classement des
extraits permis (la fusion ne garde que des rangs), sans jamais rien en montrer.

Limites : le seuil de similarité ne filtre que la partie dense. Un extrait permis qui partage
un seul terme avec la question passe par BM25 ; c'est alors au LLM de refuser (« Je ne trouve
pas… »), et la réponse sans document ne s'arrête plus avant lui. Le score affiché n'est plus
un cosinus : 1 pour un extrait premier dans les deux recherches, 0,5 pour un premier d'une
seule.
"""

import re
import unicodedata
import zlib
from collections import Counter

from app import config

# Paramètres classiques de BM25.
K1, B = 1.2, 0.75
# Longueur moyenne d'un chunk, en termes : environ 0,47 terme par token (120 pour CHUNK_SIZE
# 256, sans les mots vides). Estimée : la vraie moyenne n'est connue qu'une fois l'index écrit.
TERMES_PAR_TOKEN = 0.47
# Fusion par rangs réciproques (RRF) : 60 est la constante usuelle.
RRF_K = 60

MOTS_VIDES = frozenset(
    "a ai as au aux avec c ce ces cet cette d dans de des du elle elles en est et il ils j je "
    "l la le les leur leurs lui m ma mais me mes mon n ne nos notre nous on ont ou par pas pour "
    "qu que quel quelle quelles quels qui s sa sans se ses son sont sur t ta te tes ton tu un "
    "une vos votre vous y".split()
)
# Un mot, ou un terme composé à garder entier : 5.2, 0,40, 2026-14, password.nordelia.example.
# L'apostrophe sépare (« l'objet » donne « objet »).
_TERME = re.compile(r"\w+(?:[.,@-]\w+)*")
_SEPARATEURS = re.compile(r"[.,@-]")


def termes(texte: str) -> list[str]:
    """Termes du texte, en minuscules et sans accents, sans les mots vides. Un terme composé
    compte aussi pour ses parties : « nordelia-invités » trouve aussi « nordelia »."""
    texte = unicodedata.normalize("NFKD", texte.casefold())
    texte = "".join(c for c in texte if not unicodedata.combining(c))
    resultat = []
    for terme in _TERME.findall(texte):
        parties = _SEPARATEURS.split(terme)
        candidats = [terme, *parties] if len(parties) > 1 else [terme]
        resultat += [t for t in candidats if t and t not in MOTS_VIDES]
    return resultat


def indice(terme: str) -> int:
    """Indice stable (entier non signé sur 32 bits, comme Qdrant l'attend)."""
    return zlib.crc32(terme.encode("utf-8"))


def _vecteur(poids: dict[int, float]) -> tuple[list[int], list[float]]:
    indices = sorted(poids)
    return indices, [poids[i] for i in indices]


def encoder_documents(textes: list[str]) -> tuple[list[list[int]], list[list[float]]]:
    """Vecteurs creux des chunks : poids BM25 de chaque terme, sans l'IDF (ajouté par Qdrant)."""
    tous_indices, toutes_valeurs = [], []
    for texte in textes:
        compte = Counter(termes(texte))
        longueur = sum(compte.values())
        norme = K1 * (1 - B + B * longueur / (config.CHUNK_SIZE * TERMES_PAR_TOKEN))
        poids: dict[int, float] = {}
        for terme, frequence in compte.items():
            i = indice(terme)
            poids[i] = poids.get(i, 0.0) + frequence * (K1 + 1) / (frequence + norme)
        indices, valeurs = _vecteur(poids)
        tous_indices.append(indices)
        toutes_valeurs.append(valeurs)
    return tous_indices, toutes_valeurs


def encoder_requete(textes: list[str]) -> tuple[list[list[int]], list[list[float]]]:
    """Vecteurs creux des questions : 1 par terme distinct (l'IDF vient de Qdrant)."""
    tous_indices, toutes_valeurs = [], []
    for texte in textes:
        indices, valeurs = _vecteur({indice(t): 1.0 for t in set(termes(texte))})
        tous_indices.append(indices)
        toutes_valeurs.append(valeurs)
    return tous_indices, toutes_valeurs


def fusion_rrf(dense, creux, alpha: float = 0.5, top_k: int = 2):
    """Fusionne deux VectorStoreQueryResult par rangs réciproques.

    Les résultats denses sous SIMILARITY_CUTOFF sont écartés avant la fusion : le seuil garde
    son sens (cosinus). Un résultat creux partage au moins un terme avec la question. Le score
    rendu est ramené entre 0 et 1 (1 : premier des deux listes) ; ce n'est plus un cosinus.
    `alpha` pèse la liste dense (0 : creuse seule, 1 : dense seule), comme dans LlamaIndex.
    """
    from llama_index.core.vector_stores import VectorStoreQueryResult

    denses = [
        noeud
        for noeud, score in zip(dense.nodes or [], dense.similarities or [], strict=True)
        if score >= config.SIMILARITY_CUTOFF
    ]
    scores: dict[str, float] = {}
    noeuds = {}
    for poids, liste in ((alpha, denses), (1 - alpha, list(creux.nodes or []))):
        for rang, noeud in enumerate(liste, start=1):
            scores[noeud.node_id] = scores.get(noeud.node_id, 0.0) + poids / (RRF_K + rang)
            noeuds[noeud.node_id] = noeud
    ordre = sorted(scores, key=lambda i: (-scores[i], i))[:top_k]
    return VectorStoreQueryResult(
        nodes=[noeuds[i] for i in ordre],
        similarities=[scores[i] * (RRF_K + 1) for i in ordre],
        ids=ordre,
    )
