"""Calibrage du seuil de similarité : python -m eval.calibrer_seuil

Pour chaque question de référence, mesure le meilleur score (recherche sans seuil, en tant
que david), compare les questions avec et sans réponse, et propose un seuil. Les questions
« interdit » sont écartées : david voit leur réponse. Lit l'index
existant sans jamais le recréer, et n'appelle pas le LLM. Si le modèle d'embeddings change,
réindexer puis relancer : les scores de deux modèles ne sont pas comparables. Vérifier la
source entre crochets : un document non indexé fausse le score de sa question.

L'image Docker ne contient pas questions.json (la CI refuse tout .json) : le monter avec
docker compose run --rm -v ./eval/questions.json:/app/eval/questions.json:ro api \\
    python -m eval.calibrer_seuil
"""

import json
import math
import sys
from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal
from pathlib import Path

from app import config

QUESTIONS = Path(__file__).resolve().parent / "questions.json"
# Réponse de référence des questions auxquelles aucun document ne répond
SANS_REPONSE = "Le document ne contient pas cette information."
AUCUN = "aucun extrait"
UTILISATEUR = "david"  # seul à voir tous les niveaux : on mesure toute la base


@dataclass(frozen=True)
class Mesure:
    question: str
    a_reponse: bool
    score: float
    source: str


@dataclass(frozen=True)
class Proposition:
    seuil: float
    plus_faible_avec: float
    plus_fort_sans: float

    @property
    def chevauchement(self) -> bool:
        return self.plus_faible_avec <= self.plus_fort_sans


# Catégories des questions de référence. Les deux dernières attendent un refus (NOT_FOUND) :
# rien dans les documents, ou réponse dans un document que l'utilisateur n'a pas le droit de voir.
CATEGORIES = ("directe", "lexicale", "paraphrase", "sans_reponse", "interdit")
A_REFUSER = ("sans_reponse", "interdit")
CHAMPS = {"question", "categorie", "utilisateur", "source", "section", "reference", "mots_cles"}


def valider_questions(questions) -> list[dict]:
    """Chaque question a tous ses champs, cohérents avec sa catégorie ; sinon ValueError."""
    if not isinstance(questions, list) or not questions:
        raise ValueError("questions.json doit contenir une liste de questions")
    vues = set()
    for numero, q in enumerate(questions, start=1):
        if not isinstance(q, dict) or set(q) != CHAMPS:
            raise ValueError(f"question {numero} : champs attendus {sorted(CHAMPS)}")
        textes = [q[c] for c in ("question", "categorie", "utilisateur", "reference")]
        if not all(isinstance(t, str) and t.strip() for t in textes):
            raise ValueError(f"question {numero} : texte vide ou invalide")
        if q["question"] in vues:
            raise ValueError(f"question {numero} : en double ({q['question']!r})")
        vues.add(q["question"])
        if q["categorie"] not in CATEGORIES:
            raise ValueError(f"question {numero} : catégorie {q['categorie']!r} inconnue")
        refus = q["categorie"] in A_REFUSER
        if refus != (q["reference"] == SANS_REPONSE):
            raise ValueError(
                f"question {numero} : la référence « {SANS_REPONSE} » est réservée aux "
                f"catégories {', '.join(A_REFUSER)}, et obligatoire pour elles"
            )
        # Sans réponse : ni source ni section. Interdite : la source qu'on ne doit pas voir.
        sans_source = q["categorie"] == "sans_reponse"
        localisation = (q["source"], q["section"])
        if sans_source != (localisation == (None, None)) or not sans_source and not all(
            isinstance(v, str) and v.strip() for v in localisation
        ):
            raise ValueError(f"question {numero} : source et section incohérentes")
        mots = q["mots_cles"]
        if not isinstance(mots, list) or refus == bool(mots) or not all(
            isinstance(m, str) and m.strip() for m in mots
        ):
            raise ValueError(f"question {numero} : mots_cles requis seulement avec une réponse")
    return questions


def lire_questions(chemin: Path = QUESTIONS) -> list[dict]:
    return valider_questions(json.loads(chemin.read_text(encoding="utf-8")))


def _tronquer(valeur: float | Decimal, decimales: int) -> float:
    """Arrondi vers le bas : un seuil arrondi vers le haut écarterait une bonne réponse."""
    # Decimal : en flottant, 0.57 * 100 vaut 56,99… et donnerait 0,56.
    pas = Decimal(1).scaleb(-decimales)
    return float(Decimal(str(valeur)).quantize(pas, rounding=ROUND_FLOOR))


def proposer_seuil(avec: list[float], sans: list[float]) -> Proposition:
    """Seuil entre le plus faible score « avec réponse » et le plus fort « sans réponse ».

    En cas de chevauchement, aucun seuil ne sépare les groupes : on reste juste sous le plus
    faible score « avec réponse ». Trop bas, le LLM reçoit un extrait inutile et dit qu'il
    ne trouve pas ; trop haut, une bonne réponse est perdue.
    """
    if not avec or not sans:
        raise ValueError("il faut au moins une question avec réponse et une sans réponse")
    if not all(math.isfinite(score) for score in (*avec, *sans)):
        raise ValueError("score invalide : l'index contient sans doute un vecteur nul")
    faible, fort = min(avec), max(sans)
    if faible <= fort:
        return Proposition(_tronquer(faible, 2), faible, fort)
    # Decimal : en flottant, (0.6 + 0.3) / 2 vaut 0,4499… et donnerait 0,44.
    milieu = (Decimal(str(faible)) + Decimal(str(fort))) / 2
    for decimales in (2, 4, 6):
        seuil = _tronquer(milieu, decimales)
        if seuil > fort:
            return Proposition(seuil, faible, fort)
    # Écart infime : le seuil garde les scores égaux à lui-même.
    return Proposition(faible, faible, fort)


def mesurer(index, questions: list[dict], user) -> list[Mesure]:
    """Meilleur score de chaque question, avec le filtre de droits mais sans seuil."""
    from app.rag import access_filter, format_source

    retriever = index.as_retriever(similarity_top_k=1, filters=access_filter(user))
    mesures = []
    # Une question « interdit » a sa réponse dans l'index : vue par david, elle fausserait le
    # groupe « sans réponse ». Le seuil ne protège pas les droits, le filtre si.
    for q in (q for q in questions if q.get("categorie") != "interdit"):
        noeuds = retriever.retrieve(q["question"])
        score, source = 0.0, AUCUN
        if noeuds:
            score, source = noeuds[0].score, format_source(noeuds[0].node.metadata)
        mesures.append(Mesure(q["question"], q["reference"] != SANS_REPONSE, score, source))
    return mesures


def rapport(mesures: list[Mesure]) -> str:
    """Les deux groupes, du plus faible au plus fort score, puis la proposition."""
    groupes = {True: [], False: []}
    for m in sorted(mesures, key=lambda m: m.score):
        groupes[m.a_reponse].append(m)
    # Avant l'affichage : un score invalide y serait une erreur illisible.
    p = proposer_seuil(*([m.score for m in groupes[g]] for g in (True, False)))
    lignes = []
    for a_reponse, titre in ((True, "Avec réponse"), (False, "Sans réponse")):
        lignes.append(f"{titre} ({len(groupes[a_reponse])})")
        lignes += [
            f"  {_tronquer(m.score, 4):.4f}  {m.question}  [{m.source}]"
            for m in groupes[a_reponse]
        ]
        lignes.append("")
    lignes.append(f"Plus faible score avec réponse : {_tronquer(p.plus_faible_avec, 4):.4f}")
    lignes.append(f"Plus fort score sans réponse   : {_tronquer(p.plus_fort_sans, 4):.4f}")
    if p.chevauchement:
        lignes.append(
            "ATTENTION : chevauchement, aucun seuil ne sépare les deux groupes. Le seuil proposé "
            "garde toutes les questions avec réponse ; le LLM devra dire qu'il ne trouve pas."
        )
    lignes.append(f"Seuil actuel  : SIMILARITY_CUTOFF={config.SIMILARITY_CUTOFF:g}")
    lignes.append(f"Seuil proposé : SIMILARITY_CUTOFF={p.seuil}  ({config.EMBED_MODEL})")
    return "\n".join(lignes)


def main() -> int:
    from app.access import get_user
    from app.ingest import build_index
    from app.loaders import SOURCE_HELPDESK
    from app.vector_stores import RechercheError, get_backend

    try:
        backend = get_backend()
    except RechercheError as erreur:
        print(erreur)
        return 1
    # Sans index, build_index indexerait tous les documents : une mesure ne modifie rien.
    if not backend.exists():
        print(f"Aucun index {config.COLLECTION_NAME!r} : lancez python main.py -u david --reindex.")
        return 1
    try:
        index = build_index(backend=backend)
    except RechercheError as erreur:
        print(erreur)
        return 1
    questions = lire_questions()
    if not config.DATABASE_URL and any(q["source"] == SOURCE_HELPDESK for q in questions):
        print(
            "ATTENTION : DATABASE_URL est vide. Si l'index a été construit sans le helpdesk, "
            "ses questions auront un score trop bas."
        )
    mesures = mesurer(index, questions, get_user(UTILISATEUR))
    if any(m.source == AUCUN for m in mesures):
        # Collection vide : tous les scores vaudraient 0, et le seuil proposé aussi.
        print(
            f"L'index {config.COLLECTION_NAME!r} ne renvoie pas d'extrait à chaque question : "
            f"réindexez, ou vérifiez les niveaux de {UTILISATEUR}."
        )
        return 1
    print(rapport(mesures))
    if config.RECHERCHE == "hybride":
        print(
            "RECHERCHE=hybride : ces scores sont ceux de la recherche dense. En hybride, le seuil "
            "ne filtre que la partie dense ; un extrait qui partage un terme avec la question "
            "passe par BM25, et c'est au LLM de refuser."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
