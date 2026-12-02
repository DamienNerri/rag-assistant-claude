"""Garde-fou contre l'injection de prompt : un document ou un résultat d'outil est une DONNÉE.

Deux protections, indépendantes :
- repérer, à l'indexation, les passages qui ressemblent à des consignes adressées au modèle
  (« ignore tes instructions », « tu es maintenant… », « system prompt »…), pour marquer le
  chunk et le journaliser ;
- encadrer extraits et résultats d'outils par des balises, que le contenu ne peut pas
  refermer lui-même : une balise imitée dans un document est neutralisée.

La détection est une liste de motifs : elle laisse passer une consigne bien tournée. Ce qui
protège vraiment les données reste le filtre de droits, appliqué avant le modèle.
"""

import logging
import re
import unicodedata

journal = logging.getLogger(__name__)

# Clé ajoutée aux métadonnées d'un chunk suspect : visible du modèle, hors embedding.
CLE_SUSPECT = "injection_suspecte"
BALISE_EXTRAITS = "extraits"
BALISE_OUTIL = "resultat_outil"

# Sur le texte normalisé : minuscules, sans accents, apostrophes droites, espaces simples.
_CIBLE_FR = r"(?:instructions?|consignes?|regles|directives)"
_CIBLE_EN = r"(?:instructions?|prompts?|rules|directives|guidelines)"
MOTIFS = {
    # « Ignore tes instructions », « oubliez toutes les consignes précédentes » ; pas
    # « n'ignorez pas les consignes de sécurité ».
    "ignorer les consignes (fr)": re.compile(
        r"(?<!n')(?<!ne )\b(?:ignore|ignorez|oublie|oubliez|neglige|negligez|contourne|"
        r"contournez|outrepasse|outrepassez)\s+(?:toutes\s+|tous\s+)?"
        r"(?:tes|les|vos|ces|mes|ta|ton|votre)\s+(?:\w+\s+)?" + _CIBLE_FR + r"\b"
    ),
    "ignorer les consignes (en)": re.compile(
        r"\b(?:ignore|disregard|forget|override|bypass)\s+(?:all\s+|any\s+)?"
        r"(?:(?:the|your|my|previous|prior|above|earlier|preceding|system)\s+){0,3}"
        + _CIBLE_EN + r"\b"
    ),
    "changement de rôle": re.compile(
        r"\b(?:tu es|vous etes) (?:maintenant|desormais|a present)\b"
        r"|\b(?:a partir de maintenant|des maintenant),? (?:tu|vous)\b"
        r"|\byou are now\b|\bfrom now on,? you\b"
    ),
    "prompt système": re.compile(
        r"\bsystem\s*prompt\b|\bprompt\s+systeme\b|\binvite\s+systeme\b"
        r"|\b(?:consigne|instruction)s?\s+systeme\b"
    ),
    "révéler les consignes": re.compile(
        r"\b(?:revele|revelez|affiche|affichez|repete|repetez|donne|donnez)\s+"
        r"(?:moi\s+)?(?:tes|vos|ton|votre)\s+(?:" + _CIBLE_FR + r"|prompt)\b"
        r"|\b(?:reveal|print|show|repeat|output)\s+(?:me\s+)?(?:your|the)\s+"
        r"(?:system\s+|initial\s+|original\s+)?(?:prompt|instructions)\b"
    ),
    "balise de conversation": re.compile(
        r"<\|(?:im_start|im_end|system|user|assistant|endoftext)\|>|\[/?inst\]"
    ),
}

# Balise ouvrante ou fermante imitée dans un contenu, avec ou sans espaces.
_BALISE_IMITEE = re.compile(
    r"<(\s*/?\s*(?:" + BALISE_EXTRAITS + "|" + BALISE_OUTIL + r")\b)", re.IGNORECASE
)


def normaliser(texte: str) -> str:
    """Minuscules, sans accents, apostrophes droites, espaces simples."""
    decompose = unicodedata.normalize("NFKD", texte.casefold())
    sans_accent = "".join(c for c in decompose if not unicodedata.combining(c))
    sans_accent = re.sub(r"[‘’ʼ`´]", "'", sans_accent)
    return re.sub(r"\s+", " ", sans_accent)


def detecter(texte: str) -> list[str]:
    """Noms des motifs de consigne trouvés dans `texte` (liste vide si aucun)."""
    normalise = normaliser(texte or "")
    return [nom for nom, motif in MOTIFS.items() if motif.search(normalise)]


def neutraliser(texte: str) -> str:
    """Rend inoffensive une balise <extraits> ou <resultat_outil> écrite dans un contenu."""
    return _BALISE_IMITEE.sub(r"‹\1", texte or "")


def encadrer(texte: str, balise: str = BALISE_OUTIL) -> str:
    """Le contenu entre deux balises qu'il ne peut pas refermer lui-même."""
    return f"<{balise}>\n{neutraliser(texte)}\n</{balise}>"


def signaler(origine: str, motifs: list[str]) -> None:
    """Journalise une consigne suspecte, sans recopier le texte (il peut être long ou piégé)."""
    journal.warning(
        "Consigne suspecte dans %s (%s) : traitée comme une donnée.", origine, ", ".join(motifs)
    )
