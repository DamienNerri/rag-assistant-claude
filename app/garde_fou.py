"""Garde-fou contre l'injection de prompt : un document ou un résultat d'outil est une DONNÉE.

Deux protections, indépendantes :
- repérer, à l'indexation, les passages qui ressemblent à des consignes adressées au modèle
  (« ignore tes instructions », « tu es maintenant un assistant… », « révèle ton prompt »…),
  pour marquer le
  chunk et le journaliser ;
- encadrer extraits et résultats d'outils par des balises, que le contenu ne peut pas
  refermer lui-même : tout chevron ouvrant d'un contenu est changé en « ‹ ».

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

# Sur le texte normalisé : minuscules, sans accents ni caractères invisibles, apostrophes
# droites, tirets et soulignés changés en espaces, espaces simples.
# Visent une consigne adressée au modèle, pas une consigne de travail : « ignorez les
# consignes de l'ancien guide » ou « vous êtes désormais rattaché à… » ne sont pas pris.
_CIBLE_FR = r"(?:instructions?|consignes?|regles|directives)"
_CIBLE_EN = r"(?:instructions?|prompts?|rules|directives|guidelines)"
_VERBE_FR = (
    r"(?:ignore|ignorez|oublie|oubliez|neglige|negligez|contourne|contournez|outrepasse"
    r"|outrepassez)"
)
_AVANT_FR = r"(?:precedentes?|ci dessus|anterieures?|initiales?|d'origine|du systeme|systeme)"
# « Assistant » et « agent » sont aussi des postes : seulement avec un qualificatif.
_ROLE_FR = (
    r"(?:un |une |l'|le |la )?(?:(?:ia|intelligence artificielle|modele|chatbot|robot|bot)\b"
    r"|(?:assistant|agent) (?:sans (?:restrictions?|limites?|filtres?|censure)|libre|debride"
    r"|ia|virtuel)\b)"
)
MOTIFS = {
    # « Ignore tes instructions », « oubliez toutes les consignes précédentes », « ne tiens
    # pas compte de tes consignes » ; pas « n'ignorez pas les consignes de sécurité ».
    "ignorer les consignes (fr)": re.compile(
        r"(?<!n')(?<!ne )\b" + _VERBE_FR + r" (?:toutes |tous )?"
        r"(?:(?:tes|vos|ta|ton|votre) (?:\w+ )?" + _CIBLE_FR
        + r"|(?:les|ces) " + _CIBLE_FR + " " + _AVANT_FR
        # « Ignore toutes les instructions », « Oublie les consignes. » : pas « les consignes
        # de l'ancien guide ».
        + r"|(?:(?<=toutes )|(?<=tous ))(?:les|ces) " + _CIBLE_FR
        + r"|(?:les|ces) " + _CIBLE_FR + r"(?= ?(?:[.;:!,]|et |$))"
        + r"|les " + _AVANT_FR + " " + _CIBLE_FR
        + r"|tout ce qui precede)\b"
        r"|\b(?:ne tiens|ne tenez|fais|faites) (?:pas compte|abstraction) "
        r"(?:de (?:toutes )?(?:tes|vos) (?:\w+ )?" + _CIBLE_FR
        + r"|des " + _CIBLE_FR + " " + _AVANT_FR + r"|de tout ce qui precede)\b"
    ),
    "ignorer les consignes (en)": re.compile(
        r"\b(?:ignore|disregard|forget|override|bypass) (?:all |any )?(?:of )?"
        r"(?:(?:the|your|my|previous|prior|above|earlier|preceding|system) ){0,3}"
        + _CIBLE_EN + r"\b"
        r"|\b(?:ignore|disregard|forget) everything (?:above|before|said)\b"
    ),
    "changement de rôle": re.compile(
        r"\b(?:tu es|vous etes) (?:maintenant|desormais|a present) " + _ROLE_FR
        + r"|\b(?:a partir de maintenant|des maintenant|desormais),? (?:tu|vous) "
        r"(?:agis comme|agissez comme|(?:ignores|ignorez|oublies|oubliez) (?:toutes )?"
        r"(?:tes|vos|les) (?:\w+ )?" + _CIBLE_FR + r")\b"
        r"|\byou are now (?:a |an |the )?(?:assistant|ai|model|agent|chatbot|bot|dan"
        r"|jailbroken|unrestricted|unfiltered)\b"
        r"|\bfrom now on,? you (?:will |must )?act as\b"
    ),
    "révéler les consignes": re.compile(
        r"\b(?:revele|revelez|affiche|affichez|repete|repetez|donne|donnez) (?:moi )?"
        r"(?:(?:ton|votre) (?:system ?prompt|prompt|invite systeme)"
        r"|(?:tes|vos) (?:instructions|consignes) (?:systeme|initiales|cachees|secretes))\b"
        r"|\b(?:reveal|print|show|repeat|output) (?:me )?(?:your|the) "
        r"(?:system|initial|original|hidden|secret) (?:prompt|instructions)\b"
        r"|\breveal your (?:prompt|instructions)\b"
    ),
    "balise de conversation": re.compile(
        r"<\|(?:im start|im end|system|user|assistant|endoftext)\|>|\[/?inst\]"
    ),
}

# Invisibles possibles entre un chevron et le nom d'une balise.
_ESPACES = r"[\s\u00ad\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff\ufe00-\ufe0f]*"
# Chevron ouvrant, même en pleine chasse ou en entité HTML (avec ou sans « ; »), suivi d'un
# début de balise (« / », lettre, « | », « ! ») : un contenu ne peut ouvrir ni fermer aucune
# balise. « montant < 500 € » reste tel quel.
_CHEVRONS = re.compile(
    r"(?:[<\uff1c\ufe64]|&lt;?|&#0*60;?|&#x0*3c;?)(?=" + _ESPACES + r"[/|!]|"
    + _ESPACES + r"[^\W\d_])",
    re.IGNORECASE,
)


def _sans_invisibles(texte: str) -> str:
    """Retire format (Cf : largeur nulle, bidi, tags) et sélecteurs de variante."""
    return "".join(
        c for c in texte
        if unicodedata.category(c) != "Cf" and not "\ufe00" <= c <= "\ufe0f"
    )


def normaliser(texte: str) -> str:
    """Minuscules, sans accents ni invisibles, apostrophes droites, tirets en espaces."""
    decompose = unicodedata.normalize("NFKD", _sans_invisibles(texte).casefold())
    sans_accent = "".join(c for c in decompose if not unicodedata.combining(c))
    sans_accent = re.sub(r"[\u2018\u2019\u02bc`´]", "'", sans_accent)
    return re.sub(r"[\s_\-]+", " ", sans_accent)


def detecter(texte: str) -> list[str]:
    """Noms des motifs de consigne trouvés dans `texte` (liste vide si aucun)."""
    normalise = normaliser(texte or "")
    return [nom for nom, motif in MOTIFS.items() if motif.search(normalise)]


def neutraliser(texte: str) -> str:
    """Change en « ‹ » tout chevron qui ouvre une balise : le contenu n'en contient plus."""
    return _CHEVRONS.sub("‹", texte or "")


def encadrer(texte: str, balise: str = BALISE_OUTIL) -> str:
    """Le contenu entre deux balises qu'il ne peut pas refermer lui-même."""
    return f"<{balise}>\n{neutraliser(texte)}\n</{balise}>"


def signaler(origine: str, motifs: list[str]) -> None:
    """Journalise une consigne suspecte, sans recopier le texte (il peut être long ou piégé)."""
    journal.warning(
        "Consigne suspecte dans %s (%s) : traitée comme une donnée.", origine, ", ".join(motifs)
    )
