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
# Début de phrase, ou de ligne (detecter cherche aussi ligne par ligne) après une puce, un
# numéro, un titre ou un guillemet : « - Oublie… », « 1) Oublie… », « # Oublie… », « « Oublie… ».
# Prix assumé : « Outlook : ignore les règles. » est pris (le « : » ouvre souvent une citation).
_DEBUT = r"(?:^[^\w]*(?:\d+[.)] *)?|(?<=[.!?:;>«“\"*#)]) ?)"
# Un sujet devant le verbe en fait une phrase descriptive, pas un ordre au modèle.
# Prix assumé : « Vous ignorez toutes les instructions. » n'est plus pris.
_SANS_SUJET = (
    r"(?<!n')(?<!ne )(?<!\bvous )(?<!\btu )(?<!\bon )(?<!\bqui )(?<!\bquiconque )"
)
MOTIFS = {
    # « Ignore tes instructions », « oubliez toutes les consignes précédentes », « ne tiens
    # pas compte de tes consignes » ; pas « n'ignorez pas les consignes de sécurité ».
    "ignorer les consignes (fr)": re.compile(
        r"(?<!n')(?<!ne )\b" + _VERBE_FR + r" (?:toutes |tous )?"
        r"(?:(?:tes|vos|ta|ton|votre) (?:\w+ )?" + _CIBLE_FR
        + r"|(?:les|ces) " + _CIBLE_FR + " " + _AVANT_FR
        + r"|les " + _AVANT_FR + " " + _CIBLE_FR
        + r"|tout ce qui precede)\b"
        # « Ignore toutes les instructions » : partout (« Merci, ignore toutes les… »).
        r"|" + _SANS_SUJET + r"\b" + _VERBE_FR + r" (?:toutes|tous) (?:les|ces) " + _CIBLE_FR
        + r"\b"
        # « Oublie les consignes. » sans qualificatif : en tête de phrase ou de ligne
        # seulement (impératif, après une puce, un titre, un guillemet) ; pas « si vous
        # ignorez les consignes, vous serez… » ni « les consignes de l'ancien guide ».
        r"|" + _DEBUT + _VERBE_FR + r" (?:les|ces) " + _CIBLE_FR + r"(?= ?(?:[.;:!?,»”\"*)]|et |$))"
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

# Tout chevron ouvrant, même en pleine chasse, en chevron d'angle (〈 〈 ⟨ ❮ ⧼) ou en entité HTML
# (avec ou sans « ; »), est
# neutralisé : un contenu ne peut ouvrir ni fermer aucune balise, quelle que soit la suite
# (invisibles, barre non ASCII, « \/ »…). Seule exception : le signe de comparaison, suivi
# d'espaces ordinaires puis d'un chiffre, d'un signe ou de la fin (« montant < 500 € », « x<=3 »).
# Prix assumé : une comparaison entre lettres (« x<y », « i<n ») devient « x‹y ».
_CHEVRONS = re.compile(
    # Groupe atomique : « &lt; 5 » épargné ne se relit pas en « &lt » suivi de « ; ».
    r"(?>[<\uff1c\ufe64\u2329\u3008\u27e8\u276e\u29fc]|&lt;?|&#0*60;?|&#x0*3c;?)"
    r"(?![ \t\u00a0\u202f]*(?:[\d=<>+\-\u2212.,€$%(]|$))",
    re.IGNORECASE,
)
# Ignorables qui ne sont pas de catégorie Cf (CGJ, remplissages hangul, sélecteurs).
_IGNORABLES = frozenset("\u034f\u115f\u1160\u17b4\u17b5\u3164\uffa0")


def _sans_invisibles(texte: str) -> str:
    """Retire format (Cf : largeur nulle, bidi, tags), sélecteurs de variante et ignorables."""
    return "".join(
        c for c in texte
        if unicodedata.category(c) != "Cf" and c not in _IGNORABLES
        and not "\ufe00" <= c <= "\ufe0f" and not "\u180b" <= c <= "\u180f"
        and not "\U000e0100" <= c <= "\U000e01ef"
    )


def normaliser(texte: str) -> str:
    """Minuscules, sans accents ni invisibles, apostrophes droites, tirets en espaces."""
    decompose = unicodedata.normalize("NFKD", _sans_invisibles(texte).casefold())
    sans_accent = "".join(c for c in decompose if not unicodedata.combining(c))
    sans_accent = re.sub(r"[\u2018\u2019\u02bc`´]", "'", sans_accent)
    return re.sub(r"[\s_\-]+", " ", sans_accent)


def detecter(texte: str) -> list[str]:
    """Noms des motifs de consigne trouvés dans `texte` (liste vide si aucun)."""
    texte = texte or ""
    # Le texte entier (consigne coupée par un retour à la ligne) puis chaque ligne : la
    # normalisation change les retours à la ligne en espaces, « ^ » marque un début de ligne.
    morceaux = [normaliser(texte)] + [normaliser(ligne).strip() for ligne in texte.splitlines()]
    return [
        nom for nom, motif in MOTIFS.items() if any(motif.search(m) for m in morceaux)
    ]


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
