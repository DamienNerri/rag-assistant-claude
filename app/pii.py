"""Données personnelles : repérer et masquer e-mails, téléphones, IBAN, numéros de sécurité
sociale et cartes bancaires.

Reconnaisseurs par motif, avec contrôle de la clé quand elle existe (IBAN, sécurité sociale,
carte bancaire) : pas de Presidio. Il demande un modèle spaCy de plusieurs centaines de Mo et
n'a pas de reconnaisseur français pour le téléphone ni pour le numéro de sécurité sociale.

Trois usages, chacun avec son réglage (app/config.py) :
- en entrée, la question envoyée au LLM (par défaut seulement vers un fournisseur cloud) ;
- en sortie, la réponse renvoyée à l'utilisateur (coupé par défaut) ;
- dans le journal d'audit, la question enregistrée (actif par défaut).
"""

import re

from app import config

EMAIL = "[e-mail masqué]"
TELEPHONE = "[téléphone masqué]"
IBAN = "[IBAN masqué]"
SECU = "[n° de sécurité sociale masqué]"
CARTE = "[carte bancaire masquée]"

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# Groupes de 4 caractères, séparés ou non par un espace ; le dernier en a de 1 à 4.
_IBAN = re.compile(r"\b[A-Z]{2}[0-9]{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b")
# Sexe, année, mois (01-12, ou 20-99 pour les cas particuliers), département (2A, 2B en
# Corse), commune, ordre, clé.
_SECU = re.compile(
    r"(?<![\w+])[12] ?[0-9]{2} ?(?:0[1-9]|1[0-2]|[2-9][0-9]) ?(?:[0-9]{2}|2[AB]) ?"
    r"[0-9]{3} ?[0-9]{3} ?[0-9]{2}(?![\w])"
)
_CARTE = re.compile(r"(?<![\w+])[0-9](?:[ -]?[0-9]){12,18}(?![\w])")
# 0X XX XX XX XX, +33 X XX XX XX XX ou 0033… ; séparateurs espace, point ou tiret.
_TELEPHONE = re.compile(
    r"(?<![\w+])(?:\+33 ?(?:\(0\) ?)?|0033 ?|0)[1-9](?:[ .-]?[0-9]{2}){4}(?![\w])"
)


def _chiffres(texte: str) -> str:
    return re.sub(r"[ .-]", "", texte)


def _iban_valide(texte: str) -> bool:
    compact = _chiffres(texte)
    if not 15 <= len(compact) <= 34:
        return False
    tourne = compact[4:] + compact[:4]
    return int("".join(str(int(c, 36)) for c in tourne)) % 97 == 1


def _secu_valide(texte: str) -> bool:
    compact = _chiffres(texte).upper()
    corps, cle = compact[:13], int(compact[13:])
    # Corse : 2A vaut 19, 2B vaut 18 dans le calcul de la clé.
    corps = corps.replace("2A", "19").replace("2B", "18")
    return cle == 97 - int(corps) % 97


def _luhn(texte: str) -> bool:
    total = 0
    for rang, chiffre in enumerate(int(c) for c in reversed(_chiffres(texte))):
        if rang % 2:
            chiffre = chiffre * 2 - 9 if chiffre > 4 else chiffre * 2
        total += chiffre
    return total % 10 == 0


# Dans cet ordre : un IBAN ou un numéro de sécurité sociale contient des suites de chiffres
# qu'on prendrait sinon pour une carte ou un téléphone. Les marques ne contiennent aucun chiffre.
_RECONNAISSEURS = (
    ("e-mail", _EMAIL, None, EMAIL),
    ("IBAN", _IBAN, _iban_valide, IBAN),
    ("sécurité sociale", _SECU, _secu_valide, SECU),
    ("carte bancaire", _CARTE, _luhn, CARTE),
    ("téléphone", _TELEPHONE, None, TELEPHONE),
)


def _remplacer(motif: re.Pattern, valide, marque: str, texte: str, trouves: list) -> str:
    def remplacer(trouve: re.Match) -> str:
        if valide is not None and not valide(trouve[0]):
            return trouve[0]
        trouves.append(trouve[0])
        return marque

    return motif.sub(remplacer, texte)


def detecter(texte: str) -> list[str]:
    """Types de données personnelles trouvés dans `texte` (« e-mail », « IBAN »…)."""
    types = []
    for nom, motif, valide, marque in _RECONNAISSEURS:
        trouves: list = []
        texte = _remplacer(motif, valide, marque, texte, trouves)
        if trouves:
            types.append(nom)
    return types


def masquer(texte: str) -> str:
    """`texte` où chaque donnée personnelle est remplacée par sa marque (« [IBAN masqué] »)."""
    for _nom, motif, valide, marque in _RECONNAISSEURS:
        texte = _remplacer(motif, valide, marque, texte, [])
    return texte


def vers_le_cloud() -> bool:
    return config.LLM_PROVIDER.lower() != "ollama"


def entree(question: str) -> str:
    """La question telle que le LLM doit la voir, selon PII_ENTREE."""
    if config.PII_ENTREE == "toujours" or (config.PII_ENTREE == "cloud" and vers_le_cloud()):
        return masquer(question)
    return question


def sortie(reponse: str) -> str:
    """La réponse telle que l'utilisateur doit la voir, selon PII_SORTIE."""
    return masquer(reponse) if config.PII_SORTIE else reponse


def journal(question: str) -> str:
    """La question telle que le journal d'audit doit la garder, selon PII_JOURNAL."""
    return masquer(question) if config.PII_JOURNAL else question
