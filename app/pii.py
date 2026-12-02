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

import os
import re

from app import config

EMAIL = "[e-mail masqué]"
TELEPHONE = "[téléphone masqué]"
IBAN = "[IBAN masqué]"
SECU = "[n° de sécurité sociale masqué]"
CARTE = "[carte bancaire masquée]"

# Le regard arrière évite de réessayer à chaque position d'un long mot sans « @ ».
_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# Espaces : ordinaire, insécable et insécable fine (fréquents dans un texte copié).
_ESP = "[ \u00a0\u202f]"
# Séparateurs : espace, point, tiret.
_SEP = f"(?:{_ESP}|[.-])"
# Groupes de 4 caractères, séparés ou non par un espace ou un tiret ; le dernier en a de 1 à 4.
# Insensible à la casse : le motif peut avaler un mot qui suit (« … 7034 de Paul »), d'où
# l'essai de préfixes plus courts quand la clé échoue (_iban_plus_court). Bornes : ni lettre
# ni chiffre autour (et non \b : un IBAN peut suivre un « _ » ou une lettre accentuée).
_IBAN_SEP = f"(?:{_ESP}|-)"
_IBAN = re.compile(
    rf"(?<![A-Z0-9])[A-Z]{{2}}[0-9]{{2}}(?:{_IBAN_SEP}?[A-Z0-9]{{4}}){{2,7}}"
    rf"(?:{_IBAN_SEP}?[A-Z0-9]{{1,4}})?(?![A-Z0-9])", re.I
)
# Sexe, année, mois (01-12, ou 20-99 pour les cas particuliers), département (2A, 2B en
# Corse), commune, ordre, clé.
_SECU = re.compile(
    rf"(?<![\w+])[12]{_ESP}?[0-9]{{2}}{_ESP}?(?:0[1-9]|1[0-2]|[2-9][0-9]){_ESP}?"
    rf"(?:[0-9]{{2}}|2[AB]){_ESP}?[0-9]{{3}}{_ESP}?[0-9]{{3}}{_ESP}?[0-9]{{2}}(?![\w])", re.I
)
# Cartes des réseaux courants (préfixe 3 à 6) : 19 ou 16 chiffres par groupes de 4, ou
# 15 chiffres en 4-6-5 (American Express), avec le même séparateur partout. Longueurs fixes :
# une date d'expiration collée n'emporte pas la carte, et un SIRET (14 chiffres, clé de Luhn
# lui aussi) n'est jamais pris pour une carte. Une carte de 16 chiffres suivie de son
# cryptogramme ressemble à une de 19 : on réessaie les 16 premiers (_carte_plus_courte).
# Le cryptogramme ainsi séparé reste affiché après la marque (seul, il n'identifie rien).
# Limite : les cartes Diners de 14 chiffres ne sont pas masquées (même longueur qu'un SIRET).
_CARTE = re.compile(
    r"(?<![\w+])(?:"
    rf"[3-6][0-9]{{3}}(?P<a>{_SEP}?)[0-9]{{4}}(?P=a)[0-9]{{4}}(?P=a)[0-9]{{4}}(?P=a)[0-9]{{3}}"
    rf"|[3-6][0-9]{{3}}(?P<b>{_SEP}?)[0-9]{{4}}(?P=b)[0-9]{{4}}(?P=b)[0-9]{{4}}"
    rf"|3[47][0-9]{{2}}(?P<c>{_SEP}?)[0-9]{{6}}(?P=c)[0-9]{{5}}"
    r")(?![0-9])"
)
# 0X XX XX XX XX, +33 X XX XX XX XX ou 0033… ; même séparateur (espace, point, tiret ou rien)
# partout. Limite connue : une référence de 10 chiffres commençant par 0 est masquée aussi.
_TELEPHONE = re.compile(
    rf"(?<![\w+])(?:\+33{_ESP}?(?:\(0\){_ESP}?)?|0033{_ESP}?|0)[1-9]"
    rf"(?P<s>{_SEP}?)[0-9]{{2}}(?P=s)[0-9]{{2}}(?P=s)[0-9]{{2}}(?P=s)[0-9]{{2}}(?![\w])"
)


def _chiffres(texte: str) -> str:
    return re.sub(_SEP, "", texte).upper()


def _iban_valide(texte: str) -> bool:
    compact = _chiffres(texte)
    if not 15 <= len(compact) <= 34:
        return False
    tourne = compact[4:] + compact[:4]
    return int("".join(str(int(c, 36)) for c in tourne)) % 97 == 1


def _secu_valide(texte: str) -> bool:
    compact = _chiffres(texte)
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


def _iban_plus_court(texte: str) -> str | None:
    """Le candidat sans son dernier groupe, tant qu'il peut encore être un IBAN."""
    court = re.sub(rf"{_IBAN_SEP}?[A-Za-z0-9]{{1,4}}$", "", texte)
    return court if len(_chiffres(court)) >= 15 else None


def _carte_plus_courte(texte: str) -> str | None:
    """19 chiffres : les 16 premiers (une carte suivie de son cryptogramme)."""
    if len(_chiffres(texte)) != 19:
        return None
    seizieme = [i for i, c in enumerate(texte) if c.isdigit()][15]
    return texte[: seizieme + 1]


# Dans cet ordre : un IBAN ou un numéro de sécurité sociale contient des suites de chiffres
# qu'on prendrait sinon pour une carte ou un téléphone. Les marques ne contiennent aucun chiffre.
# (type, motif, contrôle de la clé, préfixe plus court à essayer si elle échoue, marque,
#  reprise fine : voir _traiter)
_RECONNAISSEURS = (
    ("e-mail", _EMAIL, None, None, EMAIL, False),
    ("IBAN", _IBAN, _iban_valide, _iban_plus_court, IBAN, True),
    ("sécurité sociale", _SECU, _secu_valide, None, SECU, False),
    ("carte bancaire", _CARTE, _luhn, _carte_plus_courte, CARTE, False),
    ("téléphone", _TELEPHONE, None, None, TELEPHONE, False),
)
# Plus long que le plus long candidat IBAN (44 caractères avec ses séparateurs), plus un
# caractère pour la borne de fin.
_FENETRE_COLLE = 64


def _valide(candidat: str, valide, plus_court) -> str | None:
    """Le plus long préfixe de `candidat` dont la clé est bonne, ou None."""
    while candidat is not None:
        if valide is None or valide(candidat):
            return candidat
        candidat = plus_court(candidat) if plus_court else None
    return None


def _traiter(texte: str) -> tuple[str, list[str]]:
    """(texte masqué, types trouvés)."""
    types = []
    for nom, motif, valide, plus_court, marque, reprise_fine in _RECONNAISSEURS:
        trouves, morceaux, position, colle = [], [], 0, False
        while True:
            if colle:
                # Juste après un IBAN raccourci (dont on a retiré la fin) : un autre peut
                # commencer là sans séparateur (deux IBAN collés). On l'essaie à cette seule
                # position, sans la borne de début du motif, qui voit le caractère d'avant et
                # échouerait au milieu d'un mot.
                colle = False
                trouve = motif.match(texte[position:position + _FENETRE_COLLE])
                if trouve is None:
                    continue
                debut = position
            else:
                trouve = motif.search(texte, position)
                if trouve is None:
                    break
                debut = 0
            depart = debut + trouve.start()
            donnee = _valide(trouve[0], valide, plus_court)
            if donnee is None:
                # Clé fausse. IBAN : on reprend au caractère suivant, et non après le candidat,
                # qui peut contenir le début d'un vrai IBAN (« RH25 FR76 … », ou un premier IBAN
                # mal recopié suivi d'un bon) ; la borne de début du motif empêche de repartir
                # au milieu d'un mot. Les autres types reprennent après le candidat : une suite
                # de groupes de chiffres cache sinon, par hasard, une carte qui passe Luhn.
                suite = depart + 1 if reprise_fine else debut + trouve.end()
                morceaux.append(texte[position:suite])
                position = suite
                continue
            trouves.append(donnee)
            morceaux.append(texte[position:depart] + marque)
            # On reprend juste après la donnée : la suite gardée peut commencer une autre
            # donnée du même type (deux IBAN à la suite). `donnee` n'est jamais vide.
            position = depart + len(donnee)
            colle = reprise_fine and len(donnee) < len(trouve[0])
        texte = "".join(morceaux) + texte[position:]
        if trouves:
            types.append(nom)
    return texte, types


def detecter(texte: str) -> list[str]:
    """Types de données personnelles trouvés dans `texte` (« e-mail », « IBAN »…)."""
    return _traiter(texte)[1]


def masquer(texte: str) -> str:
    """`texte` où chaque donnée personnelle est remplacée par sa marque (« [IBAN masqué] »)."""
    return _traiter(texte)[0]


def _tracage_actif() -> bool:
    """Traçage LangSmith (variables lues par le SDK, hors de app/config.py) : il envoie la
    question aux serveurs de LangSmith."""
    return any(
        os.getenv(nom, "").strip().lower() == "true"
        for nom in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING_V2",
                    "LANGCHAIN_TRACING")
    )


def vers_le_cloud() -> bool:
    """La question sort-elle du Mac ? LLM cloud, ou traçage LangSmith actif."""
    return config.LLM_PROVIDER.lower() != "ollama" or _tracage_actif()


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
