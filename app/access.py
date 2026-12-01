"""Droits d'accès : qui voit quels documents et qui peut utiliser quels agents.

Les règles sont lues dans le fichier `config.ACCESS_FILE` (`acces.json`). Chaque
document a un niveau (public, rh, finance, direction) et chaque utilisateur a une
liste de niveaux. Un utilisateur inconnu n'a aucun droit : `get_user` lève
`UnknownUserError`, il n'y a jamais d'accès par défaut.

En entreprise, les utilisateurs et leurs groupes viendraient de l'annuaire
(Active Directory, SSO) au lieu d'un fichier JSON.
"""

import json
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from app import config


class UnknownUserError(Exception):
    """Utilisateur absent des règles d'accès : il n'a aucun droit."""


@dataclass(frozen=True)
class User:
    login: str
    role: str
    niveaux: tuple[str, ...]


def _lire() -> dict:
    with Path(config.ACCESS_FILE).open(encoding="utf-8") as fichier:
        return json.load(fichier)


@lru_cache(maxsize=1)
def _rules() -> dict:
    """Lit le fichier de droits une seule fois."""
    return _lire()


def _nom_normalise(chemin: str) -> str:
    """Nom de base comparable : ni la casse ni l'encodage Unicode (macOS) ne comptent."""
    return unicodedata.normalize("NFC", Path(chemin).name).casefold()


@lru_cache(maxsize=1)
def _niveaux() -> dict[str, str]:
    """Niveau par nom normalisé ; refuse deux écritures du même nom à des niveaux différents."""
    niveaux = {}
    for nom, niveau in _rules()["documents"].items():
        if niveaux.setdefault(_nom_normalise(nom), niveau) != niveau:
            raise ValueError(f"{config.ACCESS_FILE} : deux niveaux différents pour {nom!r}")
    return niveaux


def niveau_document(nom_fichier: str) -> str:
    """Niveau d'un document ; niveau par défaut s'il n'est pas listé.

    On ne garde que le nom de base : « documents/procedure_arrivee.docx » a le même
    niveau que « procedure_arrivee.docx », quel que soit le chemin passé. De même pour
    « Procedure_Arrivee.DOCX » : sinon il retomberait au niveau par défaut, public.
    """
    return _niveaux().get(_nom_normalise(nom_fichier), _rules()["niveau_par_defaut"])


def niveau_sql() -> str:
    """Niveau des tickets de la base helpdesk SQL (TP 7)."""
    return _rules()["sql"]


def get_user(login: str, relire: bool = False) -> User:
    """Renvoie l'utilisateur, ou lève UnknownUserError s'il n'existe pas.

    `relire` ignore le cache, sans y toucher (une autre requête y remettrait l'ancien fichier) :
    un utilisateur ou un niveau retiré l'est alors sans redémarrage.
    """
    fiche = (_lire() if relire else _rules())["utilisateurs"].get(login)
    if fiche is None:
        raise UnknownUserError(f"Utilisateur inconnu : {login!r}")
    return User(login=login, role=fiche["role"], niveaux=tuple(fiche["niveaux"]))


def agents_connus() -> tuple[str, ...]:
    """Noms des agents définis dans les règles d'accès."""
    return tuple(_rules()["agents"])


def peut_utiliser(user: User, agent: str) -> bool:
    """Vrai si l'utilisateur a le niveau requis par l'agent (TP 8).

    Un agent absent des règles est refusé.
    """
    niveau = _rules()["agents"].get(agent)
    return niveau is not None and niveau in user.niveaux
