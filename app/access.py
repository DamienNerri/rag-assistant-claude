"""Droits d'accès : qui voit quels documents et qui peut utiliser quels agents.

Les règles sont lues dans le fichier `config.ACCESS_FILE` (`acces.json`). Chaque
document a un niveau (public, rh, finance, direction) et chaque utilisateur a une
liste de niveaux. Un utilisateur inconnu n'a aucun droit : `get_user` lève
`UnknownUserError`, il n'y a jamais d'accès par défaut.

En entreprise, les utilisateurs et leurs groupes viendraient de l'annuaire
(Active Directory, SSO) au lieu d'un fichier JSON.
"""

import json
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


@lru_cache(maxsize=1)
def _rules() -> dict:
    """Lit le fichier de droits une seule fois."""
    with Path(config.ACCESS_FILE).open(encoding="utf-8") as fichier:
        return json.load(fichier)


def niveau_document(nom_fichier: str) -> str:
    """Niveau d'un document ; niveau par défaut s'il n'est pas listé.

    On ne garde que le nom de base : « documents/procedure_arrivee.docx » a le même
    niveau que « procedure_arrivee.docx », quel que soit le chemin passé.
    """
    regles = _rules()
    return regles["documents"].get(Path(nom_fichier).name, regles["niveau_par_defaut"])


def niveau_sql() -> str:
    """Niveau des tickets de la base helpdesk SQL (TP 7)."""
    return _rules()["sql"]


def get_user(login: str) -> User:
    """Renvoie l'utilisateur, ou lève UnknownUserError s'il n'existe pas."""
    fiche = _rules()["utilisateurs"].get(login)
    if fiche is None:
        raise UnknownUserError(f"Utilisateur inconnu : {login!r}")
    return User(login=login, role=fiche["role"], niveaux=tuple(fiche["niveaux"]))


def peut_utiliser(user: User, agent: str) -> bool:
    """Vrai si l'utilisateur a le niveau requis par l'agent (TP 8).

    Un agent absent des règles est refusé.
    """
    niveau = _rules()["agents"].get(agent)
    return niveau is not None and niveau in user.niveaux
