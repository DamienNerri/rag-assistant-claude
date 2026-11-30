"""Authentification : mots de passe hachés (Argon2) et jetons JWT signés.

L'identité vient uniquement d'un jeton signé par ce serveur, jamais d'un champ envoyé par le
client. En production, le jeton viendrait du SSO du client et l'API ne ferait que le vérifier.
"""

import json
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path

import jwt
from pwdlib import PasswordHash
from pwdlib.exceptions import PwdlibError
from pwdlib.hashers.argon2 import Argon2Hasher

from app import config

ALGORITHME = "HS256"
SECRET_MIN_OCTETS = 32  # RFC 7518 : un secret HS256 fait au moins 256 bits

_hacheur = PasswordHash((Argon2Hasher(),))


class InvalidTokenError(Exception):
    """Jeton absent, forgé, expiré ou incomplet."""


class MissingSecretError(Exception):
    """JWT_SECRET vide ou trop court : aucun jeton n'est ni créé ni lu."""


def hacher(mot_de_passe: str) -> str:
    return _hacheur.hash(mot_de_passe)


@lru_cache(maxsize=1)
def _hachage_factice() -> str:
    return hacher("compte inexistant")


def _comptes() -> dict[str, str]:
    with Path(config.ACCOUNTS_FILE).open(encoding="utf-8") as fichier:
        return json.load(fichier)


def check_password(login: str, password: str) -> bool:
    """Vrai si le mot de passe est le bon. Même durée que le compte existe ou non."""
    attendu = _comptes().get(login)
    try:
        correct = _hacheur.verify(password, attendu or _hachage_factice())
    except (PwdlibError, UnicodeError):
        return False
    return correct and attendu is not None


def _secret() -> str:
    if len(config.JWT_SECRET.encode()) < SECRET_MIN_OCTETS:
        raise MissingSecretError(
            f"JWT_SECRET manque ou fait moins de {SECRET_MIN_OCTETS} octets."
        )
    return config.JWT_SECRET


def create_token(login: str) -> str:
    expiration = datetime.now(UTC) + timedelta(minutes=config.TOKEN_MINUTES)
    return jwt.encode({"sub": login, "exp": expiration}, _secret(), algorithm=ALGORITHME)


def read_token(token: str) -> str:
    """Login porté par le jeton, ou InvalidTokenError."""
    try:
        # L'algorithme est imposé : « none » ou un autre algorithme annoncé par le jeton
        # ne doit jamais être cru.
        contenu = jwt.decode(
            token, _secret(), algorithms=[ALGORITHME], options={"require": ["sub", "exp"]}
        )
    except (jwt.PyJWTError, ValueError) as erreur:
        raise InvalidTokenError("Jeton invalide ou expiré") from erreur
    return contenu["sub"]
