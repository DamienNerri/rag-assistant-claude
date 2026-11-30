"""Écrit comptes.json : un compte de démo par utilisateur de acces.json.

Mot de passe de démo : « <login>-demo-2026 ». Seuls les hachages Argon2 sont écrits.
Usage : python -m scripts.creer_comptes
"""

import json
from pathlib import Path

from app import config
from app.auth import hacher


def main() -> None:
    regles = json.loads(Path(config.ACCESS_FILE).read_text(encoding="utf-8"))
    comptes = {login: hacher(f"{login}-demo-2026") for login in regles["utilisateurs"]}
    texte = json.dumps(comptes, indent=2, ensure_ascii=False) + "\n"
    Path(config.ACCOUNTS_FILE).write_text(texte, encoding="utf-8")


if __name__ == "__main__":
    main()
