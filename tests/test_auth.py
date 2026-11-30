"""Mots de passe et jetons, sans réseau. Le secret est posé par les tests."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import jwt
import pytest

from app import auth, config
from app.auth import (
    InvalidTokenError,
    MissingSecretError,
    check_password,
    create_token,
    read_token,
)
from scripts import creer_comptes

RACINE = Path(__file__).resolve().parent.parent
SECRET = "secret-des-tests-" + "x" * 32


@pytest.fixture(autouse=True)
def reglages(monkeypatch):
    monkeypatch.setattr(config, "JWT_SECRET", SECRET)
    monkeypatch.setattr(config, "ACCOUNTS_FILE", str(RACINE / "comptes.json"))


def jeton(secret=SECRET, algorithme="HS256", **contenu):
    return jwt.encode(contenu, secret, algorithm=algorithme)


def dans(minutes):
    return datetime.now(UTC) + timedelta(minutes=minutes)


def test_comptes_de_demo():
    comptes = json.loads((RACINE / "comptes.json").read_text(encoding="utf-8"))
    regles = json.loads((RACINE / "acces.json").read_text(encoding="utf-8"))
    assert set(comptes) == set(regles["utilisateurs"])
    assert all(h.startswith("$argon2id$") for h in comptes.values())
    assert all(check_password(login, f"{login}-demo-2026") for login in comptes)


@pytest.mark.parametrize(("login", "mot_de_passe"), [
    ("alice", "david-demo-2026"), ("alice", ""), ("Alice", "alice-demo-2026"),
    ("intrus", "intrus-demo-2026"), ("intrus", "compte inexistant"), ("", ""),
    ("alice", "\ud800"),
])
def test_mauvais_mot_de_passe(login, mot_de_passe):
    assert check_password(login, mot_de_passe) is False


def test_compte_inconnu_verifie_quand_meme_un_hachage(monkeypatch):
    """Sinon la durée de réponse dirait quels comptes existent."""
    vus = []
    monkeypatch.setattr(auth, "_hacheur", type("H", (), {
        "verify": lambda self, *a: vus.append(a[1]) or True, "hash": lambda self, t: "factice",
    })())
    auth.hachage_factice.cache_clear()
    try:
        assert check_password("intrus", "x") is False
        assert vus == ["factice"]
    finally:
        auth.hachage_factice.cache_clear()


@pytest.mark.parametrize("hachage", [
    '"alice-demo-2026"', '""', "null", "1", "true", '["a"]', '"$argon2id$tronque"',
])
def test_hachage_vide_ou_illisible_refuse(monkeypatch, tmp_path, hachage):
    """Même si le mot de passe est celui du hachage factice."""
    fichier = tmp_path / "comptes.json"
    fichier.write_text(f'{{"alice": {hachage}}}', encoding="utf-8")
    monkeypatch.setattr(config, "ACCOUNTS_FILE", str(fichier))
    monkeypatch.setattr(auth, "hachage_factice", lambda: factice)
    factice = auth.hacher("connu")
    for mot_de_passe in ("alice-demo-2026", "compte inexistant", "connu", ""):
        assert check_password("alice", mot_de_passe) is False


def test_hachage_factice_imprevisible(monkeypatch):
    haches = []
    monkeypatch.setattr(auth, "hacher", lambda texte: haches.append(texte) or "x")
    for _ in range(2):
        auth.hachage_factice.cache_clear()
        auth.hachage_factice()
    auth.hachage_factice.cache_clear()
    assert len(set(haches)) == 2 and all(len(t) >= 32 for t in haches)


def test_verifications_plafonnees(monkeypatch):
    en_cours, pic = [], []

    class Lent:
        def verify(self, *a):
            en_cours.append(1)
            pic.append(len(en_cours))
            time.sleep(0.02)
            en_cours.pop()
            return False

    monkeypatch.setattr(auth, "hachage_factice", lambda: "x")
    monkeypatch.setattr(auth, "_hacheur", Lent())
    with ThreadPoolExecutor(12) as pool:
        list(pool.map(lambda _: check_password("intrus", "x"), range(24)))
    assert 1 < max(pic) <= 4


def test_creer_comptes(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "ACCOUNTS_FILE", str(tmp_path / "c.json"))
    creer_comptes.main()
    assert check_password("david", "david-demo-2026")
    assert "demo-2026" not in (tmp_path / "c.json").read_text(encoding="utf-8")


def test_jeton_aller_retour():
    contenu = jwt.decode(create_token("alice"), SECRET, algorithms=["HS256"])
    assert set(contenu) == {"sub", "exp"}
    reste = contenu["exp"] - datetime.now(UTC).timestamp()
    assert 0 < reste - (config.TOKEN_MINUTES - 1) * 60 <= 60
    assert read_token(create_token("alice")) == "alice"


@pytest.mark.parametrize("mauvais", [
    lambda: jeton(secret="un-autre-secret-" + "y" * 32, sub="david", exp=dans(5)),
    lambda: jeton(sub="david", exp=dans(-1 / 60)),
    lambda: jeton(sub="david"),
    lambda: jeton(exp=dans(5)),
    lambda: jeton(sub=3, exp=dans(5)),
    lambda: jeton(algorithme="HS512", sub="david", exp=dans(5)),
    lambda: jwt.encode({"sub": "david", "exp": dans(5)}, None, algorithm="none"),
    lambda: create_token("alice")[:-2],
    lambda: "", lambda: "a.b.c", lambda: "é.é.é", lambda: "\ud800",
])
def test_jeton_refuse(mauvais):
    with pytest.raises(InvalidTokenError):
        read_token(mauvais())


@pytest.mark.parametrize("secret", ["", "x" * 31])
def test_secret_obligatoire(monkeypatch, secret):
    bon = create_token("alice")
    monkeypatch.setattr(config, "JWT_SECRET", secret)
    with pytest.raises(MissingSecretError):
        create_token("alice")
    with pytest.raises(MissingSecretError):
        read_token(bon)
    if secret:
        with pytest.raises(MissingSecretError):
            read_token(jeton(secret=secret, sub="david", exp=dans(5)))
