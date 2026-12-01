"""README et démo : liens valides, et chaque mesure renvoie à une entrée du journal."""

import re
from pathlib import Path

import pytest

from app import config
from app.access import get_user, peut_utiliser

RACINE = Path(__file__).resolve().parent.parent
README = (RACINE / "README.md").read_text(encoding="utf-8")
PAGES = ["README.md", "docs/demo.md"]


@pytest.mark.parametrize("page", PAGES)
def test_liens_et_images_existent(page):
    chemin = RACINE / page
    texte = chemin.read_text(encoding="utf-8")
    liens = [c.split("#")[0] for c in re.findall(r"\]\(([^)\s]+)\)", texte)
             if not c.startswith(("http", "#"))]
    assert liens
    for lien in liens:
        assert (chemin.parent / lien).exists(), f"{page} : {lien}"


def test_badge_de_ci():
    # Le badge doit viser le vrai fichier de la CI.
    assert (RACINE / ".github/workflows/ci.yml").exists()
    assert "actions/workflows/ci.yml/badge.svg" in README.split("## 1.")[0]


def test_sept_parties():
    assert re.findall(r"^## (\d)\. ", README, re.M) == list("1234567")


def _mesures():
    section = README.split("## 6. Chiffres mesurés")[1].split("## 7.")[0]
    lignes = [li for li in section.splitlines() if li.startswith("| ")][2:]
    return [tuple(c.strip() for c in li.strip("|").split("|")) for li in lignes]


@pytest.mark.parametrize("mesure", _mesures(), ids=lambda m: m[0])
def test_chaque_chiffre_vient_du_journal(mesure):
    _, resultat, source = mesure
    if resultat == "à mesurer":
        assert source == ""
        return
    chemin = re.search(r"\(([^)]+)\)", source).group(1)
    entree = (RACINE / chemin).read_text(encoding="utf-8")
    # Les bancs écrivent « 20.4 » et « 86% », le README « 20,4 » et « 86 % ».
    normal = entree.replace(" %", "%").replace(",", ".")
    nombres = re.findall(r"\d+(?:,\d+)?(?: %)?", resultat)
    for nombre in nombres:
        attendu = re.escape(nombre.replace(" %", "%").replace(",", "."))
        assert re.search(rf"(?<![\d.]){attendu}(?![\d])", normal), f"{nombre} absent de {chemin}"


@pytest.mark.parametrize("login", ["alice", "bruno", "chloe", "david"])
def test_tableau_des_droits(login):
    user = get_user(login)
    cellules = next(li for li in README.splitlines() if li.startswith(f"| {login} |"))
    champs = [c.strip() for c in cellules.strip("|").split("|")]
    oui = {True: "oui", False: "non"}
    assert champs[1:3] == [user.role, ", ".join(user.niveaux)]
    assert champs[3:] == [
        oui["public" in user.niveaux],
        oui["rh" in user.niveaux],
        oui[peut_utiliser(user, "clients")],
        oui[peut_utiliser(user, "audit")],
    ]


def test_seuil_et_modele_du_readme_sont_les_defauts():
    env = (RACINE / ".env.example").read_text(encoding="utf-8")
    for nom, attendu in (("OLLAMA_MODEL", "qwen3.5:9b"), ("EMBED_MODEL", "bge-m3")):
        assert f"{nom}={attendu}" in env and f"`{attendu}`" in README
    assert "0,45" in README and "SIMILARITY_CUTOFF=0.45" in env
    assert "demo-2026" in README and config.NOT_FOUND.split(" cette")[0] in README
