"""README et démo : liens valides, et chaque mesure renvoie à une entrée du journal."""

import json
import re
from pathlib import Path

import pytest

from app.access import get_user, peut_utiliser
from app.auth import check_password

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
    # Le badge doit viser le vrai fichier de la CI de ce dépôt.
    assert (RACINE / ".github/workflows/ci.yml").exists()
    badge = "https://github.com/DamienNerri/rag-assistant-claude/actions/workflows/ci.yml/badge.svg"
    assert badge in README.split("## 1.")[0]


def test_sept_parties():
    assert re.findall(r"^## (\d)\. ", README, re.M) == list("1234567")


def test_ancre_de_la_demo():
    demo = (RACINE / "docs/demo.md").read_text(encoding="utf-8")
    assert "README.md#2-architecture" in demo and "## 2. Architecture" in README


def test_schemas_mermaid():
    blocs = re.findall(r"```mermaid\n(\w+)", README)
    assert blocs == ["flowchart", "flowchart"]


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
    assert chemin.startswith("docs/journal/")
    entree = (RACINE / chemin).read_text(encoding="utf-8")
    # Les bancs écrivent « 20.4 » et « 86% », le README « 20,4 » et « 86 % ».
    normal = entree.replace(" %", "%").replace(",", ".")
    nombres = re.findall(r"(?<!@)\b\d+(?:,\d+)?(?: %)?", resultat)
    assert nombres, resultat
    for nombre in nombres:
        attendu = re.escape(nombre.replace(" %", "%").replace(",", "."))
        # Ni début ni fin d'un nombre plus long : « 20 » ne doit pas être trouvé dans « 20.4 ».
        assert re.search(rf"(?<![\d.]){attendu}(?!\d|\.\d)", normal), f"{nombre} absent"


def test_blocs_bash_sans_commentaire():
    # zsh interactif (Terminal du Mac) n'accepte pas les commentaires : la commande échoue.
    for bloc in re.findall(r"```bash\n(.*?)```", README, re.S):
        assert "#" not in bloc


def test_tous_les_utilisateurs_et_eux_seuls():
    section = README.split("## 4. ")[1].split("## 5. ")[0]
    logins = [li.split("|")[1].strip() for li in section.splitlines() if li.startswith("| ")][2:]
    regles = json.loads((RACINE / "acces.json").read_text(encoding="utf-8"))
    assert logins == list(regles["utilisateurs"])


@pytest.mark.parametrize("login", ["alice", "bruno", "chloe", "david"])
def test_tableau_des_droits(login):
    user = get_user(login)
    cellules = next(li for li in README.splitlines() if li.startswith(f"| {login} |"))
    champs = [c.strip() for c in cellules.strip("|").split("|")]
    entetes = next(li for li in README.splitlines() if li.startswith("| Utilisateur |"))
    assert [c.strip() for c in entetes.strip("|").split("|")][3:] == [
        "Documents publics et helpdesk", "Procédure d'arrivée (rh)",
        "Agent Clients (finance)", "Agent Audit (direction)",
    ]
    oui = {True: "oui", False: "non"}
    assert champs[1:3] == [user.role, ", ".join(user.niveaux)]
    assert champs[3:] == [
        oui["public" in user.niveaux],
        oui["rh" in user.niveaux],
        oui[peut_utiliser(user, "clients")],
        oui[peut_utiliser(user, "audit")],
    ]


def test_lancement_suit_les_reglages():
    env = (RACINE / ".env.example").read_text(encoding="utf-8")
    for nom, modele in (("OLLAMA_MODEL", "qwen3.5:9b"), ("EMBED_MODEL", "embeddinggemma")):
        assert f"{nom}={modele}" in env and f"ollama pull {modele}" in README
    assert "SIMILARITY_CUTOFF=0.35" in env and "| Seuil retenu | 0,35 |" in README
    # Lignes que les commandes sed du README remplacent
    assert re.search(r"^DATABASE_URL=$", env, re.M) and re.search(r"^JWT_SECRET=$", env, re.M)
    assert check_password("alice", re.search(r"mot de passe `([^`]+)`", README).group(1))


def test_modeles_par_defaut_et_exemple_identiques():
    """Les défauts de config.py sont ceux du .env.example."""
    env = (RACINE / ".env.example").read_text(encoding="utf-8")
    code = (RACINE / "app/config.py").read_text(encoding="utf-8")
    for nom in ("OLLAMA_MODEL", "EMBED_MODEL", "EMBED_DIM", "SIMILARITY_CUTOFF"):
        defaut = re.search(rf'''"{nom}", "?([^")]+)"?\)''', code)[1]
        assert re.search(rf"^{nom}={re.escape(defaut)}$", env, re.M), nom
    assert f"({defauts_dim(env)} dimensions)" in README


def defauts_dim(env):
    return re.search(r"^EMBED_DIM=(\d+)$", env, re.M)[1]
