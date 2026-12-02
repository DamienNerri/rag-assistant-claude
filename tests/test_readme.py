"""README et démo : liens valides, et chaque mesure renvoie à une entrée du journal."""

import json
import os
import re
import shutil
import subprocess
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


def _blocs_shell(texte):
    ouverture = r"^[ \t]*```(?:bash|sh|shell|zsh)\b[^\n]*\n"
    return re.findall(ouverture + r"(.*?)^[ \t]*```", texte, re.S | re.M)


def test_blocs_shell_trouve_toutes_les_formes():
    texte = "```json\nnon\n```\n\n- liste\n\n  ```sh\n  indenté\n  ```\n"
    for langage in ("bash", "shell", "zsh"):
        texte += f"\n```{langage}\n{langage}\n```\n"
    assert [b.strip() for b in _blocs_shell(texte)] == ["indenté", "bash", "shell", "zsh"]


@pytest.mark.parametrize("page", ["README.md", "CLAUDE.md"])
def test_blocs_bash_sans_commentaire(page):
    # zsh interactif (Terminal du Mac) n'accepte pas les commentaires : la commande échoue.
    blocs = _blocs_shell((RACINE / page).read_text(encoding="utf-8"))
    assert blocs
    for bloc in blocs:
        assert "#" not in bloc


def test_lancement_rejouable(tmp_path):
    """Le bloc de lancement, joué deux fois, garde le secret, la base et les réglages."""
    bloc = next(b for b in _blocs_shell(README) if "sqlite3" in b)
    (tmp_path / "data").mkdir()
    for nom in (".env.example", "data/helpdesk.sql"):
        (tmp_path / nom).write_bytes((RACINE / nom).read_bytes())
    # ollama, docker, openssl et sqlite3 sont faux. sed est le vrai : GNU dans la CI (Linux),
    # BSD sur le Mac, pour prouver que la commande marche sur les deux.
    faux = tmp_path / "bin"
    faux.mkdir()
    commandes = {
        "ollama": "exit 0",
        "docker": "exit 0",
        "openssl": "echo secret$$",
        "sqlite3": "[ -s \"$1\" ] && exit 1; cat > \"$1\"",
    }
    for nom, corps in commandes.items():
        (faux / nom).write_text(f"#!/bin/sh\n{corps}\n", encoding="utf-8")
        (faux / nom).chmod(0o755)
    # PATH fermé : seuls ces faux et les vrais cp, cat, sed et rm existent, donc ni git, ni curl,
    # ni réseau.
    for nom in ("cp", "cat", "sed", "rm"):
        (faux / nom).symlink_to(shutil.which(nom))

    def lancer():
        shell = ["/bin/sh", "-c", bloc]
        resultat = subprocess.run(shell, cwd=tmp_path, env={"PATH": str(faux)},
                                  capture_output=True, text=True, timeout=30)
        # La sauvegarde de sed (qui peut contenir le secret) ne reste jamais sur le disque, et
        # un .env.bak de l'utilisateur n'est pas touché.
        assert sorted(p.name for p in tmp_path.glob(".env*")) == [".env", ".env.bak",
                                                                    ".env.example"]
        assert (tmp_path / ".env.bak").read_text(encoding="utf-8") == "copie perso\n"
        return resultat

    def jouer():
        resultat = lancer()
        assert (resultat.returncode, resultat.stderr) == (0, "")
        return (tmp_path / ".env").read_text(encoding="utf-8")

    (tmp_path / ".env.bak").write_text("copie perso\n", encoding="utf-8")

    # Base de 0 octet, laissée par exemple par un sqlite3 interrompu : elle doit être remplie.
    (tmp_path / "data/helpdesk.db").touch()
    premier = jouer()
    assert "\nDATABASE_URL=sqlite:///data/helpdesk.db\n" in premier
    assert re.search(r"^JWT_SECRET=secret\d+$", premier, re.M)
    base = (tmp_path / "data/helpdesk.db").read_bytes()
    assert base
    personnel = premier.replace("OLLAMA_MODEL=qwen3.5:9b", "OLLAMA_MODEL=mistral")
    personnel = personnel.replace("sqlite:///data/helpdesk.db", "sqlite:///data/perso.db")
    assert "mistral" in personnel and "perso.db" in personnel
    (tmp_path / ".env").write_text(personnel, encoding="utf-8")
    assert jouer() == personnel
    assert (tmp_path / "data/helpdesk.db").read_bytes() == base
    # Dépôt déjà installé dont le .env a disparu : la base existante ne bloque pas le réglage.
    (tmp_path / ".env").unlink()
    assert "\nDATABASE_URL=sqlite:///data/helpdesk.db\n" in jouer()
    # Clone neuf : ni .env, ni base.
    (tmp_path / ".env").unlink()
    (tmp_path / "data/helpdesk.db").unlink()
    assert "\nDATABASE_URL=sqlite:///data/helpdesk.db\n" in jouer()
    assert (tmp_path / "data/helpdesk.db").read_bytes() == base
    # sqlite3 en échec (absent, par exemple) : DATABASE_URL reste vide, sans sauvegarde
    # oubliée (vérifié par lancer), et le secret est quand même rempli.
    (tmp_path / ".env").unlink()
    (tmp_path / "data/helpdesk.db").unlink()
    (faux / "sqlite3").write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    assert lancer().returncode == 0
    env = (tmp_path / ".env").read_text(encoding="utf-8")
    assert re.search(r"^DATABASE_URL=$", env, re.M)
    assert re.search(r"^JWT_SECRET=secret\d+$", env, re.M)


# Repli sans git : dossiers jamais parcourus, et seuls les fichiers texte du projet sont lus.
IGNORES = {".git", ".venv", "venv", ".tox", ".idea", ".vscode", "node_modules", "__pycache__",
           ".pytest_cache", ".ruff_cache", "data", "documents", "qdrant_storage", "pgdata",
           "mlruns"}
TEXTES = {".md", ".py", ".sh", ".yml", ".yaml", ".toml", ".txt", ".json", ".cfg", ".ini"}


def _fichiers_du_depot(racine=RACINE):
    """Fichiers suivis par git ; sans git (archive ZIP), les fichiers texte du dossier."""
    try:
        sortie = subprocess.run(["git", "ls-files", "-z"], cwd=racine, capture_output=True,
                                check=True).stdout.decode()
        noms = [nom for nom in sortie.split("\0") if nom]
        # Archive extraite dans un autre dépôt git : la liste est vide ou étrangère.
        if "README.md" in noms:
            return [racine / nom for nom in noms]
    except (OSError, subprocess.CalledProcessError):
        pass
    fichiers = []
    for dossier, sous_dossiers, noms in os.walk(racine):
        sous_dossiers[:] = sorted(d for d in sous_dossiers if d not in IGNORES)
        for nom in noms:
            secret = nom.startswith(".env") and nom != ".env.example"
            if not secret and (Path(nom).suffix in TEXTES or nom in {"Dockerfile", ".env.example"}):
                fichiers.append(Path(dossier) / nom)
    return fichiers


# « sed », d'autres options ou un script entre guillemets, puis -i (seul ou groupé, comme -Ei)
# et un argument vide.
SED_MACOS = re.compile(r"""\bsed\b(?:'[^'\n]*'|"[^"\n]*"|[^\n;|&'"])*?\s-[A-Za-z]*i\s*(''|"")""")


def test_aucun_sed_propre_a_macos():
    """« sed -i » suivi d'un argument vide : macOS seulement, GNU sed le prend pour le script."""
    fautifs = []
    for chemin in _fichiers_du_depot():
        try:
            texte = chemin.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        fautifs += [str(chemin.relative_to(RACINE)) for _ in SED_MACOS.finditer(texte)]
    assert fautifs == []


def test_motif_sed_macos():
    # Exemples construits par morceaux, pour que ce fichier ne contienne pas lui-même la forme.
    for vide in ("''", '""'):
        for debut in ("sed -i", "sed -E -i", "sed -Ei", "x && sed -n -i", "sed -e 's|a|b|' -i"):
            assert SED_MACOS.search(f"{debut} {vide} .env"), debut
        assert not SED_MACOS.search(f"sed -n p f | grep -i {vide}")
    for correct in ("sed -i.sed-tmp 's|a|b|' .env", "sed -i 's|a|b|' f", "sed 's|i|j|' ''"):
        assert not SED_MACOS.search(correct), correct


def _faux_depot(tmp_path):
    vide = "''"
    (tmp_path / "README.md").write_text("ok\n", encoding="utf-8")
    (tmp_path / ".env.example").write_text("A=\n", encoding="utf-8")
    for nom in (".venv/x.sh", "docs/y.md", "documents/z.md", ".env", "docs/image.png"):
        (tmp_path / nom).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / nom).write_text(f"sed -i {vide} f\n", encoding="utf-8")
    return tmp_path


def test_fichiers_du_depot_sans_git(monkeypatch, tmp_path):
    def sans_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", sans_git)
    racine = _faux_depot(tmp_path)
    fichiers = _fichiers_du_depot(racine)
    noms = {p.relative_to(racine).as_posix() for p in fichiers}
    # Ni .venv, ni documents, ni .env (secret), ni fichier binaire.
    assert noms == {"README.md", ".env.example", "docs/y.md"}
    fautifs = [p.name for p in fichiers if SED_MACOS.search(p.read_text(encoding="utf-8"))]
    assert fautifs == ["y.md"]


def test_fichiers_du_depot_dans_un_autre_depot_git(monkeypatch, tmp_path):
    # git répond sans erreur mais ne liste rien (dépôt parent) : le repli est pris.
    def git_vide(*args, **kwargs):
        return subprocess.CompletedProcess(args, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr(subprocess, "run", git_vide)
    racine = _faux_depot(tmp_path)
    assert {p.relative_to(racine).as_posix() for p in _fichiers_du_depot(racine)} == {
        "README.md", ".env.example", "docs/y.md"}


def test_fichiers_du_depot_reel():
    noms = {p.relative_to(RACINE).as_posix() for p in _fichiers_du_depot()}
    assert {"README.md", "CLAUDE.md", "tests/test_readme.py"} <= noms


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


def test_gouvernance_et_purge_documentees():
    """TKT-37 : document de gouvernance lié, commande de purge dans le README et CLAUDE.md."""
    claude = (RACINE / "CLAUDE.md").read_text(encoding="utf-8")
    assert "](docs/gouvernance.md)" in README
    for page in (README, claude):
        assert "python -m scripts.purger_journal" in page
        assert "AUDIT_RETENTION_JOURS" in page
    gouvernance = (RACINE / "docs/gouvernance.md").read_text(encoding="utf-8")
    titres = re.findall(r"^## \d\. (.+)$", gouvernance, re.M)
    assert titres == [
        "Flux de données", "Données personnelles et protections",
        "Conservation du journal d'audit", "AI Act", "RGPD", "Validation d'un modèle",
    ]
    assert "python -m scripts.purger_journal" in gouvernance
    for lien in re.findall(r"\]\(([^)\s]+)\)", gouvernance):
        assert (RACINE / "docs" / lien).exists(), lien
