import importlib
import re
from pathlib import Path

import pytest

from app import config


@pytest.mark.parametrize(
    ("url", "attendu"),
    [
        ("http://qdrant:6333", ("qdrant", 6333)),
        ("https://exemple.fr:7000", ("exemple.fr", 7000)),
        ("qdrant:6333", ("qdrant", 6333)),
        ("localhost:6334", ("localhost", 6334)),
    ],
)
def test_qdrant_host_port(url, attendu):
    assert config.qdrant_host_port(url) == attendu


def test_qdrant_host_port_par_defaut_utilise_qdrant_url():
    assert config.qdrant_host_port() == config.qdrant_host_port(config.QDRANT_URL)


def test_variable_d_environnement_remplace_le_defaut(monkeypatch):
    monkeypatch.setenv("TOP_K", "7")
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.2")
    try:
        importlib.reload(config)
        assert config.TOP_K == 7
        assert config.OLLAMA_MODEL == "llama3.2"
    finally:
        monkeypatch.undo()
        importlib.reload(config)


def test_not_found_parle_des_documents_accessibles():
    assert "documents auxquels vous avez accès" in config.NOT_FOUND
    assert config.NOT_FOUND in config.SYSTEM_PROMPT


def test_env_example_liste_toutes_les_variables():
    racine = Path(__file__).resolve().parent.parent
    source = (racine / "app" / "config.py").read_text(encoding="utf-8")
    lues = set(re.findall(r'_(?:str|int|float)\("([A-Z0-9_]+)"', source))
    exemple = (racine / ".env.example").read_text(encoding="utf-8")
    declarees = set(re.findall(r"^([A-Z0-9_]+)=", exemple, flags=re.MULTILINE))
    assert lues, "aucune variable trouvée dans app/config.py"
    assert lues == declarees
