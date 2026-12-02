import importlib
import re
from pathlib import Path

import dotenv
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
    lues = set(re.findall(r'_(?:str|int|float|bool)\("([A-Z0-9_]+)"', source))
    exemple = (racine / ".env.example").read_text(encoding="utf-8")
    declarees = set(re.findall(r"^([A-Z0-9_]+)=", exemple, flags=re.MULTILINE))
    assert lues, "aucune variable trouvée dans app/config.py"
    # Lues par le SDK LangSmith, pas par app/config.py
    langsmith = {"LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT"}
    assert lues | langsmith == declarees


def test_variable_vide_garde_le_defaut(monkeypatch):
    monkeypatch.setenv("TOP_K", "")
    monkeypatch.setenv("OLLAMA_HOST", "  ")
    assert config._int("TOP_K", 3) == 3
    assert config._str("OLLAMA_HOST", "http://localhost:11434") == "http://localhost:11434"


def test_variable_mal_typee_donne_un_message_clair(monkeypatch):
    monkeypatch.setenv("EMBED_DIM", "abc")
    with pytest.raises(ValueError, match="EMBED_DIM doit être un entier"):
        config._int("EMBED_DIM", 1024)


@pytest.mark.parametrize("url", ["qdrant:abc", "http://qdrant:99999"])
def test_qdrant_host_port_invalide(url):
    with pytest.raises(ValueError, match="Adresse Qdrant invalide"):
        config.qdrant_host_port(url)


def test_qdrant_host_port_sans_port_ni_crochets_ipv6():
    assert config.qdrant_host_port("qdrant") == ("qdrant", 6333)
    assert config.qdrant_host_port("[::1]:6333") == ("::1", 6333)


@pytest.mark.parametrize("valeur", ["0", "-1", "1441"])
def test_token_minutes_borne(monkeypatch, valeur):
    monkeypatch.setenv("TOKEN_MINUTES", valeur)
    try:
        with pytest.raises(ValueError, match="TOKEN_MINUTES"):
            importlib.reload(config)
    finally:
        monkeypatch.undo()
        importlib.reload(config)


@pytest.mark.parametrize(("nom", "valeur"), [
    ("MAX_BODY_BYTES", "0"), ("TOKEN_RATE_SECONDS", "0"), ("TOKEN_RATE_PER_ADDRESS", "-1"),
    ("TOKEN_RATE_PER_LOGIN", "0"), ("API_DOCS", "non"), ("API_DOCS", "0"),
])
def test_reglages_de_l_api_bornes(monkeypatch, nom, valeur):
    """API_DOCS : une faute de frappe ne laisse pas /docs ouvert en silence."""
    monkeypatch.setenv(nom, valeur)
    try:
        with pytest.raises(ValueError, match=nom):
            importlib.reload(config)
    finally:
        monkeypatch.undo()
        importlib.reload(config)


@pytest.mark.parametrize(("valeur", "attendu"), [("False", False), ("TRUE", True), ("", True)])
def test_booleen(monkeypatch, valeur, attendu):
    monkeypatch.setenv("API_DOCS", valeur)
    assert config._bool("API_DOCS", True) is attendu


@pytest.mark.parametrize("valeur", ["-1", "nan", "inf", "gratuit"])
def test_prix_invalide_refuse(monkeypatch, valeur):
    monkeypatch.setenv("PRIX_ENTREE_OPENAI", valeur)
    with pytest.raises(ValueError, match="PRIX_ENTREE_OPENAI"):
        config._float("PRIX_ENTREE_OPENAI", 0.15, 0)


def test_prix_nul_ou_par_defaut(monkeypatch):
    monkeypatch.setenv("PRIX_ENTREE_OPENAI", "0")
    assert config._float("PRIX_ENTREE_OPENAI", 0.15, 0) == 0
    monkeypatch.delenv("PRIX_ENTREE_OPENAI")
    assert config._float("PRIX_ENTREE_OPENAI", 0.15, 0) == 0.15


@pytest.mark.parametrize(
    ("valeur", "attendu"), [("€", "€"), (" EUR ", "EUR"), ("", "USD")]
)
def test_devise(monkeypatch, valeur, attendu):
    """TKT-46 : devise affichée avec le coût ; vide = défaut « USD » (celle des prix par défaut)."""
    monkeypatch.setenv("DEVISE", valeur)
    try:
        importlib.reload(config)
        assert config.DEVISE == attendu
    finally:
        monkeypatch.undo()
        importlib.reload(config)


def test_devise_par_defaut_celle_des_prix(monkeypatch):
    """TKT-46 : sans .env ni variable, les prix par défaut sont des tarifs en dollars, et la
    devise affichée aussi."""
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: None)
    for nom in ("DEVISE", "PRIX_ENTREE_OPENAI", "PRIX_SORTIE_OPENAI"):
        monkeypatch.delenv(nom, raising=False)
    try:
        importlib.reload(config)
        assert config.DEVISE == "USD"
        assert config.PRIX["openai"] == (0.15, 0.60)
    finally:
        monkeypatch.undo()
        importlib.reload(config)


@pytest.mark.parametrize("valeur", ["dollars", "€\n$", "\x1b[31m"])
def test_devise_invalide_refusee(monkeypatch, valeur):
    """Trop longue ou non imprimable : elle partirait telle quelle dans la réponse de l'agent."""
    monkeypatch.setenv("DEVISE", valeur)
    try:
        with pytest.raises(ValueError, match="DEVISE"):
            importlib.reload(config)
    finally:
        monkeypatch.undo()
        importlib.reload(config)


@pytest.mark.parametrize("valeur", ["0", "-5", "3651", "six mois"])
def test_retention_du_journal_invalide(monkeypatch, valeur):
    monkeypatch.setenv("AUDIT_RETENTION_JOURS", valeur)
    try:
        with pytest.raises(ValueError, match="AUDIT_RETENTION_JOURS"):
            importlib.reload(config)
    finally:
        monkeypatch.undo()
        importlib.reload(config)


def test_retention_du_journal(monkeypatch):
    monkeypatch.setenv("AUDIT_RETENTION_JOURS", "30")
    try:
        assert importlib.reload(config).AUDIT_RETENTION_JOURS == 30
    finally:
        monkeypatch.undo()
        importlib.reload(config)
    assert config.AUDIT_RETENTION_JOURS == 180


def test_int_maximum(monkeypatch):
    monkeypatch.setenv("X_TEST", "11")
    with pytest.raises(ValueError, match="X_TEST doit valoir au plus 10, reçu 11"):
        config._int("X_TEST", 1, minimum=1, maximum=10)
    monkeypatch.setenv("X_TEST", "10")
    assert config._int("X_TEST", 1, minimum=1, maximum=10) == 10


@pytest.mark.parametrize("valeur", ["0", "-1"])
def test_chunk_size_au_moins_1(monkeypatch, valeur):
    """Avec 0, app/creux.encoder_documents divisait par zéro (TKT-40)."""
    monkeypatch.setenv("CHUNK_SIZE", valeur)
    try:
        with pytest.raises(ValueError, match="CHUNK_SIZE doit valoir au moins 1"):
            importlib.reload(config)
    finally:
        monkeypatch.undo()
        importlib.reload(config)


@pytest.mark.parametrize(("variables", "message"), [
    ({"CHUNK_OVERLAP": "-1"}, "CHUNK_OVERLAP doit valoir au moins 0"),
    ({"CHUNK_SIZE": "20", "CHUNK_OVERLAP": "30"},
     r"CHUNK_OVERLAP \(30\) doit être inférieur à CHUNK_SIZE \(20\)"),
    ({"CHUNK_SIZE": "64", "CHUNK_OVERLAP": "64"},
     r"CHUNK_OVERLAP \(64\) doit être inférieur à CHUNK_SIZE \(64\)"),
])
def test_chunk_overlap_coherent(monkeypatch, variables, message):
    """Message clair au chargement, plutôt qu'une erreur anglaise de LlamaIndex à l'indexation."""
    for nom, valeur in variables.items():
        monkeypatch.setenv(nom, valeur)
    try:
        with pytest.raises(ValueError, match=message):
            importlib.reload(config)
    finally:
        monkeypatch.undo()
        importlib.reload(config)


def test_chunk_overlap_juste_sous_chunk_size(monkeypatch):
    monkeypatch.setenv("CHUNK_SIZE", "64")
    monkeypatch.setenv("CHUNK_OVERLAP", "63")
    try:
        importlib.reload(config)
        assert (config.CHUNK_SIZE, config.CHUNK_OVERLAP) == (64, 63)
    finally:
        monkeypatch.undo()
        importlib.reload(config)
