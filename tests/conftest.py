"""Fixtures communes : faux modèles et Qdrant en mémoire (ni Ollama ni Docker)."""

import os
import shutil
import socket
import sqlite3
from pathlib import Path

# Avant tout import de app : un .env qui active LangSmith ferait sortir les tests sur le réseau
# (load_dotenv ne remplace pas une variable déjà posée).
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGSMITH_TRACING_V2"] = "false"  # lue en premier par le SDK

import psycopg2
import pytest
from llama_index.core import Settings
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.llms import MockLLM
from qdrant_client import QdrantClient

from app import config, ingest, loaders
from app.access import get_user
from app.loaders import make_document
from app.rag import RagEngine
from app.vector_stores import QdrantBackend

TESSERACT = shutil.which("tesseract") is not None


def pytest_collection_modifyitems(items):
    """Saute les tests marqués needs_ocr si Tesseract est absent (c'est le cas en CI)."""
    if not TESSERACT:
        for item in items:
            if item.get_closest_marker("needs_ocr"):
                item.add_marker(pytest.mark.skip(reason="Tesseract absent"))


@pytest.fixture(autouse=True, scope="session")
def _sans_reseau():
    """Ni connexion, ni envoi UDP, ni DNS, même depuis un thread qui survit à son test."""

    def interdit(*args, **kwargs):
        raise AssertionError("les tests ne se connectent jamais au réseau")

    with pytest.MonkeyPatch.context() as m:
        # sendto et sendmsg : l'UDP part sans connexion.
        for methode in ("connect", "connect_ex", "sendto", "sendmsg"):
            m.setattr(socket.socket, methode, interdit)
        # Chaque fonction de résolution interroge le DNS en C, sans appeler les autres.
        for fonction in ("getaddrinfo", "gethostbyname", "gethostbyname_ex", "gethostbyaddr",
                         "getnameinfo"):
            m.setattr(socket, fonction, interdit)
        # libpq ouvre ses connexions en C, sans passer par le module socket.
        m.setattr(psycopg2, "_connect", interdit)
        yield


@pytest.fixture(autouse=True)
def _sans_ocr(monkeypatch):
    """Sans Tesseract, l'OCR est coupé : une page scannée est simplement ignorée."""
    if not TESSERACT:
        monkeypatch.setattr(loaders, "ocr_page", lambda path, page: "")


@pytest.fixture(autouse=True)
def _sans_base_sql(monkeypatch, tmp_path):
    """Aucun test n'utilise les bases du .env : ni le helpdesk, ni l'audit, ni le secret JWT."""
    monkeypatch.setattr(config, "DATABASE_URL", "")
    monkeypatch.setattr(config, "JWT_SECRET", "")
    monkeypatch.setattr(config, "AUDIT_DB_URL", f"sqlite:///{tmp_path / 'audit.db'}")
    # Ni le mode de recherche ni le reranker du .env (RERANKER=llm appellerait Ollama).
    monkeypatch.setattr(config, "RECHERCHE", "vectoriel")
    monkeypatch.setattr(config, "RERANKER", "")


@pytest.fixture
def helpdesk_db(tmp_path):
    """URL d'une base SQLite temporaire, créée depuis le script data/helpdesk.sql."""
    script = Path(__file__).resolve().parent.parent / "data" / "helpdesk.sql"
    base = tmp_path / "helpdesk.db"
    connexion = sqlite3.connect(base)
    connexion.executescript(script.read_text(encoding="utf-8"))
    connexion.close()
    return f"sqlite:///{base}"


@pytest.fixture
def mock_models():
    """Remplace le LLM et les embeddings globaux de LlamaIndex par des faux."""
    ancien_llm, ancien_embed = Settings._llm, Settings._embed_model
    Settings.llm = MockLLM()
    Settings.embed_model = MockEmbedding(embed_dim=config.EMBED_DIM)
    yield Settings
    Settings._llm, Settings._embed_model = ancien_llm, ancien_embed


@pytest.fixture
def memory_backend():
    """Backend Qdrant en mémoire, vidé à chaque test."""
    client = QdrantClient(":memory:")
    yield QdrantBackend(client=client)
    client.close()


@pytest.fixture
def alice():
    """Salariée : niveau public seulement."""
    return get_user("alice")


@pytest.fixture
def david():
    """Direction : tous les niveaux."""
    return get_user("david")


@pytest.fixture
def engine(mock_models, memory_backend, monkeypatch):
    """Moteur RAG sur deux documents, un public et un réservé (niveau rh).

    MockEmbedding donne le même vecteur à tous les textes : tous les scores valent 1.
    Seul le filtre de droits peut donc écarter le document réservé.
    """
    documents = [
        make_document("Télétravail : 3 jours.", ("pub",), source="pub.txt", niveau="public"),
        make_document("Salaire secret : 99999.", ("rh",), source="rh.txt", niveau="rh"),
    ]
    monkeypatch.setattr(ingest, "load_all", lambda: documents)
    return RagEngine(reindex=True, configure_models=False, backend=memory_backend)
