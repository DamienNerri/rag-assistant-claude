"""Fixtures communes : faux modèles et Qdrant en mémoire (ni Ollama ni Docker)."""

import pytest
from llama_index.core import Settings
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.llms import MockLLM
from qdrant_client import QdrantClient

from app import config, ingest
from app.access import get_user
from app.loaders import make_document
from app.rag import RagEngine
from app.vector_stores import QdrantBackend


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
