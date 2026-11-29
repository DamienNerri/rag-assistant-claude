"""Fixtures communes : faux modèles et Qdrant en mémoire (ni Ollama ni Docker)."""

import pytest
from llama_index.core import Settings
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.llms import MockLLM
from qdrant_client import QdrantClient

from app import config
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
