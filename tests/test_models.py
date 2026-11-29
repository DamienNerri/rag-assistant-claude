import json
import subprocess
import sys

import pytest
from llama_index.core import Document, StorageContext, VectorStoreIndex

from app import config, models, vector_stores
from app.vector_stores import QdrantBackend

# Bibliothèques de fournisseurs qui ne doivent pas être chargées par `import app.models`.
FOURNISSEURS = (
    "llama_index.llms.ollama",
    "llama_index.llms.bedrock_converse",
    "llama_index.llms.openai",
    "llama_index.embeddings.ollama",
    "langchain_ollama",
    "langchain_aws",
    "langchain_openai",
    "ollama",
    "openai",
    "boto3",
)


@pytest.mark.parametrize("fabrique", [models.get_llm, models.get_chat_model])
def test_fournisseur_inconnu(monkeypatch, fabrique):
    monkeypatch.setattr(config, "LLM_PROVIDER", "mistral-cloud")
    with pytest.raises(ValueError, match="LLM_PROVIDER inconnu : 'mistral-cloud'"):
        fabrique()


def test_base_vectorielle_inconnue(monkeypatch):
    monkeypatch.setattr(config, "VECTOR_STORE", "chroma")
    with pytest.raises(ValueError, match="VECTOR_STORE inconnu"):
        vector_stores.get_backend()


def test_pgvector_pas_encore_disponible(monkeypatch):
    monkeypatch.setattr(config, "VECTOR_STORE", "pgvector")
    with pytest.raises(ValueError, match="pgvector"):
        vector_stores.get_backend()


def test_importer_app_models_ne_charge_aucun_fournisseur():
    # Sous-processus : les autres tests ont pu charger ces bibliothèques ici.
    code = (
        "import json, sys; import app.models, app.vector_stores; "
        f"prefixes = {FOURNISSEURS!r}; "
        "print(json.dumps(sorted(m for m in sys.modules "
        "if any(m == p or m.startswith(p + '.') for p in prefixes))))"
    )
    sortie = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert json.loads(sortie.stdout) == []


def test_get_llm_ollama_parametres(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    llm = models.get_llm()
    assert type(llm).__name__ == "Ollama"
    assert llm.model == config.OLLAMA_MODEL
    assert llm.base_url == config.OLLAMA_HOST
    assert llm.context_window == config.OLLAMA_NUM_CTX
    assert llm.request_timeout == config.REQUEST_TIMEOUT
    assert llm.temperature == 0
    assert llm.thinking is False


def test_get_chat_model_ollama_parametres(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "OLLAMA")  # la casse ne compte pas
    chat = models.get_chat_model()
    assert type(chat).__name__ == "ChatOllama"
    assert chat.model == config.OLLAMA_MODEL
    assert chat.num_ctx == config.OLLAMA_NUM_CTX
    assert chat.temperature == 0
    assert chat.reasoning is False


@pytest.mark.parametrize("fournisseur", ["ollama", "bedrock", "openai"])
def test_embeddings_toujours_locaux(monkeypatch, fournisseur):
    monkeypatch.setattr(config, "LLM_PROVIDER", fournisseur)
    embed = models.get_embed_model()
    assert type(embed).__name__ == "OllamaEmbedding"
    assert embed.model_name == config.EMBED_MODEL
    assert embed.base_url == config.OLLAMA_HOST


def test_get_llm_openai(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "cle-de-test")
    llm = models.get_llm()
    assert type(llm).__name__ == "OpenAI"
    assert llm.model == config.OPENAI_MODEL


def test_backend_exists_et_reset(memory_backend, mock_models):
    assert not memory_backend.exists()
    contexte = StorageContext.from_defaults(vector_store=memory_backend.store())
    VectorStoreIndex.from_documents([Document(text="Bonjour")], storage_context=contexte)
    assert memory_backend.exists()
    memory_backend.reset()
    assert not memory_backend.exists()
    memory_backend.reset()  # sans collection : ne plante pas


def test_backend_nom_de_collection_par_defaut(memory_backend):
    assert memory_backend.collection_name == config.COLLECTION_NAME


def test_get_backend_qdrant(monkeypatch):
    monkeypatch.setattr(config, "VECTOR_STORE", "qdrant")
    monkeypatch.setattr(config, "QDRANT_URL", "http://qdrant-test:6400")
    backend = vector_stores.get_backend()
    assert isinstance(backend, QdrantBackend)
    backend.client.close()


def test_mock_models(mock_models):
    assert type(mock_models.llm).__name__ == "MockLLM"
    assert len(mock_models.embed_model.get_text_embedding("test")) == config.EMBED_DIM
