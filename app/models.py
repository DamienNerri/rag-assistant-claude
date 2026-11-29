"""Fabriques des modèles : LLM (LlamaIndex et LangChain) et embeddings.

Le reste du code ne connaît que ces trois fonctions : changer de fournisseur se fait
par la variable LLM_PROVIDER, sans toucher au code. Les bibliothèques des fournisseurs
sont importées DANS les fonctions, pour ne charger que celle qui sert.
"""

from app import config

FOURNISSEURS = ("ollama", "bedrock", "openai")


def _fournisseur() -> str:
    fournisseur = config.LLM_PROVIDER.lower()
    if fournisseur not in FOURNISSEURS:
        raise ValueError(
            f"LLM_PROVIDER inconnu : {config.LLM_PROVIDER!r} "
            f"(valeurs possibles : {', '.join(FOURNISSEURS)})"
        )
    return fournisseur


def get_llm():
    """LLM au format LlamaIndex, utilisé par le moteur RAG."""
    fournisseur = _fournisseur()
    if fournisseur == "ollama":
        from llama_index.llms.ollama import Ollama

        return Ollama(
            model=config.OLLAMA_MODEL,
            base_url=config.OLLAMA_HOST,
            request_timeout=config.REQUEST_TIMEOUT,
            context_window=config.OLLAMA_NUM_CTX,
            temperature=0,
            # Modèles à réflexion (qwen3.5…) : sans ça, latence en hausse et balises
            # de réflexion dans la réponse.
            thinking=False,
        )
    if fournisseur == "bedrock":
        from llama_index.llms.bedrock_converse import BedrockConverse

        return BedrockConverse(
            model=config.BEDROCK_MODEL_ID,
            region_name=config.AWS_REGION,
            temperature=0,
            timeout=config.REQUEST_TIMEOUT,
        )
    from llama_index.llms.openai import OpenAI

    return OpenAI(model=config.OPENAI_MODEL, temperature=0, timeout=config.REQUEST_TIMEOUT)


def get_chat_model():
    """LLM au format LangChain, utilisé par l'orchestrateur et l'évaluation."""
    fournisseur = _fournisseur()
    if fournisseur == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=config.OLLAMA_MODEL,
            base_url=config.OLLAMA_HOST,
            num_ctx=config.OLLAMA_NUM_CTX,
            temperature=0,
            reasoning=False,  # coupe la réflexion des modèles qui en ont une
            client_kwargs={"timeout": config.REQUEST_TIMEOUT},
        )
    if fournisseur == "bedrock":
        from langchain_aws import ChatBedrockConverse

        return ChatBedrockConverse(
            model=config.BEDROCK_MODEL_ID,
            region_name=config.AWS_REGION,
            temperature=0,
        )
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=config.OPENAI_MODEL, temperature=0, timeout=config.REQUEST_TIMEOUT)


def get_embed_model():
    """Modèle d'embeddings, toujours local (Ollama) quel que soit le LLM.

    Les documents ne sortent ainsi jamais du Mac, même avec Bedrock ou OpenAI.
    """
    from llama_index.embeddings.ollama import OllamaEmbedding

    return OllamaEmbedding(model_name=config.EMBED_MODEL, base_url=config.OLLAMA_HOST)
