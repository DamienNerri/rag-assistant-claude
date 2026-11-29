"""Bases vectorielles derrière une même interface : exists(), reset() et store().

get_backend() choisit la base selon VECTOR_STORE. Ajouter pgvector (TP 9) revient à
écrire une classe de plus ici, sans toucher au reste du code.
"""

from app import config

BASES = ("qdrant",)


class QdrantBackend:
    """Collection Qdrant. `client` permet aux tests de passer un QdrantClient(":memory:")."""

    def __init__(self, client=None, collection_name: str | None = None):
        if client is None:
            from qdrant_client import QdrantClient

            hote, port = config.qdrant_host_port()
            client = QdrantClient(host=hote, port=port)
        self.client = client
        self.collection_name = collection_name or config.COLLECTION_NAME

    def exists(self) -> bool:
        """La collection existe-t-elle déjà (documents déjà indexés) ?"""
        return self.client.collection_exists(self.collection_name)

    def reset(self) -> None:
        """Supprime la collection, pour réindexer de zéro."""
        if self.exists():
            self.client.delete_collection(self.collection_name)

    def store(self):
        """Renvoie le QdrantVectorStore de LlamaIndex branché sur la collection."""
        from llama_index.vector_stores.qdrant import QdrantVectorStore

        return QdrantVectorStore(client=self.client, collection_name=self.collection_name)


def get_backend():
    """Backend de la base vectorielle choisie par VECTOR_STORE."""
    base = config.VECTOR_STORE.lower()
    if base == "qdrant":
        return QdrantBackend()
    raise ValueError(
        f"VECTOR_STORE inconnu ou pas encore disponible : {config.VECTOR_STORE!r} "
        f"(valeurs possibles : {', '.join(BASES)})"
    )
