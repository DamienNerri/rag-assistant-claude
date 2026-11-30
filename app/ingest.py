"""Découpage des documents et indexation dans la base vectorielle.

Le Markdown est d'abord découpé selon sa structure (une section par chunk), puis
tout passe par SentenceSplitter, qui ne redécoupe que les morceaux trop longs.
Les identifiants des chunks dérivent de celui du document : réindexer écrase les
mêmes points au lieu d'en créer de nouveaux.
"""

import uuid

from llama_index.core import Settings, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter
from llama_index.core.schema import NodeRelationship

from app import config
from app.loaders import doc_id, load_all
from app.models import get_embed_model
from app.vector_stores import get_backend


def _stable_id(i: int, parent) -> str:
    """Identifiant du i-ème chunk de `parent`, stable d'une indexation à l'autre.

    Mis au format UUID, car Qdrant n'accepte que des UUID ou des entiers.
    """
    return str(uuid.UUID(doc_id(parent.id_, i)))


def split(documents):
    """Découpe les documents en chunks (TextNode), métadonnées comprises."""
    markdown = MarkdownNodeParser()
    splitter = SentenceSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        id_func=_stable_id,
    )
    sections = []
    for document in documents:
        if document.metadata.get("source", "").lower().endswith(".md"):
            # MarkdownNodeParser numérote chaque section 0 : on donne nous-mêmes à la
            # k-ième section un identifiant stable et unique.
            for k, section in enumerate(markdown.get_nodes_from_documents([document])):
                section.id_ = _stable_id(k, document)
                sections.append(section)
        else:
            sections.append(document)
    nodes = splitter.get_nodes_from_documents(sections)
    # Un chunk issu d'une section doit pointer vers le document d'origine, pas vers
    # la section intermédiaire (qui n'est jamais stockée).
    origine = {s.node_id: s.relationships.get(NodeRelationship.SOURCE) for s in sections}
    for node in nodes:
        source = node.relationships.get(NodeRelationship.SOURCE)
        if source is not None and origine.get(source.node_id) is not None:
            node.relationships[NodeRelationship.SOURCE] = origine[source.node_id]
    return nodes


def _embed_model():
    """Modèle d'embeddings déjà réglé (faux modèle des tests), sinon celui du projet."""
    return Settings._embed_model or get_embed_model()


def build_index(reindex: bool = False, backend=None):
    """Charge l'index existant, ou (ré)indexe tous les documents de DOCUMENTS_DIR.

    Renvoie None s'il n'y a aucun document à indexer.
    """
    backend = backend or get_backend()
    embed_model = _embed_model()
    if backend.exists() and not reindex:
        return VectorStoreIndex.from_vector_store(backend.store(), embed_model=embed_model)

    backend.reset()
    documents = load_all()
    if not documents:
        print(f"Aucun document à indexer dans {config.DOCUMENTS_DIR}")
        return None
    nodes = split(documents)
    storage_context = StorageContext.from_defaults(vector_store=backend.store())
    index = VectorStoreIndex(nodes, storage_context=storage_context, embed_model=embed_model)
    print(f"{len(nodes)} chunks indexés depuis {len(documents)} documents, pages ou lignes")
    return index
