"""Découpage des documents et indexation dans la base vectorielle.

Le Markdown est d'abord découpé selon sa structure (une section par chunk), puis
tout passe par SentenceSplitter, qui ne redécoupe que les morceaux trop longs.
Les identifiants des chunks dérivent de celui du document : réindexer écrase les
mêmes points au lieu d'en créer de nouveaux.
"""

import uuid

from llama_index.core import StorageContext, VectorStoreIndex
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
            # MarkdownNodeParser donne aux sections un UUID aléatoire : on donne
            # nous-mêmes à la k-ième section un identifiant stable.
            for k, section in enumerate(markdown.get_nodes_from_documents([document])):
                section.id_ = _stable_id(k, document)
                # Le chemin des titres est déjà dans le texte : hors embedding et LLM.
                # Nouvelles listes : celles du document ne doivent pas être modifiées.
                section.excluded_embed_metadata_keys = [
                    *section.excluded_embed_metadata_keys, "header_path"
                ]
                section.excluded_llm_metadata_keys = [
                    *section.excluded_llm_metadata_keys, "header_path"
                ]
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


def build_index(reindex: bool = False, backend=None, embed_model=None):
    """Charge l'index existant, ou (ré)indexe tous les documents de DOCUMENTS_DIR.

    Sans `embed_model`, on prend celui du projet (Ollama, local) ; les tests passent
    un faux modèle. Renvoie None s'il n'y a aucun document à indexer.
    """
    backend = backend or get_backend()
    embed_model = embed_model or get_embed_model()
    if backend.exists() and not reindex:
        return VectorStoreIndex.from_vector_store(backend.store(), embed_model=embed_model)

    # Lire, découper et vectoriser avant de vider : un dossier absent, un fichier illisible
    # ou un modèle d'embeddings arrêté ne coûte pas l'index. L'écriture, elle, vient après.
    documents = load_all()
    nodes = embed_model(split(documents))  # remplit embedding : l'index ne le recalcule pas
    backend.reset()
    if not documents:
        print(f"Aucun document à indexer dans {config.DOCUMENTS_DIR}")
        return None
    storage_context = StorageContext.from_defaults(vector_store=backend.store())
    index = VectorStoreIndex(nodes, storage_context=storage_context, embed_model=embed_model)
    print(f"{len(nodes)} chunks indexés depuis {len(documents)} documents, pages ou lignes")
    return index
