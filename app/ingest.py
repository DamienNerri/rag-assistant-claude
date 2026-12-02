"""Découpage des documents et indexation dans la base vectorielle.

Le Markdown est d'abord découpé selon sa structure (une section par chunk), puis
tout passe par SentenceSplitter, qui ne redécoupe que les morceaux trop longs.
Les identifiants des chunks dérivent de celui du document : réindexer écrase les
mêmes points au lieu d'en créer de nouveaux.
"""

import uuid

from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter
from llama_index.core.schema import MetadataMode, NodeRelationship

from app import config
from app.garde_fou import CLE_SUSPECT, detecter, signaler
from app.loaders import doc_id, load_all
from app.models import get_embed_model
from app.vector_stores import get_backend


class EmbeddingError(Exception):
    """Vecteurs inutilisables : réindexer échouerait après avoir vidé la base."""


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
    if config.DETECTION_INJECTION:
        deja: dict[str, set[str]] = {}
        for node in nodes:
            marquer_si_suspect(node, deja)
    return nodes


def marquer_si_suspect(node, deja: dict[str, set[str]] | None = None) -> bool:
    """Marque le chunk qui ressemble à une consigne adressée au modèle, et le journalise.

    Le chunk est gardé : un faux positif ne fait disparaître aucune information, et le modèle
    lit la marque à côté de l'extrait. Hors embedding : elle ne doit pas changer la recherche.

    `deja` retient, par document, les motifs déjà journalisés : une consigne dans la zone de
    chevauchement de deux chunks marque les deux chunks, mais n'est journalisée qu'une fois.
    """
    motifs = detecter(node.get_content(metadata_mode=MetadataMode.NONE))
    if not motifs:
        return False
    # Nouveaux objets : métadonnées et listes peuvent être partagées avec le document.
    node.metadata = {**node.metadata, CLE_SUSPECT: ", ".join(motifs)}
    node.excluded_embed_metadata_keys = [*node.excluded_embed_metadata_keys, CLE_SUSPECT]
    origine = ", ".join(
        str(node.metadata[cle]) for cle in ("source", "page", "ticket") if cle in node.metadata
    ) or "source inconnue"
    if deja is not None:
        # Le document d'origine (une page d'un PDF, un ticket…) ; à défaut, sa description.
        source = node.relationships.get(NodeRelationship.SOURCE)
        vus = deja.setdefault(source.node_id if source is not None else origine, set())
        motifs = [m for m in motifs if m not in vus]
        vus.update(motifs)
    if motifs:
        signaler(origine, motifs)
    return True


def _vectoriser(nodes, embed_model, dimension: int | None):
    """Remplit `embedding` de chaque chunk, ou lève EmbeddingError si un vecteur est faux.

    `dimension` est celle que la base impose, None si elle les accepte toutes.
    """
    vecteurs = embed_model.get_text_embedding_batch(
        [node.get_content(metadata_mode=MetadataMode.EMBED) for node in nodes]
    )
    if len(vecteurs) != len(nodes):
        raise EmbeddingError(
            f"Le modèle d'embeddings a renvoyé {len(vecteurs)} vecteurs pour {len(nodes)} "
            "textes. Index conservé ; vérifiez EMBED_MODEL."
        )
    for node, vecteur in zip(nodes, vecteurs, strict=True):
        attendue = dimension or len(vecteurs[0] or ())
        if not vecteur or len(vecteur) != attendue:
            raise EmbeddingError(
                f"Vecteur de dimension {len(vecteur or ())} au lieu de {attendue or 'non nulle'} "
                f"({node.metadata.get('source', 'source inconnue')}). Index conservé ; "
                "vérifiez EMBED_MODEL et EMBED_DIM."
            )
        node.embedding = vecteur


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
    # ou des vecteurs manquants ou faux ne coûtent pas l'index. L'écriture se fait à côté.
    documents = load_all()
    nodes = split(documents)
    # Remplit embedding : l'index ne le recalcule pas.
    _vectoriser(nodes, embed_model, backend.dimension)
    if not nodes:
        backend.reset()
        print(f"Aucun document à indexer dans {config.DOCUMENTS_DIR}")
        return None
    # L'index en service n'est remplacé qu'une fois le nouveau complet.
    storage_context = StorageContext.from_defaults(vector_store=backend.preparer())
    VectorStoreIndex(nodes, storage_context=storage_context, embed_model=embed_model)
    backend.basculer(len(nodes))
    index = VectorStoreIndex.from_vector_store(backend.store(), embed_model=embed_model)
    print(f"{len(nodes)} chunks indexés depuis {len(documents)} documents, pages ou lignes")
    return index
