"""Lecture des documents : un Document LlamaIndex par fichier, page ou ligne.

Chaque document a un identifiant stable (calculé à partir de sa source) et un niveau
d'accès, recopié ensuite sur tous ses chunks. Les formats PDF, Word et Excel
viendront au TP 6 : il suffira d'ajouter une fonction de lecture dans LOADERS.
"""

import hashlib
from collections.abc import Callable
from pathlib import Path

from llama_index.core import Document

from app import config
from app.access import niveau_document

# Métadonnées techniques : utiles au filtrage et au suivi, pas au sens. Elles sont
# exclues du texte vectorisé ET du texte envoyé au LLM.
TECHNICAL_KEYS = ["niveau", "methode", "url"]


def doc_id(*parts) -> str:
    """Identifiant stable : SHA-256 de la source (fichier, page, ligne…), 32 caractères."""
    source = "|".join(str(part) for part in parts)
    return hashlib.sha256(source.encode("utf-8")).hexdigest()[:32]


def make_document(text: str, id_parts: tuple, **metadata) -> Document:
    """Document à l'identifiant stable, dont les clés techniques restent hors du texte."""
    return Document(
        text=text,
        id_=doc_id(*id_parts),
        metadata=metadata,
        excluded_embed_metadata_keys=list(TECHNICAL_KEYS),
        excluded_llm_metadata_keys=list(TECHNICAL_KEYS),
    )


def load_text(path: Path) -> list[Document]:
    """Fichier .md ou .txt : un document, ou aucun si le fichier est vide."""
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")  # -sig : retire un éventuel BOM
    if not text.strip():
        return []
    return [
        make_document(
            text,
            (path.as_posix(),),
            source=path.name,
            niveau=niveau_document(path.name),
        )
    ]


# Extension (en minuscules) vers fonction de lecture.
LOADERS: dict[str, Callable[[Path], list[Document]]] = {
    ".md": load_text,
    ".txt": load_text,
}


def load_folder(directory) -> list[Document]:
    """Lit récursivement, dans l'ordre alphabétique, les fichiers d'un format connu."""
    documents = []
    for path in sorted(Path(directory).rglob("*")):
        loader = LOADERS.get(path.suffix.lower())
        if loader is None or not path.is_file():
            continue
        print(f"Lecture : {path.name}")
        documents.extend(loader(path))
    return documents


def load_all() -> list[Document]:
    """Tous les documents de DOCUMENTS_DIR."""
    return load_folder(config.DOCUMENTS_DIR)
