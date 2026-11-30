"""Lecture, découpage et indexation (sans Ollama ni Docker : faux modèles, Qdrant en mémoire)."""

import shutil
from pathlib import Path

import pytest
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.schema import MetadataMode, NodeRelationship

from app import config
from app.ingest import build_index, split
from app.loaders import TECHNICAL_KEYS, doc_id, load_folder, load_text, make_document

EXEMPLE = Path(__file__).resolve().parent.parent / "documents" / "exemple_guide_interne.md"


@pytest.fixture
def dossier_exemple(tmp_path, monkeypatch):
    """DOCUMENTS_DIR pointe vers un dossier qui ne contient que le guide d'exemple."""
    shutil.copy(EXEMPLE, tmp_path / EXEMPLE.name)
    monkeypatch.setattr(config, "DOCUMENTS_DIR", str(tmp_path))
    return tmp_path


def _nb_points(backend) -> int:
    return backend.client.count(backend.collection_name).count


def test_doc_id_is_stable():
    assert doc_id("guide.md", 1) == doc_id("guide.md", 1)
    assert len(doc_id("guide.md", 1)) == 32
    assert doc_id("guide.md", 1) != doc_id("guide.md", 2)
    assert doc_id("guide.md") != doc_id("autre.md")


def test_load_text_metadata_and_empty_file(tmp_path):
    (tmp_path / "vide.txt").write_text("  \n", encoding="utf-8")
    assert load_text(tmp_path / "vide.txt") == []

    [document] = load_text(EXEMPLE)
    assert document.metadata == {"source": EXEMPLE.name, "niveau": "public"}
    assert document.id_ == load_text(EXEMPLE)[0].id_


def test_load_folder_is_recursive_sorted_and_ignores_unknown_formats(tmp_path, capsys):
    (tmp_path / "sous").mkdir()
    (tmp_path / "sous" / "b.md").write_text("# B\n\nTexte B.", encoding="utf-8")
    (tmp_path / "a.txt").write_text("Texte A.", encoding="utf-8")
    (tmp_path / "c.bin").write_bytes(b"\x00\x01")

    documents = load_folder(tmp_path)

    assert [d.metadata["source"] for d in documents] == ["a.txt", "b.md"]
    assert "Lecture : a.txt" in capsys.readouterr().out


def test_markdown_is_split_by_section():
    chunks = split(load_text(EXEMPLE))

    assert len(chunks) == 5
    titres = ["# Guide interne", "## Télétravail", "## Congés", "## Notes de frais",
              "## Support informatique"]
    for chunk, titre in zip(chunks, titres, strict=True):
        assert chunk.text.startswith(titre)
    # Le niveau passe du document à chacun de ses chunks.
    assert all(chunk.metadata["niveau"] == "public" for chunk in chunks)
    # Chaque chunk pointe vers le document d'origine.
    document = load_text(EXEMPLE)[0]
    assert {c.relationships[NodeRelationship.SOURCE].node_id for c in chunks} == {document.id_}
    # Identifiants uniques, et stables d'un découpage à l'autre.
    assert len({c.node_id for c in chunks}) == 5
    assert [c.node_id for c in chunks] == [c.node_id for c in split(load_text(EXEMPLE))]


def test_technical_metadata_stays_out_of_embed_and_llm_text():
    document = make_document(
        "Contenu utile.", ("x",), source="x.md", niveau="rh", methode="ocr", url="http://interne"
    )
    [chunk] = split([document])

    for mode in (MetadataMode.EMBED, MetadataMode.LLM):
        texte = chunk.get_content(metadata_mode=mode)
        assert "Contenu utile." in texte
        assert "x.md" in texte
        for cle in TECHNICAL_KEYS:
            assert cle not in texte
        assert "ocr" not in texte and "http://interne" not in texte
    # Les métadonnées restent sur le chunk pour le filtrage.
    assert chunk.metadata["niveau"] == "rh"


def test_reindex_does_not_create_duplicates(mock_models, memory_backend, dossier_exemple):
    embed = mock_models.embed_model
    assert build_index(reindex=True, backend=memory_backend, embed_model=embed) is not None
    premier = _nb_points(memory_backend)
    build_index(reindex=True, backend=memory_backend, embed_model=embed)

    assert premier == 5
    assert _nb_points(memory_backend) == premier


def test_build_index_loads_existing_index_without_reindexing(
    mock_models, memory_backend, dossier_exemple, capsys
):
    build_index(reindex=True, backend=memory_backend, embed_model=mock_models.embed_model)
    capsys.readouterr()

    assert build_index(backend=memory_backend, embed_model=mock_models.embed_model) is not None
    assert "chunks indexés" not in capsys.readouterr().out
    assert _nb_points(memory_backend) == 5


def test_build_index_without_documents_returns_none(
    mock_models, memory_backend, tmp_path, monkeypatch
):
    monkeypatch.setattr(config, "DOCUMENTS_DIR", str(tmp_path))

    embed = mock_models.embed_model
    assert build_index(reindex=True, backend=memory_backend, embed_model=embed) is None


def test_stable_ids_overwrite_points_without_reset(mock_models, memory_backend):
    """Même sans reset(), indexer deux fois les mêmes chunks écrase les mêmes points."""
    for _ in range(2):
        contexte = StorageContext.from_defaults(vector_store=memory_backend.store())
        VectorStoreIndex(
            split(load_text(EXEMPLE)), storage_context=contexte, embed_model=mock_models.embed_model
        )

    assert _nb_points(memory_backend) == 5


def test_header_path_stays_out_of_embed_text():
    [document] = load_text(EXEMPLE)
    [premier, *_] = split([document])

    assert "header_path" not in document.excluded_embed_metadata_keys
    assert "header_path" not in premier.get_content(metadata_mode=MetadataMode.EMBED)
    assert "header_path" not in premier.get_content(metadata_mode=MetadataMode.LLM)
