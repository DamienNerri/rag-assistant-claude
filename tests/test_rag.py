"""Lecture, découpage et indexation (sans Ollama ni Docker : faux modèles, Qdrant en mémoire)."""

import os
import shutil
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import pytest
from llama_index.core import Settings, StorageContext, VectorStoreIndex
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.llms import (
    ChatMessage,
    ChatResponse,
    CompletionResponse,
    LLMMetadata,
    MockLLM,
)
from llama_index.core.schema import MetadataMode, NodeRelationship
from qdrant_client import models

from app import config
from app.agents import safe_eval
from app.ingest import EmbeddingError, build_index, split
from app.loaders import (
    TECHNICAL_KEYS,
    DocumentsDirError,
    doc_id,
    load_folder,
    load_text,
    make_document,
)
from app.rag import RagEngine, access_filter, format_source
from app.vector_stores import EcritureError, PgVectorBackend, QdrantBackend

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


def test_unreadable_file_keeps_the_existing_index(
    mock_models, memory_backend, dossier_exemple
):
    embed = mock_models.embed_model
    build_index(reindex=True, backend=memory_backend, embed_model=embed)
    (dossier_exemple / "casse.docx").write_bytes(b"pas un document Word")

    with pytest.raises(BadZipFile):
        build_index(reindex=True, backend=memory_backend, embed_model=embed)
    assert _nb_points(memory_backend) == 5


def test_failed_split_keeps_the_existing_index(
    mock_models, memory_backend, dossier_exemple, monkeypatch
):
    embed = mock_models.embed_model
    build_index(reindex=True, backend=memory_backend, embed_model=embed)

    def echec(documents):
        raise ValueError("découpage impossible")

    monkeypatch.setattr("app.ingest.split", echec)
    with pytest.raises(ValueError, match="découpage"):
        build_index(reindex=True, backend=memory_backend, embed_model=embed)
    assert _nb_points(memory_backend) == 5


@pytest.mark.parametrize("cas", ["absent", "fichier"])
def test_missing_folder_keeps_the_existing_index(
    mock_models, memory_backend, dossier_exemple, monkeypatch, cas
):
    embed = mock_models.embed_model
    build_index(reindex=True, backend=memory_backend, embed_model=embed)
    mauvais = dossier_exemple / ("docments" if cas == "absent" else EXEMPLE.name)
    monkeypatch.setattr(config, "DOCUMENTS_DIR", str(mauvais))

    with pytest.raises(DocumentsDirError, match="DOCUMENTS_DIR") as erreur:
        build_index(reindex=True, backend=memory_backend, embed_model=embed)
    assert str(mauvais) in str(erreur.value)
    assert _nb_points(memory_backend) == 5


class PanneEmbedding(MockEmbedding):
    """Modèle qui tombe en panne au deuxième lot."""

    appels: int = 0

    def _get_text_embeddings(self, texts):
        self.appels += 1
        if self.appels > 1:
            raise ConnectionError("Ollama arrêté")
        return super()._get_text_embeddings(texts)


def test_failed_embeddings_keep_the_existing_index(mock_models, memory_backend, dossier_exemple):
    build_index(reindex=True, backend=memory_backend, embed_model=mock_models.embed_model)
    (dossier_exemple / "nouveau.txt").write_text("Nouveau.", encoding="utf-8")
    panne = PanneEmbedding(embed_dim=config.EMBED_DIM, embed_batch_size=2)

    with pytest.raises(ConnectionError, match="Ollama arrêté"):
        build_index(reindex=True, backend=memory_backend, embed_model=panne)
    assert panne.appels == 2  # la panne survient après un premier lot réussi
    assert _nb_points(memory_backend) == 5


class FauxVecteurs(MockEmbedding):
    """Modèle qui abîme ses vecteurs : `abime` reçoit la liste d'un lot et rend la sienne."""

    abime: Any

    def _get_text_embeddings(self, texts):
        return self.abime(super()._get_text_embeddings(texts))


@pytest.mark.parametrize(
    ("abime", "message"),
    [
        (lambda v: v[:-1], "4 vecteurs pour 5 textes"),
        (lambda v: [*v, v[0]], "6 vecteurs pour 5 textes"),
        (lambda v: [], "0 vecteurs pour 5 textes"),
        (lambda v: [[], *v[1:]], "dimension 0"),
        (lambda v: [*v[:-1], []], "dimension 0"),
        (lambda v: [[] for _ in v], "dimension 0 au lieu de non nulle"),
        (lambda v: [*v[:-1], v[-1][:-1]], "dimension 767 au lieu de 768"),
    ],
)
def test_wrong_vectors_keep_the_existing_index(
    mock_models, memory_backend, dossier_exemple, abime, message
):
    build_index(reindex=True, backend=memory_backend, embed_model=mock_models.embed_model)
    faux = FauxVecteurs(embed_dim=768, abime=abime)

    with pytest.raises(EmbeddingError, match=message):
        build_index(reindex=True, backend=memory_backend, embed_model=faux)
    assert _nb_points(memory_backend) == 5


@pytest.mark.parametrize("rang", [0, -1])
def test_none_vector_keeps_the_existing_index(memory_backend, dossier_exemple, rang):
    class Nul(MockEmbedding):
        def get_text_embedding_batch(self, texts, **kwargs):
            vecteurs = super().get_text_embedding_batch(texts, **kwargs)
            vecteurs[rang] = None
            return vecteurs

    embed = MockEmbedding(embed_dim=8)
    build_index(reindex=True, backend=memory_backend, embed_model=embed)
    with pytest.raises(EmbeddingError, match="dimension 0"):
        build_index(reindex=True, backend=memory_backend, embed_model=Nul(embed_dim=8))
    assert _nb_points(memory_backend) == 5


def test_wrong_pgvector_dimension_never_reaches_reset(monkeypatch, dossier_exemple):
    monkeypatch.setattr(config, "EMBED_DIM", 1024)
    backend = PgVectorBackend()  # la construction ne se connecte pas
    appels = []
    monkeypatch.setattr(backend, "exists", lambda: True)
    monkeypatch.setattr(backend, "reset", lambda: appels.append("reset"))

    with pytest.raises(EmbeddingError, match="dimension 768 au lieu de 1024.*EMBED_DIM"):
        build_index(reindex=True, backend=backend, embed_model=MockEmbedding(embed_dim=768))
    assert appels == []


def test_qdrant_accepts_another_dimension(memory_backend, dossier_exemple):
    """Qdrant recrée la collection à la dimension du modèle, quel que soit EMBED_DIM."""
    for dim in (8, 16):
        embed = MockEmbedding(embed_dim=dim)
        build_index(reindex=True, backend=memory_backend, embed_model=embed)
    assert _nb_points(memory_backend) == 5


@pytest.mark.skipif(os.geteuid() == 0, reason="root lit tous les dossiers")
@pytest.mark.parametrize("mode", [0o000, 0o444])  # 444 : noms visibles, fichiers inaccessibles
def test_unreadable_subfolder_keeps_the_existing_index(
    mock_models, memory_backend, dossier_exemple, mode
):
    embed = mock_models.embed_model
    sous_dossier = dossier_exemple / "a" / "rh"
    sous_dossier.mkdir(parents=True)
    (sous_dossier / "b.txt").write_text("Autre texte.", encoding="utf-8")
    build_index(reindex=True, backend=memory_backend, embed_model=embed)

    sous_dossier.chmod(mode)
    try:
        with pytest.raises(DocumentsDirError, match="a/rh"):
            build_index(reindex=True, backend=memory_backend, embed_model=embed)
    finally:
        sous_dossier.chmod(0o755)
    assert _nb_points(memory_backend) == 6


def _collections(backend):
    return sorted(c.name for c in backend.client.get_collections().collections)


def _index_en_service(backend, embed, origine):
    """Index créé par une réindexation (alias), ou par l'ancien code (vraie collection)."""
    if origine == "alias":
        build_index(reindex=True, backend=backend, embed_model=embed)
        return
    contexte = StorageContext.from_defaults(vector_store=backend.store())
    VectorStoreIndex(split(load_text(EXEMPLE)), storage_context=contexte, embed_model=embed)
    assert _collections(backend) == [backend.collection_name]


ORIGINES = pytest.mark.parametrize("origine", ["alias", "ancien-code"])


@ORIGINES
@pytest.mark.parametrize("dim", [768, 16], ids=["meme-dimension", "autre-dimension"])
def test_failed_write_keeps_the_existing_index(
    mock_models, memory_backend, dossier_exemple, monkeypatch, dim, origine
):
    """Panne au milieu de l'écriture : l'ancien index répond, l'essai suivant réussit."""
    embed, client = mock_models.embed_model, memory_backend.client
    _index_en_service(memory_backend, embed, origine)
    ecrire = client.upload_points

    def panne(collection_name, points, **options):
        ecrire(collection_name, list(points)[:2], **options)
        raise ConnectionError("base arrêtée")

    monkeypatch.setattr(client, "upload_points", panne)
    with pytest.raises(ConnectionError, match="base arrêtée"):
        build_index(
            reindex=True, backend=memory_backend, embed_model=MockEmbedding(embed_dim=dim)
        )
    index = build_index(backend=memory_backend, embed_model=embed)
    assert len(index.as_retriever(similarity_top_k=9).retrieve("télétravail ?")) == 5

    monkeypatch.setattr(client, "upload_points", ecrire)
    build_index(reindex=True, backend=memory_backend, embed_model=embed)
    assert _nb_points(memory_backend) == 5
    assert len(_collections(memory_backend)) == 1  # le reste de l'essai raté est effacé


@ORIGINES
def test_partial_write_keeps_the_existing_index(
    mock_models, memory_backend, dossier_exemple, monkeypatch, origine
):
    """Une écriture perdue sans erreur ne doit pas mettre un index partiel en service."""
    embed, client = mock_models.embed_model, memory_backend.client
    _index_en_service(memory_backend, embed, origine)
    ecrire = client.upload_points
    monkeypatch.setattr(
        client, "upload_points",
        lambda collection_name, points, **o: ecrire(collection_name, list(points)[:3], **o),
    )
    with pytest.raises(EcritureError, match="3 chunks écrits au lieu de 5"):
        build_index(reindex=True, backend=memory_backend, embed_model=embed)
    assert _nb_points(memory_backend) == 5


def test_failed_switch_keeps_the_existing_index(
    mock_models, memory_backend, dossier_exemple, monkeypatch
):
    embed, client = mock_models.embed_model, memory_backend.client
    build_index(reindex=True, backend=memory_backend, embed_model=embed)

    def panne(operations):
        raise ConnectionError("base arrêtée")

    monkeypatch.setattr(client, "update_collection_aliases", panne)
    with pytest.raises(ConnectionError):
        build_index(reindex=True, backend=memory_backend, embed_model=embed)
    assert _nb_points(memory_backend) == 5


def test_interrupted_migration_never_deletes_the_only_copy(
    mock_models, memory_backend, dossier_exemple, monkeypatch
):
    """Ancien index supprimé, alias pas encore créé : la copie complète survit aux essais ratés."""
    embed, client = mock_models.embed_model, memory_backend.client
    _index_en_service(memory_backend, embed, "ancien-code")

    def panne(*args, **options):
        raise ConnectionError("base arrêtée")

    with monkeypatch.context() as m:
        m.setattr(client, "update_collection_aliases", panne)
        with pytest.raises(ConnectionError):
            build_index(reindex=True, backend=memory_backend, embed_model=embed)
    [copie] = _collections(memory_backend)
    with monkeypatch.context() as m:
        m.setattr(client, "upload_points", panne)
        with pytest.raises(ConnectionError):
            build_index(reindex=True, backend=memory_backend, embed_model=embed)
    assert copie in _collections(memory_backend) and client.count(copie).count == 5
    build_index(reindex=True, backend=memory_backend, embed_model=embed)
    assert _nb_points(memory_backend) == 5 and len(_collections(memory_backend)) == 1


def test_index_from_before_aliases_is_replaced(mock_models, memory_backend, dossier_exemple):
    """Un index créé sous le vrai nom devient un alias, sans doublon ni reste."""
    embed, nom = mock_models.embed_model, memory_backend.collection_name
    _index_en_service(memory_backend, embed, "ancien-code")
    for _ in range(3):
        build_index(reindex=True, backend=memory_backend, embed_model=embed)
        [collection] = _collections(memory_backend)
        assert collection.startswith(f"{nom}__v_")
        assert _nb_points(memory_backend) == 5
    memory_backend.reset()
    assert not memory_backend.exists() and _collections(memory_backend) == []


def test_two_reindexations_at_once_never_mix(memory_backend):
    """La plus lente écrit à part : ni doublon, ni anciens droits dans l'index en service."""
    client = memory_backend.client
    lente, rapide = QdrantBackend(client=client), QdrantBackend(client=client)

    def noeuds(niveau):
        return split([make_document("Texte.", (niveau,), source="a.txt", niveau=niveau)])

    stores = {lente: lente.preparer(), rapide: rapide.preparer()}
    for backend, niveau in ((rapide, "rh"), (lente, "public")):
        chunks = noeuds(niveau)
        for chunk in chunks:
            chunk.embedding = [1.0, 0.0]
        stores[backend].add(chunks)
        if backend is rapide:
            rapide.basculer(1)
    niveaux = [p.payload["niveau"] for p in client.scroll(memory_backend.collection_name)[0]]
    assert niveaux == ["rh"]


def test_two_switches_at_once_keep_an_index(memory_backend, monkeypatch):
    """A bascule, B bascule, A nettoie puis B nettoie : la version en service survit."""
    client = memory_backend.client
    a, b = QdrantBackend(client=client), QdrantBackend(client=client)
    for backend in (a, b):
        [chunk] = split([make_document("Texte.", ("x",), source="a.txt", niveau="rh")])
        chunk.embedding = [1.0, 0.0]
        backend.preparer().add([chunk])
    nettoyer = a._nettoyer

    def b_bascule_puis_a_nettoie():
        b.basculer(1)
        nettoyer()

    # B bascule juste avant le nettoyage de A, et le sien est retardé après celui de A.
    nettoyer_b = b._nettoyer
    monkeypatch.setattr(b, "_nettoyer", lambda: None)
    monkeypatch.setattr(a, "_nettoyer", b_bascule_puis_a_nettoie)
    a.basculer(1)
    nettoyer_b()
    assert _collections(memory_backend) == [b._nouvelle]
    assert _nb_points(memory_backend) == 1


def test_foreign_collections_are_never_deleted(mock_models, memory_backend, dossier_exemple):
    """Alias posé par quelqu'un d'autre, noms voisins : on n'efface que nos versions."""
    client, nom = memory_backend.client, memory_backend.collection_name
    params = models.VectorParams(size=2, distance=models.Distance.COSINE)
    voisins = ["prod_v3", f"{nom}__v_0123abcd_x", f"{nom}__v_12", f"x{nom}__v_0123abcd", f"{nom}2"]
    for voisin in voisins:
        client.create_collection(voisin, vectors_config=params)

    def viser_prod():
        client.update_collection_aliases([models.CreateAliasOperation(
            create_alias=models.CreateAlias(collection_name="prod_v3", alias_name=nom))])

    viser_prod()
    build_index(reindex=True, backend=memory_backend, embed_model=mock_models.embed_model)
    assert set(voisins) < set(_collections(memory_backend))
    memory_backend.reset()
    assert _collections(memory_backend) == sorted(voisins)
    viser_prod()
    memory_backend.reset()
    assert not memory_backend.exists() and _collections(memory_backend) == sorted(voisins)


def test_rights_still_apply_after_the_switch(engine, memory_backend, alice, david, monkeypatch):
    """Même filtre à travers l'alias, y compris quand un document change de niveau."""
    documents = [
        make_document("Télétravail : 3 jours.", ("pub",), source="pub.txt", niveau="rh"),
        make_document("Salaire secret : 99999.", ("rh",), source="rh.txt", niveau="rh"),
    ]
    monkeypatch.setattr("app.ingest.load_all", lambda: documents)
    nouveau = RagEngine(reindex=True, configure_models=False, backend=memory_backend)
    assert nouveau.ask("télétravail ?", alice).text == config.NOT_FOUND
    assert len(nouveau.ask("télétravail ?", david).sources) == 2
    # Un moteur ouvert avant la bascule suit l'alias : il ne sert plus l'ancien index.
    assert engine.ask("télétravail ?", alice).text == config.NOT_FOUND


def test_embeddings_are_computed_once_on_the_same_text(
    mock_models, memory_backend, dossier_exemple
):
    """Calculés avant reset() : mêmes textes (métadonnées comprises), une seule fois."""
    vus = []

    class Espion(MockEmbedding):
        def _get_text_embeddings(self, texts):
            vus.extend(texts)
            return super()._get_text_embeddings(texts)

    build_index(
        reindex=True, backend=memory_backend, embed_model=Espion(embed_dim=config.EMBED_DIM)
    )
    attendus = split(load_text(dossier_exemple / EXEMPLE.name))
    assert vus == [n.get_content(metadata_mode=MetadataMode.EMBED) for n in attendus]


def test_reindex_forgets_deleted_files(mock_models, memory_backend, dossier_exemple):
    """Un document supprimé ne doit plus être interrogeable, même si c'était le dernier."""
    embed = mock_models.embed_model
    (dossier_exemple / "b.txt").write_text("Autre texte.", encoding="utf-8")
    for nom, attendu in ((None, 6), ("b.txt", 5)):
        if nom:
            (dossier_exemple / nom).unlink()
        build_index(reindex=True, backend=memory_backend, embed_model=embed)
        assert _nb_points(memory_backend) == attendu

    (dossier_exemple / EXEMPLE.name).unlink()
    build_index(reindex=True, backend=memory_backend, embed_model=embed)
    assert not memory_backend.exists()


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


class SpyLLM(MockLLM):
    """LLM espion : garde les prompts reçus."""

    prompts: list[str] = []

    def complete(self, prompt, **kwargs):
        self.prompts.append(prompt)
        return CompletionResponse(text="Réponse.")

    def chat(self, messages, **kwargs):
        self.prompts.append("\n".join(m.content or "" for m in messages))
        return ChatResponse(message=ChatMessage(role="assistant", content="Réponse."))


@pytest.fixture
def spy_llm(mock_models):
    Settings.llm = SpyLLM()
    return Settings.llm


def test_answer_contains_sources(engine, alice):
    reponse = engine.ask("Combien de jours de télétravail ?", alice)

    assert reponse.sources == ["pub.txt (score 1.00)"]
    assert reponse.contexts == ["Télétravail : 3 jours."]


def test_below_threshold_answers_not_found_without_llm(engine, alice, spy_llm, monkeypatch):
    monkeypatch.setattr(config, "SIMILARITY_CUTOFF", 1.1)
    # Même la synthèse ne démarre pas : on répond avant d'appeler LlamaIndex.
    from llama_index.core.query_engine import RetrieverQueryEngine

    def interdit(*args, **kwargs):
        raise AssertionError("aucune synthèse sans extrait")

    monkeypatch.setattr(RetrieverQueryEngine, "synthesize", interdit)
    reponse = engine.ask("Quelle est la capitale du Pérou ?", alice)

    assert reponse.text == config.NOT_FOUND
    assert reponse.sources == [] and reponse.contexts == []
    assert spy_llm.prompts == []


def test_our_prompt_reaches_the_llm(engine, alice, spy_llm):
    engine.ask("Combien de jours de télétravail ?", alice)

    [prompt] = spy_llm.prompts
    assert config.SYSTEM_PROMPT in prompt
    assert "Télétravail : 3 jours." in prompt
    assert "Combien de jours de télétravail ?" in prompt


def test_empty_question_or_no_document_answers_not_found(
    engine, alice, spy_llm, memory_backend, monkeypatch
):
    assert engine.ask("  ", alice).text == config.NOT_FOUND
    monkeypatch.setattr("app.ingest.load_all", lambda: [])
    vide = RagEngine(reindex=True, configure_models=False, backend=memory_backend)
    assert vide.ask("Télétravail ?", alice).text == config.NOT_FOUND
    assert spy_llm.prompts == []


def test_access_filter_uses_user_levels(david):
    [filtre] = access_filter(david).filters
    assert filtre.key == "niveau"
    assert filtre.value == list(david.niveaux)
    assert filtre.operator.value == "in"


def test_format_source():
    complet = {"source": "a.pdf", "page": 3, "section": "Congés", "onglet": "T1", "ligne": 4}
    attendu = "a.pdf, p. 3, Congés, onglet T1, ligne 4 (score 0.62)"
    assert format_source(complet, 0.62) == attendu
    assert format_source({"source": "a.md"}) == "a.md"
    ticket = {"source": "Base helpdesk", "ticket": 101}
    assert format_source(ticket) == "Base helpdesk : ticket 101"
    assert format_source(ticket, 0.62) == "Base helpdesk : ticket 101 (score 0.62)"


def test_sources_are_deduplicated(mock_models, memory_backend, alice, monkeypatch):
    documents = [
        make_document(f"Texte {i}.", (i,), source="a.txt", niveau="public") for i in range(2)
    ]
    monkeypatch.setattr("app.ingest.load_all", lambda: documents)
    moteur = RagEngine(reindex=True, configure_models=False, backend=memory_backend)
    reponse = moteur.ask("Texte ?", alice)

    assert len(reponse.contexts) == 2
    assert reponse.sources == ["a.txt (score 1.00)"]


def test_best_score_is_kept_per_source(engine, alice, monkeypatch):
    """Deux extraits du même fichier à des scores différents : une seule ligne."""
    from llama_index.core.query_engine import RetrieverQueryEngine
    from llama_index.core.schema import NodeWithScore, TextNode

    noeuds = [
        NodeWithScore(node=TextNode(text=t, metadata={"source": "a.md"}), score=s)
        for t, s in (("un", 0.7), ("deux", 0.5))
    ]
    monkeypatch.setattr(RetrieverQueryEngine, "retrieve", lambda self, requete: noeuds)
    reponse = engine.ask("Question ?", alice)

    assert reponse.sources == ["a.md (score 0.70)"]
    assert reponse.contexts == ["un", "deux"]


@pytest.mark.parametrize(
    "brut",
    [f"« {config.NOT_FOUND} »", f"«\u00a0{config.NOT_FOUND}\u00a0»", f"**{config.NOT_FOUND}**",
     f"“{config.NOT_FOUND}”", "Empty Response"],
)
def test_llm_not_found_is_normalized_without_sources(engine, alice, monkeypatch, brut):
    from llama_index.core.query_engine import RetrieverQueryEngine

    monkeypatch.setattr(RetrieverQueryEngine, "synthesize", lambda *a, **k: brut)
    reponse = engine.ask("Télétravail ?", alice)

    assert reponse.text == config.NOT_FOUND
    assert reponse.sources == [] and reponse.contexts == []


def test_multiline_chunk_reaches_the_llm_intact(mock_models, memory_backend, alice, monkeypatch,
                                                spy_llm):
    texte = "L'accès : « x ».\nLigne 2"
    document = make_document(texte, ("m",), source="m.txt", niveau="public")
    monkeypatch.setattr("app.ingest.load_all", lambda: [document])
    moteur = RagEngine(reindex=True, configure_models=False, backend=memory_backend)
    moteur.ask("Accès ?", alice)

    [prompt] = spy_llm.prompts
    assert texte in prompt


def test_overflow_keeps_our_instructions(mock_models, memory_backend, alice, monkeypatch, spy_llm):
    """Extraits trop longs : plusieurs appels au LLM, tous avec nos consignes."""
    monkeypatch.setattr(type(spy_llm), "metadata", property(
        lambda self: LLMMetadata(context_window=1000, num_output=100)))
    documents = [make_document("mot " * 240, (i,), source=f"{i}.txt", niveau="public")
                 for i in range(8)]
    monkeypatch.setattr("app.ingest.load_all", lambda: documents)
    monkeypatch.setattr(config, "TOP_K", 8)
    RagEngine(reindex=True, configure_models=False, backend=memory_backend).ask("Mot ?", alice)

    assert len(spy_llm.prompts) > 1
    assert all(config.SYSTEM_PROMPT in prompt for prompt in spy_llm.prompts)


def test_top_k_is_respected(engine, david, monkeypatch):
    monkeypatch.setattr(config, "TOP_K", 1)
    assert len(engine.ask("Télétravail ?", david).contexts) == 1


@pytest.mark.parametrize(
    ("expression", "attendu"),
    [("2 + 3 * 4", 14), ("(2 + 3) * -4", -20), ("12000 / 4", 3000), (" 0.5 - 1 ", -0.5)],
)
def test_safe_eval_computes(expression, attendu):
    assert safe_eval(expression) == attendu


@pytest.mark.parametrize("expression", [
    "__import__('os').system('ls')", "2 ** 9", "9 // 2", "9 % 2", "+1", "True", "'a' * 3", "x",
    "[1]", "1j", "1 if 1 else 2", "1, 5", "", "1 / 0", "1e999", "1e308 * 10", "(" * 150,
    "-" * 190 + "1" + "0" * 50, "\0", None, 5, b"1", "0x10", "1_000", "1 # texte", "(1\n+ 1)",
    "1e5", "9" * 201,
])
def test_safe_eval_refuses_code(expression):
    with pytest.raises(ValueError, match="Expression refusée"):
        safe_eval(expression)


def test_empty_documents_dir_is_not_the_current_folder(tmp_path, monkeypatch):
    (tmp_path / "a.txt").write_text("Texte.", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(DocumentsDirError):
        load_folder("")


@pytest.mark.skipif(os.geteuid() == 0, reason="root lit tous les dossiers")
def test_folder_links_not_followed_and_unread_formats_do_not_block(tmp_path):
    """Un lien vers un dossier n'est pas suivi ; un format non lu ne bloque pas."""
    dehors, dossier = tmp_path / "dehors", tmp_path / "docs"
    prive = dehors / "prive"
    prive.mkdir(parents=True)
    dossier.mkdir()
    (dehors / "secret.txt").write_text("Secret.", encoding="utf-8")
    (dossier / "a.txt").write_text("Texte.", encoding="utf-8")
    (dossier / "lien").symlink_to(dehors)
    (dossier / "cache.lock").symlink_to(prive / "cle")
    (dossier / "~$v.docx").symlink_to(prive / "cle")
    (dossier / "B.TXT").write_text("Autre texte.", encoding="utf-8")
    prive.chmod(0)
    try:
        documents = load_folder(dossier)
    finally:
        prive.chmod(0o755)
    assert [d.metadata["source"] for d in documents] == ["B.TXT", "a.txt"]


def test_no_test_can_reach_postgresql(monkeypatch):
    """libpq contourne le module socket : sans garde dédiée, 5432 serait vraiment appelé."""
    monkeypatch.setattr(config, "PG_PORT", 9)  # port fermé, si la garde disparaît
    with pytest.raises(AssertionError, match="réseau"):
        PgVectorBackend().exists()
