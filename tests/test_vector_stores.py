"""pgvector sans base réelle : aucune connexion, SQL produit, exists() et reset() sur SQLite."""

import socket

import psycopg2
import pytest
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores import FilterOperator, MetadataFilter
from llama_index.vector_stores.postgres import PGVectorStore
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.dialects import postgresql
from sqlalchemy.engine import make_url
from sqlalchemy.pool import StaticPool

from app import config
from app.access import User, get_user
from app.rag import access_filter
from app.vector_stores import PgVectorBackend, QdrantBackend, get_backend


@pytest.fixture(autouse=True)
def _sans_connexion(monkeypatch):
    """Toute tentative de connexion fait échouer le test."""

    def interdit(*args, **kwargs):
        raise AssertionError("connexion interdite")

    monkeypatch.setattr(psycopg2, "connect", interdit)
    monkeypatch.setattr(socket.socket, "connect", interdit)
    monkeypatch.setattr(config, "VECTOR_STORE", "pgvector")
    monkeypatch.setattr(config, "COLLECTION_NAME", "documents")


@pytest.fixture
def sqlite():
    """SQLite en mémoire, avec un schéma « public » comme PostgreSQL."""
    engine = create_engine("sqlite://", poolclass=StaticPool)
    with engine.begin() as connexion:
        connexion.execute(text("ATTACH DATABASE ':memory:' AS public"))
    yield engine
    engine.dispose()


@pytest.mark.parametrize("valeur", ["pgvector", "PGVector"])
def test_get_backend_pgvector_sans_base(monkeypatch, valeur):
    monkeypatch.setattr(config, "VECTOR_STORE", valeur)
    assert isinstance(get_backend(), PgVectorBackend)


def test_connexion_depuis_les_reglages(monkeypatch):
    for nom, valeur in {
        "PG_HOST": "base.interne", "PG_PORT": 5433, "PG_USER": "u@x",
        "PG_PASSWORD": "p@ss/w:o%rd", "PG_DATABASE": "ma_base",
    }.items():
        monkeypatch.setattr(config, nom, valeur)
    backend = PgVectorBackend()
    store = backend.store()
    urls = [backend.engine.url, make_url(store.connection_string),
            make_url(store.async_connection_string)]
    for url in urls:
        assert (url.host, url.port, url.username, url.password, url.database) == (
            "base.interne", 5433, "u@x", "p@ss/w:o%rd", "ma_base"
        )
    assert [u.drivername for u in urls] == [
        "postgresql+psycopg2", "postgresql+psycopg2", "postgresql+asyncpg"
    ]


def test_store(monkeypatch):
    monkeypatch.setattr(config, "EMBED_DIM", 7)
    store = PgVectorBackend().store()
    assert store.embed_dim == 7
    assert store.initialization_fail_on_error is True
    assert store.perform_setup is True
    assert store.schema_name == "public"
    assert not store.hybrid_search and store.hnsw_kwargs is None  # recherche exacte
    assert store.create_engine_kwargs == {"pool_pre_ping": True}


def test_table_du_reglage(monkeypatch):
    monkeypatch.setattr(config, "COLLECTION_NAME", "Autre")
    assert PgVectorBackend().table_name == "data_autre"


def test_exists_et_reset_visent_la_table_du_store(sqlite):
    backend = PgVectorBackend(engine=sqlite, collection_name="Mes_Docs")
    table = backend.store()._table_class.__table__
    # La casse compte : PostgreSQL, lui, distingue data_Mes_Docs de data_mes_docs.
    assert (backend.table_name, "public") == (table.name, table.schema)
    assert backend.exists() is False
    backend.reset()  # sans table : aucune erreur
    with sqlite.begin() as connexion:
        connexion.execute(text(f"CREATE TABLE public.{table.name} (id int)"))
        connexion.execute(text("CREATE TABLE public.autre (id int)"))
        connexion.execute(text(f"CREATE TABLE main.{table.name} (id int)"))
    assert backend.exists() is False  # vide : indexation ratée
    with sqlite.begin() as connexion:
        connexion.execute(text(f"INSERT INTO public.{table.name} VALUES (1)"))
    assert backend.exists() is True
    backend.reset()
    assert backend.exists() is False
    assert inspect(sqlite).get_table_names(schema="public") == ["autre"]
    assert inspect(sqlite).get_table_names() == [table.name]


def _where(niveaux):
    """Clause WHERE et paramètres de la requête pour ces niveaux."""
    store = PgVectorBackend().store()
    filtres = access_filter(User("x", "x", tuple(niveaux)))
    compile_ = store._build_query([0.1] * config.EMBED_DIM, 3, filtres).compile(
        dialect=postgresql.dialect(), compile_kwargs={"render_postcompile": True}
    )
    where = str(compile_).split("WHERE", 1)[1].split("ORDER BY")[0]
    return where, compile_.params


@pytest.mark.parametrize("login", ["alice", "bruno", "chloe", "david"])
def test_filtre_des_droits_dans_le_sql(login):
    niveaux = get_user(login).niveaux
    where, params = _where(niveaux)
    assert " IN (" in where and " OR " not in where and "NOT" not in where
    # param_1_* : la liste du IN ; metadata_1 : la clé (l'embedding est un autre paramètre).
    assert [params[k] for k in sorted(params) if k.startswith("param_1_")] == list(niveaux)
    assert params["metadata_1"] == "niveau"


@pytest.mark.parametrize("piege", ["l'equipe", "x') OR ('1'='1", "a :b", "50%"])
def test_un_niveau_est_un_parametre_jamais_du_sql(piege):
    where, params = _where(["public", piege])
    assert piege not in where and " OR " not in where
    assert piege in [params[k] for k in params if k.startswith("param_1_")]


def test_sans_niveau_aucun_niveau_dans_la_requete():
    where, params = _where([])
    assert " IN (" in where
    assert not [k for k in params if k.startswith("param_1_")]


@pytest.mark.parametrize("operateur", [
    FilterOperator.EQ, FilterOperator.NE, FilterOperator.NIN, FilterOperator.ANY,
    FilterOperator.ALL, FilterOperator.CONTAINS, FilterOperator.TEXT_MATCH,
])
def test_autres_filtres_inchanges(operateur):
    store = PgVectorBackend().store()
    filtre = MetadataFilter(key="niveau", value=["rh"], operator=operateur)
    if operateur in (FilterOperator.EQ, FilterOperator.NE, FilterOperator.CONTAINS,
                     FilterOperator.TEXT_MATCH):
        filtre.value = "rh"
    attendu = str(PGVectorStore._build_filter_clause(store, filtre))
    assert str(store._build_filter_clause(filtre)) == attendu


def test_caractere_nul_retire_avant_ecriture():
    metadonnees = {"niveau": "rh", "header_path": "/Ti\x00tre/", "page": 3}
    noeud = TextNode(text="a\x00b", metadata=metadonnees, embedding=[0.1])
    ligne = PgVectorBackend().store()._node_to_table_row(noeud)
    assert ligne.text == "ab"
    assert ligne.metadata_["niveau"] == "rh" and ligne.metadata_["page"] == 3
    assert ligne.metadata_["header_path"] == "/Titre/"
    assert noeud.text == "a\x00b" and noeud.metadata["header_path"] == "/Ti\x00tre/"


def test_base_inconnue_et_qdrant(monkeypatch):
    monkeypatch.setattr(config, "VECTOR_STORE", "pgvecteur")
    with pytest.raises(ValueError, match="qdrant, pgvector"):
        get_backend()
    monkeypatch.setattr(config, "VECTOR_STORE", "qdrant")
    monkeypatch.setattr("qdrant_client.QdrantClient", lambda **kwargs: object())
    assert isinstance(get_backend(), QdrantBackend)
