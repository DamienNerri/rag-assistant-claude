"""Bases vectorielles derrière une même interface : exists(), reset() et store().

get_backend() choisit la base selon VECTOR_STORE : le reste du code ne la connaît pas.
"""

from app import config

BASES = ("qdrant", "pgvector")
SCHEMA = "public"  # schéma PostgreSQL de la table


class QdrantBackend:
    """Collection Qdrant. `client` permet aux tests de passer un QdrantClient(":memory:")."""

    dimension = None  # la collection prend celle des vecteurs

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


def _pg_vector_store():
    """PGVectorStore corrigé, importé ici : le module ne charge aucune base inutile."""
    from llama_index.core.vector_stores import FilterOperator
    from llama_index.vector_stores.postgres import PGVectorStore

    class StoreCorrige(PGVectorStore):
        def _build_filter_clause(self, filter_):
            # LlamaIndex colle les valeurs dans le SQL (« '{valeur}' ») : un niveau avec une
            # apostrophe casserait la requête, ou ouvrirait tous les documents.
            if filter_.operator == FilterOperator.IN:
                colonne = self._table_class.metadata_[filter_.key].astext
                return colonne.in_([str(v) for v in filter_.value])
            return super()._build_filter_clause(filter_)

        def _node_to_table_row(self, node):
            # PostgreSQL refuse le caractère nul, que certains fichiers contiennent. Dans les
            # métadonnées (titre Markdown), il ferait échouer le filtre de toutes les questions.
            ligne = super()._node_to_table_row(node)
            ligne.text = ligne.text.replace("\x00", "")
            ligne.metadata_ = {
                cle: valeur.replace("\x00", "") if isinstance(valeur, str) else valeur
                for cle, valeur in ligne.metadata_.items()
            }
            return ligne

    return StoreCorrige


class PgVectorBackend:
    """Table PostgreSQL (extension pgvector). `engine` permet aux tests d'éviter PostgreSQL.

    Rien ne se connecte à la construction : SQLAlchemy attend la première requête.
    """

    def __init__(self, engine=None, collection_name: str | None = None):
        from sqlalchemy import create_engine

        # PGVectorStore met le nom en minuscules et le préfixe : exists() doit viser cette table.
        self.collection_name = (collection_name or config.COLLECTION_NAME).lower()
        self.dimension = config.EMBED_DIM  # imposée par la colonne de la table
        self.table_name = f"data_{self.collection_name}"
        self.engine = engine or create_engine(self._url("psycopg2"), pool_pre_ping=True)

    @staticmethod
    def _url(pilote: str):
        """URL construite par SQLAlchemy : un mot de passe avec « @ » ou « / » reste juste."""
        from sqlalchemy import URL

        return URL.create(
            f"postgresql+{pilote}",
            username=config.PG_USER,
            password=config.PG_PASSWORD,
            host=config.PG_HOST,
            port=config.PG_PORT,
            database=config.PG_DATABASE,
        )

    def _table(self):
        from sqlalchemy import MetaData, Table

        return Table(self.table_name, MetaData(), schema=SCHEMA)

    def exists(self) -> bool:
        """Des documents sont-ils déjà indexés ?

        Une table vide est ce qui reste d'une indexation ratée : l'API répondrait
        « introuvable » à tout, sans erreur. Elle compte donc comme absente.
        """
        from sqlalchemy import inspect, literal, select

        if not inspect(self.engine).has_table(self.table_name, schema=SCHEMA):
            return False
        requete = select(literal(1)).select_from(self._table()).limit(1)
        with self.engine.connect() as connexion:
            return connexion.execute(requete).first() is not None

    def reset(self) -> None:
        """Supprime la table, pour réindexer de zéro."""
        self._table().drop(self.engine, checkfirst=True)

    def store(self):
        """Renvoie le PGVectorStore de LlamaIndex branché sur la table."""
        # str(URL) remplacerait le mot de passe par « *** ».
        connexions = {
            cle: self._url(pilote).render_as_string(hide_password=False)
            for cle, pilote in (
                ("connection_string", "psycopg2"),
                ("async_connection_string", "asyncpg"),
            )
        }
        return _pg_vector_store()(
            **connexions,
            table_name=self.collection_name,
            schema_name=SCHEMA,
            embed_dim=self.dimension,
            # Sinon une table ou une extension impossible à créer n'est qu'un avertissement.
            initialization_fail_on_error=True,
            create_engine_kwargs={"pool_pre_ping": True},
        )


def get_backend():
    """Backend de la base vectorielle choisie par VECTOR_STORE."""
    base = config.VECTOR_STORE.lower()
    if base == "qdrant":
        return QdrantBackend()
    if base == "pgvector":
        return PgVectorBackend()
    raise ValueError(
        f"VECTOR_STORE inconnu : {config.VECTOR_STORE!r} "
        f"(valeurs possibles : {', '.join(BASES)})"
    )
