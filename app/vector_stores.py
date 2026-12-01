"""Bases vectorielles derrière une même interface : exists(), reset(), store(), et pour
réindexer sans perdre l'index, preparer() (écrire à côté) puis basculer().

get_backend() choisit la base selon VECTOR_STORE : le reste du code ne la connaît pas.
"""

from app import config

BASES = ("qdrant", "pgvector")
SCHEMA = "public"  # schéma PostgreSQL de la table


class EcritureError(Exception):
    """La nouvelle version de l'index est incomplète : l'ancienne reste en service."""


def _verifier(ecrits: int, attendus: int) -> None:
    if ecrits != attendus:
        raise EcritureError(
            f"{ecrits} chunks écrits au lieu de {attendus}. Index conservé ; relancez --reindex."
        )


class QdrantBackend:
    """Collection Qdrant. `client` permet aux tests de passer un QdrantClient(":memory:").

    Après une réindexation, `collection_name` est un alias vers <nom>__a ou <nom>__b : Qdrant
    ne renomme pas une collection, mais change la cible d'un alias en une seule opération.
    """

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
        """Supprime l'index, et les deux collections de travail."""
        if self._cible() is None:
            self._supprimer(self.collection_name)
        for nom in self._versions():
            self._supprimer(nom)  # supprime aussi l'alias qui la vise

    def _versions(self) -> tuple[str, str]:
        return f"{self.collection_name}__a", f"{self.collection_name}__b"

    def _cible(self) -> str | None:
        """Collection que vise l'alias ; None si le nom est une vraie collection, ou rien."""
        for alias in self.client.get_aliases().aliases:
            if alias.alias_name == self.collection_name:
                return alias.collection_name
        return None

    def _libre(self) -> str:
        a, b = self._versions()
        return b if self._cible() == a else a

    def _supprimer(self, nom: str) -> None:
        if self.client.collection_exists(nom):
            self.client.delete_collection(nom)

    def preparer(self):
        """Store vide, à côté de l'index en service, sans le reste d'un essai raté."""
        self._supprimer(self._libre())
        return self._store(self._libre())

    def basculer(self, attendus: int) -> None:
        """Met en service ce qui a été écrit dans le store de preparer()."""
        from qdrant_client import models

        nouvelle, ancienne = self._libre(), self._cible()
        _verifier(self.client.count(nouvelle, exact=True).count, attendus)
        operations = [
            models.CreateAliasOperation(
                create_alias=models.CreateAlias(
                    collection_name=nouvelle, alias_name=self.collection_name
                )
            )
        ]
        if ancienne is None:
            # Index d'avant les alias : un alias ne peut pas porter le nom d'une collection.
            self._supprimer(self.collection_name)
        else:
            operations.insert(0, models.DeleteAliasOperation(
                delete_alias=models.DeleteAlias(alias_name=self.collection_name)
            ))
        self.client.update_collection_aliases(operations)
        if ancienne is not None:
            self._supprimer(ancienne)

    def store(self):
        """Renvoie le QdrantVectorStore de LlamaIndex branché sur l'index en service."""
        return self._store(self.collection_name)

    def _store(self, nom: str):
        from llama_index.vector_stores.qdrant import QdrantVectorStore

        return QdrantVectorStore(client=self.client, collection_name=nom)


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

    def _table(self, nom: str | None = None):
        from sqlalchemy import MetaData, Table

        return Table(nom or self.table_name, MetaData(), schema=SCHEMA)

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
        """Supprime l'index, et la table de travail."""
        for nom in (self.table_name, self._nouvelle()):
            self._table(nom).drop(self.engine, checkfirst=True)

    def _nouvelle(self) -> str:
        return f"{self.table_name}__nouveau"

    def preparer(self):
        """Store vide, à côté de l'index en service, sans le reste d'un essai raté."""
        self._table(self._nouvelle()).drop(self.engine, checkfirst=True)
        return self._store(f"{self.collection_name}__nouveau")

    def basculer(self, attendus: int) -> None:
        """Remplace l'ancienne table par la nouvelle, en une seule transaction."""
        from sqlalchemy import func, select, text
        from sqlalchemy.sql.ddl import DropTable

        nouvelle = self._table(self._nouvelle())
        citer = self.engine.dialect.identifier_preparer.quote
        with self.engine.begin() as connexion:
            ecrits = connexion.execute(select(func.count()).select_from(nouvelle)).scalar_one()
            _verifier(ecrits, attendus)
            connexion.execute(DropTable(self._table(), if_exists=True))
            connexion.execute(text(
                f"ALTER TABLE {SCHEMA}.{citer(nouvelle.name)} RENAME TO {citer(self.table_name)}"
            ))
            # L'index garde sinon son nom : la réindexation suivante ne pourrait pas le recréer.
            index = f"{self.collection_name}__nouveau_idx_1"
            connexion.execute(text(
                f"ALTER INDEX {SCHEMA}.{citer(index)} "
                f"RENAME TO {citer(f'{self.collection_name}_idx_1')}"
            ))

    def store(self):
        """Renvoie le PGVectorStore de LlamaIndex branché sur l'index en service."""
        return self._store(self.collection_name)

    def _store(self, nom: str):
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
            table_name=nom,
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
