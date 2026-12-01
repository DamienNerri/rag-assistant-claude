"""Journal d'audit : qui a demandé quoi, quand, et quels agents ont été appelés.

Il ne se lit que par les requêtes prévues ici (`stats`, `consultations`). Un texte venu du
LLM n'est jamais du SQL : c'est au plus une valeur comparée, ou liée comme paramètre.
"""

import json
from collections import Counter
from datetime import UTC, datetime, timedelta

from sqlalchemy import Column, DateTime, Integer, MetaData, Table, Text, create_engine, select
from sqlalchemy.schema import CreateIndex, CreateTable

from app import config
from app.access import agents_connus

JOURS_MAX = 3650

_metadata = MetaData()
JOURNAL = Table(
    "journal",
    _metadata,
    Column("id", Integer, primary_key=True),
    Column("horodatage", DateTime, nullable=False, index=True),  # UTC, sans fuseau
    Column("login", Text, nullable=False),
    Column("question", Text, nullable=False),
    Column("agents", Text, nullable=False),  # listes JSON
    Column("sources", Text, nullable=False),
    Column("duree_ms", Integer, nullable=False),
)

# À part : ces lignes ne comptent pas dans les statistiques des questions.
ECHECS = Table(
    "echecs_connexion",
    _metadata,
    Column("id", Integer, primary_key=True),
    Column("horodatage", DateTime, nullable=False, index=True),  # UTC, sans fuseau
    Column("login", Text, nullable=False),
    Column("adresse", Text, nullable=False),
    Column("motif", Text, nullable=False),
)


def _maintenant() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


def _texte(valeur) -> str:
    """Texte toujours enregistrable : un octet non UTF-8 ne fait pas perdre l'entrée."""
    return str(valeur).encode("utf-8", "backslashreplace").decode("utf-8")


def _liste(valeurs) -> str:
    """Liste JSON de textes."""
    return json.dumps([_texte(v) for v in valeurs], ensure_ascii=False)


def _elements(valeurs) -> list:
    """Une chaîne seule compte pour un élément, pas pour ses lettres."""
    return [valeurs] if isinstance(valeurs, str) else list(valeurs)


def _nom_agent(agent) -> str:
    """Ni la casse ni les espaces autour ne comptent, à l'écriture comme à la lecture."""
    return _texte(agent).strip().casefold()


def _une_ligne(texte: str) -> str:
    """Sur une ligne, sans « », ni caractère de contrôle : rien n'imite une autre entrée."""
    texte = " ".join(texte.split()).replace("«", '"').replace("»", '"')
    return "".join(c if c.isprintable() else "?" for c in texte)


def _valider_jours(jours) -> int:
    # Un modèle peut envoyer « 7 » ; rien d'autre (booléen, décimal, infini…).
    chiffres = isinstance(jours, str) and jours.isascii() and jours.isdigit()
    if (type(jours) is int or chiffres) and len(str(jours)) <= 4 and 1 <= int(jours) <= JOURS_MAX:
        return int(jours)
    raise ValueError(
        f"jours doit être un entier entre 1 et {JOURS_MAX}, reçu {str(jours)[:50]!r}"
    )


class AuditLog:
    """On ajoute avec `record*`, on lit avec `stats` et `consultations`, rien d'autre."""

    def __init__(self, url: str | None = None):
        self.engine = create_engine(url or config.AUDIT_DB_URL)
        # IF NOT EXISTS : deux processus peuvent créer la base en même temps.
        with self.engine.begin() as connexion:
            for table in (JOURNAL, ECHECS):
                connexion.execute(CreateTable(table, if_not_exists=True))
                for index in table.indexes:
                    connexion.execute(CreateIndex(index, if_not_exists=True))

    def record(self, login: str, question: str, agents, sources, duree_ms: float) -> None:
        """Ajoute une question, avec les agents réellement appelés et les sources utilisées."""
        with self.engine.begin() as connexion:
            connexion.execute(JOURNAL.insert().values(
                horodatage=_maintenant(),
                login=_texte(login),
                question=_texte(question),
                agents=_liste([_nom_agent(a) for a in _elements(agents)]),
                sources=_liste(_elements(sources)),
                duree_ms=round(duree_ms),
            ))

    def record_echec(self, login: str, adresse: str, motif: str) -> None:
        """Ajoute une connexion refusée. Le mot de passe n'arrive jamais ici."""
        with self.engine.begin() as connexion:
            connexion.execute(ECHECS.insert().values(
                horodatage=_maintenant(),
                login=_texte(login),
                adresse=_texte(adresse),
                motif=motif,
            ))

    def _entrees(self, jours: int) -> list:
        """Entrées des `jours` derniers jours, de la plus ancienne à la plus récente."""
        requete = (
            select(JOURNAL)
            .where(JOURNAL.c.horodatage >= _maintenant() - timedelta(days=jours))
            .order_by(JOURNAL.c.horodatage, JOURNAL.c.id)
        )
        with self.engine.connect() as connexion:
            return connexion.execute(requete).all()

    def stats(self, jours: int = 7) -> str:
        """Nombre de questions, par utilisateur et par agent."""
        jours = _valider_jours(jours)
        entrees = self._entrees(jours)
        if not entrees:
            return f"Aucune question enregistrée sur les {jours} derniers jours."
        # Un agent appelé deux fois pour une question ne compte qu'une fois.
        agents = Counter(a for e in entrees for a in set(json.loads(e.agents)))
        utilisateurs = Counter(e.login for e in entrees)
        return "\n".join([
            f"{len(entrees)} question(s) sur les {jours} derniers jours",
            f"Par utilisateur : {_compte(utilisateurs)}",
            f"Par agent : {_compte(agents) or 'aucun agent appelé'}",
        ])

    def consultations(self, agent: str, jours: int = 7) -> str:
        """Qui a utilisé cet agent, quand et pour quelle question."""
        nom = _nom_agent(agent)
        if nom not in agents_connus():
            connus = ", ".join(agents_connus())
            raise ValueError(f"Agent inconnu : {str(agent)[:50]!r}. Agents possibles : {connus}.")
        jours = _valider_jours(jours)
        trouvees = [e for e in self._entrees(jours) if nom in json.loads(e.agents)]
        if not trouvees:
            return f"Aucune utilisation de l'agent {nom} sur les {jours} derniers jours."
        lignes = [f"{len(trouvees)} utilisation(s) de l'agent {nom} sur {jours} jours"]
        lignes += [
            f"- {e.horodatage:%Y-%m-%d %H:%M} UTC, {_une_ligne(e.login)} : "
            f"« {_une_ligne(e.question)} »"
            for e in trouvees
        ]
        return "\n".join(lignes)


def _compte(compteur: Counter) -> str:
    """« alice 5, chloe 2 » : du plus fréquent au moins fréquent, puis par ordre alphabétique."""
    tries = sorted(compteur.items(), key=lambda paire: (-paire[1], paire[0]))
    return ", ".join(f"{_une_ligne(nom)} {nombre}" for nom, nombre in tries)
