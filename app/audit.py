"""Journal d'audit : qui a demandé quoi, quand, et quels agents ont été appelés.

Il ne se lit que par les requêtes prévues ici (`stats`, `consultations`). Un texte venu du
LLM n'est jamais du SQL : c'est au plus une valeur comparée, ou liée comme paramètre.
"""

import json
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta

from sqlalchemy import (
    Column,
    DateTime,
    Integer,
    MetaData,
    Table,
    Text,
    create_engine,
    inspect,
    select,
    text,
)
from sqlalchemy.exc import DBAPIError
from sqlalchemy.schema import CreateIndex, CreateTable

from app import config, pii
from app.access import agents_connus

# Même borne que le maximum de config.AUDIT_RETENTION_JOURS : à changer ensemble.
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
    # Ajoutées par TKT-32 : NULL pour les entrées plus anciennes, ou sans usage annoncé.
    Column("tokens_entree", Integer),
    Column("tokens_sortie", Integer),
    Column("fournisseur", Text),
    Column("modele", Text),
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
        self._ajouter_colonnes()

    def _colonnes(self) -> set[str]:
        with self.engine.connect() as connexion:
            return {colonne["name"] for colonne in inspect(connexion).get_columns("journal")}

    def _ajouter_colonnes(self) -> None:
        """Base créée avant une colonne : on l'ajoute, vide. Rien n'est supprimé ni réécrit."""
        presentes = self._colonnes()
        for colonne in JOURNAL.columns:
            if colonne.name in presentes:
                continue
            if not colonne.nullable or colonne.default is not None:
                # Une colonne obligatoire ne s'ajoute pas à une base qui a déjà des lignes.
                raise RuntimeError(f"Journal d'audit : la colonne {colonne.name} manque.")
            # Noms et types viennent de JOURNAL, jamais de l'extérieur.
            nom = self.engine.dialect.identifier_preparer.quote(colonne.name)
            type_ = colonne.type.compile(self.engine.dialect)
            try:
                ajout = f"ALTER TABLE journal ADD COLUMN {nom} {type_}"
                with self.engine.begin() as connexion:
                    connexion.execute(text(ajout))
            except DBAPIError:
                if colonne.name not in self._colonnes():  # pas ajoutée par un autre processus
                    raise

    def record(
        self, login: str, question: str, agents, sources, duree_ms: float,
        tokens_entree: int | None = None, tokens_sortie: int | None = None,
        fournisseur: str | None = None, modele: str | None = None,
    ) -> None:
        """Ajoute une question, avec les agents réellement appelés et les sources utilisées.

        Tokens : None si aucun appel de LLM n'a annoncé son usage.
        """
        with self.engine.begin() as connexion:
            connexion.execute(JOURNAL.insert().values(
                horodatage=_maintenant(),
                login=_texte(login),
                question=pii.journal(_texte(question)),
                agents=_liste([_nom_agent(a) for a in _elements(agents)]),
                sources=_liste(_elements(sources)),
                duree_ms=round(duree_ms),
                tokens_entree=tokens_entree,
                tokens_sortie=tokens_sortie,
                fournisseur=None if fournisseur is None else _texte(fournisseur),
                modele=None if modele is None else _texte(modele),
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

    def purger(self, jours: int | None = None) -> tuple[int, int]:
        """Supprime les entrées strictement plus vieilles que `jours` jours (par défaut
        config.AUDIT_RETENTION_JOURS), dans le journal des questions et dans celui des échecs
        de connexion. Renvoie le nombre de lignes supprimées dans chacun.

        Une entrée pile à la limite est gardée. Les deux suppressions forment une seule
        transaction : on ne purge jamais une table sans l'autre.
        """
        jours = _valider_jours(config.AUDIT_RETENTION_JOURS if jours is None else jours)
        limite = _maintenant() - timedelta(days=jours)
        with self.engine.begin() as connexion:
            questions = connexion.execute(JOURNAL.delete().where(JOURNAL.c.horodatage < limite))
            echecs = connexion.execute(ECHECS.delete().where(ECHECS.c.horodatage < limite))
            return questions.rowcount, echecs.rowcount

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
        """Nombre de questions, par utilisateur et par agent ; latence ; tokens et coût."""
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
            _latence(entrees),
            f"Par fournisseur : {_par_fournisseur(entrees)}",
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


def centile(valeurs: list, pourcentage: int):
    """Centile au rang le plus proche : la plus petite valeur qui en a `pourcentage` % sous elle
    ou à son niveau. Toujours une valeur mesurée, jamais une interpolation."""
    tries = sorted(valeurs)
    rang = -(-pourcentage * len(tries) // 100)  # arrondi au-dessus, en entiers (pas de flottant)
    return tries[max(1, rang) - 1]


def _latence(entrees) -> str:
    durees = [e.duree_ms for e in entrees]
    return f"Latence : p50 {centile(durees, 50)} ms, p95 {centile(durees, 95)} ms"


def cout(fournisseur: str | None, tokens_entree: int, tokens_sortie: int) -> float | None:
    """Coût estimé en config.DEVISE, d'après config.PRIX ; None pour un fournisseur sans prix
    connu."""
    if fournisseur not in config.PRIX:
        return None
    prix_entree, prix_sortie = config.PRIX[fournisseur]
    return (tokens_entree * prix_entree + tokens_sortie * prix_sortie) / 1_000_000


def _par_fournisseur(entrees) -> str:
    """« ollama (qwen3.5:9b) : 3 question(s), 1200 tokens en entrée, 300 en sortie, coût
    estimé 0.0000 USD » (config.DEVISE). Les entrées d'avant TKT-32 n'ont ni fournisseur ni
    tokens."""
    groupes = defaultdict(list)
    for entree in entrees:
        groupes[entree.fournisseur].append(entree)
    parties = []
    for fournisseur in sorted(groupes, key=lambda f: (f is None, f or "")):
        groupe = groupes[fournisseur]
        nom = "inconnu" if fournisseur is None else _une_ligne(fournisseur)
        modeles = sorted({_une_ligne(e.modele) for e in groupe if e.modele})
        if modeles:
            nom += f" ({', '.join(modeles)})"
        comptees = [
            e for e in groupe if e.tokens_entree is not None or e.tokens_sortie is not None
        ]
        partie = f"{nom} : {len(groupe)} question(s)"
        if not comptees:
            parties.append(f"{partie}, tokens inconnus")
            continue
        entree = sum(e.tokens_entree or 0 for e in comptees)
        sortie = sum(e.tokens_sortie or 0 for e in comptees)
        partie += f", {entree} tokens en entrée, {sortie} en sortie"
        if len(comptees) < len(groupe):
            partie += f" (sur {len(comptees)} question(s))"
        estime = cout(fournisseur, entree, sortie)
        if estime is None:
            partie += ", coût inconnu"
        else:
            partie += f", coût estimé {estime:.4f} {config.DEVISE}"
        parties.append(partie)
    return " ; ".join(parties)


def _compte(compteur: Counter) -> str:
    """« alice 5, chloe 2 » : du plus fréquent au moins fréquent, puis par ordre alphabétique."""
    tries = sorted(compteur.items(), key=lambda paire: (-paire[1], paire[0]))
    return ", ".join(f"{_une_ligne(nom)} {nombre}" for nom, nombre in tries)
