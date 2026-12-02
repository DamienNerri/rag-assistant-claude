"""Journal d'audit, sur des bases SQLite temporaires."""

import importlib
import sqlite3
import threading
import time
from datetime import UTC, datetime, timedelta

import pytest
import sqlalchemy

from app import audit, config
from app.audit import JOURNAL, AuditLog


@pytest.fixture
def journal(tmp_path):
    log = AuditLog(f"sqlite:///{tmp_path}/journal.db")
    yield log
    log.engine.dispose()


def enregistrer(journal, login="alice", question="Télétravail ?", agents=("documents",), **extra):
    champs = {"sources": ["a.md"], "duree_ms": 12.4} | extra
    journal.record(login=login, question=question, agents=agents, **champs)


def vieillir(monkeypatch, jours):
    base = datetime.now(UTC).replace(tzinfo=None)
    monkeypatch.setattr(audit, "_maintenant", lambda: base + timedelta(days=jours))


def test_record_and_stats(journal):
    enregistrer(journal)
    enregistrer(journal, question="Congés ?")
    enregistrer(journal, login="chloe", question="Impayés ?", agents=["clients", "documents"])

    assert journal.stats() == (
        "3 question(s) sur les 7 derniers jours\n"
        "Par utilisateur : alice 2, chloe 1\n"
        "Par agent : documents 3, clients 1\n"
        "Latence : p50 12 ms, p95 12 ms\n"
        "Par fournisseur : inconnu : 3 question(s), tokens inconnus"
    )


def test_record_stores_everything(journal):
    avant = datetime.now(UTC).replace(tzinfo=None)
    enregistrer(journal, login="chloe", question="Impayés ?", agents=["clients"],
                sources=["Suivi clients", "Base helpdesk : ticket 101"], duree_ms=1234.6)

    with journal.engine.connect() as connexion:
        [entree] = connexion.execute(JOURNAL.select()).all()
    assert (entree.login, entree.question) == ("chloe", "Impayés ?")
    assert entree.agents == '["clients"]'
    assert entree.sources == '["Suivi clients", "Base helpdesk : ticket 101"]'
    assert entree.duree_ms == 1235
    assert avant <= entree.horodatage <= datetime.now(UTC).replace(tzinfo=None)


def test_agent_called_twice_counts_once(journal):
    enregistrer(journal, agents=["documents", "documents"])
    assert "Par agent : documents 1" in journal.stats()


def test_question_without_agent_is_recorded(journal):
    enregistrer(journal, agents=[], sources=[])
    assert "Par agent : aucun agent appelé" in journal.stats().splitlines()


def test_stats_ties_are_sorted_by_name(journal):
    for login in ("chloe", "alice", "bruno"):
        enregistrer(journal, login=login)
    assert "Par utilisateur : alice 1, bruno 1, chloe 1" in journal.stats()


def test_consultations_by_agent(journal):
    enregistrer(journal)
    enregistrer(journal, login="chloe", question="Qui n'a pas payé ?", agents=["clients"])
    titre, ligne = journal.consultations("clients").splitlines()

    assert titre == "1 utilisation(s) de l'agent clients sur 7 jours"
    assert ligne.startswith(f"- {datetime.now(UTC):%Y-%m-%d}")
    assert ligne.endswith(" UTC, chloe : « Qui n'a pas payé ? »")


def test_agent_names_are_not_prefixes_or_patterns(journal):
    enregistrer(journal, agents=["clients"])
    with pytest.raises(ValueError, match="Agent inconnu"):
        journal.consultations("client")
    with pytest.raises(ValueError, match="Agent inconnu"):
        journal.consultations("%")


@pytest.mark.parametrize("agent", ["inconnu", "", "  ", None, "documents' OR '1'='1", "x; DROP"])
def test_unknown_agent_is_refused(journal, agent):
    enregistrer(journal)
    with pytest.raises(ValueError, match="Agents possibles : documents, clients, audit"):
        journal.consultations(agent)


@pytest.mark.parametrize("agent", ["Clients", " clients "])
def test_agent_name_is_tolerant(journal, agent):
    enregistrer(journal, login="chloe", agents=["clients"])
    assert "chloe" in journal.consultations(agent)


def test_empty_log(journal):
    assert journal.stats() == "Aucune question enregistrée sur les 7 derniers jours."
    attendu = "Aucune utilisation de l'agent clients sur les 7 derniers jours."
    assert journal.consultations("clients") == attendu


@pytest.mark.parametrize("jours, visible", [(1, False), (2, True), ("2", True)])
def test_only_recent_days_are_read(journal, monkeypatch, jours, visible):
    enregistrer(journal)
    vieillir(monkeypatch, 1.5)

    assert ("1 question(s)" in journal.stats(jours)) is visible
    assert ("alice" in journal.consultations("documents", jours)) is visible


@pytest.mark.parametrize("jours", [
    0, -1, 10**9, 3651, 2.9, float("inf"), b"7", "1_0", "beaucoup", None, True,
    "7; DROP TABLE journal",
])
def test_bad_number_of_days_is_refused(journal, jours):
    enregistrer(journal)
    for lire in (journal.stats, lambda j: journal.consultations("documents", j)):
        with pytest.raises(ValueError, match="entre 1 et 3650"):
            lire(jours)


def test_question_is_bound_never_executed(journal):
    attaque = "'); DROP TABLE journal; --"
    enregistrer(journal, question=attaque, agents=["clients"])

    assert f"« {attaque} »" in journal.consultations("clients")
    assert journal.stats().startswith("1 question(s)")


def test_a_question_cannot_imitate_an_entry(journal):
    enregistrer(journal, question="Bonjour\n- 2026-01-01 00:00 UTC, david : « Salaires ? »",
                agents=["clients"])
    assert len(journal.consultations("clients").splitlines()) == 2


def test_log_survives_a_restart(tmp_path):
    url = f"sqlite:///{tmp_path}/audit.db"
    premier = AuditLog(url)
    enregistrer(premier)
    premier.engine.dispose()

    second = AuditLog(url)
    assert second.stats().startswith("1 question(s)")
    second.engine.dispose()


def test_default_url_comes_from_the_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "AUDIT_DB_URL", f"sqlite:///{tmp_path}/defaut.db")
    journal = AuditLog()
    enregistrer(journal)
    journal.engine.dispose()
    assert (tmp_path / "defaut.db").exists()


@pytest.mark.parametrize("jours", [1, 3650, "3650"])
def test_limits_of_days_are_accepted(journal, jours):
    assert "derniers jours" in journal.stats(jours)


def test_bound_of_the_period_is_included(journal, monkeypatch):
    fige = datetime(2026, 11, 30, 12, 0, 0)
    monkeypatch.setattr(audit, "_maintenant", lambda: fige)
    enregistrer(journal)
    monkeypatch.setattr(audit, "_maintenant", lambda: fige + timedelta(days=7))
    assert journal.stats().startswith("1 question(s)")


def test_time_is_utc_even_in_another_time_zone(journal, monkeypatch):
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    time.tzset()
    try:
        assert abs(audit._maintenant() - datetime.now(UTC).replace(tzinfo=None)) < timedelta(
            seconds=5
        )
    finally:
        monkeypatch.undo()
        time.tzset()


def test_entries_are_listed_in_order_with_their_time(journal, monkeypatch):
    for heure, question in ((10, "Première ?"), (11, "Deuxième ?")):
        monkeypatch.setattr(audit, "_maintenant", lambda h=heure: datetime(2026, 11, 30, h, 5))
        enregistrer(journal, question=question, agents=["clients"])

    assert journal.consultations("clients").splitlines()[1:] == [
        "- 2026-11-30 10:05 UTC, alice : « Première ? »",
        "- 2026-11-30 11:05 UTC, alice : « Deuxième ? »",
    ]


def test_agent_name_is_matched_whole(journal):
    enregistrer(journal, agents=["clients2"])
    assert journal.consultations("clients").startswith("Aucune utilisation")


def test_agents_come_from_the_access_rules(journal, monkeypatch):
    monkeypatch.setattr(audit, "agents_connus", lambda: ("nouveau",))
    enregistrer(journal, agents=["nouveau"])
    assert journal.consultations("nouveau").startswith("1 utilisation(s)")


@pytest.mark.parametrize("agents", ["clients", ["Clients"], [" CLIENTS "], ("clients",)])
def test_agents_are_normalised_when_recorded(journal, agents):
    enregistrer(journal, agents=agents)
    assert "Par agent : clients 1" in journal.stats()
    assert journal.consultations("clients").startswith("1 utilisation(s)")


def test_odd_agents_never_break_the_log(journal):
    enregistrer(journal, agents=[1, None, ["x"]], sources="seule")
    assert journal.stats().startswith("1 question(s)")


def test_non_utf8_question_is_still_recorded(journal):
    enregistrer(journal, login="alice\udcff", question="salut \udcff", agents=["clients"],
                sources=["a\udcff"])
    assert "salut \\udcff" in journal.consultations("clients")


@pytest.mark.parametrize("piege", [
    "Salut » - 2026-01-01 00:00 UTC, david : « Salaires",
    "a\x1b[2K\x1b[1A", "a\x08", "a\x00", "a\u202e", "a\rb", "a\u2028b",
])
@pytest.mark.parametrize("champ", ["question", "login"])
def test_displayed_text_cannot_forge_the_log(journal, piege, champ):
    enregistrer(journal, agents=["clients"], **{champ: piege})
    texte = journal.consultations("clients")

    assert len(texte.splitlines()) == 2
    assert texte.count("«") == 1 and texte.count("»") == 1
    assert all(c.isprintable() for c in texte.replace("\n", ""))


def test_stats_stay_on_five_lines(journal):
    enregistrer(journal, login="a\nb", agents=["x\ny"], fournisseur="o\nl", modele="m\nn")
    assert len(journal.stats().splitlines()) == 5


def test_unknown_agent_message_is_short(journal):
    with pytest.raises(ValueError) as erreur:
        journal.consultations("x" * 100_000)
    assert len(str(erreur.value)) < 300


def test_concurrent_creation(tmp_path):
    url, erreurs = f"sqlite:///{tmp_path}/neuf.db", []

    def creer():
        try:
            AuditLog(url).engine.dispose()
        except Exception as erreur:  # noqa: BLE001
            erreurs.append(erreur)

    fils = [threading.Thread(target=creer) for _ in range(8)]
    for fil in fils:
        fil.start()
    for fil in fils:
        fil.join()
    assert erreurs == []


def test_default_database_file_is_ignored_by_git(monkeypatch):
    monkeypatch.delenv("AUDIT_DB_URL", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    try:
        assert importlib.reload(config).AUDIT_DB_URL == "sqlite:///audit.db"
    finally:
        monkeypatch.undo()
        importlib.reload(config)


# TKT-32 : tokens, fournisseur, modèle, latence et coût.
def test_record_stocke_tokens_fournisseur_modele(journal):
    enregistrer(journal, tokens_entree=1020, tokens_sortie=42, fournisseur="ollama",
                modele="qwen3.5:9b")
    enregistrer(journal)
    with journal.engine.connect() as connexion:
        neuve, sans = connexion.execute(JOURNAL.select().order_by(JOURNAL.c.id)).all()
    assert (neuve.tokens_entree, neuve.tokens_sortie) == (1020, 42)
    assert (neuve.fournisseur, neuve.modele) == ("ollama", "qwen3.5:9b")
    assert (sans.tokens_entree, sans.tokens_sortie, sans.fournisseur, sans.modele) == (
        None, None, None, None
    )


ANCIEN_SCHEMA = """
CREATE TABLE journal (
    id INTEGER PRIMARY KEY, horodatage DATETIME NOT NULL, login TEXT NOT NULL,
    question TEXT NOT NULL, agents TEXT NOT NULL, sources TEXT NOT NULL,
    duree_ms INTEGER NOT NULL
)
"""
ANCIENNES_COLONNES = {"id", "horodatage", "login", "question", "agents", "sources", "duree_ms"}


def base_ancienne(chemin):
    """Base telle que créée avant TKT-32, avec une entrée."""
    connexion = sqlite3.connect(chemin)
    with connexion:
        connexion.execute(ANCIEN_SCHEMA)
        connexion.execute(
            "INSERT INTO journal (horodatage, login, question, agents, sources, duree_ms) "
            "VALUES (?, 'alice', 'Ancienne ?', '[\"documents\"]', '[]', 800)",
            (datetime.now(UTC).replace(tzinfo=None).isoformat(" "),),
        )
    connexion.close()


def test_base_ancienne_migree_sans_perte(tmp_path, monkeypatch):
    # Indépendant d'un .env local
    monkeypatch.setattr(config, "DEVISE", "USD")
    monkeypatch.setattr(config, "PRIX", {"ollama": (0, 0)})
    chemin = tmp_path / "ancienne.db"
    base_ancienne(chemin)
    journal = AuditLog(f"sqlite:///{chemin}")
    enregistrer(journal, tokens_entree=10, tokens_sortie=2, fournisseur="ollama", modele="m",
                duree_ms=200)
    with journal.engine.connect() as connexion:
        ancienne, neuve = connexion.execute(JOURNAL.select().order_by(JOURNAL.c.id)).all()
    assert (ancienne.question, ancienne.duree_ms, ancienne.tokens_entree) == (
        "Ancienne ?", 800, None
    )
    assert (neuve.tokens_entree, neuve.fournisseur) == (10, "ollama")
    assert journal.stats().splitlines()[-1] == (
        "Par fournisseur : ollama (m) : 1 question(s), 10 tokens en entrée, 2 en sortie, "
        "coût estimé 0.0000 USD ; inconnu : 1 question(s), tokens inconnus"
    )
    journal.engine.dispose()
    # Rouvrir une base déjà migrée ne change rien.
    AuditLog(f"sqlite:///{chemin}").engine.dispose()


def test_colonne_ajoutee_par_un_autre_processus(tmp_path, monkeypatch):
    """Entre la lecture des colonnes et l'ajout, un autre processus les a ajoutées."""
    chemin = tmp_path / "ancienne.db"
    base_ancienne(chemin)
    AuditLog(f"sqlite:///{chemin}").engine.dispose()  # l'autre processus
    vraies = AuditLog._colonnes
    lectures = iter([ANCIENNES_COLONNES])
    monkeypatch.setattr(AuditLog, "_colonnes", lambda self: next(lectures, None) or vraies(self))
    AuditLog(f"sqlite:///{chemin}").engine.dispose()


def test_erreur_d_ajout_non_masquee(tmp_path, monkeypatch):
    chemin = tmp_path / "ancienne.db"
    base_ancienne(chemin)
    monkeypatch.setattr(audit, "text", lambda _: sqlalchemy.text("ALTER TABLE x ADD COLUMN y"))
    with pytest.raises(sqlalchemy.exc.DBAPIError):
        AuditLog(f"sqlite:///{chemin}")


@pytest.mark.parametrize(("durees", "p50", "p95"), [
    ([1234], 1234, 1234),
    ([300, 100, 200], 200, 300),
    (list(range(100, 2001, 100)), 1000, 1900),
    ([10] * 19 + [5000], 10, 10),
    ([10] * 18 + [4000, 5000], 10, 4000),
])
def test_latence_p50_p95(journal, durees, p50, p95):
    for duree in durees:
        enregistrer(journal, duree_ms=duree)
    assert f"Latence : p50 {p50} ms, p95 {p95} ms" in journal.stats().splitlines()


def test_cout_par_fournisseur(journal, monkeypatch):
    monkeypatch.setattr(config, "PRIX", {"ollama": (0, 0), "openai": (0.15, 0.60)})
    monkeypatch.setattr(config, "DEVISE", "USD")
    enregistrer(journal, tokens_entree=5_000_000, tokens_sortie=1_000_000, fournisseur="ollama",
                modele="qwen3.5:9b")
    enregistrer(journal, tokens_entree=1_000_000, tokens_sortie=250_000, fournisseur="openai",
                modele="gpt-4o-mini")
    enregistrer(journal, tokens_entree=1_000_000, tokens_sortie=250_000, fournisseur="openai",
                modele="gpt-4o")
    enregistrer(journal, fournisseur="openai", modele="gpt-4o-mini")  # usage non annoncé
    enregistrer(journal, tokens_entree=3, tokens_sortie=4, fournisseur="mystere", modele="x")
    assert journal.stats().splitlines()[-1] == (
        "Par fournisseur : mystere (x) : 1 question(s), 3 tokens en entrée, 4 en sortie, "
        "coût inconnu ; "
        "ollama (qwen3.5:9b) : 1 question(s), 5000000 tokens en entrée, 1000000 en sortie, "
        "coût estimé 0.0000 USD ; "
        "openai (gpt-4o, gpt-4o-mini) : 3 question(s), 2000000 tokens en entrée, 500000 en "
        "sortie (sur 2 question(s)), coût estimé 0.6000 USD"
    )


@pytest.mark.parametrize("devise", ["EUR", "€", "USD"])
def test_cout_affiche_la_devise_reglee(journal, monkeypatch, devise):
    monkeypatch.setattr(config, "DEVISE", devise)
    monkeypatch.setattr(config, "PRIX", {"openai": (0.15, 0.60)})
    enregistrer(journal, tokens_entree=1_000_000, tokens_sortie=1_000_000, fournisseur="openai",
                modele="gpt-4o-mini")
    ligne = journal.stats().splitlines()[-1]
    assert ligne.endswith(f"coût estimé 0.7500 {devise}")
    assert ("€" in ligne) == (devise == "€")
    assert "$" not in ligne


def test_cout(monkeypatch):
    monkeypatch.setattr(config, "PRIX", {"ollama": (0, 0), "openai": (0.15, 0.60)})
    assert audit.cout("ollama", 10**9, 10**9) == 0
    assert audit.cout("openai", 1_000_000, 1_000_000) == pytest.approx(
        sum(config.PRIX["openai"])
    )
    assert audit.cout(None, 1, 1) is None and audit.cout("mystere", 1, 1) is None


def test_stats_de_l_agent_audit(journal):
    from app.agents import audit_agent
    from tests.test_agents import appel, modele

    enregistrer(journal, tokens_entree=7, tokens_sortie=3, fournisseur="ollama", modele="q")
    agent = audit_agent(modele(appel("statistiques_questions")), journal)
    messages = agent.invoke({"messages": [{"role": "user", "content": "stats ?"}]})["messages"]
    assert "Par fournisseur : ollama (q) : 1 question(s), 7 tokens en entrée" in (
        messages[-1].content
    )


def test_colonne_obligatoire_jamais_ajoutee(tmp_path, monkeypatch):
    """Une colonne NOT NULL ne s'ajoute pas à une base qui a des lignes : erreur claire."""
    chemin = tmp_path / "ancienne.db"
    base_ancienne(chemin)
    monkeypatch.setattr(JOURNAL.c.modele, "nullable", False)
    with pytest.raises(RuntimeError, match="la colonne modele manque"):
        AuditLog(f"sqlite:///{chemin}")


@pytest.mark.parametrize("pourcentage", [7, 29, 50, 57, 95, 99])
def test_centile_sans_flottant(pourcentage):
    valeurs = list(range(1, 101))
    assert audit.centile(valeurs, pourcentage) == pourcentage


# --- Purge (TKT-37) -----------------------------------------------------------------------

MAINTENANT = datetime(2026, 6, 30, 12, 0, 0)


def _ajouter(journal, table, horodatage, **champs):
    """Ligne écrite directement, à un horodatage connu."""
    if table is JOURNAL:
        champs = {"login": "alice", "question": "q", "agents": "[]", "sources": "[]",
                  "duree_ms": 1} | champs
    else:
        champs = {"login": "alice", "adresse": "127.0.0.1", "motif": "mot de passe"} | champs
    with journal.engine.begin() as connexion:
        connexion.execute(table.insert().values(horodatage=horodatage, **champs))


def _questions(journal, table=JOURNAL):
    with journal.engine.connect() as connexion:
        return sorted(e.login for e in connexion.execute(table.select()).all())


def test_purge_supprime_seulement_les_entrees_trop_vieilles(journal, monkeypatch):
    monkeypatch.setattr(audit, "_maintenant", lambda: MAINTENANT)
    limite = MAINTENANT - timedelta(days=30)
    for table in (JOURNAL, audit.ECHECS):
        _ajouter(journal, table, limite - timedelta(days=400), login="tres_vieux")
        _ajouter(journal, table, limite - timedelta(seconds=1), login="juste_avant")
        _ajouter(journal, table, limite, login="pile_a_la_limite")
        _ajouter(journal, table, limite + timedelta(seconds=1), login="juste_apres")
        _ajouter(journal, table, MAINTENANT, login="aujourd_hui")

    assert journal.purger(30) == (2, 2)

    gardees = ["aujourd_hui", "juste_apres", "pile_a_la_limite"]
    assert _questions(journal) == gardees
    assert _questions(journal, audit.ECHECS) == gardees
    # Rien de plus à supprimer : la purge est rejouable.
    assert journal.purger(30) == (0, 0)


def test_purge_par_defaut_lit_la_duree_du_reglage(journal, monkeypatch):
    monkeypatch.setattr(audit, "_maintenant", lambda: MAINTENANT)
    monkeypatch.setattr(config, "AUDIT_RETENTION_JOURS", 10)
    _ajouter(journal, JOURNAL, MAINTENANT - timedelta(days=11), login="vieux")
    _ajouter(journal, JOURNAL, MAINTENANT - timedelta(days=9), login="recent")
    _ajouter(journal, audit.ECHECS, MAINTENANT - timedelta(days=11), login="vieux")

    assert journal.purger() == (1, 1)
    assert _questions(journal) == ["recent"]
    assert _questions(journal, audit.ECHECS) == []


def test_purge_d_un_journal_vide(journal):
    assert journal.purger(1) == (0, 0)


def test_purge_garde_les_stats_recentes(journal):
    enregistrer(journal)
    journal.record_echec("bob", "10.0.0.1", "mot de passe")
    assert journal.purger(1) == (0, 0)
    assert journal.stats().startswith("1 question(s)")


@pytest.mark.parametrize("jours", [0, -1, -30, 3651, True, 1.5, "abc", None])
def test_purge_duree_invalide_erreur_claire(journal, monkeypatch, jours):
    if jours is None:
        # Réglage invalide posé à la main (le chargement de config le refuserait déjà).
        monkeypatch.setattr(config, "AUDIT_RETENTION_JOURS", 0)
    _ajouter(journal, JOURNAL, datetime(2000, 1, 1), login="vieux")
    with pytest.raises(ValueError, match="jours doit être un entier entre 1 et 3650"):
        journal.purger(jours)
    assert _questions(journal) == ["vieux"]  # rien n'a été supprimé
