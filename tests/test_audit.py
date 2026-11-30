"""Journal d'audit, sur des bases SQLite temporaires."""

import importlib
import threading
import time
from datetime import UTC, datetime, timedelta

import pytest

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
        "Par agent : documents 3, clients 1"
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
    assert journal.stats().endswith("Par agent : aucun agent appelé")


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


def test_stats_stay_on_three_lines(journal):
    enregistrer(journal, login="a\nb", agents=["x\ny"])
    assert len(journal.stats().splitlines()) == 3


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
