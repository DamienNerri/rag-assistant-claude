"""Commande de purge du journal d'audit (scripts/purger_journal.py), sur une base temporaire."""

import os
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pytest

from app import audit, config
from app.audit import ECHECS, JOURNAL, AuditLog
from scripts import purger_journal

RACINE = Path(__file__).resolve().parent.parent


@pytest.fixture
def base(tmp_path, monkeypatch):
    url = f"sqlite:///{tmp_path}/journal.db"
    monkeypatch.setattr(config, "AUDIT_DB_URL", url)
    journal = AuditLog(url)
    maintenant = audit._maintenant()
    with journal.engine.begin() as connexion:
        for jours in (400, 100, 1):
            horodatage = maintenant - timedelta(days=jours)
            connexion.execute(JOURNAL.insert().values(
                horodatage=horodatage, login=f"j{jours}", question="q", agents="[]",
                sources="[]", duree_ms=1))
            connexion.execute(ECHECS.insert().values(
                horodatage=horodatage, login=f"j{jours}", adresse="127.0.0.1", motif="m"))
    yield journal
    journal.engine.dispose()


def _restants(journal):
    with journal.engine.connect() as connexion:
        return (len(connexion.execute(JOURNAL.select()).all()),
                len(connexion.execute(ECHECS.select()).all()))


def test_commande_avec_la_duree_par_defaut(base, capsys, monkeypatch):
    monkeypatch.setattr(config, "AUDIT_RETENTION_JOURS", 180)
    assert purger_journal.main([]) == 0
    assert capsys.readouterr().out == (
        "Journal d'audit : 1 question(s) et 1 échec(s) de connexion supprimé(s), "
        "plus vieux que 180 jours.\n"
    )
    assert _restants(base) == (2, 2)


def test_commande_avec_jours(base, capsys):
    assert purger_journal.main(["--jours", "30"]) == 0
    assert "2 question(s) et 2 échec(s)" in capsys.readouterr().out
    assert _restants(base) == (1, 1)


@pytest.mark.parametrize("jours", ["0", "-1", "3651"])
def test_commande_duree_invalide(base, capsys, jours):
    assert purger_journal.main(["--jours", jours]) == 2
    sortie = capsys.readouterr()
    assert sortie.out == ""
    assert sortie.err.startswith("Purge impossible : jours doit être un entier entre 1 et 3650")
    assert _restants(base) == (3, 3)


def test_commande_duree_non_entiere(base, capsys):
    with pytest.raises(SystemExit) as sortie:
        purger_journal.main(["--jours", "six"])
    assert sortie.value.code == 2
    assert "invalid int value" in capsys.readouterr().err
    assert _restants(base) == (3, 3)


def test_commande_reglage_invalide(base, tmp_path):
    """AUDIT_RETENTION_JOURS faux dans l'environnement : un message, pas une trace Python.

    Dans un vrai processus : le réglage n'est lu qu'au premier chargement de app.config.
    """
    env = os.environ | {"AUDIT_RETENTION_JOURS": "0", "AUDIT_DB_URL": config.AUDIT_DB_URL}
    resultat = subprocess.run(
        [sys.executable, "-m", "scripts.purger_journal"],
        cwd=tmp_path, env=env | {"PYTHONPATH": str(RACINE)},
        capture_output=True, text=True, timeout=120,
    )
    assert resultat.returncode == 2
    assert resultat.stdout == ""
    assert resultat.stderr == (
        "Purge impossible : AUDIT_RETENTION_JOURS doit valoir au moins 1, reçu 0\n"
    )
    assert _restants(base) == (3, 3)
