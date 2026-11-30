"""Ligne de commande, sans vrai moteur RAG."""

import sys

import pytest

import main
from app import rag
from app.rag import Answer


class FauxMoteur:
    def __init__(self, reindex=False):
        self.questions = []
        FauxMoteur.dernier = self
        self.reindex = reindex

    def ask(self, question, user):
        self.questions.append((question, user.login))
        return Answer(f"Réponse à {question}", ["a.md (score 0.62)"])


@pytest.fixture(autouse=True)
def faux_moteur(monkeypatch):
    monkeypatch.setattr(rag, "RagEngine", FauxMoteur)


def test_question_et_connexion(capsys):
    assert main.main(["-u", "alice", "--reindex", "-q", "Télétravail ?"]) == 0
    sortie = capsys.readouterr().out
    assert "Connecté en tant que alice (Salariée), niveaux : public\n" in sortie
    assert "Réponse à Télétravail ?" in sortie
    assert "a.md (score 0.62)" in sortie
    assert FauxMoteur.dernier.reindex is True
    assert FauxMoteur.dernier.questions == [("Télétravail ?", "alice")]


def test_utilisateur_inconnu(capsys):
    assert main.main(["-u", "intrus"]) == 1
    assert capsys.readouterr().out.strip() == "Utilisateur inconnu : 'intrus'"


def test_utilisateur_obligatoire():
    with pytest.raises(SystemExit):
        main.main(["-q", "Bonjour"])


@pytest.mark.parametrize("fin", ["exit", "quit"])
def test_boucle_interactive(monkeypatch, fin):
    lignes = iter(["Une question", "", fin, "jamais lue"])
    monkeypatch.setattr("builtins.input", lambda _: next(lignes))
    assert main.main(["-u", "alice"]) == 0
    assert FauxMoteur.dernier.questions == [("Une question", "alice")]


def test_agent_pas_encore_disponible(capsys, monkeypatch):
    # app.audit existe depuis TKT-11 (et test_audit l'importe) : on repart sans lui.
    monkeypatch.delitem(sys.modules, "app.audit", raising=False)
    assert main.main(["-u", "alice", "--agent", "-q", "x"]) == 1
    assert "pas encore disponible" in capsys.readouterr().out
    assert "app.agents" not in sys.modules and "app.audit" not in sys.modules
