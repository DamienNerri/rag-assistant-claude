"""Ligne de commande, sans vrai moteur RAG."""

import sys

import pytest

import main
from app import agents, rag
from app.audit import AuditLog
from app.ingest import EmbeddingError
from app.loaders import DocumentsDirError
from app.rag import Answer
from app.vector_stores import EcritureError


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


class FauxOrchestrateur:
    tool_names = ["calculer", "agent_documents"]

    def __init__(self, engine, user, audit):
        assert isinstance(engine, FauxMoteur) and isinstance(audit, AuditLog)
        self.user = user

    def ask(self, question):
        return Answer(f"Agent de {self.user.login} : {question}")


def test_mode_agent(capsys, monkeypatch):
    monkeypatch.setattr(agents, "Orchestrator", FauxOrchestrateur)
    assert main.main(["-u", "alice", "--agent", "-q", "x"]) == 0
    sortie = capsys.readouterr().out
    assert "Agents disponibles : calculer, agent_documents\n" in sortie
    assert "Agent de alice : x" in sortie
    assert FauxMoteur.dernier.questions == []


def test_sans_agent_pas_d_orchestrateur(capsys, monkeypatch):
    monkeypatch.delitem(sys.modules, "app.agents")
    assert main.main(["-u", "alice", "-q", "x"]) == 0
    assert "Agents disponibles" not in capsys.readouterr().out
    assert "app.agents" not in sys.modules


@pytest.mark.parametrize("erreur", [DocumentsDirError, EcritureError, EmbeddingError])
def test_reindexation_impossible_message_sans_trace(monkeypatch, capsys, erreur):
    def echec(**kwargs):
        raise erreur("Dossier des documents illisible")

    monkeypatch.setattr(rag, "RagEngine", echec)
    assert main.main(["-u", "alice", "--reindex"]) == 1
    assert "Dossier des documents illisible" in capsys.readouterr().out
