"""Évaluation : échantillons, paramètres et journal MLflow (sans juge, ni Ollama, ni réseau)."""

import math
import os

import pytest

from app import config
from app.access import get_user
from app.rag import Answer
from eval import run_eval


class FauxMoteur:
    def __init__(self):
        self.appels = []

    def ask(self, question, user):
        self.appels.append((question, user))
        if "inconnue" in question:
            return Answer(config.NOT_FOUND)
        return Answer(f"Réponse à {question}", contexts=["extrait 1", "extrait 2"])


ITEMS = [
    {"question": "q1 ?", "reference": "r1"},
    {"question": "question inconnue ?", "reference": "r2"},
]


@pytest.fixture
def mlflow_temporaire(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setattr(config, "MLFLOW_EXPERIMENT", "test")
    # Sans cela, les artefacts iraient dans mlruns/ du dossier courant.
    monkeypatch.chdir(tmp_path)
    import mlflow

    yield mlflow
    mlflow.set_tracking_uri(None)


def test_telemetrie_coupee_a_l_import():
    assert os.environ["RAGAS_DO_NOT_TRACK"] == "true"
    assert os.environ["MLFLOW_DISABLE_TELEMETRY"] == "true"


def test_collect_samples():
    moteur, david = FauxMoteur(), get_user("david")
    dataset = run_eval.collect_samples(moteur, ITEMS, david)
    assert moteur.appels == [("q1 ?", david), ("question inconnue ?", david)]
    trouve, absent = dataset.samples
    assert (trouve.user_input, trouve.response, trouve.reference) == (
        "q1 ?", "Réponse à q1 ?", "r1",
    )
    assert trouve.retrieved_contexts == ["extrait 1", "extrait 2"]
    assert (absent.response, absent.retrieved_contexts) == (config.NOT_FOUND, [])


@pytest.mark.parametrize(
    ("fournisseur", "attendu"),
    [("ollama", "OLLAMA_MODEL"), ("Bedrock", "BEDROCK_MODEL_ID"), ("openai", "OPENAI_MODEL")],
)
def test_run_params(monkeypatch, fournisseur, attendu):
    monkeypatch.setattr(config, "LLM_PROVIDER", fournisseur)
    monkeypatch.setattr(config, "CHUNK_SIZE", 512)
    monkeypatch.setattr(config, "VECTOR_STORE", "pgvector")
    p = run_eval.run_params()
    assert p["llm_provider"] == fournisseur.lower()
    assert p["llm_model"] == p["judge_model"] == getattr(config, attendu)
    assert (p["chunk_size"], p["chunk_overlap"]) == (512, config.CHUNK_OVERLAP)
    assert (p["top_k"], p["similarity_cutoff"]) == (config.TOP_K, config.SIMILARITY_CUTOFF)
    assert (p["embed_model"], p["vector_store"]) == (config.EMBED_MODEL, "pgvector")


def test_moyennes_ignore_et_compte_les_notes_manquantes():
    import pandas as pd

    df = pd.DataFrame(
        {
            "faithfulness": [1.0, math.nan, 0.5],
            "answer_relevancy": [0.2, 0.4, 0.6],
            "context_precision": [math.nan] * 3,  # le juge a échoué partout
            "context_recall": [1.0, 1.0, 0.0],
        }
    )
    scores, manquantes = run_eval.moyennes(df)
    assert scores == pytest.approx(
        {"faithfulness": 0.75, "answer_relevancy": 0.4, "context_recall": 2 / 3}
    )
    assert manquantes == {
        "faithfulness": 1, "answer_relevancy": 0, "context_precision": 3, "context_recall": 0,
    }


def test_journaliser_dans_mlflow(mlflow_temporaire, tmp_path):
    csv = tmp_path / "results.csv"
    csv.write_text("question\nq1\n", encoding="utf-8")
    manquantes = {"faithfulness": 1}
    run_id = run_eval.journaliser({"chunk_size": 512}, {"faithfulness": 0.75}, manquantes, csv)

    client = mlflow_temporaire.MlflowClient()
    run = client.get_run(run_id)
    assert run.data.params == {"chunk_size": "512"}
    assert run.data.metrics == {"faithfulness": 0.75, "faithfulness_missing": 1.0}
    assert [a.path for a in client.list_artifacts(run_id)] == ["results.csv"]
    assert run.info.artifact_uri.startswith(str(tmp_path))


class FauxBackend:
    def __init__(self, existe):
        self.existe = existe

    def exists(self):
        return self.existe


def test_main_sans_index_n_indexe_pas(monkeypatch, capsys):
    def interdit(*args, **kwargs):
        raise AssertionError("ne doit pas être construit")

    monkeypatch.setattr("app.vector_stores.get_backend", lambda: FauxBackend(False))
    monkeypatch.setattr("app.rag.RagEngine", interdit)
    assert run_eval.main() == 1
    assert "Aucun index" in capsys.readouterr().out


def test_main_bout_en_bout_sans_juge(monkeypatch, mlflow_temporaire, tmp_path, capsys):
    import pandas as pd

    monkeypatch.setattr("app.vector_stores.get_backend", lambda: FauxBackend(True))
    monkeypatch.setattr("app.rag.RagEngine", FauxMoteur)
    monkeypatch.setattr("eval.calibrer_seuil.lire_questions", lambda: ITEMS)
    notes = pd.DataFrame({nom: [1.0, 0.5] for nom in run_eval.METRIQUES})
    monkeypatch.setattr(run_eval, "evaluer", lambda dataset: notes)
    monkeypatch.setattr(run_eval, "RESULTATS", tmp_path / "results.csv")
    assert run_eval.main() == 0
    assert (tmp_path / "results.csv").exists()
    sortie = capsys.readouterr().out
    assert "faithfulness       0.750" in sortie and "Run MLflow" in sortie
