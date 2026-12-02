"""Évaluation : échantillons, paramètres et journal MLflow (sans juge, ni Ollama, ni réseau)."""

import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from app import config
from app.access import get_user
from app.rag import Answer
from eval import run_eval
from eval.calibrer_seuil import SANS_REPONSE

RACINE = Path(__file__).resolve().parent.parent


class FauxMoteur:
    def __init__(self):
        self.appels = []

    def ask(self, question, user):
        self.appels.append((question, user))
        if "inconnue" in question:
            return Answer(config.NOT_FOUND)
        return Answer(f"Réponse à {question}", contexts=["extrait 1", "extrait 2"])


ITEMS = [
    {"question": "q1 ?", "reference": "r1", "categorie": "directe", "utilisateur": "david",
     "source": "a.md"},
    {"question": "question inconnue ?", "reference": SANS_REPONSE, "categorie": "sans_reponse",
     "utilisateur": "david", "source": None},
]


def _users(items):
    return run_eval.utilisateurs(items)


@pytest.fixture
def mlflow_temporaire(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'suivi.db'}")
    monkeypatch.setattr(config, "MLFLOW_EXPERIMENT", "test")
    # Sans cela, les artefacts iraient dans mlruns/ du dossier courant.
    monkeypatch.chdir(tmp_path)
    import mlflow

    # set_tracking_uri et set_experiment écrivent aussi dans l'environnement.
    avant = {c: os.environ.get(c) for c in ("MLFLOW_TRACKING_URI", "MLFLOW_EXPERIMENT_ID")}
    yield mlflow
    mlflow.set_tracking_uri(None)
    for cle, valeur in avant.items():
        os.environ.pop(cle, None)
        if valeur is not None:
            os.environ[cle] = valeur


def test_telemetrie_coupee_avant_les_imports():
    # Dans un processus neuf : sous pytest, MLflow coupe de lui-même sa télémétrie.
    code = (
        "import os, sys, eval.run_eval;"
        "assert not {'ragas', 'mlflow'} & set(sys.modules);"
        "assert os.environ['RAGAS_DO_NOT_TRACK'] == 'true';"
        "assert os.environ['MLFLOW_DISABLE_TELEMETRY'] == 'true'"
    )
    env = {**os.environ, "RAGAS_DO_NOT_TRACK": "false", "MLFLOW_DISABLE_TELEMETRY": "false"}
    subprocess.run([sys.executable, "-c", code], cwd=RACINE, check=True, env=env)


def test_langsmith_est_coupe_dans_les_tests():
    from langsmith.utils import tracing_is_enabled

    assert not tracing_is_enabled()
    assert os.environ["LANGSMITH_TRACING_V2"] == "false"


def test_collect_samples():
    moteur, david = FauxMoteur(), get_user("david")
    dataset = run_eval.collect_samples(moteur, ITEMS, _users(ITEMS))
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
    monkeypatch.setattr(config, "VECTOR_STORE", "PgVector")
    p = run_eval.run_params(ITEMS)
    assert p["llm_provider"] == fournisseur.lower()
    assert p["llm_model"] == p["judge_model"] == getattr(config, attendu)
    assert (p["chunk_size"], p["chunk_overlap"]) == (512, config.CHUNK_OVERLAP)
    assert (p["top_k"], p["similarity_cutoff"]) == (config.TOP_K, config.SIMILARITY_CUTOFF)
    assert (p["embed_model"], p["vector_store"]) == (config.EMBED_MODEL, "pgvector")


def _df(references, reponses, notes):
    import pandas as pd

    return pd.DataFrame(
        {
            "reference": references,
            "response": reponses,
            # Comme RagEngine.ask : un refus ne rend aucun extrait
            "retrieved_contexts": [[] if r == config.NOT_FOUND else ["extrait"] for r in reponses],
            **{n: notes for n in run_eval.METRIQUES},
        }
    )


def test_moyennes_sur_les_questions_avec_reponse():
    df = _df(
        ["r1", "r2", "r3", SANS_REPONSE],
        ["bon", config.NOT_FOUND, "bon", config.NOT_FOUND],
        [1.0, 0.0, 0.5, 0.0],  # le refus correct, noté 0 par Ragas, ne compte pas
    )
    df.loc[2, "faithfulness"] = math.nan
    scores, manquantes = run_eval.moyennes(df)
    assert scores == pytest.approx(
        {
            "faithfulness": 0.5, "answer_relevancy": 0.5, "context_precision": 0.5,
            "context_recall": 0.5, "refus_corrects": 1.0, "refus_a_tort": 1 / 3,
        }
    )
    assert manquantes == {
        "faithfulness": 1, "answer_relevancy": 0, "context_precision": 0, "context_recall": 0,
    }


def test_moyennes_refus_manque():
    df = _df(["r1", SANS_REPONSE], ["bon", "Voiture pour tous"], [1.0, 0.0])
    assert run_eval.moyennes(df)[0]["refus_corrects"] == 0.0


def test_moyennes_juge_en_panne():
    # Refus à tort : context_precision vaut 0 sans appeler le juge, pas une note du juge.
    df = _df(
        ["r1", "r2", "r3", "r4", SANS_REPONSE],
        ["bon", "bon", config.NOT_FOUND, config.NOT_FOUND, config.NOT_FOUND],
        [math.nan] * 5,
    )
    df.loc[2:3, "context_precision"] = 0.0
    scores, manquantes = run_eval.moyennes(df)
    assert set(scores) == {"refus_corrects", "refus_a_tort"}
    assert manquantes["context_precision"] == 2
    assert manquantes["faithfulness"] == 4


@pytest.mark.parametrize(("notees", "compte"), [(1, False), (2, True), (4, True)])
def test_moyennes_panne_en_cours_de_calcul(notees, compte):
    # Ollama tombe après `notees` questions sur 4 : il en faut au moins la moitié.
    df = _df(["r"] * 4, ["bon"] * 4, [1.0] * notees + [math.nan] * (4 - notees))
    assert ("faithfulness" in run_eval.moyennes(df)[0]) is compte


def test_moyennes_sans_reponse_notable():
    # Aucune réponse n'a d'extrait : la question sans réponse ne prouve pas que le juge marche.
    n = config.NOT_FOUND
    df = _df(["r1", "r2", SANS_REPONSE], [n, n, "inventé"], [0.0, 0.0, 1.0])
    assert not set(run_eval.METRIQUES) & set(run_eval.moyennes(df)[0])


def test_moyennes_sans_question_sans_reponse():
    assert "refus_corrects" not in run_eval.moyennes(_df(["r1"], ["bon"], [1.0]))[0]


def test_evaluer_passe_le_juge_local_et_les_delais(monkeypatch):
    import ragas

    recu = {}

    def faux_evaluate(dataset, **kwargs):
        recu.update(kwargs, dataset=dataset)
        return SimpleNamespace(to_pandas=lambda: "tableau")

    juge = object()
    embed = SimpleNamespace(
        get_text_embedding_batch=lambda t: [[1.0]] * len(t), get_query_embedding=lambda t: [2.0]
    )
    monkeypatch.setattr(ragas, "evaluate", faux_evaluate)
    monkeypatch.setattr("app.models.get_chat_model", lambda: juge)
    monkeypatch.setattr("app.models.get_embed_model", lambda: embed)
    monkeypatch.setattr(config, "EVAL_TIMEOUT", 1234)
    assert run_eval.evaluer("jeu") == "tableau"
    assert recu["dataset"] == "jeu" and recu["llm"] is juge
    assert tuple(m.name for m in recu["metrics"]) == run_eval.METRIQUES
    assert recu["metrics"][1].strictness == 1
    consigne = recu["metrics"][0].nli_statements_prompt.to_string()
    assert run_eval.FORMAT_FAITHFULNESS in consigne and "$defs" not in consigne
    # Clés lues par Ragas, instruction et exemples toujours envoyés au juge
    for cle in ('"statements": [', '"statement": ', '"reason": ', '"verdict": 0 or 1}'):
        assert cle in run_eval.FORMAT_FAITHFULNESS
    assert recu["metrics"][0].nli_statements_prompt.instruction in consigne
    assert "John is majoring in Biology" in consigne
    # Une autre instance garde le prompt de Ragas : rien n'est changé au niveau de la classe.
    assert "$defs" in type(recu["metrics"][0])().nli_statements_prompt.to_string()
    assert recu["embeddings"].embed_documents(["a", "b"]) == [[1.0], [1.0]]
    assert recu["embeddings"].embed_query("a") == [2.0]
    assert (recu["run_config"].timeout, recu["run_config"].max_workers) == (1234, 1)
    assert recu["run_config"].max_retries == 2


def test_journaliser_dans_mlflow(mlflow_temporaire, tmp_path):
    csv = tmp_path / "results.csv"
    csv.write_text("question\nq1\n", encoding="utf-8")
    run_id = run_eval.journaliser(
        {"chunk_size": 512}, {"faithfulness": 0.75}, {"faithfulness": 1}, csv
    )
    client = mlflow_temporaire.MlflowClient()
    run = client.get_run(run_id)
    assert run.data.params == {"chunk_size": "512"}
    assert run.data.metrics == {"faithfulness": 0.75, "faithfulness_missing": 1.0}
    assert [a.path for a in client.list_artifacts(run_id)] == ["results.csv"]
    assert run.info.artifact_uri.startswith(str(tmp_path))
    assert client.get_experiment(run.info.experiment_id).name == "test"
    assert mlflow_temporaire.get_tracking_uri() == config.MLFLOW_TRACKING_URI


class FauxBackend:
    def __init__(self, existe):
        self.existe = existe

    def exists(self):
        return self.existe


def interdit(*args, **kwargs):
    raise AssertionError("ne doit pas être appelé")


def test_main_utilisateur_inconnu(monkeypatch, capsys):
    """Avant toute question, et même avant de chercher l'index."""
    monkeypatch.setattr(
        "eval.run_eval.lire_questions", lambda: ITEMS + [ITEMS[0] | {"utilisateur": "zoe"}]
    )
    monkeypatch.setattr("app.vector_stores.get_backend", interdit)
    assert run_eval.main() == 1
    assert "questions.json" in capsys.readouterr().out


def test_main_sans_index_n_indexe_pas(monkeypatch, capsys):
    monkeypatch.setattr("app.vector_stores.get_backend", lambda: FauxBackend(False))
    monkeypatch.setattr("app.rag.RagEngine", interdit)
    assert run_eval.main() == 1
    assert "Aucun index" in capsys.readouterr().out


@pytest.fixture
def pret(monkeypatch, mlflow_temporaire, tmp_path):
    """main() prêt à tourner : seuls l'index, le moteur et le juge sont faux."""
    moteur = FauxMoteur()
    monkeypatch.setattr(config, "DATABASE_URL", "")
    monkeypatch.setattr("app.vector_stores.get_backend", lambda: FauxBackend(True))
    monkeypatch.setattr("app.rag.RagEngine", lambda: moteur)
    monkeypatch.setattr("eval.run_eval.lire_questions", lambda: ITEMS)
    monkeypatch.setattr(run_eval, "RESULTATS", tmp_path / "results.csv")
    return SimpleNamespace(moteur=moteur, mlflow=mlflow_temporaire, csv=tmp_path / "results.csv")


def _runs(mlflow):
    experience = mlflow.MlflowClient().get_experiment_by_name("test")
    return mlflow.MlflowClient().search_runs([experience.experiment_id])


def test_main_bout_en_bout_sans_juge(monkeypatch, pret, capsys):
    import pandas as pd

    notes = _df(["r1", SANS_REPONSE], ["bon", config.NOT_FOUND], [0.75, 0.0])
    monkeypatch.setattr(run_eval, "evaluer", lambda dataset: notes)
    assert run_eval.main() == 0
    assert {user.login for _, user in pret.moteur.appels} == {"david"}
    assert pd.read_csv(pret.csv)["faithfulness"].tolist() == [0.75, 0.0]
    [run] = _runs(pret.mlflow)
    assert run.data.params == {k: str(v) for k, v in run_eval.run_params(ITEMS).items()}
    assert run.data.params["eval_user"] == "david"
    assert run.data.params["nb_questions"] == "2"
    assert run.data.params["repartition"] == "directe 1, sans_reponse 1"
    assert run.data.metrics["faithfulness"] == 0.75
    assert run.data.metrics["refus_corrects"] == 1.0
    assert run.data.metrics["context_recall_missing"] == 0.0
    sortie = capsys.readouterr().out
    assert "faithfulness       0.750" in sortie and run.info.run_id in sortie
    assert "DATABASE_URL est vide" not in sortie  # aucune question du helpdesk


def test_main_juge_en_echec_ne_journalise_rien(monkeypatch, pret, capsys):
    notes = _df(["r1", SANS_REPONSE], ["bon", config.NOT_FOUND], [0.5, 0.0])
    notes.loc[0, "context_precision"] = math.nan  # une seule métrique en échec suffit
    monkeypatch.setattr(run_eval, "evaluer", lambda dataset: notes)
    assert run_eval.main() == 1
    assert _runs(pret.mlflow) == [] and pret.csv.exists()
    assert "Juge en échec" in capsys.readouterr().out


def test_main_index_vide_n_appelle_pas_le_juge(monkeypatch, pret, capsys):
    monkeypatch.setattr("eval.run_eval.lire_questions", lambda: ITEMS[1:])
    monkeypatch.setattr(run_eval, "evaluer", interdit)
    assert run_eval.main() == 1
    assert "aucune question" in capsys.readouterr().out
    assert _runs(pret.mlflow) == []


def test_main_mlflow_invalide_echoue_avant_le_calcul(monkeypatch, pret):
    def panne():
        raise RuntimeError("MLflow injoignable")

    monkeypatch.setattr(run_eval, "ouvrir_mlflow", panne)
    with pytest.raises(RuntimeError, match="injoignable"):
        run_eval.main()
    assert pret.moteur.appels == []


# --- TKT-35 : utilisateur et catégorie de chaque question -------------------------------------

ITEMS_CATEGORIES = [
    {"question": "q1 ?", "reference": "r1", "categorie": "directe", "utilisateur": "alice",
     "source": "a.md"},
    {"question": "q2 ?", "reference": "r2", "categorie": "lexicale", "utilisateur": "bruno",
     "source": "Base helpdesk"},
    {"question": "question inconnue ?", "reference": SANS_REPONSE, "categorie": "interdit",
     "utilisateur": "chloe", "source": "b.docx"},
]


def test_collect_samples_pose_chaque_question_en_tant_que_son_utilisateur():
    moteur = FauxMoteur()
    items = ITEMS_CATEGORIES + ITEMS[:1]
    run_eval.collect_samples(moteur, items, _users(items))
    assert [(q, u.login) for q, u in moteur.appels] == [
        ("q1 ?", "alice"), ("q2 ?", "bruno"), ("question inconnue ?", "chloe"), ("q1 ?", "david"),
    ]


def test_utilisateurs_inconnu():
    from app.access import UnknownUserError

    assert list(_users(ITEMS_CATEGORIES)) == ["alice", "bruno", "chloe"]
    with pytest.raises(UnknownUserError):
        _users([ITEMS[0] | {"utilisateur": "zoe"}])


def test_moyennes_par_categorie():
    df = _df(
        ["r1", "r2", "r3", SANS_REPONSE, SANS_REPONSE, SANS_REPONSE],
        ["bon", config.NOT_FOUND, "bon", config.NOT_FOUND, "fuite", config.NOT_FOUND],
        [1.0, 0.0, 0.5, 0.0, 0.0, 0.0],
    )
    df["categorie"] = ["directe", "lexicale", "lexicale", "interdit", "interdit", "sans_reponse"]
    scores, _ = run_eval.moyennes(df)
    assert scores["faithfulness_directe"] == 1.0
    assert scores["faithfulness_lexicale"] == 0.25
    assert scores["refus_a_tort_directe"] == 0.0
    assert scores["refus_a_tort_lexicale"] == 0.5
    assert scores["refus_corrects_interdit"] == 0.5
    assert scores["refus_corrects_sans_reponse"] == 1.0
    # Les scores globaux ne changent pas.
    assert scores["faithfulness"] == pytest.approx(0.5)
    assert scores["refus_corrects"] == pytest.approx(2 / 3)
    assert "faithfulness_interdit" not in scores and "refus_a_tort_interdit" not in scores


def test_moyennes_par_categorie_juge_en_panne():
    """Même règle que globalement : moins de la moitié des notes, pas de moyenne."""
    df = _df(["r1", "r2"], ["bon", "bon"], [1.0, 1.0])
    df["categorie"] = ["lexicale", "directe"]
    df.loc[0, "context_recall"] = math.nan
    scores, _ = run_eval.moyennes(df)
    assert "context_recall_lexicale" not in scores and scores["context_recall_directe"] == 1.0


def test_repartition():
    assert run_eval.repartition(ITEMS_CATEGORIES) == "directe 1, interdit 1, lexicale 1"


def test_repartition_du_vrai_fichier():
    from eval.calibrer_seuil import lire_questions

    assert run_eval.repartition(lire_questions()) == (
        "directe 14, interdit 4, lexicale 7, paraphrase 8, sans_reponse 7"
    )


def test_run_params_jeu_de_questions():
    p = run_eval.run_params(ITEMS_CATEGORIES)
    assert p["eval_user"] == "alice, bruno, chloe"
    assert (p["nb_questions"], p["repartition"]) == (3, "directe 1, interdit 1, lexicale 1")


def test_main_avec_categories(monkeypatch, pret, capsys):
    import pandas as pd

    notes = _df(["r1", "r2", SANS_REPONSE], ["bon", "bon", config.NOT_FOUND], [1.0, 0.5, 0.0])
    monkeypatch.setattr("eval.run_eval.lire_questions", lambda: ITEMS_CATEGORIES)
    monkeypatch.setattr(run_eval, "evaluer", lambda dataset: notes.copy())
    assert run_eval.main() == 0
    assert [u.login for _, u in pret.moteur.appels] == ["alice", "bruno", "chloe"]
    csv = pd.read_csv(pret.csv)
    assert csv["categorie"].tolist() == ["directe", "lexicale", "interdit"]
    assert csv["utilisateur"].tolist() == ["alice", "bruno", "chloe"]
    [run] = _runs(pret.mlflow)
    assert run.data.params["eval_user"] == "alice, bruno, chloe"
    assert run.data.metrics["faithfulness_lexicale"] == 0.5
    assert run.data.metrics["refus_corrects_interdit"] == 1.0
    sortie = capsys.readouterr().out
    assert "3 questions : directe 1, interdit 1, lexicale 1" in sortie
    assert "refus_corrects_interdit 1.000" in sortie
    # Une question du helpdesk, et DATABASE_URL vide : l'index l'a peut-être oublié.
    assert "ATTENTION : DATABASE_URL est vide" in sortie


def test_main_utilisateur_inconnu_dans_le_fichier(monkeypatch, pret, capsys):
    monkeypatch.setattr(
        "eval.run_eval.lire_questions", lambda: [ITEMS_CATEGORIES[0] | {"utilisateur": "zoe"}]
    )
    monkeypatch.setattr(run_eval, "evaluer", interdit)
    assert run_eval.main() == 1
    assert "questions.json" in capsys.readouterr().out
    assert pret.moteur.appels == []  # rien n'est posé au LLM avant de connaître tout le monde


def test_run_params_mode_de_recherche(monkeypatch):
    p = run_eval.run_params(ITEMS)
    assert (p["recherche"], p["reranker"], p["rerank_candidats"]) == ("vectoriel", "aucun", 0)
    monkeypatch.setattr(config, "RECHERCHE", "hybride")
    monkeypatch.setattr(config, "RERANKER", "llm")
    p = run_eval.run_params(ITEMS)
    assert (p["recherche"], p["reranker"], p["rerank_candidats"]) == ("hybride", "llm", 10)
