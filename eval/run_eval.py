"""Évaluation du RAG avec Ragas et MLflow : python -m eval.run_eval

Pose les questions de référence au RAG, puis fait noter les réponses par le LLM du projet
(le juge, local par défaut) sur 4 métriques : faithfulness et answer_relevancy (génération),
context_precision et context_recall (recherche). Résultats dans eval/results.csv et MLflow.

Lit l'index existant sans jamais le recréer : après un changement de CHUNK_SIZE, réindexer
d'abord (python main.py -u david --reindex), sinon MLflow noterait un réglage qui n'est pas
celui de l'index. À lancer depuis la racine du dépôt (mlflow.db et mlruns/ y sont écrits).

Les moyennes portent sur les questions qui ont une réponse dans les documents : sur l'autre,
le bon comportement est de refuser, et Ragas le noterait 0. Deux comptes à part :
refus_corrects (questions sans réponse refusées) et refus_a_tort (avec réponse, refusées).
Les scores sont indicatifs : le juge est un petit modèle local, qui se note lui-même. Deux
runs dont le nombre de notes manquantes (<métrique>_missing) diffère se comparent mal.

ATTENTION : david voit tous les niveaux, donc results.csv et son artefact MLflow contiennent
des extraits rh et direction. Ils restent sur le Mac si MLFLOW_TRACKING_URI est local ; un
LLM_PROVIDER distant (openai, bedrock) reçoit, lui, tous les extraits.
"""

import math
import os
import sys
from pathlib import Path

# Avant tout import de ragas et mlflow (donc avant app.*, qui ne les importe pas) :
# aucune statistique d'usage ne doit quitter le Mac.
os.environ["RAGAS_DO_NOT_TRACK"] = "true"
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"

from app import config  # noqa: E402
from eval.calibrer_seuil import SANS_REPONSE  # noqa: E402

RESULTATS = Path(__file__).resolve().parent / "results.csv"
METRIQUES = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


def collect_samples(engine, items: list[dict], user):
    """Pose chaque question au RAG et construit le jeu de données Ragas."""
    from ragas import EvaluationDataset, SingleTurnSample

    echantillons = []
    for item in items:
        reponse = engine.ask(item["question"], user)
        echantillons.append(
            SingleTurnSample(
                user_input=item["question"],
                response=reponse.text,
                retrieved_contexts=list(reponse.contexts),
                reference=item["reference"],
            )
        )
    return EvaluationDataset(samples=echantillons)


def run_params() -> dict:
    """Réglages qui expliquent les scores (journalisés dans MLflow)."""
    modele = {
        "ollama": config.OLLAMA_MODEL,
        "bedrock": config.BEDROCK_MODEL_ID,
        "openai": config.OPENAI_MODEL,
    }
    fournisseur = config.LLM_PROVIDER.lower()
    return {
        "llm_provider": fournisseur,
        "llm_model": modele.get(fournisseur, "inconnu"),
        "judge_model": modele.get(fournisseur, "inconnu"),
        "embed_model": config.EMBED_MODEL,
        "chunk_size": config.CHUNK_SIZE,
        "chunk_overlap": config.CHUNK_OVERLAP,
        "top_k": config.TOP_K,
        "similarity_cutoff": config.SIMILARITY_CUTOFF,
        "vector_store": config.VECTOR_STORE.lower(),
        "eval_user": config.EVAL_USER,
    }


def evaluer(dataset):
    """Les 4 métriques, notées par le LLM du projet ; renvoie un DataFrame (une ligne/question)."""
    from langchain_core.embeddings import Embeddings
    from ragas import RunConfig, evaluate

    # Dépréciées, mais les seules acceptées par evaluate() en 0.4.4
    from ragas.metrics import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

    from app.models import get_chat_model, get_embed_model

    modele = get_embed_model()

    class _Embeddings(Embeddings):
        def embed_documents(self, texts):
            return modele.get_text_embedding_batch(texts)

        def embed_query(self, text):
            return modele.get_query_embedding(text)

    resultat = evaluate(
        dataset,
        # strictness=1 : à 3 (défaut), trois requêtes partiraient ensemble vers Ollama, et la
        # dernière attendrait les autres dans son propre délai (REQUEST_TIMEOUT).
        metrics=[
            Faithfulness(), AnswerRelevancy(strictness=1), ContextPrecision(), ContextRecall()
        ],
        llm=get_chat_model(),
        embeddings=_Embeddings(),
        # EVAL_TIMEOUT borne une métrique sur une question ; chaque requête au juge reste
        # bornée par REQUEST_TIMEOUT.
        run_config=RunConfig(timeout=config.EVAL_TIMEOUT, max_workers=1, max_retries=2),
    )
    return resultat.to_pandas()


def moyennes(df) -> tuple[dict[str, float], dict[str, int]]:
    """Scores et nombre de notes manquantes (échec du juge), sur les questions avec réponse."""
    avec = df[df["reference"] != SANS_REPONSE]
    sans = df[df["reference"] == SANS_REPONSE]
    scores, manquantes = {}, {}
    for nom in METRIQUES:
        # Sans extrait, Ragas donne context_precision = 0 sans appeler le juge : ce 0 est
        # une vraie faute ici, mais ne prouve pas que le juge fonctionne (voir main).
        moyenne = avec[nom].mean()  # ignore les notes manquantes
        manquantes[nom] = int(avec[nom].isna().sum())
        if not math.isnan(moyenne):
            scores[nom] = float(moyenne)
    if len(scores) == len(METRIQUES):
        scores["refus_corrects"] = float((sans["response"] == config.NOT_FOUND).mean())
        scores["refus_a_tort"] = float((avec["response"] == config.NOT_FOUND).mean())
    return scores, manquantes


def ouvrir_mlflow() -> None:
    """Ouvre le suivi MLflow avant le long calcul : une adresse invalide échoue tout de suite."""
    import mlflow

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT)


def journaliser(params: dict, scores: dict, manquantes: dict, csv: Path) -> str:
    """Un run MLflow : paramètres, métriques et CSV en artefact. Renvoie l'identifiant du run."""
    import mlflow

    ouvrir_mlflow()
    with mlflow.start_run() as run:
        mlflow.log_params(params)
        mlflow.log_metrics(scores)
        mlflow.log_metrics({f"{nom}_missing": n for nom, n in manquantes.items()})
        mlflow.log_artifact(str(csv))
    return run.info.run_id


def main() -> int:
    from app.access import UnknownUserError, get_user
    from app.rag import RagEngine
    from app.vector_stores import get_backend
    from eval import calibrer_seuil

    try:
        user = get_user(config.EVAL_USER)
    except UnknownUserError as erreur:
        print(f"EVAL_USER : {erreur}")
        return 1
    # Sans index, RagEngine indexerait tous les documents : une mesure ne modifie rien.
    if not get_backend().exists():
        print(f"Aucun index {config.COLLECTION_NAME!r} : lancez python main.py -u david --reindex.")
        return 1
    ouvrir_mlflow()
    dataset = collect_samples(RagEngine(), calibrer_seuil.lire_questions(), user)
    # Collection vide, ou utilisateur sans niveau : tous les scores vaudraient 0.
    if not any(e.retrieved_contexts for e in dataset.samples):
        print(
            f"L'index {config.COLLECTION_NAME!r} n'a donné d'extrait à aucune question : "
            f"réindexez, ou vérifiez les niveaux de {user.login}."
        )
        return 1
    df = evaluer(dataset)
    df.to_csv(RESULTATS, index=False)
    scores, manquantes = moyennes(df)
    for nom in METRIQUES:
        valeur = f"{scores[nom]:.3f}" if nom in scores else "aucune note"
        suite = f" ({manquantes[nom]} note(s) manquante(s))" if manquantes[nom] else ""
        print(f"{nom:18} {valeur}{suite}")
    # Avant MLflow : une panne de MLflow ne doit pas cacher des heures de calcul.
    if any(nom not in scores for nom in METRIQUES):
        print(f"Juge en échec : rien n'est journalisé. Détail dans {RESULTATS}")
        return 1
    print(f"{'refus_corrects':18} {scores['refus_corrects']:.3f}")
    print(f"{'refus_a_tort':18} {scores['refus_a_tort']:.3f}")
    run_id = journaliser(run_params(), scores, manquantes, RESULTATS)
    print(f"Run MLflow {run_id}, détail dans {RESULTATS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
