"""Évaluation du RAG avec Ragas et MLflow : python -m eval.run_eval

Pose les questions de référence au RAG, puis fait noter les réponses par le LLM du projet
(le juge, local par défaut) sur 4 métriques : faithfulness et answer_relevancy (génération),
context_precision et context_recall (recherche). Résultats dans eval/results.csv et MLflow.

Lit l'index existant sans jamais le recréer : après un changement de CHUNK_SIZE, réindexer
d'abord (python main.py -u david --reindex), sinon MLflow noterait un réglage qui n'est pas
celui de l'index. Avec un petit juge local, les scores sont indicatifs.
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
        "vector_store": config.VECTOR_STORE,
        "eval_user": config.EVAL_USER,
    }


def evaluer(dataset):
    """Les 4 métriques, notées par le LLM du projet ; renvoie un DataFrame (une ligne/question)."""
    from langchain_core.embeddings import Embeddings
    from ragas import RunConfig, evaluate
    from ragas.metrics import (  # dépréciées, mais les seules acceptées par evaluate() en 0.4.4
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

    from app.models import get_chat_model, get_embed_model

    modele = get_embed_model()

    class _Embeddings(Embeddings):
        def embed_documents(self, texts):
            return modele.get_text_embedding_batch(texts)

        def embed_query(self, text):
            return modele.get_query_embedding(text)

    resultat = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=get_chat_model(),
        embeddings=_Embeddings(),
        # Un seul worker : Ollama traite les requêtes une par une, les autres expireraient.
        run_config=RunConfig(timeout=config.EVAL_TIMEOUT, max_workers=1, max_retries=2),
    )
    return resultat.to_pandas()


def moyennes(df) -> tuple[dict[str, float], dict[str, int]]:
    """Moyenne de chaque métrique et nombre de notes manquantes (échec du juge)."""
    scores, manquantes = {}, {}
    for nom in METRIQUES:
        moyenne = df[nom].mean()  # ignore les notes manquantes
        manquantes[nom] = int(df[nom].isna().sum())
        if not math.isnan(moyenne):
            scores[nom] = float(moyenne)
    return scores, manquantes


def journaliser(params: dict, scores: dict, manquantes: dict, csv: Path) -> str:
    """Un run MLflow : paramètres, métriques et CSV en artefact. Renvoie l'identifiant du run."""
    import mlflow

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT)
    with mlflow.start_run() as run:
        mlflow.log_params(params)
        mlflow.log_metrics(scores)
        mlflow.log_metrics({f"{nom}_missing": n for nom, n in manquantes.items()})
        mlflow.log_artifact(str(csv))
    return run.info.run_id


def main() -> int:
    from app.access import get_user
    from app.rag import RagEngine
    from app.vector_stores import get_backend
    from eval.calibrer_seuil import lire_questions

    # Sans index, RagEngine indexerait tous les documents : une mesure ne modifie rien.
    if not get_backend().exists():
        print(f"Aucun index {config.COLLECTION_NAME!r} : lancez python main.py -u david --reindex.")
        return 1
    dataset = collect_samples(RagEngine(), lire_questions(), get_user(config.EVAL_USER))
    df = evaluer(dataset)
    df.to_csv(RESULTATS, index=False)
    scores, manquantes = moyennes(df)
    run_id = journaliser(run_params(), scores, manquantes, RESULTATS)
    for nom in METRIQUES:
        valeur = f"{scores[nom]:.3f}" if nom in scores else "aucune note"
        suite = f" ({manquantes[nom]} note(s) manquante(s))" if manquantes[nom] else ""
        print(f"{nom:18} {valeur}{suite}")
    print(f"Run MLflow {run_id}, détail dans {RESULTATS}")
    return 0 if scores else 1


if __name__ == "__main__":
    sys.exit(main())
