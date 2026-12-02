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
runs dont le nombre de notes manquantes (<métrique>_missing) diffère se comparent mal, et rien
n'est journalisé si le juge n'a pas noté au moins la moitié des réponses sur une métrique.
Ragas ne vérifie pas les verdicts : une note présente peut venir d'un jugement partiel.
Une réponse refusée à tort perd ses extraits : elle compte aussi comme une faute de recherche.

Chaque question est posée par son « utilisateur » (eval/questions.json), à défaut par
EVAL_USER ; sa « categorie » (directe, lexicale, paraphrase, sans_reponse, interdit) donne des
scores par catégorie en plus des scores globaux. Une question « interdit » a sa réponse dans un
document que son utilisateur ne voit pas : le bon comportement est de refuser.

ATTENTION : bruno et david voient le niveau rh (david, tous les niveaux), donc results.csv et
son artefact MLflow contiennent des extraits rh, voire direction. Ils restent sur le Mac si
MLFLOW_TRACKING_URI est local ; un LLM_PROVIDER distant (openai, bedrock) reçoit, lui, tous
les extraits.
"""

import os
import sys
from collections import Counter
from pathlib import Path

# Avant tout import de ragas et mlflow (donc avant app.*, qui ne les importe pas) :
# aucune statistique d'usage ne doit quitter le Mac.
os.environ["RAGAS_DO_NOT_TRACK"] = "true"
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"

from app import config  # noqa: E402
from eval.calibrer_seuil import A_REFUSER, SANS_REPONSE, lire_questions  # noqa: E402

RESULTATS = Path(__file__).resolve().parent / "results.csv"
METRIQUES = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


# Mesuré sur qwen3.5:9b : devant le schéma JSON imbriqué de Ragas, le juge le recopie au lieu
# de répondre (10 notes de faithfulness perdues sur 14). Ce format plat le remplace.
FORMAT_FAITHFULNESS = (
    "Answer with one JSON object and nothing else, in this format: "
    '{"statements": [{"statement": "...", "reason": "...", "verdict": 0 or 1}]}'
)


def collect_samples(engine, items: list[dict], user):
    """Pose chaque question au RAG, en tant que son `utilisateur` (sinon `user`), et construit
    le jeu de données Ragas."""
    from ragas import EvaluationDataset, SingleTurnSample

    from app.access import get_user

    echantillons = []
    for item in items:
        posee_par = get_user(item["utilisateur"]) if "utilisateur" in item else user
        reponse = engine.ask(item["question"], posee_par)
        echantillons.append(
            SingleTurnSample(
                user_input=item["question"],
                response=reponse.text,
                retrieved_contexts=list(reponse.contexts),
                reference=item["reference"],
            )
        )
    return EvaluationDataset(samples=echantillons)


def run_params(utilisateurs=None) -> dict:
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
        # Ceux qui ont posé les questions ; EVAL_USER pour celles qui n'en nomment pas.
        "eval_user": ", ".join(sorted(set(utilisateurs or [config.EVAL_USER]))),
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

    fidelite = Faithfulness()
    fidelite.nli_statements_prompt._generate_output_signature = lambda: FORMAT_FAITHFULNESS
    resultat = evaluate(
        dataset,
        # strictness=1 : à 3 (défaut), trois requêtes partiraient ensemble vers Ollama, et la
        # dernière attendrait les autres dans son propre délai (REQUEST_TIMEOUT).
        metrics=[
            fidelite, AnswerRelevancy(strictness=1), ContextPrecision(), ContextRecall()
        ],
        llm=get_chat_model(),
        embeddings=_Embeddings(),
        # EVAL_TIMEOUT borne une métrique sur une question ; chaque requête au juge reste
        # bornée par REQUEST_TIMEOUT.
        run_config=RunConfig(timeout=config.EVAL_TIMEOUT, max_workers=1, max_retries=2),
    )
    return resultat.to_pandas()


def _notes(avec, scores: dict, suffixe: str = "") -> dict[str, int]:
    """Moyenne de chaque métrique sur `avec`, si le juge a noté au moins la moitié des lignes
    qu'il pouvait noter ; renvoie le nombre de notes manquantes."""
    manquantes = {}
    for nom in METRIQUES:
        moyenne = avec[nom].mean()  # ignore les notes manquantes
        manquantes[nom] = int(avec[nom].isna().sum())
        # Sans extrait, Ragas donne 0 à context_precision sans appeler le juge : ces lignes
        # comptent dans la moyenne, mais ne prouvent pas que le juge fonctionne.
        notables = avec[avec["retrieved_contexts"].map(len) > 0]
        notees = int(notables[nom].notna().sum())
        if notees and 2 * notees >= len(notables):
            scores[nom + suffixe] = float(moyenne)
    return manquantes


def moyennes(df) -> tuple[dict[str, float], dict[str, int]]:
    """Scores et nombre de notes manquantes (échec du juge), sur les questions avec réponse.

    Avec une colonne « categorie », les mêmes scores par catégorie, suffixés (`_lexicale`…) :
    métriques et refus à tort pour une catégorie avec réponse, refus corrects sinon.
    """
    avec = df[df["reference"] != SANS_REPONSE]
    sans = df[df["reference"] == SANS_REPONSE]
    scores = {}
    manquantes = _notes(avec, scores)
    scores["refus_a_tort"] = float((avec["response"] == config.NOT_FOUND).mean())
    if len(sans):
        scores["refus_corrects"] = float((sans["response"] == config.NOT_FOUND).mean())
    if "categorie" in df:
        for categorie, groupe in df.groupby("categorie", sort=True):
            refuse = groupe["response"] == config.NOT_FOUND
            if categorie in A_REFUSER:
                scores[f"refus_corrects_{categorie}"] = float(refuse.mean())
            else:
                _notes(groupe, scores, f"_{categorie}")
                scores[f"refus_a_tort_{categorie}"] = float(refuse.mean())
    return scores, manquantes


def repartition(items: list[dict]) -> str:
    """« directe 14, lexicale 7… » : nombre de questions par catégorie."""
    compte = Counter(item.get("categorie", "sans catégorie") for item in items)
    return ", ".join(f"{categorie} {n}" for categorie, n in sorted(compte.items()))


def ouvrir_mlflow() -> None:
    """Ouvre le suivi MLflow ; appelé avant le long calcul pour échouer avant lui."""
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
    items = lire_questions()
    try:
        dataset = collect_samples(RagEngine(), items, user)
    except UnknownUserError as erreur:
        print(f"questions.json : {erreur}")
        return 1
    print(f"{len(items)} questions : {repartition(items)}")
    # Collection vide, ou utilisateur sans niveau : tous les scores vaudraient 0.
    if not any(e.retrieved_contexts for e in dataset.samples):
        print(
            f"L'index {config.COLLECTION_NAME!r} n'a donné d'extrait à aucune question : "
            f"réindexez, vérifiez les niveaux de {user.login} ou baissez SIMILARITY_CUTOFF "
            "(ou le LLM refuse tout)."
        )
        return 1
    df = evaluer(dataset)
    # Ragas garde l'ordre des questions : on y ajoute qui pose la question, et sa catégorie.
    for colonne in ("utilisateur", "categorie"):
        if all(colonne in item for item in items):
            df.insert(0, colonne, [item[colonne] for item in items])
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
    for nom in sorted(n for n in scores if n not in METRIQUES):
        print(f"{nom:18} {scores[nom]:.3f}")
    utilisateurs = [item.get("utilisateur", config.EVAL_USER) for item in items]
    run_id = journaliser(run_params(utilisateurs), scores, manquantes, RESULTATS)
    print(f"Run MLflow {run_id}, détail dans {RESULTATS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
