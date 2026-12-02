"""Mesures d'un modèle : embeddings, vitesse, qualité RAG et appels d'outils."""

import signal
import time
from contextlib import contextmanager
from pathlib import Path
from statistics import mean

from langchain_core.tools import tool

from app import config
from app.access import get_user
from app.ingest import build_index
from app.loaders import LOADERS, SOURCE_HELPDESK
from app.models import get_chat_model, get_embed_model, get_reranker
from app.vector_stores import QdrantBackend
from bench import scores

PROMPT_VITESSE = (
    "Explique en français, en une dizaine de phrases, ce qu'est un assistant RAG "
    "(recherche documentaire puis génération de réponse)."
)
TOKENS_VITESSE = 200
K_MAX = 3  # on garde les 3 premiers extraits : hit@1, hit@3 et MRR
# Utilisateur qui voit tous les niveaux : le banc mesure les modèles, pas les droits.
UTILISATEUR = "david"


class DelaiDepasse(BaseException):
    """Délai par modèle dépassé. BaseException : aucun `except Exception` ne doit l'avaler."""


@contextmanager
def delai(secondes: float):
    """Lève DelaiDepasse après `secondes`, même pendant une requête bloquante (SIGALRM)."""

    def sonner(signum, frame):
        raise DelaiDepasse(f"délai de {secondes:.0f} s dépassé")

    if secondes <= 0:  # 0 désarmerait la minuterie : aucun délai du tout
        raise ValueError("BENCH_TIMEOUT doit être supérieur à 0")
    ancien = signal.signal(signal.SIGALRM, sonner)
    try:
        signal.setitimer(signal.ITIMER_REAL, secondes)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, ancien)


def garder_questions(questions: list[dict], dossier) -> tuple[list[dict], list[dict]]:
    """Sépare les questions utilisables de celles dont le fichier manque ou n'est pas lisible.

    Avec eval/questions.json, écarte aussi les questions de droits (catégorie « interdit » :
    le banc pose tout en tant que david) et celles du helpdesk (le banc ne l'indexe pas).
    """
    presents = {p.name: p for p in Path(dossier).rglob("*") if p.is_file()}
    gardees, ignorees = [], []
    for question in questions:
        source = question["source"]
        if question.get("categorie") == "interdit":
            raison = f"question de droits : le banc pose tout en tant que {UTILISATEUR}"
            ignorees.append({"question": question["question"], "raison": raison})
        elif source == SOURCE_HELPDESK:
            raison = "base helpdesk : le banc n'indexe que les documents"
            ignorees.append({"question": question["question"], "raison": raison})
        elif source is None:
            gardees.append(question)
        elif source not in presents:
            ignorees.append({"question": question["question"], "raison": f"{source} absent"})
        elif presents[source].suffix.lower() not in LOADERS:
            raison = f"{source} : format pas encore lu par l'application"
            ignorees.append({"question": question["question"], "raison": raison})
        else:
            gardees.append(question)
    return gardees, ignorees


def index_en_memoire(embed_model):
    """Backend Qdrant en mémoire et index de DOCUMENTS_DIR (pas besoin de Docker).

    Jamais la base helpdesk : les scores ne doivent pas dépendre du DATABASE_URL du .env.
    """
    from qdrant_client import QdrantClient

    backend = QdrantBackend(client=QdrantClient(":memory:"), collection_name="bench")
    ancienne_url, config.DATABASE_URL = config.DATABASE_URL, ""
    try:
        index = build_index(reindex=True, backend=backend, embed_model=embed_model)
    finally:
        config.DATABASE_URL = ancienne_url
    if index is None:
        raise RuntimeError(f"aucun document lisible dans {config.DOCUMENTS_DIR}")
    return index, backend


def mesurer_embedding(tag: str, questions: list[dict], embed_model=None) -> dict:
    config.EMBED_MODEL = tag
    embed_model = embed_model or get_embed_model()
    embed_model.get_query_embedding("chauffe")  # chargement hors du temps d'indexation
    depart = time.perf_counter()
    index, _ = index_en_memoire(embed_model)
    indexation = time.perf_counter() - depart

    from app.rag import options_recherche

    # Même recherche que l'application (RECHERCHE, RERANKER), mais sans seuil : on mesure le
    # classement. En hybride, le seuil s'applique aux résultats denses avant la fusion.
    seuil, config.SIMILARITY_CUTOFF = config.SIMILARITY_CUTOFF, 0.0
    try:
        chercheur = index.as_retriever(**options_recherche(K_MAX))
        reranker = get_reranker(K_MAX)
        rangs, durees, details = [], [], []
        for question in (q for q in questions if q["source"] is not None):
            depart = time.perf_counter()
            noeuds = chercheur.retrieve(question["question"])
            if reranker is not None:
                noeuds = reranker.postprocess_nodes(noeuds, query_str=question["question"])
            durees.append(time.perf_counter() - depart)
            chunks = [(n.node.get_content(), n.node.metadata) for n in noeuds][:K_MAX]
            rangs.append(scores.rang_attendu(chunks, question["source"], question["section"]))
            details.append({"question": question["question"], "rang": rangs[-1]})
    finally:
        config.SIMILARITY_CUTOFF = seuil
    if not rangs:
        raise RuntimeError("aucune question avec une source attendue")
    return {
        "hit@1": scores.hit_a(rangs, 1),
        "hit@3": scores.hit_a(rangs, 3),
        "mrr": scores.mrr(rangs),
        "indexation_s": indexation,
        "requete_s": mean(durees),
        "details_recherche": details,
    }


def mesurer_vitesse(client, tag: str, essais: int) -> dict:
    """Chargement à froid, tokens par seconde et mémoire occupée."""
    client.decharger(tag)
    froid = client.generer(tag, "Bonjour", 1)
    reponses = [client.generer(tag, PROMPT_VITESSE, TOKENS_VITESSE) for _ in range(essais)]
    tokens = sum(r.get("eval_count", 0) for r in reponses)
    duree = sum(r.get("eval_duration", 0) for r in reponses)
    return {
        "chargement_s": froid.get("load_duration", 0) / 1e9,
        "tokens_s": tokens / (duree / 1e9) if duree else None,
        "memoire_octets": client.memoire_octets(tag),
    }


def mesurer_rag(tag: str, embed_tag: str, questions: list[dict], poser=None) -> dict:
    """Qualité RAG. `poser(question)` renvoie le texte de la réponse (les tests le simulent)."""
    if poser is None:
        poser = _poser_avec_rag(tag, embed_tag)
    notes_reponse, notes_vide, durees, details = [], [], [], []
    for question in questions:
        depart = time.perf_counter()
        texte = poser(question["question"])
        durees.append(time.perf_counter() - depart)
        note = scores.score_reponse(question, texte)
        (notes_vide if question["source"] is None else notes_reponse).append(note)
        details.append({"question": question["question"], "note": note, "reponse": texte})
    return {
        "rag": mean(notes_reponse) if notes_reponse else None,
        "sans_reponse": mean(notes_vide) if notes_vide else None,
        "reponse_s": mean(durees),
        "details_rag": details,
    }


def _poser_avec_rag(tag: str, embed_tag: str):
    from app import rag

    config.OLLAMA_MODEL, config.EMBED_MODEL = tag, embed_tag
    # Seuil neutralisé : on mesure le LLM, pas le calibrage du seuil. Sinon une question
    # sans réponse n'atteindrait jamais le modèle (NOT_FOUND écrit par le code).
    config.SIMILARITY_CUTOFF = 0.0
    _, backend = index_en_memoire(get_embed_model())
    moteur = rag.RagEngine(backend=backend)
    utilisateur = get_user(UTILISATEUR)
    return lambda question: moteur.ask(question, utilisateur).text


@tool
def calculer(expression: str) -> str:
    """Calcule une expression arithmétique, par exemple « 12 * 3.5 »."""
    return str(scores.calculer_expression(expression))


@tool
def rechercher_clients(ville: str) -> str:
    """Recherche les clients de l'entreprise situés dans une ville donnée."""
    return f"Aucun client de test à {ville}."


DEMANDES_OUTILS = [
    {"demande": "Combien font 137 multiplié par 24 ?",
     "outil": "calculer", "argument": "expression", "resultat": 3288},
    {"demande": "Calcule le total de 1250 plus 399.",
     "outil": "calculer", "argument": "expression", "resultat": 1649},
    {"demande": "Combien font 980 divisé par 7 ?",
     "outil": "calculer", "argument": "expression", "resultat": 140},
    {"demande": "Calcule (18 + 24) multiplié par 3.",
     "outil": "calculer", "argument": "expression", "resultat": 126},
    {"demande": "Trois licences à 49,90 euros chacune : quel est le total ?",
     "outil": "calculer", "argument": "expression", "resultat": 149.7},
    {"demande": "Liste les clients situés à Lyon.",
     "outil": "rechercher_clients", "argument": "ville", "texte": "lyon"},
    {"demande": "Quels clients avons-nous à Marseille ?",
     "outil": "rechercher_clients", "argument": "ville", "texte": "marseille"},
    {"demande": "Je passe deux jours dans la capitale des Gaules : qui y sont nos clients ?",
     "outil": "rechercher_clients", "argument": "ville", "texte": "lyon"},
    # Ces demandes ne doivent appeler aucun outil.
    {"demande": "Bonjour, comment vas-tu ?", "outil": None},
    {"demande": "Quelle est la capitale de l'Italie ?", "outil": None},
    {"demande": "Explique en une phrase ce qu'est un client fidèle.", "outil": None},
    {"demande": "Que visiter à Marseille pendant un week-end ?", "outil": None},
]


def mesurer_outils(tag: str, modele=None) -> dict:
    config.OLLAMA_MODEL = tag
    modele = (modele or get_chat_model()).bind_tools([calculer, rechercher_clients])
    bons, details = 0, []
    for demande in DEMANDES_OUTILS:
        reponse = modele.invoke(demande["demande"])
        bon = scores.outil_correct(reponse.tool_calls, demande)
        bons += bon
        appels = [{"name": a.get("name"), "args": a.get("args")} for a in reponse.tool_calls]
        details.append({"demande": demande["demande"], "bon": bon, "appels": appels})
    return {"outils": bons / len(DEMANDES_OUTILS), "details_outils": details}
