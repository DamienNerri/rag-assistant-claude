"""Écarts de classement vectoriel / hybride / hybride + reranker, question par question.

Même index en mémoire et mêmes questions que le banc (seuil à 0, sans helpdesk, sans filtre de
droits). Pour chaque question avec une source attendue :

- rang du bon chunk dans la liste dense seule, la liste creuse (BM25) seule, la fusion RRF
  (hybride, 3 + 3 candidats comme le banc) et hybride + reranker (RERANK_CANDIDATS, puis le
  reranker en garde 3) ;
- quand le hit@1 est perdu : le chunk classé premier à sa place, les termes BM25 que chacun
  partage avec la question, leurs scores dense et creux, et leur score de fusion ;
- la latence de la recherche hybride avec et sans reranker (p50, p95), mesurée.

Rien ne sort du Mac (Ollama local, traçage coupé). Usage :

    python -m bench.ecarts
    python -m bench.ecarts --llm qwen3.5:9b --embed embeddinggemma --sans-reranker
"""

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

from app import config, creux
from bench import mesures, run, scores

RACINE = Path(__file__).resolve().parent
K = mesures.K_MAX  # 3, comme le banc
ALPHAS = (0.5, 0.7, 0.9, 0.95, 0.99, 1.0)  # poids de la liste dense (1 : dense seule)


def percentile(valeurs: list[float], p: float) -> float | None:
    """Percentile par rang le plus proche (p entre 0 et 100) ; None si la liste est vide."""
    if not valeurs:
        return None
    ordonnees = sorted(valeurs)
    rang = max(1, math.ceil(p / 100 * len(ordonnees)))
    return ordonnees[rang - 1]


def termes_partages(question: str, texte: str) -> list[str]:
    """Termes BM25 (app/creux.py) communs à la question et au chunk, triés."""
    return sorted(set(creux.termes(question)) & set(creux.termes(texte)))


def etiquette(texte: str, meta: dict) -> str:
    """« fichier › titre » d'un chunk, pour le tableau."""
    titres = sorted(scores.titres(texte, meta))
    if "page" in meta and not titres:
        titres = [f"p. {meta['page']}"]
    return f"{meta.get('source', '?')} › {titres[0] if titres else '?'}"


def est_bon(chunk: dict, question: dict) -> bool:
    return scores.rang_attendu([(chunk["texte"], chunk["meta"])], question["source"],
                               question["section"]) == 1


def rang(chunks: list[dict], question: dict) -> int | None:
    """Rang (à partir de 1) du bon chunk, ou None s'il est absent."""
    return scores.rang_attendu([(c["texte"], c["meta"]) for c in chunks], question["source"],
                               question["section"])


def score_rrf(cle: str, dense: list[dict], creuse: list[dict], alpha: float = 0.5) -> float:
    """Score de fusion d'un chunk, comme creux.fusion_rrf (même k, même poids)."""
    total = 0.0
    for poids, liste in ((alpha, dense), (1 - alpha, creuse)):
        for position, chunk in enumerate(liste, start=1):
            if chunk["id"] == cle:
                total += poids / (creux.RRF_K + position)
    return total


def fusion(dense: list[dict], creuse: list[dict], alpha: float, top_k: int = K) -> list[dict]:
    """Rejoue creux.fusion_rrf sur deux listes déjà récupérées (seuil à 0, comme le banc)."""
    chunks = {c["id"]: c for c in [*dense, *creuse]}
    ordre = sorted(chunks, key=lambda i: (-score_rrf(i, dense, creuse, alpha), i))
    return [chunks[i] for i in ordre[:top_k]]


def cause(question: dict, dense: list[dict], creuse: list[dict], premier: dict) -> str:
    """Explication, tirée des listes, d'un hit@1 perdu en hybride (vectoriel juste)."""
    rang_dense, rang_creux = rang(dense[:K], question), rang(creuse[:K], question)
    pos_dense = next((i for i, c in enumerate(dense[:K], 1) if c["id"] == premier["id"]), None)
    pos_creux = next((i for i, c in enumerate(creuse[:K], 1) if c["id"] == premier["id"]), None)
    if rang_creux is None and pos_dense and pos_creux:
        return (f"bon chunk absent du top {K} BM25 ; l'intrus est dans les deux listes "
                f"(dense {pos_dense}, BM25 {pos_creux}) : la fusion favorise ce qui est "
                "présent deux fois")
    if rang_creux is None:
        egalite = score_rrf(premier["id"], dense[:K], creuse[:K]) == score_rrf(
            next((c["id"] for c in dense[:K] if est_bon(c, question)), ""), dense[:K], creuse[:K]
        )
        return (f"bon chunk absent du top {K} BM25 ; l'intrus (dense {pos_dense or '–'}, "
                f"BM25 {pos_creux or '–'}) passe devant"
                + (" : scores RRF égaux, départagés par l'identifiant" if egalite else ""))
    if pos_dense and pos_creux:
        return (f"bon chunk dense {rang_dense}, BM25 {rang_creux} ; l'intrus dense {pos_dense}, "
                f"BM25 {pos_creux} : mieux placé en moyenne")
    return f"bon chunk dense {rang_dense}, BM25 {rang_creux} ; intrus devant à la fusion"


def _score(chunk: dict | None, liste: list[dict], champ: str) -> float | None:
    """Score du chunk dans une liste (dense ou creuse), None s'il n'y est pas."""
    if chunk is None:
        return None
    return next((c.get(champ) for c in liste if c["id"] == chunk["id"]), None)


def analyser(question: dict, dense: list[dict], creuse: list[dict], hybride: list[dict],
             rerank: list[dict] | None) -> dict:
    """Une ligne du tableau : rangs dans chaque mode et, si le hit@1 hybride est perdu
    alors que le vectoriel l'avait, le détail de l'intrus."""
    ligne = {
        "question": question["question"],
        "categorie": question.get("categorie", ""),
        "attendu": f"{question['source']} › {question['section']}",
        "rang_vectoriel": rang(dense[:K], question),
        "rang_creux": rang(creuse[:K], question),
        "rang_hybride": rang(hybride[:K], question),
        "rang_rerank": None if rerank is None else rang(rerank[:K], question),
    }
    if ligne["rang_vectoriel"] == 1 and ligne["rang_hybride"] != 1 and hybride:
        premier = hybride[0]
        bon = next((c for c in [*dense, *creuse] if est_bon(c, question)), None)
        ligne["perte"] = {
            "intrus": etiquette(premier["texte"], premier["meta"]),
            "termes_intrus": termes_partages(question["question"], premier["texte"]),
            "termes_bon": termes_partages(question["question"], bon["texte"]) if bon else [],
            "dense_intrus": _score(premier, dense, "dense"),
            "dense_bon": _score(bon, dense, "dense"),
            "creux_intrus": _score(premier, creuse, "creux"),
            "creux_bon": _score(bon, creuse, "creux"),
            "rrf_intrus": score_rrf(premier["id"], dense[:K], creuse[:K]),
            "rrf_bon": score_rrf(bon["id"], dense[:K], creuse[:K]) if bon else 0.0,
            "cause": cause(question, dense, creuse, premier),
        }
    return ligne


def sensibilite_alpha(lignes_brutes: list[tuple[dict, list, list]]) -> dict[str, float]:
    """hit@1 de la fusion selon le poids de la liste dense (0,5 : réglage actuel)."""
    resultats = {}
    for alpha in ALPHAS:
        rangs = [rang(fusion(d[:K], c[:K], alpha), q) for q, d, c in lignes_brutes]
        resultats[f"{alpha:g}"] = scores.hit_a(rangs, 1)
    return resultats


def _fmt(valeur, chiffres: int = 3) -> str:
    if valeur is None:
        return "–"
    return f"{valeur:.{chiffres}f}" if isinstance(valeur, float) else str(valeur)


def tableau(lignes: list[dict]) -> str:
    """Tableau Markdown question par question, puis le détail de chaque perte."""
    entete = (
        "| # | Catégorie | Question | Vectoriel | BM25 seul | Hybride | Hybride + reranker |\n"
        "| --- | --- | --- | --- | --- | --- | --- |"
    )
    corps = [
        f"| {i} | {ligne['categorie']} | {ligne['question']} | "
        f"{_fmt(ligne['rang_vectoriel'])} | "
        f"{_fmt(ligne['rang_creux'])} | {_fmt(ligne['rang_hybride'])} | "
        f"{_fmt(ligne['rang_rerank'])} |"
        for i, ligne in enumerate(lignes, start=1)
    ]
    pertes = []
    for i, ligne in enumerate(lignes, start=1):
        p = ligne.get("perte")
        if not p:
            continue
        pertes.append(
            f"- **#{i}** « {ligne['question']} » — attendu `{ligne['attendu']}`, "
            f"premier en hybride `{p['intrus']}`.\n"
            f"  - Termes BM25 partagés : intrus {', '.join(p['termes_intrus']) or 'aucun'} ; "
            f"bon chunk {', '.join(p['termes_bon']) or 'aucun'}.\n"
            f"  - Cosinus : intrus {_fmt(p['dense_intrus'])}, bon {_fmt(p['dense_bon'])} ; "
            f"score BM25 : intrus {_fmt(p['creux_intrus'], 2)}, bon {_fmt(p['creux_bon'], 2)} ; "
            f"RRF : intrus {_fmt(p['rrf_intrus'], 4)}, bon {_fmt(p['rrf_bon'], 4)}.\n"
            f"  - Cause : {p['cause']}."
        )
    texte = entete + "\n" + "\n".join(corps)
    if pertes:
        texte += "\n\nPertes du hit@1 en hybride (vectoriel juste) :\n\n" + "\n".join(pertes)
    return texte


def _chunks(noeuds, champ: str | None = None) -> list[dict]:
    resultat = []
    for n in noeuds:
        chunk = {"id": n.node.node_id, "texte": n.node.get_content(), "meta": n.node.metadata}
        if champ:
            chunk[champ] = n.score
        resultat.append(chunk)
    return resultat


def diagnostiquer(questions: list[dict], chercher, reranker=None) -> dict:
    """`chercher(mode, question, top_k)` renvoie des NodeWithScore pour mode « dense »,
    « creux » ou « hybride » ; `reranker` a postprocess_nodes (ou None). Les tests simulent
    les deux."""
    lignes, brutes, sans, avec, reranker_s = [], [], [], [], []
    candidats = max(config.RERANK_CANDIDATS, K)
    avec_source = [q for q in questions if q["source"] is not None]
    if reranker is not None and avec_source:  # chauffe : chargement du LLM hors mesure
        texte = avec_source[0]["question"]
        reranker.postprocess_nodes(chercher("hybride", texte, candidats), query_str=texte)
    ecarts_fusion = 0  # questions où la fusion rejouée diffère de celle de Qdrant
    for question in avec_source:
        texte = question["question"]
        # Listes de 10 pour l'affichage ; la fusion du banc n'en prend que 3 de chaque.
        dense = _chunks(chercher("dense", texte, candidats), "dense")
        creuse = _chunks(chercher("creux", texte, candidats), "creux")

        depart = time.perf_counter()
        hybride = _chunks(chercher("hybride", texte, K))
        sans.append(time.perf_counter() - depart)
        rejouee = fusion(dense[:K], creuse[:K], 0.5)
        ecarts_fusion += [c["id"] for c in rejouee] != [c["id"] for c in hybride]

        rerank = None
        if reranker is not None:
            depart = time.perf_counter()
            noeuds = chercher("hybride", texte, candidats)
            milieu = time.perf_counter()
            noeuds = reranker.postprocess_nodes(noeuds, query_str=texte)
            fin = time.perf_counter()
            avec.append(fin - depart)
            reranker_s.append(fin - milieu)
            rerank = _chunks(noeuds)
        lignes.append(analyser(question, dense, creuse, hybride, rerank))
        brutes.append((question, dense, creuse))

    def resume(cle):
        rangs = [ligne[cle] for ligne in lignes]
        return {"hit@1": scores.hit_a(rangs, 1), "hit@3": scores.hit_a(rangs, 3),
                "mrr": scores.mrr(rangs)}

    latence = {
        "hybride_p50_s": percentile(sans, 50), "hybride_p95_s": percentile(sans, 95),
        "rerank_p50_s": percentile(avec, 50), "rerank_p95_s": percentile(avec, 95),
        "reranker_seul_p50_s": percentile(reranker_s, 50),
        "reranker_seul_p95_s": percentile(reranker_s, 95),
    }
    return {
        "lignes": lignes,
        "resume": {"vectoriel": resume("rang_vectoriel"), "bm25_seul": resume("rang_creux"),
                   "hybride": resume("rang_hybride"),
                   **({"hybride_rerank": resume("rang_rerank")} if reranker is not None else {})},
        "alpha": sensibilite_alpha(brutes),
        "latence": latence,
        "candidats_reranker": candidats if reranker is not None else None,
        "fusion_rejouee_differente": ecarts_fusion,
    }


def arguments(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--llm", default=None, help="LLM du reranker (défaut : OLLAMA_MODEL)")
    parser.add_argument("--embed", default=None, help="embedding (défaut : EMBED_MODEL)")
    parser.add_argument("--questions", type=Path, default=RACINE.parent / "eval/questions.json")
    parser.add_argument("--sans-reranker", action="store_true", help="ne mesure pas le reranker")
    return parser.parse_args(argv)


def _chercheur(index):
    from llama_index.core.vector_stores.types import VectorStoreQueryMode

    modes = {
        "dense": {},
        "creux": {"vector_store_query_mode": VectorStoreQueryMode.SPARSE},
        "hybride": {"vector_store_query_mode": VectorStoreQueryMode.HYBRID},
    }

    def chercher(mode, texte, top_k):
        options = {"similarity_top_k": top_k, "sparse_top_k": top_k, "hybrid_top_k": top_k}
        return index.as_retriever(**options, **modes[mode]).retrieve(texte)

    return chercher


def main(argv=None) -> int:
    args = arguments(argv)
    run.isoler()
    config.OLLAMA_HOST = run.base_locale(config.OLLAMA_HOST)
    config.OLLAMA_MODEL = args.llm or config.OLLAMA_MODEL
    config.EMBED_MODEL = args.embed or config.EMBED_MODEL
    config.RECHERCHE, config.SIMILARITY_CUTOFF = "hybride", 0.0
    config.RERANKER = "" if args.sans_reranker else "llm"

    from app.models import get_embed_model, get_reranker

    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    questions, ignorees = mesures.garder_questions(questions, config.DOCUMENTS_DIR)
    index, backend = mesures.index_en_memoire(get_embed_model())
    nb_chunks = backend.client.count(backend.collection_name).count
    reranker = None if args.sans_reranker else get_reranker(K)
    resultats = diagnostiquer(questions, _chercheur(index), reranker)
    resultats |= {
        "date": f"{datetime.now():%Y-%m-%d}",
        "horodatage": datetime.now().isoformat(timespec="seconds"),
        "llm": config.OLLAMA_MODEL, "embed": config.EMBED_MODEL, "nb_chunks": nb_chunks,
        "questions": run.nom_questions(args.questions), "questions_ignorees": len(ignorees),
    }
    sortie = RACINE / "results" / f"{resultats['date']}-ecarts-hybride.json"
    numero = 2
    while sortie.exists():  # jamais écraser un passage précédent
        sortie = RACINE / "results" / f"{resultats['date']}-ecarts-hybride-{numero}.json"
        numero += 1
    sortie.write_text(json.dumps(resultats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(tableau(resultats["lignes"]))
    print("\nRésumé :", json.dumps(resultats["resume"], ensure_ascii=False))
    print("hit@1 selon alpha :", resultats["alpha"])
    print("Fusion rejouée différente de Qdrant :", resultats["fusion_rejouee_differente"])
    print("Latence :", {k: _fmt(v) for k, v in resultats["latence"].items()})
    print(f"{nb_chunks} chunks indexés. Écrit : {sortie.relative_to(RACINE.parent)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
