"""Banc d'essai des modèles locaux : python -m bench.run [--rapide] [--pull] …"""

import argparse
import json
import os
import shlex
import sys
import tomllib
from datetime import datetime
from pathlib import Path

import httpx

from app import config
from bench import mesures, rapport
from bench.client import OllamaClient, OllamaError, base_locale, est_cloud
from bench.materiel import GO, lire_materiel, raison_trop_gros

RACINE = Path(__file__).resolve().parent
RESULTATS = RACINE / "results"
JOURNAL = RACINE.parent / "docs" / "journal"
# --rapide : une seule mesure de vitesse et les premières questions seulement.
ESSAIS, ESSAIS_RAPIDE = 3, 1
QUESTIONS_RAPIDE = 4


def arguments(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m bench.run", description="Mesure les modèles Ollama sur ce Mac."
    )
    p.add_argument("--rapide", action="store_true", help="moins d'essais et de questions")
    p.add_argument("--llm", metavar="TAG", action="append", help="seulement ce LLM (répétable)")
    p.add_argument(
        "--embed", metavar="TAG", action="append", help="seulement cet embedding (répétable)"
    )
    p.add_argument("--pull", action="store_true", help="télécharger les modèles manquants")
    p.add_argument(
        "--nettoyer", action="store_true", help="proposer de supprimer les modèles non retenus"
    )
    p.add_argument(
        "--questions", metavar="CHEMIN", type=Path, default=RACINE / "questions.json",
        help="fichier de questions (défaut : bench/questions.json ; eval/questions.json marche "
             "aussi)",
    )
    p.add_argument(
        "--recherche", choices=("vectoriel", "hybride"),
        help="mode de recherche (défaut : RECHERCHE du .env)",
    )
    p.add_argument(
        "--reranker", metavar="NOM", help="reranker : llm, ou un cross-encoder (défaut : RERANKER)"
    )
    return p.parse_args(argv)


def isoler() -> None:
    """Rien ne sort du Mac : fournisseur local, pas de proxy, pas de traçage LangSmith."""
    config.LLM_PROVIDER = "ollama"
    for nom in ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2",
                "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2"):
        os.environ[nom] = "false"
    for nom in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        os.environ.pop(nom, None)
        os.environ.pop(nom.lower(), None)
    for nom in ("NO_PROXY", "no_proxy"):
        os.environ[nom] = "localhost,127.0.0.1,::1"


def nom_complet(tag: str) -> str:
    """Ollama ajoute « :latest » à un tag sans version."""
    return tag if ":" in tag else f"{tag}:latest"


def choisir(genre: str, candidats: list[dict], installes: dict, demandes) -> list[dict]:
    """Candidats à mesurer : ceux du fichier, ou ceux demandés en ligne de commande."""
    connus = {c["tag"]: c for c in candidats}
    entrees = [connus.get(t, {"tag": t, "taille_go": None}) for t in demandes or connus]
    choisis = []
    for entree in entrees:
        noms = [nom_complet(n) for n in (entree["tag"], *entree.get("alias", []))]
        installe = next((n for n in noms if n in installes), None)
        taille = entree["taille_go"]
        if installe:
            taille = installes[installe]["size"] / GO
        choisis.append({"type": genre, "tag": entree["tag"], "nom": installe, "taille_go": taille})
    return choisis


def telecharger(modele: dict, memoire: int, client) -> str | None:
    """Télécharge puis revérifie la vraie fiche (cloud, taille). Renvoie la raison d'un refus."""
    if modele["taille_go"] is None:
        return "taille inconnue : ajoute-le à bench/candidats.toml pour le télécharger"
    print(f"Téléchargement de {modele['tag']}")
    try:
        client.telecharger(modele["tag"])
        fiche = client.modeles().get(nom_complet(modele["tag"]))
    except (httpx.HTTPError, OllamaError, RuntimeError, ValueError) as erreur:
        return f"téléchargement impossible : {erreur}"
    if fiche is None:  # modeles() écarte les modèles cloud
        return "absent de la liste locale après téléchargement (modèle cloud ?)"
    modele["nom"], modele["taille_go"] = fiche["name"], fiche["size"] / GO
    raison = raison_trop_gros(modele["taille_go"], memoire)
    return raison and f"{raison} ; téléchargé mais pas mesuré : ollama rm {modele['tag']}"


def filtrer(choisis: list[dict], memoire: int, client, pull: bool) -> tuple[list, list]:
    """Sépare les modèles à mesurer de ceux ignorés, avec la raison."""
    gardes, ignores = [], []
    for modele in choisis:
        raison = None
        if est_cloud(modele["tag"]):
            raison = "modèle cloud : interdit dans le banc"
        elif modele["taille_go"] is not None:
            raison = raison_trop_gros(modele["taille_go"], memoire)
        if raison is None and modele["nom"] is None:
            if pull:
                raison = telecharger(modele, memoire, client)
            else:
                raison = f"non installé : ollama pull {modele['tag']}"
        if raison:
            ignores.append({"tag": modele["tag"], "type": modele["type"], "raison": raison})
        else:
            gardes.append(modele)
    return gardes, ignores


def mesurer_sans_arreter(modele: dict, mesure, client) -> dict:
    """Lance `mesure(nom)` avec un délai ; un échec est noté et n'arrête pas le banc."""
    ligne = {
        "tag": modele["tag"], "nom": modele["nom"], "type": modele["type"],
        "taille_go": modele["taille_go"],
    }
    print(f"\n=== {modele['type']} {modele['tag']}")
    try:
        with mesures.delai(config.BENCH_TIMEOUT):
            mesure(modele["nom"], ligne)
    except mesures.DelaiDepasse as erreur:
        ligne["erreur"] = str(erreur)
    except Exception as erreur:  # tout échec d'un modèle est rapporté, pas propagé
        ligne["erreur"] = f"{type(erreur).__name__} : {erreur}"
    finally:
        client.decharger(modele["nom"])
    if "erreur" in ligne:
        print(f"  Échec : {ligne['erreur']}")
    return ligne


def cle_embedding(ligne: dict) -> tuple:
    return (ligne["mrr"], ligne["hit@1"], -ligne["requete_s"])


def cle_llm(ligne: dict) -> tuple:
    """Qualité (réponses et refus corrects), puis outils, puis vitesse."""
    qualite = (ligne.get("rag") or 0) + (ligne.get("sans_reponse") or 0)
    return (qualite, ligne.get("outils") or 0, ligne.get("tokens_s") or 0)


def meilleur(lignes: list[dict], cle) -> dict | None:
    reussies = [ligne for ligne in lignes if "erreur" not in ligne]
    return max(reussies, key=cle) if reussies else None


def a_supprimer(resultats: dict, defauts: tuple[str, ...]) -> list[str]:
    """Modèles mesurés sans erreur, ni les meilleurs ni ceux par défaut du projet."""
    proteges = {nom_complet(tag).lower() for tag in defauts}
    gardes = set()
    for genre, cle in (("embeddings", cle_embedding), ("llm", cle_llm)):
        gagnant = meilleur(resultats[genre], cle)
        if gagnant:
            gardes.add(gagnant["nom"])
    lignes = [*resultats["embeddings"], *resultats["llm"]]
    return [
        x["nom"] for x in lignes
        if "erreur" not in x and x["nom"] not in gardes
        and not {x["nom"].lower(), nom_complet(x["tag"]).lower()} & proteges
    ]


def nettoyer(resultats: dict, client, defauts: tuple[str, ...], demander=input) -> None:
    noms = a_supprimer(resultats, defauts)
    if not noms:
        print("Rien à nettoyer.")
        return
    print("Modèles non retenus :", *(f"  ollama rm {n}" for n in noms), sep="\n")
    try:
        reponse = demander("Les supprimer ? [o/N] ")
    except (EOFError, KeyboardInterrupt):
        reponse = ""
    if reponse.strip().lower() not in ("o", "oui"):
        print("Aucun modèle supprimé.")
        return
    for nom in noms:
        try:
            client.supprimer(nom)
            print(f"Supprimé : {nom}")
        except (httpx.HTTPError, OllamaError) as erreur:
            print(f"Échec de la suppression de {nom} : {erreur}")


def lancer(args, client) -> dict:
    materiel = lire_materiel(client.version())
    print(f"{materiel.puce}, {materiel.memoire_go} Go, macOS {materiel.macos}, "
          f"Ollama {materiel.ollama}")
    candidats = tomllib.loads((RACINE / "candidats.toml").read_text(encoding="utf-8"))
    installes = client.modeles()
    embeds, ignores = filtrer(
        choisir("embed", candidats["embed"], installes, args.embed),
        materiel.memoire_octets, client, args.pull,
    )
    llms, ignores_llm = filtrer(
        choisir("llm", candidats["llm"], installes, args.llm),
        materiel.memoire_octets, client, args.pull,
    )
    ignores += ignores_llm
    for ignore in ignores:
        print(f"Ignoré : {ignore['tag']} ({ignore['raison']})")

    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    questions, ignorees = mesures.garder_questions(questions, config.DOCUMENTS_DIR)
    for ignoree in ignorees:
        print(f"Question ignorée : {ignoree['question']} ({ignoree['raison']})")
    if args.rapide:
        avec = _une_par_categorie([q for q in questions if q["source"] is not None])
        questions = avec[:QUESTIONS_RAPIDE] + [q for q in questions if q["source"] is None][:1]

    resultats = {
        "date": f"{datetime.now():%Y-%m-%d}",
        "embedding_rag": None,
        "nb_questions": len(questions),
        "questions": nom_questions(args.questions),
        "recherche": config.RECHERCHE,
        "reranker": config.RERANKER or "aucun",
        "horodatage": datetime.now().isoformat(timespec="seconds"),
        "rapide": args.rapide,
        "materiel": materiel.dict(),
        "embeddings": [],
        "llm": [],
        "ignores": ignores,
        "questions_ignorees": ignorees,
    }
    try:
        _mesurer_tout(args, client, embeds, llms, questions, resultats)
    except KeyboardInterrupt:
        resultats["interrompu"] = True
        _noter_non_mesures(embeds, llms, resultats)
        print("\nInterrompu : les mesures déjà faites sont écrites.")
    return resultats


def nom_questions(chemin: Path) -> str:
    """Chemin du fichier relatif au dépôt (« eval/questions.json ») : jamais un chemin
    personnel dans les résultats commités, et le même nom quelle que soit la façon de l'écrire."""
    chemin = chemin.resolve()
    try:
        return chemin.relative_to(RACINE.parent.resolve()).as_posix()
    except ValueError:
        return chemin.name


def _une_par_categorie(questions: list[dict]) -> list[dict]:
    """La première question de chaque catégorie d'abord, puis les autres, dans l'ordre :
    en --rapide, eval/questions.json mesure ainsi aussi une lexicale et une paraphrase."""
    vues, premieres, suite = set(), [], []
    for question in questions:
        categorie = question.get("categorie")
        (suite if categorie in vues else premieres).append(question)
        vues.add(categorie)
    return premieres + suite


def _noter_non_mesures(embeds, llms, resultats) -> None:
    """Après Ctrl+C : les modèles prévus mais pas mesurés restent visibles dans le rapport."""
    if not resultats["embeddings"] and not resultats["llm"]:
        return  # rien de mesuré : main() n'écrit rien
    for genre, prevus in (("embeddings", embeds), ("llm", llms)):
        faits = {ligne["tag"] for ligne in resultats[genre]}
        resultats[genre] += [{**m, "erreur": "banc interrompu"}
                             for m in prevus if m["tag"] not in faits]


def _mesurer_tout(args, client, embeds, llms, questions, resultats) -> None:
    for modele in embeds:
        resultats["embeddings"].append(mesurer_sans_arreter(
            modele,
            lambda nom, ligne: ligne.update(mesures.mesurer_embedding(nom, questions)),
            client,
        ))
    gagnant = meilleur(resultats["embeddings"], cle_embedding)
    resultats["embedding_rag"] = gagnant["tag"] if gagnant else None
    if gagnant:
        print(f"\nMeilleur embedding : {gagnant['tag']}")
    essais = ESSAIS_RAPIDE if args.rapide else ESSAIS

    def mesurer_llm(nom, ligne):
        ligne.update(mesures.mesurer_vitesse(client, nom, essais))
        ligne.update(mesures.mesurer_outils(nom))
        if gagnant is None:
            raise RuntimeError("aucun embedding mesuré : qualité RAG non évaluée")
        ligne.update(mesures.mesurer_rag(nom, gagnant["nom"], questions))

    for modele in llms:
        if gagnant:
            client.decharger(gagnant["nom"])  # chaque LLM part de la même mémoire libre
        resultats["llm"].append(mesurer_sans_arreter(modele, mesurer_llm, client))


def main(argv=None, client=None) -> int:
    args = arguments(argv)
    isoler()
    if args.recherche:
        config.RECHERCHE = args.recherche
    if args.reranker is not None:
        config.RERANKER = args.reranker
    # Lus avant les mesures, qui changent ces réglages d'un modèle à l'autre.
    defauts = (config.OLLAMA_MODEL, config.EMBED_MODEL)
    try:
        if not 0 < config.BENCH_TIMEOUT < float("inf"):  # écarte aussi nan
            raise OllamaError("BENCH_TIMEOUT doit être supérieur à 0.")
        client = client or OllamaClient()
        # Même adresse complète (port compris) pour LlamaIndex et LangChain.
        config.OLLAMA_HOST = base_locale(config.OLLAMA_HOST)
        resultats = lancer(args, client)
    except KeyboardInterrupt:
        print("Interrompu avant la première mesure : rien n'est écrit.")
        return 130
    except (OllamaError, httpx.HTTPError) as erreur:
        print(erreur)
        return 1
    if not resultats["embeddings"] and not resultats["llm"]:
        print("Aucun modèle mesuré : rien n'est écrit.")
        return 1
    commande = "python -m bench.run " + shlex.join(sys.argv[1:] if argv is None else argv)
    for chemin in rapport.ecrire(resultats, RESULTATS, JOURNAL, commande.strip()):
        print(f"Écrit : {chemin}")
    if args.nettoyer:
        if args.rapide or resultats.get("interrompu"):
            print("Nettoyage seulement après un banc complet, sans --rapide.")
        else:
            nettoyer(resultats, client, defauts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
