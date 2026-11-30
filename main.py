"""Ligne de commande : python main.py -u alice [--reindex] [--agent] [-q "question"]."""

import argparse
import importlib
import sys

from app.access import UnknownUserError, get_user


def _lire_arguments(argv) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Assistant RAG local")
    parser.add_argument("-u", "--user", required=True, help="identifiant de l'utilisateur")
    parser.add_argument("--reindex", action="store_true", help="réindexer tous les documents")
    parser.add_argument("--agent", action="store_true", help="passer par l'orchestrateur (TP 8)")
    parser.add_argument("-q", "--question", help="poser une seule question, puis quitter")
    return parser.parse_args(argv)


def _afficher(reponse) -> None:
    print(reponse.text)
    for source in reponse.sources:
        print(f"  - {source}")


def _boucle(repondre) -> None:
    """Questions en boucle, jusqu'à « exit », « quit » ou Ctrl-D."""
    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if question.lower() in ("exit", "quit"):
            return
        if question:
            repondre(question)


def main(argv=None) -> int:
    args = _lire_arguments(argv)
    try:
        user = get_user(args.user)
    except UnknownUserError as erreur:
        print(erreur)
        return 1
    print(f"Connecté en tant que {user.login} ({user.role}), niveaux : {', '.join(user.niveaux)}")

    if args.agent:
        # Importés seulement ici : sans --agent, le programme tourne sans eux.
        try:
            importlib.import_module("app.agents")
            importlib.import_module("app.audit")
        except ModuleNotFoundError as erreur:
            if erreur.name not in ("app.agents", "app.audit"):
                raise  # une dépendance manque : ne pas le masquer
            print("Le mode --agent n'est pas encore disponible (TP 8).")
            return 1
        # L'orchestrateur sera branché ici au TP 8.
        print("Le mode --agent n'est pas encore branché (TP 8).")
        return 1

    from app.rag import RagEngine  # import lourd : inutile si l'utilisateur est refusé

    moteur = RagEngine(reindex=args.reindex)

    def repondre(question: str) -> None:
        _afficher(moteur.ask(question, user))

    if args.question is not None:
        repondre(args.question)
    else:
        _boucle(repondre)
    return 0


if __name__ == "__main__":
    sys.exit(main())
