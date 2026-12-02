"""Purge du journal d'audit : python -m scripts.purger_journal [--jours N].

Supprime les questions et les échecs de connexion plus vieux que la durée de conservation
(AUDIT_RETENTION_JOURS, ou --jours). La purge est manuelle : rien ne la lance tout seul.
"""

import argparse
import sys


def _lire_arguments(argv) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Supprime les entrées du journal d'audit plus vieilles que la durée gardée."
    )
    parser.add_argument(
        "--jours",
        type=int,
        help="durée de conservation en jours, entre 1 et 3650 (défaut : AUDIT_RETENTION_JOURS)",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _lire_arguments(argv)
    try:
        # Ici et pas en tête : un AUDIT_RETENTION_JOURS invalide donne un message, pas une trace.
        from app import config
        from app.audit import AuditLog

        jours = config.AUDIT_RETENTION_JOURS if args.jours is None else args.jours
        questions, echecs = AuditLog().purger(jours)
    except ValueError as erreur:
        print(f"Purge impossible : {erreur}", file=sys.stderr)
        return 2
    print(
        f"Journal d'audit : {questions} question(s) et {echecs} échec(s) de connexion "
        f"supprimé(s), plus vieux que {jours} jours."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
