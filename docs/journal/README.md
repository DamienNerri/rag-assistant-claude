# Journal des tests

Une entrée par ticket ou par mesure, dans un fichier à part : `AAAA-MM-JJ-<sujet>.md` (par exemple `2026-12-01-TKT-5.md`). Un fichier par entrée évite les conflits entre deux PR ouvertes en même temps.

Chaque entrée contient :

1. **Contexte** : le ticket, et ce qui a changé.
2. **Commandes lancées** : les commandes exactes (`ruff check .`, `pytest -q`, scripts…).
3. **Résultats** : nombre de tests passés ou sautés, durée, chiffres mesurés.
4. **Comparaison** : avec l'entrée précédente (tests en plus, scores qui montent ou baissent).
5. **Non vérifié dans le cloud** : ce qui demande Ollama, Docker, Tesseract ou Notion, avec la commande à lancer sur le Mac et le résultat attendu.

Les mesures faites sur le Mac (banc d'essai, évaluation Ragas) gardent aussi leurs fichiers bruts dans `bench/results/`.
