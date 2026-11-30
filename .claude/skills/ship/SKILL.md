---
name: ship
description: Livrer un ticket de bout en bout dans ce dépôt — vérifications (ruff, pytest), relecture du diff par un sous-agent, entrée de journal, commit, push de la branche claude/…, PR avec les sections obligatoires, puis suivi de la CI jusqu'au vert. Ne merge jamais. À utiliser quand le code d'un ticket est prêt à partir en PR, ou quand on tape /ship.
argument-hint: "[TKT-<n>] [notes pour la PR]"
allowed-tools: Bash(ruff check:*), Bash(pytest:*), Bash(git status:*), Bash(git diff:*), Bash(git log:*)
---

# /ship — du code prêt à une PR verte

Arguments : $ARGUMENTS (la référence du ticket, par exemple `TKT-4`, puis des notes facultatives pour la PR).

Règles : ne jamais merger, ne jamais pousser sur `main`, et s'arrêter pour expliquer plutôt que contourner une vérification.

## 1. Préparer

- Trouve la référence du ticket : dans les arguments, sinon dans le nom de la branche (`claude/tkt-<n>-…`). Sans référence, demande-la ; si personne ne peut répondre, utilise un slug descriptif.
- Si tu es sur `main`, crée la branche `claude/tkt-<n>-<slug-court>` avant tout commit.
- Lance `git status` et `git diff` : aucun `.env`, base `*.db`, dossier `qdrant_storage/`, `pgdata/` ou `mlruns/`, ni secret (clé, jeton, mot de passe) ne doit figurer dans les changements. Sinon, retire-les et préviens.

## 2. Vérifier

- Lance `ruff check .` puis `pytest -q`, et corrige jusqu'à ce que tout passe. Après 3 échecs sur le même problème, arrête-toi et rapporte l'erreur exacte.
- Lance un sous-agent de relecture qui n'a pas vu le travail. Il relit `git diff origin/main...HEAD` et les fichiers non commités, critère par critère du ticket, et cherche les bugs, les régressions, les failles de sécurité, le code inutile et les écarts aux conventions de `CLAUDE.md`. Corrige ce qui est fondé, puis relance `ruff check .` et `pytest -q`.

## 3. Tracer

Écris `docs/journal/AAAA-MM-JJ-TKT-<n>.md` au format de `docs/journal/README.md` : contexte, commandes exactes, résultats (tests passés ou sautés, durée), comparaison avec l'entrée précédente, et ce qui n'a pas pu être vérifié ici, avec la commande à lancer sur le Mac.

## 4. Committer et pousser

- Message de commit en français : `TKT-<n> : <résumé court>`, puis un corps qui liste les changements.
- `git push -u origin <branche>`.

## 5. Ouvrir la PR

PR vers `main`, titre `TKT-<n> : <titre du ticket>`, avec ces sections, dans cet ordre :

1. **Ticket** : le lien Notion du ticket, s'il est connu.
2. **Résumé** : 3 à 5 lignes.
3. **Critères d'acceptation** : chaque critère coché, avec sa preuve (test, ou commande et sa sortie).
4. **🎤 En entretien** : 3 points à savoir expliquer.
5. **À vérifier sur le Mac** : les commandes et le résultat attendu pour ce qui demande Ollama, Docker, Tesseract ou Notion.
6. **Points à relire en priorité**.

Ajoute les notes passées en argument. Si une PR existe déjà pour la branche, mets-la à jour au lieu d'en ouvrir une autre.

## 6. Suivre la CI jusqu'au vert

- Passe par l'API REST : le GraphQL de GitHub peut être bloqué, donc évite `gh pr checks`. Commande : `gh api repos/<owner>/<repo>/commits/<sha>/check-runs`.
- Interroge-la toutes les 30 à 60 secondes, pendant 20 minutes au plus : l'installation des dépendances prend plusieurs minutes.
- En cas d'échec : lis le journal du job (`gh api repos/<owner>/<repo>/actions/jobs/<job_id>/logs`), corrige, relance les vérifications de l'étape 2, puis pousse. Deux cycles au plus, ensuite arrête-toi et rapporte.

## 7. Conclure

- Si le connecteur Notion est disponible et le ticket connu : Statut « PR ouverte », PR, Branche, et « Retour de Claude » en 2 ou 3 lignes, avec l'état de la CI.
- Réponds avec le lien de la PR, l'état de la CI, le nombre de tests, et ce qui reste à vérifier sur le Mac.
