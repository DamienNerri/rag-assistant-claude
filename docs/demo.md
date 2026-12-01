# Démo de 5 minutes

But : montrer que l'assistant répond avec ses sources, que les droits tiennent, et que tout est mesuré et tracé. Durées indicatives : à ajuster en répétant, chronomètre en main.

## Avant de commencer (10 minutes avant)

- Ollama lancé, `docker compose up --build`, <http://localhost:8000/docs> ouvert, et poser une première question pour charger le modèle.
- Deux fenêtres de navigateur (une privée) sur `/docs` : l'une pour alice, l'autre pour chloe. `/docs` garde un seul jeton par page.
- `mlflow ui --backend-store-uri sqlite:///mlflow.db` (après `python -m eval.run_eval`), onglet [Actions](https://github.com/DamienNerri/rag-assistant-claude/actions) ouvert.
- Le schéma du [README](../README.md#2-architecture) affiché.
- La base clients Notion configurée dans `.env` ; sinon, passer directement au plan B pour la minute 2.

Mots de passe de démo : `<identifiant>-demo-2026`.

## Minute 0 à 1 : le schéma

Montrer le trajet d'une question dans le README. À dire : « L'utilisateur vient du jeton, jamais de la question. L'orchestrateur ne reçoit que les agents autorisés : une injection de prompt ne peut pas appeler un outil qui n'existe pas. Chaque question est journalisée, même en échec. »

## Minute 1 à 3 : `/docs`, en alice puis en chloe

1. Se connecter en alice (« Authorize »), puis `POST /ask` : « Combien de jours de télétravail par semaine sont autorisés ? » → réponse avec ses sources.
2. Toujours en alice, `POST /ask` : « Quelle est la durée de la période d'essai d'un cadre ? » → « Je ne trouve pas… ». Le document existe, mais il est de niveau rh : le filtre agit pendant la recherche, et rien ne révèle qu'il existe. (Bruno, lui, obtient « 4 mois ».)
3. En alice, `POST /chat` : « Quels clients n'ont pas payé leur licence, et combien ça représente ? » → même message : elle n'a pas l'agent Clients.
4. En chloe, la même question → les clients impayés et leur total. Le total vient du code, pas du modèle.

## Minute 3 à 4 : le hors-sujet et le seuil

En chloe, `POST /ask` :

- « Quelle est la capitale du Pérou ? » → « Je ne trouve pas… », presque instantané : aucun extrait ne passe le seuil de similarité, le LLM n'est même pas appelé.
- « Quelle est la politique de Nordelia sur les voitures de fonction ? » → « Je ne trouve pas… » : des extraits passent le seuil, mais le modèle refuse d'inventer.

À dire : « Le seuil a été calibré sur quinze questions de référence. Les deux groupes se chevauchent, donc je l'ai gardé un peu bas : un extrait inutile coûte moins cher qu'une bonne réponse perdue. »

## Minute 4 à 5 : l'audit, MLflow et Actions

1. En david, `POST /chat` : « Qui a utilisé l'agent clients ? » → la question de chloe, avec sa date.
2. MLflow : le run d'évaluation, ses réglages et ses quatre scores Ragas.
3. Onglet Actions : le style, les tests (dont celui qui prouve qu'un utilisateur ne reçoit jamais un document interdit), puis l'image Docker.

Conclure sur la suite logique : déploiement continu sur le cloud du client, avec son SSO.

## Plan B : si un service ne répond pas

Captures à montrer à la place de l'écran en direct :

- L'API : ![La page /docs de l'API, avec ses cinq routes](captures/api-docs.png)
- MLflow : ![Les métriques d'un run d'évaluation dans MLflow](captures/mlflow.png)

Réponses réelles, obtenues le 1er décembre 2026 (Qdrant jetable, `qwen3.5:9b`, `bge-m3`, faux Notion du dépôt). Source : [TKT-17](journal/2026-12-01-TKT-17.md).

| Qui | Route | Question | Réponse |
| --- | --- | --- | --- |
| alice | `/ask` | Combien de jours de télétravail par semaine sont autorisés ? | « Les salariés peuvent télétravailler jusqu'à 3 jours par semaine, après validation de leur manager. » (`exemple_guide_interne.md`) |
| alice | `/ask` | Quelle est la durée de la période d'essai d'un cadre ? | « Je ne trouve pas cette information dans les documents auxquels vous avez accès. » |
| bruno | `/ask` | Quelle est la durée de la période d'essai d'un cadre ? | « La période d'essai est de 4 mois pour les cadres. » (`procedure_arrivee.docx`) |
| alice | `/chat` | Quels clients n'ont pas payé leur licence, et combien ça représente ? | « Je ne trouve pas cette information dans les documents auxquels vous avez accès. » |
| chloe | `/chat` | Quels clients n'ont pas payé leur licence, et combien ça représente ? | « 4 client(s) trouvé(s), total des montants annuels : 12000 € […] » (Base clients Notion) |
| david | `/ask` | Quelle est la capitale du Pérou ? | « Je ne trouve pas cette information dans les documents auxquels vous avez accès. » (0,1 s) |
| david | `/ask` | Quelle est la politique de Nordelia sur les voitures de fonction ? | « Je ne trouve pas cette information dans les documents auxquels vous avez accès. » |
| david | `/chat` | Qui a utilisé l'agent clients ? | « 1 utilisation(s) de l'agent clients sur 7 jours […] chloe » |

Si seul le modèle est lent : le dire (c'est un modèle local), et passer à la réponse du tableau.
