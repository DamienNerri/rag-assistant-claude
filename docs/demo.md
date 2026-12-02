# Démo de 5 minutes

But : montrer que l'assistant répond avec ses sources, que les droits tiennent, et que tout est mesuré et tracé. Durées indicatives : à ajuster en répétant, chronomètre en main.

## Avant de commencer (10 minutes avant)

- Ollama lancé, `docker compose up --build`, <http://localhost:8000/docs> ouvert (Internet requis : Swagger charge ses scripts en ligne).
- Poser une question moins de 5 minutes avant : Ollama décharge ensuite le modèle.
- Trois sessions sur `/docs` (fenêtre normale, privée, autre navigateur) : alice, chloe et david. `/docs` garde un seul jeton par page.
- `mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5050`, dans le venv (5000 est souvent pris par AirPlay ; après `python -m eval.run_eval`), onglet [Actions](https://github.com/DamienNerri/rag-assistant-claude/actions) ouvert.
- Le schéma du [README](../README.md#2-architecture) affiché.
- La base clients Notion configurée dans `.env` ; sinon, passer directement au plan B pour la question de chloe et pour l'audit.

Mots de passe de démo : `<identifiant>-demo-2026`.

## Minute 0 à 1 : le schéma

Montrer le trajet d'une question dans le README. À dire : « L'utilisateur vient du jeton, jamais de la question. L'orchestrateur ne reçoit que les agents autorisés : une injection de prompt ne peut pas appeler un outil qui n'existe pas. Chaque question acceptée par l'API est journalisée. »

## Minute 1 à 3 : `/docs`, en alice puis en chloe

1. Se connecter en alice (« Authorize »), puis `POST /ask` : « Combien de jours de télétravail par semaine sont autorisés ? » → réponse avec ses sources.
2. Toujours en alice, `POST /ask` : « Quelle est la durée de la période d'essai d'un cadre ? » → « Je ne trouve pas… ». Le document existe, mais il est de niveau rh : le filtre agit pendant la recherche, et rien ne révèle qu'il existe. (Bruno, lui, obtient « 4 mois ».)
3. En alice, `POST /chat` : « Quels clients n'ont pas payé leur licence, et combien ça représente ? » → même message : elle n'a pas l'agent Clients.
4. En chloe, la même question → les clients impayés et leur total. Le total vient du code, pas du modèle.

## Minute 3 à 4 : le hors-sujet et le seuil

En chloe, `POST /ask` :

- « Quelle est la capitale du Pérou ? » → « Je ne trouve pas… », presque instantané : aucun extrait ne passe le seuil de similarité, le LLM n'est même pas appelé.
- « Quelle est la politique de Nordelia sur les voitures de fonction ? » → « Je ne trouve pas… » : des extraits passent le seuil, mais le modèle refuse d'inventer.

À dire : « Le seuil a été calibré sur quinze questions de référence. Sur les quarante questions d'aujourd'hui, les groupes se chevauchent davantage : quatre paraphrases ont un score sous le seuil. C'est la faiblesse que la recherche hybride atténue. »

## Minute 4 à 5 : l'audit, MLflow et Actions

1. En david, `POST /chat` : « Qui a utilisé l'agent clients ? » → la question de chloe, avec sa date.
2. MLflow : un run d'évaluation et ses scores Ragas.
3. Onglet Actions : le style, les tests (dont celui qui vérifie qu'un utilisateur ne reçoit jamais un document interdit), puis l'image Docker.

Conclure sur la suite logique : déploiement continu sur le cloud du client, avec son SSO.

## Plan B : si un service ne répond pas

Captures du 1er décembre 2026 (`qwen3.5:9b`, `embeddinggemma`) : Swagger sur l'API locale (Qdrant jetable, faux Notion du dépôt), MLflow avec un run sur ce Qdrant, schémas et Actions sur GitHub. La capture d'Actions est plus ancienne.

**Minute 0 à 1**

1. ![Schéma de l'indexation, affiché par GitHub](captures/schema-1.png)
2. ![Schéma du trajet d'une question, affiché par GitHub](captures/schema-2.png)

**Minute 1 à 3**

3. ![alice : télétravail, avec ses sources](captures/alice-teletravail.png)
4. ![alice : période d'essai introuvable](captures/alice-periode-essai.png)
5. ![alice : impayés introuvables](captures/alice-impayes.png)
6. ![chloe : impayés et total](captures/chloe-impayes.png)

**Minute 3 à 4**

7. ![chloe : hors sujet](captures/hors-sujet.png)
8. ![chloe : question sans réponse](captures/sans-reponse.png)

**Minute 4 à 5**

9. ![david : journal d'audit](captures/david-audit.png)
10. ![MLflow : scores d'un run](captures/mlflow.png)
11. ![GitHub Actions : historique de la CI](captures/actions.png)

Réponses réelles en texte (`qwen3.5:9b`, `embeddinggemma`). Source : [TKT-26](journal/2026-12-01-TKT-26.md).

| Qui | Route | Question | Réponse |
| --- | --- | --- | --- |
| alice | `/ask` | Combien de jours de télétravail par semaine sont autorisés ? | « Les salariés peuvent télétravailler jusqu'à 3 jours par semaine, après validation de leur manager. » (`exemple_guide_interne.md`, `charte_informatique.pdf`) |
| alice | `/ask` | Quelle est la durée de la période d'essai d'un cadre ? | « Je ne trouve pas cette information dans les documents auxquels vous avez accès. » |
| bruno | `/ask` | Quelle est la durée de la période d'essai d'un cadre ? | « La période d'essai est de 4 mois pour les cadres. » (`procedure_arrivee.docx`) |
| alice | `/chat` | Quels clients n'ont pas payé leur licence, et combien ça représente ? | « Je ne trouve pas cette information dans les documents auxquels vous avez accès. » |
| chloe | `/chat` | Quels clients n'ont pas payé leur licence, et combien ça représente ? | « 4 client(s) trouvé(s), total des montants annuels : 12000 € […] » (Base clients Notion) |
| chloe | `/ask` | Quelle est la capitale du Pérou ? | « Je ne trouve pas cette information dans les documents auxquels vous avez accès. » |
| chloe | `/ask` | Quelle est la politique de Nordelia sur les voitures de fonction ? | « Je ne trouve pas cette information dans les documents auxquels vous avez accès. » |
| david | `/chat` | Qui a utilisé l'agent clients ? | « 1 utilisation(s) de l'agent clients sur 7 jours […] chloe » |

Si seul le modèle est lent : le dire (c'est un modèle local), et passer à la réponse du tableau.
