# CLAUDE.md

## But du projet

Assistant RAG local (guide « Construire un RAG local de A à Z ») : répondre aux questions sur
des documents internes (PDF, scans, Word, Excel), une base helpdesk SQL et une base clients
Notion, en respectant les droits de chaque utilisateur. Construit ticket par ticket.

## Arborescence

- `app/` : code de l'application. `app/config.py` contient **tous** les réglages.
- `main.py` : ligne de commande (`python main.py -u alice -q "…"`).
- `tests/` : tests pytest (un fichier `test_<module>.py` par module).
- `documents/` : documents à indexer (seuls les documents fictifs listés dans `.gitignore` sont commités).
- `data/` : données générées ou bases locales (non commitées, sauf `helpdesk.sql` et `suivi_clients_notion.csv`).
- `eval/` : questions de référence et évaluation.
- `bench/` : banc d'essai des modèles ; résultats bruts dans `bench/results/`.
- `docs/gouvernance.md` : flux de données, RGPD, AI Act, conservation du journal, validation d'un modèle.
- `docs/journal/` : journal des tests, une entrée par ticket (format dans `docs/journal/README.md`).
- `.github/workflows/ci.yml` : CI (ruff + pytest, puis image Docker) sur push vers `main` et sur pull request.

## Commandes

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
ruff check .
pytest -q
```

Base helpdesk fictive (puis `DATABASE_URL=sqlite:///data/helpdesk.db` dans `.env`, et réindexer) ;
le script ne s'applique qu'à une base vide, d'où le `rm` :

```bash
rm -f data/helpdesk.db
sqlite3 data/helpdesk.db < data/helpdesk.sql
```

API (avec `JWT_SECRET` dans `.env`), puis http://localhost:8000/docs :

```bash
uvicorn app.api:app --reload
```

Purger le journal d'audit (questions et échecs de connexion plus vieux que
`AUDIT_RETENTION_JOURS`, 180 jours par défaut ; `--jours N` pour une autre durée ; dans Docker :
`docker compose run --rm --no-deps api python -m scripts.purger_journal`). Voir `docs/gouvernance.md` :

```bash
python -m scripts.purger_journal
```

Régénérer `comptes.json` :

```bash
python -m scripts.creer_comptes
```

Tout le projet dans Docker (API, Qdrant et PostgreSQL/pgvector ; Ollama reste sur le Mac, `.env` requis) :

```bash
docker compose up --build
```

Puis http://localhost:8000/docs. Réindexer, dans un autre terminal :

```bash
docker compose run --rm api python main.py -u alice --reindex -q "Télétravail ?"
```

- Réindexer API arrêtée (`docker compose stop api`, puis `start api`) : une seule réindexation à la fois, et une question posée pendant la bascule peut échouer.
- `acces.json` et `comptes.json` (utilisateurs) sont relus par l'API à chaque requête ; le niveau d'un document ne change qu'à la réindexation, et `agents` au redémarrage. Dans Docker, après une modification : `docker compose up -d --force-recreate api`.
- Dans `.env`, `DATABASE_URL` doit être un chemin relatif (`sqlite:///data/helpdesk.db`) : il vaut dans le conteneur.
- PostgreSQL n'est pas publié sur le Mac (5432 est souvent pris) : `VECTOR_STORE=pgvector` ne fonctionne que dans les conteneurs ; sur le Mac, garder `qdrant`.
- Ports 6333 (Qdrant) et 8000 à libérer avant (`docker stop qdrant`).

Banc d'essai des modèles (sur le Mac, avec Ollama ; rien ne sort de la machine) :

```bash
python -m bench.run --help
python -m bench.run --rapide
python -m bench.run --llm qwen3.5:9b
python -m bench.run --pull
python -m bench.run --nettoyer
python -m bench.run --rapide --questions eval/questions.json
python -m bench.run --llm qwen3.5:9b --embed embeddinggemma --questions eval/questions.json --recherche hybride --reranker llm
```

Écarts vectoriel / hybride / reranker question par question, et latence du reranker
(`bench/results/<date>-ecarts-hybride.json`) :

```bash
python -m bench.ecarts
```

- `--rapide` : modèles installés, peu de questions.
- `--llm` : un seul LLM (`--embed` pour un embedding).
- `--pull` : télécharge les modèles manquants.
- `--nettoyer` : propose de supprimer les modèles non retenus.
- `--recherche` (vectoriel, hybride) et `--reranker` (llm, un cross-encoder, ou vide) : mode de
  recherche mesuré, noté dans les résultats (défaut : celui du `.env`).
- `--questions` : un autre fichier de questions. `eval/questions.json` (questions de l'évaluation,
  avec leur catégorie) marche aussi : le banc écarte alors les questions de droits et celles
  du helpdesk, qu'il n'indexe pas.

Évaluation (`eval/questions.json` : au moins 35 questions, chacune avec sa catégorie, son
utilisateur et sa source ; le RAG lit l'index existant, sans le recréer) :

```bash
python -m eval.calibrer_seuil
python -m eval.run_eval
```

Recherche hybride (BM25 + vecteurs, Qdrant seulement) et reranker : `RECHERCHE=hybride`,
`RERANKER=llm` dans `.env` (ou devant `python -m eval.run_eval`). Passer en hybride oblige à
réindexer (`--reindex`) : l'index a besoin des vecteurs creux. En hybride, le seuil ne filtre
que la partie dense (`app/creux.py`).

Il écrit `bench/results/<date>-<puce>-<mémoire>.json` et `.md`, et `docs/journal/<date>-bench.md`
(suffixe `-2`, `-3`… si un banc du même jour existe déjà).

Modèles par défaut, choisis par le banc (`docs/journal/2026-12-01-choix-modeles.md`) : `qwen3.5:9b` et
`embeddinggemma` (768 dimensions). Changer d'embedding : réindexer et recalibrer `SIMILARITY_CUTOFF`.

Pour livrer un ticket : `/ship TKT-<n>` (skill du dépôt, `.claude/skills/ship/SKILL.md`). Elle vérifie,
fait relire le diff, écrit le journal, ouvre la PR et suit la CI jusqu'au vert, sans jamais merger.

Il n'y a pas d'étape de build : `ruff check .` et `pytest -q` suffisent (ce sont celles de la CI).

## Conventions

- Python 3.12, ruff (règles E, F, I, N, UP, B, lignes de 100 caractères).
- Code, commentaires, messages et docs en français.
- Aucun réglage en dur hors de `app/config.py` ; chaque nouvelle variable est ajoutée
  aussi dans `.env.example`, commentée, sans secret. Le `.env` n'est jamais commité.
- Importer les réglages par `from app import config` (puis `config.TOP_K`), pas
  `from app.config import TOP_K` : les tests rechargent le module.
- Ne jamais nommer un fichier comme une bibliothèque (`langchain.py`, `ollama.py`, `qdrant.py`…).
- Réponse hors documents ou document interdit : toujours `config.NOT_FOUND`, sans jamais
  révéler qu'un document interdit existe.
- Branches `claude/tkt-<n>-<slug>`, une PR par ticket, jamais de push sur `main`.

## Règle des tests

**Les tests tournent sans Ollama, Docker, Notion ni Tesseract.** On utilise des faux :
MockLLM, Qdrant en mémoire, faux client Notion. Ce qui demande un vrai modèle ou un vrai
service est décrit dans la section « À vérifier sur le Mac » de la PR et du journal.

## Definition of done

1. Les critères d'acceptation du ticket sont remplis, avec une preuve pour chacun.
2. `ruff check .` et `pytest -q` passent en local et dans la CI.
3. Tests ajoutés ou adaptés pour le code modifié.
4. `.env.example` à jour si une variable a été ajoutée.
5. Entrée de journal `docs/journal/AAAA-MM-JJ-TKT-<n>.md` écrite.
6. PR ouverte avec « À vérifier sur le Mac » et « 🎤 En entretien ».

## Journal des tests

Chaque ticket ajoute `docs/journal/AAAA-MM-JJ-TKT-<n>.md` : contexte, commandes exactes,
résultats (tests passés, durée), comparaison avec l'entrée précédente, et ce qui n'a pas pu
être vérifié dans le cloud (avec la commande à lancer sur le Mac).
