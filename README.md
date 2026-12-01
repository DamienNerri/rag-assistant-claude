# rag-assistant-claude

[![CI](https://github.com/DamienNerri/rag-assistant-claude/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/DamienNerri/rag-assistant-claude/actions/workflows/ci.yml)

## 1. En une phrase

Un assistant RAG qui tourne en local et répond aux questions sur des documents internes (PDF, scans, Word, Excel), une base helpdesk SQL et une base clients Notion, sans jamais montrer à un utilisateur ce que ses droits lui interdisent.

Projet construit ticket par ticket avec un agent Claude, à partir du guide « Construire un RAG local de A à Z ». L'entreprise « Nordelia » et toutes ses données sont fictives.

## 2. Architecture

Indexation : chaque chunk reçoit le niveau d'accès de son document.

```mermaid
flowchart LR
    D["Documents : md, PDF, scans, Word, Excel"] --> L["Lecture (OCR si besoin)"]
    H["Base helpdesk SQL, sans données personnelles"] --> L
    A["acces.json : niveau de chaque document"] --> L
    L --> S["Découpage en chunks"]
    S --> E["Embeddings bge-m3 (Ollama)"]
    E --> V[("Qdrant ou pgvector")]
```

Trajet d'une question posée à `/chat` :

```mermaid
flowchart LR
    U["Utilisateur"] -->|"jeton JWT"| API["API FastAPI"]
    API --> O["Orchestrateur : ne reçoit que les agents autorisés"]
    O --> AD["Agent Documents"]
    O -.->|"niveau finance"| AC["Agent Clients"]
    O -.->|"niveau direction"| AA["Agent Audit"]
    AD -->|"filtre de droits pendant la recherche"| V[("Base vectorielle")]
    AD --> LLM["LLM local (Ollama)"]
    AC --> N["Notion, en direct"]
    AA --> J[("Journal d'audit")]
    O -->|"chaque question, même en échec"| J
```

`/ask` pose la question directement au RAG, avec le même filtre et le même journal.

## 3. Stack

| Choix | Pourquoi |
| --- | --- |
| Ollama, `qwen3.5:9b` | Modèle local : avec ce fournisseur, les questions et les extraits restent sur la machine. |
| `bge-m3` | Embeddings multilingues, toujours locaux, quel que soit le fournisseur du LLM. |
| LlamaIndex | Découpage, index et recherche filtrée par métadonnées. |
| LangChain (LangGraph) | Agents et appels d'outils de l'orchestrateur. |
| Qdrant (défaut) ou pgvector | Filtre de droits appliqué pendant la recherche ; un seul réglage pour changer de base. |
| Tesseract, pypdf, python-docx, openpyxl | Lecture des scans, PDF, Word et Excel, sans service externe. |
| Notion (API) | Données clients lues en direct : jamais copiées dans l'index. |
| FastAPI, PyJWT, Argon2 | API typée, identité portée par un jeton signé, mots de passe jamais stockés en clair. |
| SQLAlchemy | Journal d'audit et base helpdesk, sur SQLite ou PostgreSQL. |
| Ragas, MLflow | Mesurer la qualité, garder chaque réglage avec ses scores. |
| Docker Compose, GitHub Actions | Même lancement partout ; style, tests et image vérifiés à chaque push. |

## 4. Qui voit quoi

Niveaux définis dans [`acces.json`](acces.json). Même réponse (« Je ne trouve pas… ») pour un document absent ou interdit : on ne révèle pas qu'il existe.

| Utilisateur | Rôle | Niveaux | Documents publics et helpdesk | Procédure d'arrivée (rh) | Agent Clients (finance) | Agent Audit (direction) |
| --- | --- | --- | :---: | :---: | :---: | :---: |
| alice | Salariée | public | oui | non | non | non |
| bruno | Ressources humaines | public, rh | oui | oui | non | non |
| chloe | Finance | public, finance | oui | non | oui | non |
| david | Direction | public, rh, finance, direction | oui | oui | oui | oui |

## 5. Lancement

Prérequis : Docker, Ollama et Git. Les ports 6333 (Qdrant) et 8000 (API) doivent être libres.

```bash
ollama pull qwen3.5:9b
ollama pull bge-m3
cp .env.example .env   # puis renseigner JWT_SECRET (la commande est dans le fichier)
docker compose up --build
```

Puis ouvrir <http://localhost:8000/docs> et se connecter avec « Authorize » : identifiant `alice`, mot de passe `alice-demo-2026` (comptes de démo, définis dans [`scripts/creer_comptes.py`](scripts/creer_comptes.py)).

La base helpdesk et la base clients Notion sont facultatives : voir [`CLAUDE.md`](CLAUDE.md) et [`.env.example`](.env.example).

Développement :

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
ruff check . && pytest -q                # ni Ollama ni Docker nécessaires
python main.py -u alice -q "Combien de jours de télétravail par semaine ?"
python -m eval.run_eval                  # évaluation, une dizaine de minutes ou plus
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## 6. Chiffres mesurés

Tous mesurés sur un Mac Apple M3, 16 Go. Chaque ligne renvoie à son entrée du [journal](docs/journal/).

| Mesure | Résultat | Source |
| --- | --- | --- |
| Index de démo | 32 chunks, 28 documents, pages ou lignes | [TKT-14](docs/journal/2026-11-30-TKT-14.md) |
| `qwen3.5:9b` : vitesse | 20,4 tokens/s, 8,1 Go en mémoire, réponse en 2,8 s | [banc 3](docs/journal/2026-11-30-bench-3.md) |
| `qwen3.5:9b` : qualité RAG, refus, outils | 100 %, 100 %, 100 % | [banc 3](docs/journal/2026-11-30-bench-3.md) |
| `llama3.2:3b` : vitesse | 26,2 tokens/s, 3,0 Go en mémoire | [banc 3](docs/journal/2026-11-30-bench-3.md) |
| `bge-m3` : recherche | hit@1 86 %, hit@3 100 %, MRR 0,93 | [banc 3](docs/journal/2026-11-30-bench-3.md) |
| `embeddinggemma` : recherche | hit@1 100 %, hit@3 100 %, MRR 1,00 | [banc 3](docs/journal/2026-11-30-bench-3.md) |
| Seuil : plus faible score avec réponse | 0,4913 | [TKT-15](docs/journal/2026-11-30-TKT-15.md) |
| Seuil : question sans réponse | 0,5280 (chevauchement : aucun seuil ne sépare) | [TKT-15](docs/journal/2026-11-30-TKT-15.md) |
| Seuil retenu | 0,45 | [TKT-15](docs/journal/2026-11-30-TKT-15.md) |
| Ragas `faithfulness` | 0,964 | [TKT-16](docs/journal/2026-12-01-TKT-16.md) |
| Ragas `answer_relevancy` | 0,853 | [TKT-16](docs/journal/2026-12-01-TKT-16.md) |
| Ragas `context_precision` | 0,952 | [TKT-16](docs/journal/2026-12-01-TKT-16.md) |
| Ragas `context_recall` | 1,000 | [TKT-16](docs/journal/2026-12-01-TKT-16.md) |
| Questions sans réponse refusées | 1,000 (une seule question) | [TKT-16](docs/journal/2026-12-01-TKT-16.md) |
| Ragas avec un juge plus grand, indépendant | à mesurer | |
| Bedrock et OpenAI | à mesurer | |
| Qualité sur un grand corpus de documents | à mesurer | |

À lire avec prudence : les scores de qualité du banc sont saturés (tous les LLM sont à 100 %), le juge Ragas est le petit modèle local qui a aussi répondu, et `faithfulness` varie d'un run à l'autre. Les rapports bruts du banc sont dans [`bench/results/`](bench/results/).

## 7. Limites connues

- Comptes locaux (`comptes.json`) au lieu d'un SSO d'entreprise ; aucune limite de débit sur `/token`.
- Réindexation manuelle : un document ajouté, ou un niveau changé dans `acces.json`, n'est pris en compte qu'après `--reindex`.
- Recherche uniquement vectorielle : ni recherche hybride (mots-clés), ni reranker.
- Petit modèle local, parfois hésitant sur les appels d'outils : le code ne renvoie que des résultats d'outils, jamais la mémoire du modèle.
- Pas de déploiement cloud : le projet tourne sur une machine, avec Docker.
- Un LLM distant (`LLM_PROVIDER=bedrock` ou `openai`) recevrait les extraits : le défaut est local.

## Pour aller plus loin

- [Démo de 5 minutes](docs/demo.md)
- [Journal des tests](docs/journal/README.md), une entrée par ticket ou par mesure
- [Conventions du dépôt](CLAUDE.md)
