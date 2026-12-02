# rag-assistant-claude

[![CI](https://github.com/DamienNerri/rag-assistant-claude/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/DamienNerri/rag-assistant-claude/actions/workflows/ci.yml)

## 1. En une phrase

Un assistant RAG qui tourne en local et répond aux questions sur des documents internes (PDF, scans, Word, Excel), une base helpdesk SQL et une base clients Notion, sans jamais montrer à un utilisateur ce que ses droits lui interdisent.

Projet construit ticket par ticket avec un agent Claude, à partir du guide « Construire un RAG local de A à Z ». Nordelia et ses données sont fictives.

Sécurité, coûts et gouvernance : garde-fous contre l'injection de prompt, masquage des données personnelles, tokens et latence de chaque question dans le journal d'audit, et [gouvernance](docs/gouvernance.md) (flux de données, RGPD, AI Act, durée de conservation du journal, validation d'un modèle).

## 2. Architecture

Indexation : chaque chunk reçoit le niveau d'accès de son document ; un chunk qui ressemble à une consigne adressée au modèle est gardé, mais marqué et journalisé.

```mermaid
flowchart LR
    D["Documents : md, PDF, scans, Word, Excel"] --> L["Lecture (OCR si besoin)"]
    H["Base helpdesk SQL, sans la colonne demandeur"] --> L
    A["acces.json : niveau de chaque document"] --> L
    L --> S["Découpage en chunks"]
    S --> I["Garde-fou : consigne suspecte, chunk marqué injection_suspecte et journalisé"]
    I --> E["Embeddings embeddinggemma (Ollama)"]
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
    AD -->|"filtre de droits, puis seuil"| V[("Base vectorielle")]
    V -.->|"options : RECHERCHE=hybride et/ou RERANKER"| HR["BM25 + vecteurs (hybride) et/ou reranker (llm : prompt encadré)"]
    V & HR --> G["Garde-fou : extraits encadrés et neutralisés, consignes en message système"]
    G --> M1["Masquage de la question (PII_ENTREE ; par défaut, si elle sort du Mac)"]
    O & AC & AA --> M1
    M1 --> LLM["LLM local (Ollama)"]
    LLM --> M2["Masquage de la réponse (PII_SORTIE, coupé par défaut)"]
    M2 -->|"réponse"| U
    AC --> N["Notion, en direct"]
    AA --> J[("Journal d'audit : durée, tokens, fournisseur")]
    O -->|"chaque question acceptée par l'API"| M3["Masquage de la question (PII_JOURNAL)"]
    M3 --> J
```

`/ask` pose la question directement au RAG, avec le même filtre, les mêmes garde-fous et le même journal. Par défaut, la question n'est masquée avant le LLM que si elle sort du Mac : LLM cloud ou traçage LangSmith actif (`PII_ENTREE=cloud`). Le prompt du reranker `llm` et les résultats d'outils renvoyés à un agent sont encadrés de la même façon.

## 3. Stack

| Choix | Pourquoi |
| --- | --- |
| Ollama, `qwen3.5:9b`, `embeddinggemma` | LLM et embeddings locaux : par défaut, questions et extraits restent sur la machine. |
| LlamaIndex | Découpage, index et recherche filtrée. |
| LangChain | Agents et appels d'outils. |
| Qdrant ou pgvector | Filtre de droits appliqué pendant la recherche. |
| Tesseract, pypdf, python-docx, openpyxl | Lecture des scans, PDF, Word et Excel sans service externe. |
| Notion (API) | Données clients lues en direct, jamais indexées. |
| FastAPI, PyJWT, Argon2 | Identité portée par un jeton signé, mots de passe stockés hachés. |
| SQLAlchemy | Journal d'audit et helpdesk, essayés sur SQLite. |
| Garde-fous ([`garde_fou.py`](app/garde_fou.py), [`pii.py`](app/pii.py)) | Injection : consignes suspectes repérées à l'indexation, extraits encadrés et neutralisés (prompt de réponse, prompt du reranker, résultats d'outils), consignes dans un vrai message système. Données personnelles (e-mail, téléphone, IBAN, sécurité sociale, carte) masquées dans la question envoyée au LLM, dans la réponse et dans le journal, chacun réglable. |
| Coûts / latence ([`consommation.py`](app/consommation.py), [`audit.py`](app/audit.py)) | Tokens annoncés par le fournisseur, fournisseur, modèle et durée de chaque question dans le journal d'audit ; `AuditLog().stats()` (ou l'agent Audit) donne la latence p50/p95 et un coût estimé d'après `PRIX_*`, affiché en `DEVISE` (sans conversion). |
| Ragas, MLflow | Mesurer, et garder chaque réglage avec ses scores. |
| Docker Compose, GitHub Actions | Un seul lancement ; style, tests et image vérifiés à chaque PR et push sur `main`. |

## 4. Qui voit quoi

Niveaux définis dans [`acces.json`](acces.json). Document absent ou interdit : même réponse, « Je ne trouve pas… ».

| Utilisateur | Rôle | Niveaux | Documents publics et helpdesk | Procédure d'arrivée (rh) | Agent Clients (finance) | Agent Audit (direction) |
| --- | --- | --- | :---: | :---: | :---: | :---: |
| alice | Salariée | public | oui | non | non | non |
| bruno | Ressources humaines | public, rh | oui | oui | non | non |
| chloe | Finance | public, finance | oui | non | oui | non |
| david | Direction | public, rh, finance, direction | oui | oui | oui | oui |

## 5. Lancement

Prérequis : Docker, Ollama, `sqlite3` et `openssl` (fournis avec macOS ; sous Debian ou Ubuntu : `sudo apt install sqlite3 openssl`), ports 6333 et 8000 libres. Essayé sur Mac ; Linux non vérifié. Sans `JWT_SECRET`, la connexion est refusée (503). Pour se passer du helpdesk, sauter toute la ligne `sqlite3`. Cloner une seule fois :

```bash
git clone https://github.com/DamienNerri/rag-assistant-claude && cd rag-assistant-claude
```

Puis, dans le dossier du dépôt (bloc rejouable : `.env` et la base déjà remplis sont gardés ; si la création de la base échoue en route, `rm -f data/helpdesk.db` avant de rejouer) :

```bash
ollama pull qwen3.5:9b && ollama pull embeddinggemma
[ -f .env ] || cp .env.example .env
[ -s data/helpdesk.db ] || sqlite3 data/helpdesk.db < data/helpdesk.sql && sed -i.sed-tmp 's|^DATABASE_URL=$|DATABASE_URL=sqlite:///data/helpdesk.db|' .env && rm .env.sed-tmp
sed -i.sed-tmp 's|^JWT_SECRET=$|JWT_SECRET='"$(openssl rand -hex 32)"'|' .env && rm .env.sed-tmp
docker compose up --build
```

Puis <http://localhost:8000/docs>, « Authorize » : identifiant `alice`, mot de passe `alice-demo-2026` (compte de démo). Réindexer, base Notion, développement : [`CLAUDE.md`](CLAUDE.md).

### Modèles

`qwen3.5:9b` pour les réponses et les agents, `embeddinggemma` (768 dimensions) pour la recherche : meilleurs du banc sur ce Mac (`qwen3.5:9b` à égalité avec `ministral-3:8b`, qui ne swappe pas : choix validé par Damien), voir [le choix](docs/journal/2026-12-01-choix-modeles.md). Changer d'embedding oblige à réindexer et à recalibrer le seuil.

## 6. Chiffres mesurés

| Mesure (Mac M3, 16 Go) | Résultat | Source |
| --- | --- | --- |
| Index de démo, helpdesk compris | 32 chunks | [TKT-14](docs/journal/2026-11-30-TKT-14.md) |
| `qwen3.5:9b` : vitesse et mémoire | 20,2 tokens/s, 8,1 Go | [choix des modèles](docs/journal/2026-12-01-choix-modeles.md) |
| `embeddinggemma` : recherche (26 questions avec réponse de `bench/questions.json`) | hit@1 96 %, hit@3 100 %, MRR 0,97 | [choix des modèles](docs/journal/2026-12-01-choix-modeles.md) |
| Calibrage (36 questions de `eval/questions.json`, sans les 4 « interdit ») : plus faible score avec réponse, plus fort sans réponse | 0,1989 et 0,5952 | [TKT-35](docs/journal/2026-12-02-TKT-35.md) |
| Seuil retenu | 0,35 | [choix des modèles](docs/journal/2026-12-01-choix-modeles.md) |
| Ragas (40 questions, vectoriel) : faithfulness, answer_relevancy | 0,810 et 0,667 | [TKT-38](docs/journal/2026-12-02-TKT-38.md) |
| Ragas (40 questions, vectoriel) : context_precision, context_recall | 0,799 et 0,889 | [TKT-38](docs/journal/2026-12-02-TKT-38.md) |
| Ragas (les 14 questions directes seules) : faithfulness, context_recall | 0,964 et 1,000 | [TKT-35](docs/journal/2026-12-02-TKT-35.md) |
| Banc (`eval/questions.json`) : hit@1 vectoriel, hybride, hybride + reranker | 92 %, 83 %, 96 % | [TKT-38](docs/journal/2026-12-02-TKT-38.md) |
| Ragas faithfulness : vectoriel, hybride, hybride + reranker | 0,810, 0,868, 0,914 | [TKT-38](docs/journal/2026-12-02-TKT-38.md) |
| Paraphrases refusées à tort : vectoriel, hybride, hybride + reranker | 62,5 %, 37,5 %, 25 % | [TKT-38](docs/journal/2026-12-02-TKT-38.md) |
| Latence d'une question (`/ask`, `qwen3.5:9b`, vectoriel sans reranker, 40 questions de `eval/questions.json`) | p50 1,6 s, p95 3,3 s ; les 31 qui appellent le LLM : p50 2,1 s, p95 3,6 s | [TKT-43](docs/journal/2026-12-02-TKT-43.md) |
| Coût par question appelant le LLM : local, OpenAI `gpt-4o-mini` (estimé) | 0 $ hors électricité et matériel ; environ 0,00007 $ (379 tokens en entrée, 20 en sortie, tarif public de `gpt-4o-mini`, 0,15 $ / 0,60 $ par million, repris dans `app/config.py` en TKT-32 le 2026-12-02) | [TKT-43](docs/journal/2026-12-02-TKT-43.md) |
| Reranker `llm` (hybride, 10 candidats, 24 questions du banc) : latence recherche + reranker p50, p95 | p50 de 2,6 à 10,6 s, p95 de 7,8 à 19,8 s selon le passage (4 passages) | [TKT-45](docs/journal/2026-12-02-TKT-45.md) |
| Grand corpus, juge indépendant, Bedrock, OpenAI en vrai (latence, coût : celui du dessus est estimé) | à mesurer | |

À lire avec prudence : le juge Ragas est le modèle qui répond, le prompt de `faithfulness` est modifié (ne pas comparer ailleurs), et les notes varient d'un run à l'autre. Les scores se chevauchent : aucun seuil ne sépare les deux groupes. Le seuil de 0,35 a été choisi sur l'ancien jeu de 15 questions. Sur le nouveau jeu, le calibrage propose 0,19, et 4 paraphrases ont un score sous 0,35. Le seuil n'a pas été changé (TKT-35). En hybride, le seuil ne filtre que la partie dense, et les paraphrases refusées à tort passent de 62,5 % à 37,5 % (TKT-38). Les scores Ragas d'avant TKT-35 (faithfulness 0,964) portaient sur 15 questions (14 avec réponse, 1 sans) : on retrouve les mêmes sur les 14 questions directes d'aujourd'hui. La baisse globale vient des paraphrases (faithfulness 0,375 sur cette catégorie). Le [banc](docs/journal/2026-12-01-bench.md) départage peu les LLM (85 à 92 %) : choix à revoir sur un corpus plus grand. Le coût OpenAI applique son tarif aux tokens comptés par `qwen3.5:9b` : ordre de grandeur, pas une facture. Les prix par défaut sont en dollars : `stats` affiche « USD » (réglage `DEVISE`, sans conversion).

## 7. Limites connues

- Comptes locaux au lieu d'un SSO.
- Connexion limitée par adresse et par login (429), compteurs en mémoire d'un seul processus : quelqu'un peut bloquer un login en insistant, et deux fenêtres qui se suivent laissent passer le double. Derrière un proxy ou Docker, les clients peuvent partager une seule adresse. Échecs tracés dans la table `echecs_connexion` du journal d'audit, sans le mot de passe ; un blocage n'y laisse qu'une ligne par fenêtre.
- Réindexation manuelle. Un document non listé dans `acces.json` est public.
- Recherche vectorielle par défaut. L'hybride (BM25 + vecteurs, Qdrant seulement) et le reranker sont en option (`RECHERCHE`, `RERANKER`). En hybride, le seuil ne filtre que la partie dense : un extrait qui partage un seul terme avec la question atteint le LLM, qui doit refuser, et le score affiché n'est plus un cosinus. Le reranker `llm` est lent : recherche + reranker de 2,6 à 10,6 s par question en médiane selon le passage, jusqu'à 19,8 s au 95e centile, hors appel de chauffe (un appel au LLM sur 10 extraits ; la recherche hybride seule prend 0,02 s).
- Pourquoi l'hybride baisse le hit@1 au banc (92 % → 83 %) : les 4 pertes sont des paraphrases, dont le bon passage ne partage avec la question qu'un mot banal, ou aucun. La fusion RRF met devant un extrait présent dans les deux listes grâce à un autre mot banal (« semaines », « nouveau »), même s'il n'est que 2e en dense ; changer le poids de la fusion n'y fait rien tant que BM25 compte. Le reranker relit les extraits et répare ces pertes (96 % puis 100 % selon le passage : le LLM varie). Le vectoriel reste le défaut : meilleur que l'hybride seul, et sans les secondes du reranker. Détail question par question : [TKT-45](docs/journal/2026-12-02-TKT-45.md).
- Cross-encoder (`BAAI/bge-reranker-v2-m3`) non mesuré : il vient de Hugging Face (avec `sentence-transformers`), et l'agent ne télécharge que des modèles de la bibliothèque officielle d'Ollama sans autorisation écrite. Le code est prêt et testé avec un faux.
- Petit modèle local, parfois hésitant sur les outils : sans appel d'outil, l'orchestrateur ne répond pas. La réponse documentaire reste rédigée par le modèle, qui peut se tromper.
- Un LLM distant recevrait questions et extraits ; LangSmith, s'il est activé, aussi.
- Journal d'audit gardé `AUDIT_RETENTION_JOURS` jours (180 par défaut), purge manuelle : `python -m scripts.purger_journal` (dans Docker : `docker compose run --rm --no-deps api python -m scripts.purger_journal`). Flux de données, RGPD, AI Act et validation d'un modèle : [gouvernance](docs/gouvernance.md).
- Pas de déploiement cloud.

Voir aussi : [démo de 5 minutes](docs/demo.md), [gouvernance](docs/gouvernance.md), [journal des tests](docs/journal/README.md).
