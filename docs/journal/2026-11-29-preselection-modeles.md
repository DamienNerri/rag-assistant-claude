# 2026-11-29 — Présélection des modèles pour le Mac de Damien

## Contexte

Matériel : Mac Apple Silicon, 16 Go de mémoire unifiée. Le guide propose `llama3.2` (3B) pour développer, `mistral` (7B) pour les appels d'outils et `bge-m3` pour les embeddings. Cette entrée choisit les candidats à mesurer et fixe des valeurs par défaut provisoires.

**Rien n'est mesuré ici.** C'est une présélection faite à partir de sources publiques (liste en bas). Le banc d'essai (ticket « Banc d'essai des modèles ») la confirmera ou la corrigera sur le Mac.

## Contraintes du matériel

- Avec 16 Go, la puce graphique n'adresse par défaut qu'environ 11 Go : macOS garde le reste.
- Le LLM partage cette mémoire avec le modèle d'embeddings (environ 1 Go), Qdrant dans Docker et le code Python. On vise donc un LLM d'environ 7 Go au plus en 4 bits.
- La classe confortable sur 16 Go est celle des modèles récents de 7 à 9 milliards de paramètres en 4 bits.
- Depuis fin septembre 2026, Ollama fait tourner Qwen 3.5 et Gemma 4 sur MLX par défaut sur Apple Silicon, quand ils viennent de sa bibliothèque officielle. C'est un plus pour la vitesse.

## LLM candidats

| Tag Ollama | Taille indicative | Pourquoi le tester |
| --- | --- | --- |
| `qwen3.5:9b` | ~6,6 Go | Recommandé pour 8 à 16 Go. La famille Qwen domine les évaluations publiques d'appels d'outils (utile pour l'orchestrateur du TP 8). Mode réflexion à couper pour les réponses du RAG. |
| `ministral-3:8b` | ~6 Go | Famille Mistral 3 (décembre 2025, 3B/8B/14B), multilingue dont le français, appels d'outils, Apache 2.0. Successeur naturel du `mistral` du guide. |
| `gemma4:e4b` | 5 à 9,6 Go selon les sources | Rapide d'après les mesures publiées sur Mac 16 Go. Sa taille réelle en mémoire est à vérifier. |
| `llama3.2:3b` | ~2 Go | Référence du guide pour développer : rapide, mais plus faible. |
| `mistral:7b` | ~4,1 Go | Référence du guide pour les appels d'outils (TP 8). |

Écartés pour 16 Go : `gpt-oss:20b` (environ 14 Go, trop juste avec le reste) et tous les modèles de 24 milliards de paramètres ou plus.

## Embeddings candidats

| Tag Ollama | Dimensions | Pourquoi le tester |
| --- | --- | --- |
| `bge-m3` | 1024 | Le choix le plus sûr pour le français : multilingue, contexte de 8 192 tokens, environ 1,2 Go. Défaut du guide. |
| `qwen3-embedding:0.6b` | 1024 | Multilingue (plus de 100 langues), contexte de 32 000 tokens, très bon en recherche pour sa taille. Même dimension que `bge-m3` : on peut basculer sans toucher `EMBED_DIM`. |
| `embeddinggemma` | 768 | 300 millions de paramètres : le plus léger, contexte de 2 048 tokens. |
| `nomic-embed-text` | 768 | Référence : modèle étiqueté anglais. On s'attend à ce qu'il soit nettement moins bon en français, et le banc doit le montrer. |

## Valeurs par défaut provisoires

- `OLLAMA_MODEL=qwen3.5:9b` (réponses et orchestrateur)
- `EMBED_MODEL=bge-m3`, `EMBED_DIM=1024`
- Pour développer vite : `OLLAMA_MODEL=llama3.2` dans le `.env`.

## Ce que le banc mesurera sur le Mac

- **Vitesse** : temps de chargement, tokens par seconde, mémoire réellement occupée (`ollama ps`).
- **Qualité RAG** : bonnes réponses sur des questions de référence, et un « je ne trouve pas » correct quand la réponse n'est pas dans les documents.
- **Appels d'outils** : le bon outil, avec des arguments valides.
- **Embeddings** : hit@1, hit@3 et MRR sur des questions en français, y compris les pièges de numéros proches (4242 / 4244 / 4250).

Règle de choix : la meilleure qualité parmi les modèles qui tiennent en mémoire sans swap, puis la vitesse à qualité égale. Si le modèle d'embeddings change, il faut recalibrer le seuil de similarité.

## Sources

- localaimaster.com — Best LLM for a 16GB Mac : https://localaimaster.com/mac/best-llm-16gb-mac
- jonathansblog.co.uk — Best Local LLM for Mac: What Runs Well on 16GB : https://jonathansblog.co.uk/best-local-llm-for-mac-what-runs-well-on-16gb
- agenticwire.news — Ollama Qwen (tags et tailles) : https://www.agenticwire.news/article/ollama-qwen
- Towards AI — What Is the Best Local LLM for Mac in 2026? : https://pub.towardsai.net/what-is-the-best-local-llm-for-mac-in-2026-74997dc26341
- Docker — Which local model should I use for tool calling? : https://www.docker.com/blog/local-llm-tool-calling-a-practical-evaluation/
- Ollama — page BatiAI qwen3.5-9b (mesures sur Mac 16 Go) : https://ollama.com/batiai/qwen3.5-9b
- LM Studio — notes de version Ministral 3 : https://lmstudio.ai/blog/lmstudio-v0.3.33
- Ollama — bibliothèque ministral-3 : https://ollama.com/library/ministral-3:8b
- Analytics Vidhya — Best Local LLMs on a Mac mini in 2026 (gpt-oss:20b) : https://analyticsvidhya.com/blog/2026/09/best-local-llms-mac-mini-2026
- bestllmfor.com — Les meilleurs modèles d'embeddings en français : https://bestllmfor.com/guide/embeddings-francais-modeles/
- bestllmfor.com — BGE-M3 : https://bestllmfor.com/guide/bge-m3-embeddings-multilingues/
- arXiv 2607.23507 — Choosing a Text Embedding Model : https://arxiv.org/pdf/2607.23507
