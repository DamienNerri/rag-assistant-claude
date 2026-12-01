# 2026-12-01 — TKT-7 : choix des modèles d'après les mesures du Mac

## Contexte

Ticket TKT-7. Choix à partir du banc complet de TKT-18 (`bench/results/2026-12-01-apple-m3-16go.json`, 31 questions, Apple M3, 16 Go). Changements : `EMBED_MODEL` passe de bge-m3 à embeddinggemma, `EMBED_DIM` de 1024 à 768, `SIMILARITY_CUTOFF` par défaut de 0.45 à 0.35. Le LLM ne change pas.

## Commandes lancées

```bash
ruff check .
pytest -q
# vrais essais : Qdrant jetable (127.0.0.1:6335, collection agent_test), traçage coupé
python main.py -u david --reindex -q ""
python -m eval.calibrer_seuil
python main.py -u alice -q "Quel jour la présence au bureau est-elle obligatoire ?"
```

## Résultats

### Comparatif

| LLM | Qualité RAG | Outils | Tokens/s | Mémoire |
| --- | --- | --- | --- | --- |
| qwen3.5:9b | 92% | 100% | 20.2 | 8.1 Go |
| ministral-3:8b | 92% | 100% | 10.3 | 6.2 Go |
| llama3.2:3b | 88% | 58% | 21.6 | 3.0 Go |
| gemma4:e4b | 85% | 92% | 23.1 | 9.5 Go |
| mistral:7b | 85% | 67% | 11.6 | 5.6 Go |

| Embedding | hit@1 | hit@3 | MRR | Taille |
| --- | --- | --- | --- | --- |
| embeddinggemma | 96% | 100% | 0.97 | 0.6 Go |
| bge-m3 | 77% | 96% | 0.86 | 1.2 Go |
| qwen3-embedding:0.6b | 81% | 88% | 0.85 | 0.6 Go |
| nomic-embed-text | 62% | 69% | 0.65 | 0.3 Go |

### Choix

- **RAG : `qwen3.5:9b`**. Meilleure qualité, à égalité avec ministral-3:8b (92 %), et 20.2 tokens/s contre 10.3 (seuil demandé : 15).
- **Orchestrateur : `qwen3.5:9b`** aussi, 100 % d'outils, à égalité avec ministral. Même modèle : `OLLAMA_AGENT_MODEL` n'est pas ajouté, il ferait charger deux modèles pour rien.
- **Embedding : `embeddinggemma`**, meilleur MRR (0.97 contre 0.86 pour bge-m3) et plus léger.

### Seuil

- Scores embeddinggemma, 15 questions de référence (`eval/questions.json`) : plus faible avec réponse **0,3914**, sans réponse **0,4504** : chevauchement, comme avec bge-m3 (0,4913 et 0,5280).
- À 0,45 (ancien défaut), 3 des 14 questions avec réponse sont perdues (0.3914, 0.4290, 0.4480). À **0,35**, 14/14 et le refus correct : égal à bge-m3 à 0,45. Le refus vient du LLM, pas du seuil.
- Droits (période d'essai, rh) : alice et chloe ne trouvent pas, bruno et david répondent « 4 mois », avec les deux embeddings.

### Le swap

Le swap du Mac passe de 7.9 à 13.8 Go pendant ces essais, avec d'autres applications ouvertes : « sans swap » n'est pas démontré, ni pour qwen3.5 ni pour les autres. qwen3.5 occupe 8.1 Go sur 16.

## Ce qu'il faut refaire

1. Dans le `.env` de Damien : `SIMILARITY_CUTOFF=0.35` (il contient 0.45, qui l'emporte sur le défaut).
2. Réindexer la base : 768 dimensions au lieu de 1024, l'ancienne collection ne convient plus.
3. Relancer `python -m eval.run_eval` et les essais Ragas, mesurés avec bge-m3.

## Comparaison

Entrée précédente : `2026-12-01-TKT-18.md`, 645 tests. Ici : 646, 1 de plus.

- pgvector jetable (768 dimensions, 32 lignes) et orchestrateur `--agent` : période d'essai trouvée par bruno.
- Ancienne collection 1024 lue avec les nouveaux défauts : erreur Qdrant « Vector dimension error: expected dim: 1024, got 768 ». **Tant que la base n'est pas réindexée, toute question échoue.**

## Non vérifié avant la fusion

La vraie base (port 6333), volontairement non touchée.
