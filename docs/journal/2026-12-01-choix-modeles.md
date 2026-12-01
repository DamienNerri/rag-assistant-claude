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
python main.py -u bruno --agent -q "Quelle est la durée de la période d'essai d'un cadre ?"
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

### Swap et vitesse (hors banc)

Écritures sur le swap (`vm_stat`, « Swapouts ») pendant une génération de 200 tokens, contexte 8192, 20 s de pause entre deux modèles, trois tours en alternant l'ordre, autres applications ouvertes :

| Modèle | Tokens/s | Swap écrit |
| --- | --- | --- |
| qwen3.5:9b | 20.2, 20.5, 20.4 | 816, 400, 198 Mo |
| ministral-3:8b | 16.2, 16.2, 16.2 | 0, 0, 0 Mo |

Un premier essai (non alterné) donnait 1 Go pour qwen3.5 et 0 pour ministral. Au banc, ministral fait 10.3 tokens/s (TKT-18) et 11.94 (banc 3), avec les mêmes réglages (`num_ctx` 8192, `think` coupé) : **l'écart avec 16.2 n'est pas expliqué**, le seuil de 15 n'est donc pas établi pour lui. `vm_stat` est global (autres applications ouvertes) : les Mo ne sont pas attribuables au seul modèle ; gemma4, llama3.2 et mistral n'ont pas été mesurés en swap. Swap total du Mac de 7.9 à 13.8 Go pendant d'autres essais.

Commandes : `vm_stat | grep Swapouts` avant et après, et `POST /api/generate` (`num_predict` 200, `num_ctx` 8192, `think` false), `ollama stop` des deux modèles et 20 s de pause entre deux essais. Script jetable non conservé.

### Choix

- **RAG : `qwen3.5:9b` (inchangé). Validé par Damien le 2026-12-01.** Meilleure qualité au banc, à égalité avec ministral-3:8b (92 %, 24/26 chacun, un seul passage). De bout en bout, un seul passage sur un Qdrant jetable (32 chunks, embeddinggemma à 0,35) : les 14 questions avec réponse de `eval/questions.json`, jugées à la lecture, donnent 14/14 avec qwen3.5 et 13/14 avec ministral (première classe en train). Refus, 6 questions sans réponse (Pérou, salaire, Londres, service juridique, maternité, voitures) posées par alice et david : 12/12 pour ministral ; refait pour qwen3.5 par TKT-26 : 12/12 aussi (`2026-12-01-TKT-26.md`). Agent : période d'essai, et une multiplication, justes pour ministral ; période d'essai juste pour qwen3.5. Scripts jetables non conservés. Une question d'écart sur un passage : indice, pas preuve. Mais la règle du ticket demande « sans swap », et **ministral est le seul des deux à ne pas swapper**. Les deux critères ne désignent pas le même modèle : le statu quo est gardé, sans régression ; Damien a choisi de garder qwen3.5. Replis plus légers : ministral (6.2 Go, vitesse à vérifier), ou `llama3.2:3b` (3.0 Go, 21.6 tokens/s, qualité 88 %, outils 58 %, swap non mesuré).
- **Orchestrateur : `qwen3.5:9b`**, 100 % d'outils, à égalité avec ministral. Même modèle que le RAG : `OLLAMA_AGENT_MODEL` n'est pas ajouté, il ferait charger deux modèles.
- **Embedding : `embeddinggemma`**, meilleur MRR (0.97 contre 0.86 pour bge-m3) et plus léger.

### Seuil

- Scores embeddinggemma, 15 questions de référence (`eval/questions.json`) : plus faible avec réponse **0,3914**, sans réponse **0,4504** : chevauchement, comme avec bge-m3 (0,4913 et 0,5280).
- À 0,45 (ancien défaut), 3 des 14 questions avec réponse sont perdues (0.3914, 0.4290, 0.4480). À **0,35**, 14/14 et le refus correct : égal à bge-m3 à 0,45. Le refus vient du LLM, pas du seuil. `eval.calibrer_seuil` propose 0,39 : 0,35 garde une marge de 0,04 sous 0,3914, comme TKT-15 (0,45 sous 0,4913). « Capitale du Pérou » : 0,1181 avec embeddinggemma (0,2818 avec bge-m3), donc sous le seuil, comme l'annonce `docs/demo.md`.
- Droits (période d'essai, rh) : alice et chloe ne trouvent pas, bruno et david répondent « 4 mois », avec les deux embeddings.

## Ce qu'il faut refaire

1. Télécharger le modèle **avant** de réindexer : `ollama pull embeddinggemma`. Sans le modèle, la réindexation échoue ; depuis TKT-19, les vecteurs sont calculés avant de vider la base, donc l'index n'est pas perdu.
2. Dans un `.env` existant : `SIMILARITY_CUTOFF=0.35`, et, s'ils y sont, `EMBED_MODEL=embeddinggemma` et `EMBED_DIM=768` (l'ancien `.env.example` les contenait : sans cela, on resterait en bge-m3 sans erreur, avec un mauvais seuil).
3. Avec Docker, l'image contient les défauts : reconstruire avant de réindexer, sinon on réindexe en bge-m3 (`docker compose build api`, `docker compose stop api`, `docker compose run --rm api python main.py -u david --reindex -q ""`, puis `docker compose up -d --force-recreate api` : le `.env` n'est lu qu'à la création du conteneur). Hors Docker : `python main.py -u david --reindex -q ""`. Pour pgvector, `--reindex` recrée la table en 768.
4. Relancer `python -m eval.run_eval` et refaire les captures de `docs/demo.md` : fait par TKT-26.

## Comparaison

Entrée précédente : `2026-12-01-TKT-18.md`, 645 tests. Ici : 646, 1 de plus ; `ruff check .` OK, `pytest -q` en 11 s. Après mise à jour avec `main` (TKT-19 et TKT-22) : 654. Le nom de l'entrée est celui demandé par le ticket (`choix-modeles`).

- pgvector jetable (768 dimensions, 32 lignes) et orchestrateur `--agent` : période d'essai trouvée par bruno.
- Ancienne collection 1024 lue avec les nouveaux défauts : erreur Qdrant « Vector dimension error: expected dim: 1024, got 768 ». **Tant que la base n'est pas réindexée, toute question échoue.**

## Non vérifié avant la fusion

La vraie base (port 6333), volontairement non touchée.
