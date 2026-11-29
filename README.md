# rag-assistant-claude

Assistant RAG local, construit ticket par ticket par un agent Claude à partir du guide « Construire un RAG local de A à Z ». C'est la version de l'agent : le dépôt `agentic-rag-assistant` reste celui où Damien suit le guide lui-même.

Le projet final répond aux questions sur des documents internes (PDF, scans, Word, Excel), une base helpdesk SQL et une base clients Notion interrogée en direct. Il s'appuie sur un orchestrateur multi-agents, une API protégée par JWT et un journal d'audit, et respecte les droits d'accès de chaque utilisateur.

## Suivi

- **Journal des tests** : [`docs/journal/`](docs/journal/), une entrée par ticket ou par mesure.
- **Choix des modèles** : présélection pour un Mac Apple Silicon 16 Go dans [`docs/journal/2026-11-29-preselection-modeles.md`](docs/journal/2026-11-29-preselection-modeles.md). Elle sera confirmée par le banc d'essai lancé sur le Mac.

Le README complet (architecture, stack, lancement, chiffres) arrive avec le dernier ticket.
