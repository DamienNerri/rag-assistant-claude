# Gouvernance : données, conservation, AI Act, RGPD, choix du modèle

Document de travail, pas un avis juridique : les points marqués « à valider » relèvent du DPO ou du service juridique de l'entreprise qui déploie l'assistant.

## 1. Flux de données

| Donnée | Où elle va avec la configuration par défaut (`LLM_PROVIDER=ollama`) | Ce qui change avec un fournisseur cloud |
| --- | --- | --- |
| Documents (`documents/`) et helpdesk SQL | Découpés et vectorisés par Ollama sur la machine, stockés dans Qdrant (ou PostgreSQL/pgvector) en local. | Rien : les embeddings restent toujours locaux (`app/models.py`, `get_embed_model`). |
| Question et extraits retrouvés | Envoyés au LLM local (Ollama, `qwen3.5:9b`). Rien ne sort de la machine. La question ne part pas non plus chez Notion : l'agent Clients y relit toute la base, puis filtre en local (ligne suivante). | Envoyés au fournisseur : AWS Bedrock (`BEDROCK_MODEL_ID`, région `AWS_REGION`, `eu-north-1` par défaut) ou OpenAI (`OPENAI_MODEL`). |
| Base clients | Lue dans Notion (service cloud, par l'API) seulement quand l'agent Clients est appelé (rôle finance ou direction), jamais indexée. Notion héberge déjà ces données. | Les lignes trouvées partent aussi chez le fournisseur du LLM, dans la réponse de l'agent. |
| Journal d'audit | Base SQL locale (`AUDIT_DB_URL`, `audit.db`, ou le volume `audit` dans Docker). | Inchangé. |
| Traces LangSmith | Coupées (`LANGSMITH_TRACING=false`). | Si on les active, questions, extraits et réponses partent chez LangSmith. |

Choisir Bedrock ou OpenAI est donc un transfert de données vers un sous-traitant : contrat, région d'hébergement et durée de conservation chez le fournisseur sont à valider avant.

## 2. Données personnelles et protections

Données personnelles traitées :

- dans l'index : ce que contiennent les documents (l'annuaire `annuaire_et_baremes.xlsx`, la procédure d'arrivée). Le demandeur d'un ticket helpdesk n'est jamais lu (`app/loaders.py`) ;
- dans Notion : les contacts des clients (e-mail, téléphone), lus à la demande ;
- dans le journal d'audit : le login, le texte de chaque question (qui peut contenir n'importe quoi), les sources, la durée, les tokens ; pour un échec de connexion, le login tenté, l'adresse IP et le motif, jamais le mot de passe.

Protections en place :

- droits par niveau (`acces.json`) appliqués dans la recherche elle-même : un extrait interdit n'est jamais retrouvé, et la réponse est la même qu'un document soit absent ou interdit ;
- agents réservés à certains rôles (Clients pour finance, Audit pour direction) ;
- API : mots de passe hachés (Argon2), jeton JWT de durée limitée, débit limité sur `/token`, taille des requêtes bornée ;
- masquage des données personnelles (`app/pii.py`, TKT-36) : e-mail, téléphone français, IBAN, n° de sécurité sociale et carte bancaire, par motifs avec contrôle de la clé (IBAN, sécurité sociale, Luhn). Limites connues : les noms ne sont pas masqués, ni les cartes Diners de 14 chiffres (même longueur qu'un SIRET) ; une référence de 10 chiffres commençant par 0 est prise pour un téléphone ; un IBAN suivi d'un mot collé de moins de 4 caractères (« …189ABC »), ou deux IBAN collés sans aucun espace, restent en clair (deux IBAN collés écrits par groupes sont masqués, TKT-42) ; dans une longue suite de codes alphanumériques par groupes de 4, un morceau peut passer la clé de l'IBAN par hasard et être masqué (environ 1 cas sur 2 000 suites aléatoires). Trois réglages :
  - `PII_ENTREE` (`cloud` par défaut) : la question est masquée avant d'aller au LLM quand elle sort du Mac (LLM cloud, ou traçage LangSmith actif) ; `toujours` ou `jamais` pour forcer. La recherche, locale, garde la question d'origine (sauf le reranker `llm`, qui est un LLM). Avec `RERANKER=llm`, la recherche BM25 (mode hybride) lit aussi la question masquée. Les **extraits** envoyés au LLM cloud ne sont pas masqués. Avec le traçage LangSmith actif, même avec Ollama en local, les résultats des outils (extraits, lignes clients) et la réponse **non masquée** partent aussi chez LangSmith : le couper (`LANGSMITH_TRACING=false`) pour des données réelles. Conséquence : en cloud, l'agent Clients ne peut plus chercher un client par son e-mail ou son téléphone, et le RAG peut répondre « introuvable » à une question qui cite une adresse ;
  - `PII_SORTIE` (`false` par défaut) : la réponse (API et ligne de commande, RAG et agents) est masquée. Coupé par défaut, car l'annuaire interne contient des téléphones qu'un salarié a le droit de lire ;
  - `PII_JOURNAL` (`true` par défaut) : la question enregistrée au journal d'audit est masquée. Les questions enregistrées avant TKT-36 restent en clair (et l'outil `consultations` les affiche) jusqu'à leur purge.

## 3. Conservation du journal d'audit

- Durée : `AUDIT_RETENTION_JOURS`, 180 jours par défaut (6 mois), entre 1 et 3650. La CNIL recommande en général de garder des journaux de traçabilité de 6 mois à 1 an : la durée exacte est à fixer avec le DPO.
- Application : la commande `python -m scripts.purger_journal` supprime les questions et les échecs de connexion strictement plus vieux que cette durée (`--jours N` pour une autre durée). Dans Docker : `docker compose run --rm --no-deps api python -m scripts.purger_journal`.
- La purge est manuelle : il faut la planifier (cron, tâche de l'hébergeur). Une durée invalide (0, négative, plus de 3650) est refusée avec un message, sans rien supprimer.
- Les statistiques de l'agent Audit ne portent ensuite que sur ce qui reste.
- Avec SQLite, `DELETE` ne réécrit pas le fichier : les lignes supprimées peuvent rester lisibles dans les pages libres de `audit.db` jusqu'à un `VACUUM`, API arrêtée : `sqlite3 audit.db "VACUUM;"` sur le Mac ; dans Docker, où l'image n'a pas `sqlite3` et où la base est `/app/var/audit.db`, `docker compose run --rm --no-deps api python -c "import sqlite3; sqlite3.connect('/app/var/audit.db').execute('VACUUM')"`. À faire après une purge si l'effacement doit être effectif sur le disque.

## 4. AI Act

- Catégorie probable : un assistant documentaire interne, qui répond à partir de documents de l'entreprise, n'entre pas dans les usages interdits ni, a priori, dans les usages à haut risque de l'annexe III (recrutement, évaluation des salariés, accès au crédit…). Il relèverait alors du risque limité (obligations de transparence) ou minimal. **À valider** : utilisé pour décider d'un recrutement, d'une promotion ou de l'octroi d'un crédit à un client, il pourrait devenir à haut risque.
- Obligation principale qui peut en découler : la transparence (article 50), c'est-à-dire informer l'utilisateur qu'il échange avec une IA quand ce n'est pas évident. Citer les sources de chaque réponse, comme le fait l'assistant, n'est pas exigé par le texte mais permet de vérifier les réponses : bonne pratique.
- Maîtrise de l'IA : les personnes qui l'utilisent ou l'exploitent doivent être formées à ses limites (le modèle peut se tromper, voir la section 7 du README).
- Rôles : le fournisseur du modèle (Alibaba pour Qwen, Mistral, OpenAI) porte les obligations des modèles d'usage général. L'entreprise, qui construit l'assistant et le met en service sous son nom, est probablement à la fois fournisseur du système (c'est alors à elle d'informer les utilisateurs qu'ils échangent avec une IA) et déployeur. **À valider.**

## 5. RGPD

- Base légale envisageable : l'intérêt légitime de l'employeur (donner accès à la documentation interne), plutôt que le consentement, difficile à considérer comme libre entre employeur et salarié. **À valider** par le DPO, avec une mention d'information aux salariés.
- Droit d'accès : les données d'une personne se retrouvent par son login dans les tables `journal` (questions) et `echecs_connexion` (login tenté, adresse IP). Droit d'effacement : supprimer ses lignes dans ces deux tables (puis `VACUUM` sous SQLite) ; pour un document indexé, le retirer de `documents/` puis réindexer. Une personne citée dans le texte d'une question posée par quelqu'un d'autre ne se retrouve pas par login : il faut chercher dans le texte. Aucune commande dédiée n'existe encore : c'est une opération manuelle.
- Analyse d'impact (AIPD) : la CNIL et le CEPD la jugent probablement nécessaire dès que deux critères au moins sont réunis. Ici, plusieurs peuvent l'être en déploiement réel : personnes vulnérables (des salariés face à leur employeur), usage innovant (l'IA), surveillance de l'activité (le journal garde qui a demandé quoi), données sensibles (santé, RH détaillées), évaluation des salariés. Un déploiement interne réel, même entièrement local, demande donc probablement une AIPD. Pour la démonstration actuelle (données fictives), elle ne semble pas requise. Un fournisseur hors de l'Union européenne pose en plus la question des garanties de transfert (chapitre V du RGPD). **À valider.**
- Registre des traitements : l'assistant et son journal d'audit y sont à inscrire.

## 6. Validation d'un modèle

Aucun modèle ne change sans ces trois étapes :

1. **Banc d'essai** (`python -m bench.run`) sur la machine cible : qualité des réponses, appel des outils, vitesse, mémoire et swap (`docs/journal/2026-12-01-bench.md`).
2. **Évaluation Ragas** (`eval/run_eval.py`) sur les questions de référence : faithfulness, answer_relevancy, context_precision, context_recall, consignées dans MLflow et le journal des tests.
3. **Essais de bout en bout** : réponses justes, refus corrects sur les questions sans réponse, droits respectés pour chaque utilisateur.

Critères de refus : qualité ou appel d'outils plus bas que le modèle en place, refus incorrect (une réponse inventée au lieu de « Je ne trouve pas… »), fuite d'un document interdit, swap ou mémoire au-delà de ce que supporte la machine, ou modèle cloud sans contrat validé. Changer d'embedding oblige en plus à réindexer et à recalibrer le seuil.

Qui décide : le responsable du projet, sur la base de l'entrée de journal qui compare les mesures ; c'est ainsi qu'a été choisi `qwen3.5:9b` ([choix des modèles](journal/2026-12-01-choix-modeles.md)). Pour un passage chez un fournisseur cloud, le DPO et le responsable de la sécurité valident en plus le transfert de données.
