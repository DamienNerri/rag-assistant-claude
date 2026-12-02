"""Données personnelles (TKT-36) : détection, masquage en entrée, en sortie et au journal."""

import importlib

import pytest
from fastapi.testclient import TestClient
from llama_index.core import Settings
from llama_index.core.llms import CompletionResponse
from sqlalchemy import select

from app import api, config, ingest, pii
from app.access import get_user
from app.agents import Orchestrator
from app.audit import JOURNAL, AuditLog
from app.loaders import make_document
from app.rag import RagEngine
from tests.test_agents import FauxMoteur, appel, modele
from tests.test_auth import RACINE, SECRET
from tests.test_clients import FakeNotion
from tests.test_rag import SpyLLM

EMAIL = "jean.dupont@exemple.fr"
IBAN = "FR76 3000 6000 0112 3456 7890 189"
SECU = "1 85 05 78 006 084 91"
CARTE = "4111 1111 1111 1111"


@pytest.mark.parametrize(("texte", "donnee", "type_", "marque"), [
    (f"Écrivez à {EMAIL} demain.", EMAIL, "e-mail", pii.EMAIL),
    ("Contact : compta@delage.example", "compta@delage.example", "e-mail", pii.EMAIL),
    ("Appelez le 06 12 34 56 78.", "06 12 34 56 78", "téléphone", pii.TELEPHONE),
    ("Standard : 01.99.00.10.01", "01.99.00.10.01", "téléphone", pii.TELEPHONE),
    ("Depuis l'étranger : +33 6 12 34 56 78", "+33 6 12 34 56 78", "téléphone", pii.TELEPHONE),
    ("Tél. 0612345678", "0612345678", "téléphone", pii.TELEPHONE),
    (f"Virement sur {IBAN} svp", IBAN, "IBAN", pii.IBAN),
    ("IBAN FR7630006000011234567890189.", "FR7630006000011234567890189", "IBAN", pii.IBAN),
    (f"Numéro de sécu : {SECU}", SECU, "sécurité sociale", pii.SECU),
    ("NIR 185057800608491", "185057800608491", "sécurité sociale", pii.SECU),
    (f"Carte {CARTE}, expire 12/27", CARTE, "carte bancaire", pii.CARTE),
    ("Carte 5555-5555-5555-4444", "5555-5555-5555-4444", "carte bancaire", pii.CARTE),
    # Corrections de la review 1
    (f"Carte {CARTE} 12/27 cvv 123", CARTE, "carte bancaire", pii.CARTE),
    ("Carte 4111.1111.1111.1111", "4111.1111.1111.1111", "carte bancaire", pii.CARTE),
    ("Amex 3782 822463 10005", "3782 822463 10005", "carte bancaire", pii.CARTE),
    ("IBAN fr76 3000 6000 0112 3456 7890 189", "fr76 3000 6000 0112 3456 7890 189", "IBAN",
     pii.IBAN),
    ("IBAN FR76-3000-6000-0112-3456-7890-189", "FR76-3000-6000-0112-3456-7890-189", "IBAN",
     pii.IBAN),
    # Corrections de la review 2 : mot ou cryptogramme collé, espaces insécables
    ("Virement BE68 5390 0754 7034 de Paul", "BE68 5390 0754 7034", "IBAN", pii.IBAN),
    ("Virement BE68539007547034 de Paul", "BE68539007547034", "IBAN", pii.IBAN),
    ("ES91 2100 0418 4502 0005 1332 et merci", "ES91 2100 0418 4502 0005 1332", "IBAN",
     pii.IBAN),
    (f"IBAN {IBAN} PAIEMENT", IBAN, "IBAN", pii.IBAN),
    (f"Carte {CARTE} 123", CARTE, "carte bancaire", pii.CARTE),
    ("Carte 4111-1111-1111-1111-123 merci", "4111-1111-1111-1111", "carte bancaire", pii.CARTE),
    ("Carte 4111\u00a01111\u00a01111\u00a01111", "4111\u00a01111\u00a01111\u00a01111",
     "carte bancaire", pii.CARTE),
    ("Tél 06\u202f12\u202f34\u202f56\u202f78", "06\u202f12\u202f34\u202f56\u202f78",
     "téléphone", pii.TELEPHONE),
    # Corrections de la review 3
    ("N° 1\u00a085\u00a005\u00a078\u00a0006\u00a0084\u00a091",
     "1\u00a085\u00a005\u00a078\u00a0006\u00a0084\u00a091", "sécurité sociale", pii.SECU),
    ("Tél +33\u00a06\u00a012\u00a034\u00a056\u00a078", "+33\u00a06\u00a012\u00a034\u00a056\u00a078",
     "téléphone", pii.TELEPHONE),
    ("Carte 4111111111111111123", "4111111111111111", "carte bancaire", pii.CARTE),
])

def test_chaque_type_detecte_et_masque(texte, donnee, type_, marque):
    assert pii.detecter(texte) == [type_]
    masque = pii.masquer(texte)
    assert donnee not in masque and marque in masque
    # Le reste du texte est gardé.
    assert masque == texte.replace(donnee, marque)


def test_deux_iban_a_la_suite():
    texte = f"BE68 5390 0754 7034 {IBAN} merci"
    assert pii.masquer(texte) == f"{pii.IBAN} {pii.IBAN} merci"
    assert pii.detecter(texte) == ["IBAN"]


# TKT-42 : un candidat rejeté (clé fausse) ne cache plus un IBAN valide placé dedans ou juste après.
@pytest.mark.parametrize(("texte", "attendu"), [
    (f"BE68 5390 0754 7035 {IBAN}", f"BE68 5390 0754 7035 {pii.IBAN}"),
    (f"Lot RH25 {IBAN}", f"Lot RH25 {pii.IBAN}"),
    (f"Lot RH25 {IBAN} merci", f"Lot RH25 {pii.IBAN} merci"),
    (f"BE68-5390-0754-7035 {IBAN}.", f"BE68-5390-0754-7035 {pii.IBAN}."),
])
def test_iban_apres_un_candidat_rejete(texte, attendu):
    assert pii.masquer(texte) == attendu
    assert pii.detecter(texte) == ["IBAN"]


# TKT-42 : deux IBAN collés sans séparateur, ou un IBAN après un « _ ».
@pytest.mark.parametrize(("texte", "attendu"), [
    (f"{IBAN}BE68 5390 0754 7034", f"{pii.IBAN}{pii.IBAN}"),
    (f"IBAN {IBAN}BE68 5390 0754 7034 merci", f"IBAN {pii.IBAN}{pii.IBAN} merci"),
    (f"BE68 5390 0754 7034{IBAN}", f"{pii.IBAN}{pii.IBAN}"),
    (f"réf_{IBAN}", f"réf_{pii.IBAN}"),
])
def test_iban_colles(texte, attendu):
    assert pii.masquer(texte) == attendu


@pytest.mark.parametrize("texte", [
    # Limites documentées (docs/gouvernance.md) : un IBAN suivi d'un mot collé de moins de
    # 4 caractères, ou deux IBAN collés sans aucun espace, dépassent la forme reconnue.
    f"{IBAN}ABC",
    "FR7630006000011234567890189BE68539007547034",
])
def test_iban_limites_connues(texte):
    assert pii.masquer(texte) == texte


def test_motifs_sans_remplacement_de_caracteres():
    # Les espaces sont insérés par f-string (_ESP), plus par .replace("_", …) : un « _ » dans un
    # motif resterait un « _ ».
    for motif in (pii._IBAN, pii._SECU, pii._TELEPHONE):
        assert pii._ESP in motif.pattern
    assert "+33" not in pii.masquer("Tél +33 (0) 6 12 34 56 78")
    assert pii.masquer("Tél 0033 6 12 34 56 78") == f"Tél {pii.TELEPHONE}"


@pytest.mark.parametrize("texte", [
    "Le contrat court du 2026-09-30 au 31/01/2027, à 14h30.",
    "Montant annuel : 12 000 € (2400 € par mois), TVA 20 %.",
    "Ticket INC-2026-0042 et TCK0001234 ; commande 1234567890.",
    "Version 4.2.1 du client VPN, port 8443, 3 jours de télétravail.",
    "Le plafond est de 25 euros par personne, 10 repas par mois.",
    "Référence 2026 0930 1234 5678 (pas une carte : clé de Luhn fausse).",
    "IBAN FR76 3000 6000 0112 3456 7890 188 (clé fausse).",
    "N° 1 85 05 78 006 084 92 (clé fausse).",
    "Écrire @support ou support@ dans le canal.",
    "SIRET 732 829 320 00074 et SIRET 73282932000074.",
    "Dossiers 4000 2000 3000 4000 5000.",
    "Horaires 08 30 12.00 13-30.",
    # TKT-42 : la reprise au caractère suivant ne crée pas de faux positif.
    "Lot RH25 du 2026-03-12, réf AB12 CD34 EF56 GH78, montant 1 234,56 €.",
    "Ticket INC2026 FR76 3000 6000 0112 3456 7890 188 (clé fausse).",
    "Codes FR76AB12CD34EF56GH78IJ90 et BE68 5390 0754 7035.",
    # Review 1 : seul l'IBAN reprend au caractère suivant ; une suite de groupes de chiffres
    # rejetée comme carte ne cache pas une carte qui passerait Luhn par hasard.
    "Dossiers 5471 4967 6411 9308 9798",
    "Réf 3614 8463 7386 3656 8583 0502 6470",
])
def test_pas_de_faux_positif(texte):
    assert pii.detecter(texte) == []
    assert pii.masquer(texte) == texte


def test_plusieurs_donnees_dans_un_meme_texte():
    texte = f"{EMAIL}, {IBAN}, {SECU}, {CARTE}, 06 12 34 56 78"
    assert pii.detecter(texte) == [
        "e-mail", "IBAN", "sécurité sociale", "carte bancaire", "téléphone",
    ]
    assert pii.masquer(texte) == (
        f"{pii.EMAIL}, {pii.IBAN}, {pii.SECU}, {pii.CARTE}, {pii.TELEPHONE}"
    )


def test_long_texte_sans_arobase_rapide():
    """La regex de l'e-mail ne réessaie pas à chaque position d'un long mot (review 1)."""
    import time

    texte = "a" * 100_000 + " " + "1" * 100_000
    debut = time.perf_counter()
    assert pii.masquer(texte) == texte
    assert time.perf_counter() - debut < 2  # l'ancienne regex mettait plus d'une minute


def test_secu_corse():
    corps = "269062A123456"  # 2 69 06 2A 123 456
    cle = 97 - int(corps.replace("2A", "19")) % 97
    texte = f"N° 2 69 06 2A 123 456 {cle:02d}"
    assert pii.detecter(texte) == ["sécurité sociale"]


@pytest.mark.parametrize(("fournisseur", "mode", "masquee"), [
    ("openai", "cloud", True), ("bedrock", "cloud", True), ("ollama", "cloud", False),
    ("ollama", "toujours", True), ("openai", "jamais", False),
])
def test_entree_selon_le_reglage(monkeypatch, fournisseur, mode, masquee):
    for nom in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING_V2",
                "LANGCHAIN_TRACING"):
        monkeypatch.delenv(nom, raising=False)
    monkeypatch.setattr(config, "LLM_PROVIDER", fournisseur)
    monkeypatch.setattr(config, "PII_ENTREE", mode)
    question = f"Quel client a l'adresse {EMAIL} ?"
    assert (EMAIL not in pii.entree(question)) is masquee


@pytest.mark.parametrize("variable", ["LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"])
def test_entree_masquee_si_le_tracage_sort_du_mac(monkeypatch, variable):
    """En local, le traçage LangSmith enverrait la question à ses serveurs (review 1)."""
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(config, "PII_ENTREE", "cloud")
    monkeypatch.setenv(variable, "true")
    assert EMAIL not in pii.entree(f"Mon adresse {EMAIL}")


def test_reglages_par_defaut_et_invalides(monkeypatch):
    assert (config.PII_ENTREE, config.PII_SORTIE, config.PII_JOURNAL) == ("cloud", False, True)
    monkeypatch.setenv("PII_ENTREE", "parfois")
    try:
        with pytest.raises(ValueError, match="PII_ENTREE"):
            importlib.reload(config)
    finally:
        monkeypatch.undo()
        importlib.reload(config)


# --- Entrée : le prompt envoyé au LLM -------------------------------------------------------

@pytest.fixture
def moteur_espion(mock_models, memory_backend, monkeypatch):
    documents = [make_document(
        f"Le client Delage paie par virement sur l'IBAN {IBAN}.", (1,),
        source="clients.md", niveau="public",
    )]
    monkeypatch.setattr(ingest, "load_all", lambda: documents)
    monkeypatch.setattr(config, "SIMILARITY_CUTOFF", 0.0)
    SpyLLM.prompts = []
    Settings.llm = SpyLLM()
    return RagEngine(reindex=True, configure_models=False, backend=memory_backend)


def test_prompt_cloud_sans_l_email_de_la_question(moteur_espion, monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "openai")
    question = f"Quel client a l'adresse {EMAIL} ?"
    moteur_espion.ask(question, get_user("alice"))
    [prompt] = Settings.llm.prompts
    assert EMAIL not in prompt
    assert f"Quel client a l'adresse {pii.EMAIL} ?" in prompt


def test_prompt_local_inchange_par_defaut(moteur_espion, monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    question = f"Quel client a l'adresse {EMAIL} ?"
    moteur_espion.ask(question, get_user("alice"))
    [prompt] = Settings.llm.prompts
    assert EMAIL in prompt


def test_embedding_garde_la_question_d_origine(moteur_espion, monkeypatch):
    """La recherche (locale) se fait sur la vraie question, seul le LLM voit la masquée."""
    monkeypatch.setattr(config, "LLM_PROVIDER", "openai")
    vues = []
    embed = Settings.embed_model
    original = type(embed)._get_query_embedding
    monkeypatch.setattr(
        type(embed), "_get_query_embedding",
        lambda self, requete: vues.append(requete) or original(self, requete),
    )
    moteur_espion.ask(f"Quel client a l'adresse {EMAIL} ?", get_user("alice"))
    assert vues and all(EMAIL in v for v in vues)


def test_recherche_locale_sur_la_question_d_origine(moteur_espion, monkeypatch):
    """Sans reranker llm, le retriever (dense, et BM25 en hybride) lit l'originale."""
    monkeypatch.setattr(config, "LLM_PROVIDER", "openai")
    from llama_index.core.base.base_retriever import BaseRetriever

    vues = []

    original = BaseRetriever.retrieve
    monkeypatch.setattr(
        BaseRetriever, "retrieve",
        lambda self, requete: vues.append(requete.query_str) or original(self, requete),
    )
    moteur_espion.ask(f"Quel client a l'adresse {EMAIL} ?", get_user("alice"))
    assert vues and all(EMAIL in v for v in vues)
    assert EMAIL not in Settings.llm.prompts[0]


def test_reranker_llm_voit_la_question_masquee(moteur_espion, monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "openai")
    monkeypatch.setattr(config, "RERANKER", "llm")
    from app import models

    monkeypatch.setattr(models, "get_llm", lambda: Settings.llm)
    vues = []
    embed = Settings.embed_model
    original = type(embed)._get_query_embedding
    monkeypatch.setattr(
        type(embed), "_get_query_embedding",
        lambda self, requete: vues.append(requete) or original(self, requete),
    )
    moteur_espion.ask(f"Quel client a l'adresse {EMAIL} ?", get_user("alice"))
    assert len(Settings.llm.prompts) == 2  # le reranker, puis la réponse
    assert all(EMAIL not in p for p in Settings.llm.prompts)
    assert vues and all(EMAIL in v for v in vues)  # l'embedding dense garde l'originale


def test_orchestrateur_cloud_sans_l_email(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "LLM_PROVIDER", "openai")
    moteur = FauxMoteur()
    orch = Orchestrator(
        moteur, get_user("alice"), AuditLog(f"sqlite:///{tmp_path / 'j.db'}"),
        modele(appel("agent_documents"), appel("rechercher_documents")),
    )
    question = f"Mon adresse {EMAIL} reçoit-elle la paie ?"
    orch.ask(question)
    vus = [str(m.content) for messages in orch.model.vus for m in messages]
    assert vus and not any(EMAIL in texte for texte in vus)
    assert any(pii.EMAIL in texte for texte in vus)


# --- Journal ---------------------------------------------------------------------------------

def _questions(journal: AuditLog) -> list[str]:
    with journal.engine.connect() as connexion:
        return list(connexion.execute(select(JOURNAL.c.question)).scalars())


def test_question_masquee_au_journal(tmp_path):
    journal = AuditLog(f"sqlite:///{tmp_path / 'j.db'}")
    journal.record("alice", f"Mon IBAN {IBAN} et mon mail {EMAIL} ?", ["documents"], [], 10)
    [question] = _questions(journal)
    assert IBAN not in question and EMAIL not in question
    assert question == f"Mon IBAN {pii.IBAN} et mon mail {pii.EMAIL} ?"


def test_journal_en_clair_si_coupe(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PII_JOURNAL", False)
    journal = AuditLog(f"sqlite:///{tmp_path / 'j.db'}")
    journal.record("alice", f"Mon mail {EMAIL} ?", [], [], 10)
    assert _questions(journal) == [f"Mon mail {EMAIL} ?"]


def test_question_de_l_orchestrateur_masquee_au_journal(tmp_path):
    journal = AuditLog(f"sqlite:///{tmp_path / 'j.db'}")
    orch = Orchestrator(
        FauxMoteur(), get_user("alice"), journal,
        modele(appel("agent_documents"), appel("rechercher_documents")),
    )
    orch.ask("Mon téléphone 06 12 34 56 78 est-il dans l'annuaire ?")
    assert _questions(journal) == [f"Mon téléphone {pii.TELEPHONE} est-il dans l'annuaire ?"]


# --- Sortie ----------------------------------------------------------------------------------

class LLMQuiRecopie(SpyLLM):
    """Recopie dans sa réponse l'IBAN qu'il a lu dans les extraits."""

    def complete(self, prompt, **kwargs):
        self.prompts.append(prompt)
        return CompletionResponse(text=f"Le virement se fait sur l'IBAN {IBAN}.")


@pytest.fixture
def api_sur_le_vrai_moteur(moteur_espion, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "JWT_SECRET", SECRET)
    monkeypatch.setattr(config, "ACCOUNTS_FILE", str(RACINE / "comptes.json"))
    Settings.llm = LLMQuiRecopie()
    journal = AuditLog(f"sqlite:///{tmp_path / 'api.db'}")
    app = api.create_app(moteur_espion, journal, modele(), FakeNotion())
    with TestClient(app) as client:
        jeton = client.post(
            "/token", data={"username": "alice", "password": "alice-demo-2026"}
        ).json()["access_token"]
        yield client, {"Authorization": f"Bearer {jeton}"}


def test_api_masque_l_iban_du_contexte_si_sortie_active(api_sur_le_vrai_moteur, monkeypatch):
    client, entetes = api_sur_le_vrai_moteur
    monkeypatch.setattr(config, "PII_SORTIE", True)
    reponse = client.post("/ask", json={"question": "Comment paie Delage ?"}, headers=entetes)
    assert reponse.status_code == 200
    assert IBAN in Settings.llm.prompts[0]  # l'IBAN était bien dans le contexte
    assert IBAN not in reponse.text
    assert reponse.json()["answer"] == f"Le virement se fait sur l'IBAN {pii.IBAN}."


def test_api_reponse_en_clair_par_defaut(api_sur_le_vrai_moteur):
    client, entetes = api_sur_le_vrai_moteur
    reponse = client.post("/ask", json={"question": "Comment paie Delage ?"}, headers=entetes)
    assert IBAN in reponse.json()["answer"]


def test_reponse_clients_masquee_si_sortie_active(monkeypatch, tmp_path):
    """Résultat d'outil (fiche client avec e-mail et téléphone) renvoyé sans réécriture."""
    monkeypatch.setattr(config, "PII_SORTIE", True)
    monkeypatch.setattr(config, "NOTION_DATABASE_ID", "base")
    monkeypatch.setattr(config, "NOTION_TOKEN", "")
    orch = Orchestrator(
        FauxMoteur(), get_user("chloe"), AuditLog(f"sqlite:///{tmp_path / 'j.db'}"),
        modele(appel("agent_clients"), appel("rechercher_clients", nom="Boulangeries Delage")),
        FakeNotion(),
    )
    reponse = orch.ask("Comment joindre Boulangeries Delage ?")
    assert "Delage" in reponse.text
    assert "compta@delage.example" not in reponse.text
    assert "01 99 00 10 01" not in reponse.text
    assert pii.EMAIL in reponse.text and pii.TELEPHONE in reponse.text
