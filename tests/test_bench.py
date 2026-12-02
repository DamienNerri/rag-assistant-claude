"""Banc d'essai, sans Ollama : sysctl, API et modèles simulés."""

import json
import os
import signal
import time
from collections import Counter
from pathlib import Path

import httpx
import pytest
from llama_index.core.embeddings import MockEmbedding

from app import config
from app.loaders import HELPDESK_QUERY
from bench import client as module_client
from bench import materiel, mesures, rapport, run, scores
from bench.client import OllamaClient, OllamaError, est_cloud

GIO16 = 17179869184
NOTE_OCR = (
    "NORDELIA — Note de service n° 2026-14\n\nObjet : fermeture des locaux en fin d'année\n"
    "Une astreinte informatique est assurée au poste 4250, de 9h à 17h."
)


@pytest.fixture(autouse=True)
def aucun_vrai_qdrant(monkeypatch):
    """Un test qui viserait le Qdrant de la machine échoue, même s'il tourne."""
    import qdrant_client

    reel = qdrant_client.QdrantClient

    def seulement_en_memoire(*args, **kwargs):
        # pytest.fail est une BaseException : même mesurer_sans_arreter ne l'avale pas.
        if args != (":memory:",) or kwargs:
            pytest.fail("connexion à un vrai Qdrant interdite")
        return reel(*args, **kwargs)

    monkeypatch.setattr(qdrant_client, "QdrantClient", seulement_en_memoire)


@pytest.fixture(autouse=True)
def reglages(monkeypatch):
    """Le banc change ces réglages : on les remet après chaque test."""
    for nom in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.delenv(nom, raising=False)
        monkeypatch.delenv(nom.lower(), raising=False)
    for nom in ("OLLAMA_MODEL", "EMBED_MODEL", "LLM_PROVIDER", "SIMILARITY_CUTOFF"):
        monkeypatch.setattr(config, nom, getattr(config, nom))
    for nom in ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING",
                "LANGCHAIN_TRACING_V2", "NO_PROXY", "no_proxy"):
        monkeypatch.setenv(nom, "")
    monkeypatch.setattr(config, "OLLAMA_HOST", "http://localhost:11434")


def faux_client(handler):
    return OllamaClient(transport=httpx.MockTransport(handler))


# --- Matériel et filtre ------------------------------------------------------
def test_lire_materiel_depuis_sysctl():
    sorties = {"machdep.cpu.brand_string": "Apple M3", "hw.memsize": str(GIO16)}
    lu = materiel.lire_materiel("0.40.16", sysctl=sorties.get)

    assert (lu.puce, lu.memoire_go, lu.ollama) == ("Apple M3", 16, "0.40.16")


@pytest.mark.parametrize(("taille", "garde"), [(6.6, True), (9.6, True), (14.0, False)])
def test_filtre_memoire_16_go(taille, garde):
    raison = materiel.raison_trop_gros(taille, GIO16)
    assert (raison is None) is garde
    if not garde:
        assert "14.0 Go" in raison and "limite 10.0 Go" in raison


# --- Scores ------------------------------------------------------------------
def test_hit_et_mrr():
    rangs = [1, 3, None, 2]
    assert scores.hit_a(rangs, 1) == 0.25
    assert scores.hit_a(rangs, 3) == 0.75
    assert scores.mrr(rangs) == pytest.approx((1 + 1 / 3 + 1 / 2) / 4)


def test_rang_attendu_verifie_source_et_section():
    chunks = [
        ("## Congés\n25 jours", {"source": "a.md"}),
        ("## Télétravail\n3 jours", {"source": "b.md"}),
        ("## Télétravail\n3 jours", {"source": "a.md"}),
    ]
    assert scores.rang_attendu(chunks, "a.md", "télétravail") == 3
    assert scores.rang_attendu(chunks, "a.md", "Frais") is None


@pytest.mark.parametrize(("texte", "meta", "attendus"), [
    ("## Congés\nPaie", {"header_path": "/Guide/"}, {"conges"}),
    ("Paie", {"section": "Le premier mois"}, {"le premier mois"}),
    ("Annuaire — Service : Paie ; Poste : 4244", {"onglet": "Annuaire"}, {"paie"}),
    ("Charte\n1. Mots de passe\nUn\n2. Matériel\nDeux", {"page": 1},
     {"mots de passe", "materiel"}),
    (NOTE_OCR, {"page": 1}, {"fermeture des locaux en fin d'annee"}),
])
def test_titres_selon_le_format(texte, meta, attendus):
    assert scores.titres(texte, meta) == attendus


def test_section_comparee_au_titre_et_non_en_sous_chaine():
    # « Paie » est dans le texte et dans un titre plus long, mais n'est le titre d'aucun chunk.
    chunks = [("## Service Paie\nPaie : 4244", {"source": "a.md"}),
              ("Annuaire — Service : RH ; Poste : Paie", {"source": "a.md", "onglet": "x"})]
    assert scores.rang_attendu(chunks, "a.md", "Paie") is None


def reponse_attendue(debut):
    questions = json.loads((run.RACINE / "questions.json").read_text(encoding="utf-8"))
    [trouvee] = [q for q in questions if q["question"].startswith(debut)]
    return trouvee


@pytest.mark.parametrize(("debut", "texte", "juste"), [
    ("Nous sommes le 28", "Appelez le 4250 (et non le 4242), jusqu'à 17 heures.", 1),
    ("Nous sommes le 28", "Appelez la hotline au 4242, jusqu'à 19h.", 0),
    ("Puis-je brancher", "Non, seules les clés chiffrées sont autorisées.", 1),
    ("Puis-je brancher", "Oui, votre clé USB non chiffrée peut servir.", 0.5),
    ("Je ne suis pas cadre", "4 mois pour les cadres, 2 mois pour vous.", 1),
    ("Sur ma fiche", "Le service Paie, poste 4244, jusqu'à 12 heures.", 1),
    ("À quelle heure est l'accueil", "À 9 heures.", 1),
    ("On m'a volé", "Sous 24h.", 1),
    ("Dans quelle classe", "En 2nde classe.", 1),
    ("À quelle heure et quel jour", "Le 02 janvier à 8h30.", 1),
    ("Sur ma fiche", "Pour votre fiche de paie, contactez Hugo Lambert, 4244, 12h.", 2 / 3),
])
def test_bareme_juste_pour_les_formulations_courantes(debut, texte, juste):
    assert scores.score_reponse(reponse_attendue(debut), texte) == pytest.approx(juste)


def test_aucun_outil_attendu():
    assert scores.outil_correct([], {"outil": None})
    appel = {"name": "calculer", "args": {"expression": "1+1"}}
    assert not scores.outil_correct([appel], {"outil": None})


def test_demandes_d_outils_assez_nombreuses_et_certaines_sans_outil():
    assert len(mesures.DEMANDES_OUTILS) >= 10
    assert sum(d["outil"] is None for d in mesures.DEMANDES_OUTILS) >= 3


@pytest.mark.parametrize(
    ("texte", "mots", "score"),
    [
        ("Vous avez trois jours.", ["3|trois"], 1.0),
        ("Le poste est le 4250.", ["25|vingt-cinq"], 0.0),
        ("Appelez le poste 4244.", ["4242"], 0.0),
        ("Dans EXPENSIA, avant le 5.", ["5", "expensia"], 1.0),
        ("Dans Expensia.", ["5", "expensia"], 0.5),
        ("À 9 h", ["9h|9 h"], 1.0),
    ],
)
def test_score_mots_cles(texte, mots, score):
    assert scores.score_mots_cles(texte, mots) == score


def test_score_sans_reponse_exige_le_message_exact():
    question = {"source": None, "mots_cles": []}
    assert scores.score_reponse(question, config.NOT_FOUND) == 1
    assert scores.score_reponse(question, "La capitale est Lima.") == 0


@pytest.mark.parametrize(
    ("expression", "attendu"),
    [("137 * 24", 3288), ("137 x 24", 3288), ("1 250 + 399", 1649), ("3 * 49,90 €", 149.7),
     ("3 * 49,90 euros", 149.7),
     ("(18 + 24) x 3", 126), ("3 x (18 + 24)", 126), ("137 X 24", 3288),
     ("(2+3)*4", 20), ("-5 + 2,5", -2.5),
     ("__import__('os')", None), ("2 ** 9999", None), ("1/0", None), ("abc", None)],
)
def test_calculer_expression_sans_eval(expression, attendu):
    assert scores.calculer_expression(expression) == (attendu and pytest.approx(attendu))


def test_outil_correct():
    attendu = {"outil": "calculer", "argument": "expression", "resultat": 3288}
    bon = {"name": "calculer", "args": {"expression": "137*24"}}
    assert scores.outil_correct([bon], attendu)
    assert not scores.outil_correct([bon, bon], attendu)
    assert not scores.outil_correct([], attendu)
    assert not scores.outil_correct([{"name": "calculer", "args": {"expression": 3288}}], attendu)
    assert not scores.outil_correct([{"name": "calculer", "args": {"x": "137*24"}}], attendu)
    ville = {"outil": "rechercher_clients", "argument": "ville", "texte": "lyon"}
    appel = {"name": "rechercher_clients", "args": {"ville": "Lyon"}}
    assert scores.outil_correct([appel], ville)


# --- Client Ollama -----------------------------------------------------------
def test_client_generer_memoire_et_modeles():
    recus = []

    def handler(requete):
        recus.append((requete.url.path, requete.content))
        if requete.url.path == "/api/generate":
            return httpx.Response(200, json={"load_duration": 2_000_000_000, "eval_count": 100,
                                             "eval_duration": 4_000_000_000})
        if requete.url.path == "/api/ps":
            return httpx.Response(200, json={"models": [{"name": "m:1", "size": 7_000_000_000}]})
        return httpx.Response(200, json={"models": [
            {"name": "m:1", "size": 5}, {"name": "gros:120b-cloud", "size": 0},
            {"name": "distant:1", "size": 1, "remote_host": "https://ollama.com"}]})

    client = faux_client(handler)
    assert list(client.modeles()) == ["m:1"]
    mesure = mesures.mesurer_vitesse(client, "m:1", essais=2)

    assert mesure == {"chargement_s": 2.0, "tokens_s": 25.0, "memoire_octets": 7_000_000_000}
    corps = [json.loads(c) for p, c in recus if p == "/api/generate"]
    assert corps[0] == {"model": "m:1", "keep_alive": 0}  # déchargé avant la mesure à froid
    assert all(c["think"] is False for c in corps[1:])


def test_client_injoignable_message_clair(capsys):
    def handler(requete):
        raise httpx.ConnectError("refusé", request=requete)

    assert run.main([], client=faux_client(handler)) == 1
    assert "Ollama ne répond pas" in capsys.readouterr().out


@pytest.mark.parametrize("hote", ["http://exemple.fr:11434", "https://ollama.com", "10.0.0.5:1"])
def test_serveur_distant_refuse(hote, monkeypatch, capsys):
    monkeypatch.setattr(config, "OLLAMA_HOST", hote)
    with pytest.raises(OllamaError):
        OllamaClient()
    assert run.main([]) == 1
    assert "OLLAMA_HOST refusé" in capsys.readouterr().out


@pytest.mark.parametrize("hote", ["localhost:11434", "http://127.0.0.1:11434/"])
def test_serveur_local_accepte(hote):
    assert module_client.base_locale(hote).startswith("http://")


@pytest.mark.parametrize("hote", ["http://evil.com\\@localhost", "http://a@localhost",
                                  "https://localhost", "http://localhost:abc", "http://[::1"])
def test_adresse_ambigue_refusee(hote):
    with pytest.raises(OllamaError):
        module_client.base_locale(hote)


def test_hotes_locaux_seulement_et_port_par_defaut():
    assert module_client.HOTES_LOCAUX == {"localhost", "127.0.0.1", "::1"}
    assert module_client.base_locale("127.0.0.1") == "http://127.0.0.1:11434"
    assert module_client.base_locale("http://[::1]:1234") == "http://[::1]:1234"


def test_modeles_cloud_proxy_et_tracage_coupes(monkeypatch):
    assert est_cloud("gpt-oss:120b-cloud") and est_cloud("x:CLOUD") and not est_cloud("m:8b")
    monkeypatch.setattr(config, "LLM_PROVIDER", "openai")
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("ALL_PROXY", "socks5://127.0.0.1:1")
    run.isoler()
    assert config.LLM_PROVIDER == "ollama"
    for nom in ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING",
                "LANGCHAIN_TRACING_V2"):
        assert os.environ[nom] == "false"
    assert "ALL_PROXY" not in os.environ and "localhost" in os.environ["NO_PROXY"]


def test_main_isole_avant_de_creer_le_client(monkeypatch, banc):
    monkeypatch.setattr(config, "LLM_PROVIDER", "openai")
    assert run.main(["--rapide"], client=faux_client(api_complete)) == 0
    assert config.LLM_PROVIDER == "ollama"


def test_client_sans_proxy_ni_redirection(monkeypatch):
    vus = []
    reel = httpx.Client

    def espion(**kwargs):
        vus.append(kwargs)
        return reel(**kwargs)

    monkeypatch.setattr(module_client.httpx, "Client", espion)
    client = faux_client(lambda r: httpx.Response(307, headers={"location": "http://evil.com"}))
    assert vus[0]["trust_env"] is False and not vus[0].get("follow_redirects")
    with pytest.raises(httpx.HTTPError):
        client.version()


def test_clients_llm_et_embeddings_sans_redirection():
    import ollama

    from app.models import get_chat_model, get_embed_model, get_llm

    assert get_llm().async_client._client.follow_redirects is False
    for client in (get_llm().client, get_chat_model()._client, get_embed_model()._client):
        assert isinstance(client, ollama.Client)
        assert client._client.follow_redirects is False


def test_candidats_sans_modele_cloud():
    import tomllib

    candidats = tomllib.loads((run.RACINE / "candidats.toml").read_text(encoding="utf-8"))
    tags = [c["tag"] for c in candidats["llm"]]
    assert tags == ["qwen3.5:9b", "ministral-3:8b", "gemma4:e4b", "llama3.2:3b", "mistral:7b"]
    assert [c["tag"] for c in candidats["embed"]] == [
        "bge-m3", "qwen3-embedding:0.6b", "embeddinggemma", "nomic-embed-text"]
    for entree in candidats["llm"] + candidats["embed"]:
        assert not est_cloud(entree["tag"]) and entree["taille_go"] > 0


# --- Questions ---------------------------------------------------------------
def test_questions_valides_et_filtrees(tmp_path, monkeypatch):
    questions = json.loads((run.RACINE / "questions.json").read_text(encoding="utf-8"))
    assert len(questions) >= 15
    assert any(q["source"] is None for q in questions)
    mots = {m for q in questions for m in q["mots_cles"]}
    assert {"4242", "4244", "4250"} <= mots
    for q in questions:
        assert (q["source"] is None) == (not q["mots_cles"])
        assert (q["source"] is None) == (q["section"] is None)
    (tmp_path / "exemple_guide_interne.md").write_text("x", encoding="utf-8")
    (tmp_path / "charte_informatique.pdf").write_bytes(b"x")
    monkeypatch.delitem(mesures.LOADERS, ".pdf")  # un format que l'application ne lirait pas
    gardees, ignorees = mesures.garder_questions(questions, tmp_path)

    assert {q["source"] for q in gardees} == {"exemple_guide_interne.md", None}
    raisons = {i["raison"] for i in ignorees}
    assert "charte_informatique.pdf : format pas encore lu par l'application" in raisons
    assert "procedure_arrivee.docx absent" in raisons


def test_chaque_question_a_un_titre_exact_dans_les_vrais_documents():
    """Tous les formats ; le scan est remplacé par son texte (pas de Tesseract dans la CI)."""
    from pathlib import Path

    from app.ingest import split
    from app.loaders import load_docx, load_pdf, load_text, load_xlsx

    dossier = Path(config.DOCUMENTS_DIR)
    documents = [
        *load_text(dossier / "exemple_guide_interne.md"),
        *load_pdf(dossier / "charte_informatique.pdf"),
        *load_docx(dossier / "procedure_arrivee.docx"),
        *load_xlsx(dossier / "annuaire_et_baremes.xlsx"),
    ]
    chunks = [(n.get_content(), n.metadata) for n in split(documents)]
    chunks.append((NOTE_OCR, {"source": "note_service_scannee.pdf", "page": 1}))
    questions = json.loads((run.RACINE / "questions.json").read_text(encoding="utf-8"))
    for q in (q for q in questions if q["source"] is not None):
        assert scores.rang_attendu(chunks, q["source"], q["section"]), q["question"]


# --- Mesures -----------------------------------------------------------------
def test_mesurer_embedding(tmp_path, monkeypatch):
    (tmp_path / "a.md").write_text("# A\n\n## Frais\n\nTexte.", encoding="utf-8")
    monkeypatch.setattr(config, "DOCUMENTS_DIR", str(tmp_path))
    questions = [{"question": "q", "source": "a.md", "section": "Frais", "mots_cles": ["x"]}]
    mesure = mesures.mesurer_embedding("faux", questions, MockEmbedding(embed_dim=8))
    assert mesure["hit@3"] == 1.0 and mesure["mrr"] > 0 and mesure["indexation_s"] >= 0


def test_mesurer_rag_separe_reponses_et_refus():
    questions = [
        {"question": "a", "source": "a.md", "section": "s", "mots_cles": ["3|trois"]},
        {"question": "b", "source": "a.md", "section": "s", "mots_cles": ["9"]},
        {"question": "c", "source": None, "section": None, "mots_cles": []},
    ]
    reponses = {"a": "trois", "b": "rien", "c": config.NOT_FOUND}
    mesure = mesures.mesurer_rag("m", "e", questions, poser=reponses.get)
    assert mesure["rag"] == 0.5 and mesure["sans_reponse"] == 1.0
    assert mesure["details_rag"][1] == {"question": "b", "note": 0, "reponse": "rien"}


def test_mesurer_outils_compte_les_bons_appels():
    class Faux:
        def bind_tools(self, outils):
            assert {o.name for o in outils} == {"calculer", "rechercher_clients"}
            return self

        def invoke(self, demande):
            appels = {"Liste les clients situés à Lyon.": [
                {"name": "rechercher_clients", "args": {"ville": "Lyon"}}]}
            return type("R", (), {"tool_calls": appels.get(demande, [])})()

    # Un appel juste (Lyon), et les demandes sans outil : le faux n'appelle rien d'autre.
    sans = sum(d["outil"] is None for d in mesures.DEMANDES_OUTILS)
    attendu = (1 + sans) / len(mesures.DEMANDES_OUTILS)
    mesure = mesures.mesurer_outils("m", Faux())
    assert mesure["outils"] == attendu
    assert sum(d["bon"] for d in mesure["details_outils"]) == 1 + sans


def test_delai_interrompt_meme_un_except_exception():
    with pytest.raises(mesures.DelaiDepasse):
        with mesures.delai(0.05):
            try:
                time.sleep(2)
            except Exception:  # noqa: S110 - une bibliothèque qui avalerait l'erreur
                pass


# --- Orchestration -----------------------------------------------------------
MODELES = [{"name": "bge-m3:latest", "size": 1_157_672_605},
           {"name": "llama3.2:latest", "size": 2_019_393_189}]


def api_complete(requete):
    chemin = requete.url.path
    if chemin == "/api/version":
        return httpx.Response(200, json={"version": "0.40.16"})
    if chemin == "/api/tags":
        return httpx.Response(200, json={"models": MODELES})
    if chemin == "/api/ps":
        return httpx.Response(200, json={"models": [{"name": "llama3.2:latest", "size": 3}]})
    return httpx.Response(200, json={"load_duration": 1, "eval_count": 5, "eval_duration": 10**9})


@pytest.fixture
def banc(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RESULTATS", tmp_path / "results")
    monkeypatch.setattr(run, "JOURNAL", tmp_path / "journal")
    monkeypatch.setattr(materiel, "_sysctl", lambda c: "Apple M3" if "cpu" in c else str(GIO16))
    monkeypatch.setattr(run, "lire_materiel", lambda version: materiel.lire_materiel(
        version, sysctl=materiel._sysctl))
    monkeypatch.setattr(mesures, "mesurer_embedding", lambda nom, q: {
        "hit@1": 1.0, "hit@3": 1.0, "mrr": 1.0, "indexation_s": 0.1, "requete_s": 0.01})
    monkeypatch.setattr(mesures, "mesurer_outils", lambda nom: {"outils": 0.8})
    monkeypatch.setattr(mesures, "mesurer_rag", lambda *a: {
        "rag": 0.9, "sans_reponse": 1.0, "reponse_s": 2.0})
    return tmp_path


def test_banc_complet_ecrit_les_sorties(banc):
    assert run.main(["--rapide"], client=faux_client(api_complete)) == 0

    [brut] = (banc / "results").glob("*.json")
    assert brut.name.endswith("-apple-m3-16go.json")
    resultats = json.loads(brut.read_text(encoding="utf-8"))
    assert [x["tag"] for x in resultats["llm"]] == ["llama3.2:3b"]  # trouvé par son alias
    assert resultats["llm"][0]["tokens_s"] == 5
    raisons = {i["tag"]: i["raison"] for i in resultats["ignores"]}
    assert raisons["qwen3.5:9b"] == "non installé : ollama pull qwen3.5:9b"
    assert [p.name for p in (banc / "journal").iterdir()] == [f"{resultats['date']}-bench.md"]
    texte = next((banc / "results").glob("*.md")).read_text(encoding="utf-8")
    assert "| llama3.2:3b | 2.0 Go |" in texte
    assert "90%" in texte and "qwen3.5:9b" in texte


def test_un_modele_en_echec_n_arrete_pas_le_banc(banc, monkeypatch):
    def outils(nom):
        raise RuntimeError("cassé")

    monkeypatch.setattr(mesures, "mesurer_outils", outils)
    assert run.main(["--rapide"], client=faux_client(api_complete)) == 0
    resultats = json.loads(next((banc / "results").glob("*.json")).read_text(encoding="utf-8"))
    assert resultats["llm"][0]["erreur"] == "RuntimeError : cassé"
    assert resultats["llm"][0]["tokens_s"] == 5  # les mesures déjà faites sont gardées
    assert resultats["embeddings"][0]["mrr"] == 1.0


def test_delai_depasse_est_note(banc, monkeypatch):
    monkeypatch.setattr(config, "BENCH_TIMEOUT", 0.05)
    monkeypatch.setattr(mesures, "mesurer_outils", lambda nom: time.sleep(2))
    run.main(["--rapide"], client=faux_client(api_complete))
    resultats = json.loads(next((banc / "results").glob("*.json")).read_text(encoding="utf-8"))
    assert "dépassé" in resultats["llm"][0]["erreur"]


def test_filtre_trop_gros_cloud_et_pull_impossible():
    def handler(requete):
        return httpx.Response(200, text='{"error": "introuvable"}\n')

    choisis = [{"type": "llm", "tag": "enorme:70b", "nom": "enorme:70b", "taille_go": 40.0},
               {"type": "llm", "tag": "x:120b-cloud", "nom": None, "taille_go": None},
               {"type": "llm", "tag": "inconnu:1b", "nom": None, "taille_go": 1.0}]
    gardes, ignores = run.filtrer(choisis, GIO16, faux_client(handler), pull=True)

    assert gardes == []
    raisons = [i["raison"] for i in ignores]
    assert "trop gros" in raisons[0] and "cloud" in raisons[1]
    assert "téléchargement impossible" in raisons[2]


def test_pull_telecharge_seulement_sur_demande():
    appels = []

    def handler(requete):
        appels.append((requete.url.path, json.loads(requete.content)))
        return httpx.Response(200, text='{"status": "success"}\n')

    def choix():
        return [{"type": "llm", "tag": "m:1b", "nom": None, "taille_go": 1.0}]

    def handler_avec_fiche(requete):
        if requete.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "m:1b", "size": 10**9}]})
        return handler(requete)

    _, ignores = run.filtrer(choix(), GIO16, faux_client(handler), pull=False)
    assert appels == [] and ignores[0]["raison"] == "non installé : ollama pull m:1b"
    gardes, _ = run.filtrer(choix(), GIO16, faux_client(handler_avec_fiche), pull=True)
    assert appels == [("/api/pull", {"model": "m:1b"})] and gardes[0]["nom"] == "m:1b"


def test_pull_verifie_la_fiche_reelle():
    """Après téléchargement : un modèle cloud ou trop gros n'est jamais mesuré."""
    def handler_avec(fiche):
        def handler(requete):
            if requete.url.path == "/api/pull":
                return httpx.Response(200, text='{"status": "success"}\n')
            return httpx.Response(200, json={"models": [fiche]})
        return handler

    def choix(taille=1.0):
        return [{"type": "llm", "tag": "m:1b", "nom": None, "taille_go": taille}]

    cloud = {"name": "m:1b", "size": 1, "remote_host": "https://ollama.com:443"}
    _, ignores = run.filtrer(choix(), GIO16, faux_client(handler_avec(cloud)), pull=True)
    assert "absent de la liste locale" in ignores[0]["raison"]
    gros = {"name": "m:1b", "size": 40 * 10**9}
    _, ignores = run.filtrer(choix(), GIO16, faux_client(handler_avec(gros)), pull=True)
    assert "trop gros" in ignores[0]["raison"]
    appels = []

    def espion(requete):
        appels.append(requete.url.path)
        return handler_avec(gros)(requete)

    _, ignores = run.filtrer(choix(None), GIO16, faux_client(espion), pull=True)
    assert "taille inconnue" in ignores[0]["raison"]
    assert appels == []  # refusé AVANT tout téléchargement


def test_pull_reponse_illisible_n_arrete_pas_le_banc():
    client = faux_client(lambda r: httpx.Response(200, text="pas du json\n"))
    choisis = [{"type": "llm", "tag": "m:1b", "nom": None, "taille_go": 1.0}]
    _, ignores = run.filtrer(choisis, GIO16, client, pull=True)
    assert "téléchargement impossible" in ignores[0]["raison"]


def test_ctrl_c_ecrit_les_mesures_deja_faites(banc, monkeypatch):
    def interrompre(nom):
        raise KeyboardInterrupt

    monkeypatch.setattr(mesures, "mesurer_outils", interrompre)
    monkeypatch.setattr(run, "nettoyer", lambda *a: pytest.fail("pas de nettoyage"))
    assert run.main(["--nettoyer"], client=faux_client(api_complete)) == 0
    resultats = json.loads(next((banc / "results").glob("*.json")).read_text(encoding="utf-8"))
    assert resultats["interrompu"] is True and resultats["embeddings"]
    # Le LLM interrompu reste visible, en échec.
    [ligne] = resultats["llm"]
    assert (ligne["tag"], ligne["erreur"]) == ("llama3.2:3b", "banc interrompu")


def test_json_precedent_incomplet_n_arrete_pas_l_ecriture(banc):
    (banc / "results").mkdir()
    (banc / "results" / "vieux.json").write_text(json.dumps({
        "materiel": {"puce": "Apple M3", "memoire_go": 16}, "llm": None, "date": "2026-01-01"}))
    assert run.main(["--rapide"], client=faux_client(api_complete)) == 0
    assert len(list((banc / "results").glob("*.json"))) == 2
    texte = next((banc / "journal").glob("*.md")).read_text(encoding="utf-8")
    assert "Banc précédent illisible" in texte


def test_adresse_ollama_normalisee_pour_les_bibliotheques(banc, monkeypatch):
    monkeypatch.setattr(config, "OLLAMA_HOST", "http://localhost")
    run.main(["--rapide"], client=faux_client(api_complete))
    assert config.OLLAMA_HOST == "http://localhost:11434"


def test_options_llm_et_embed(banc):
    run.main(["--rapide", "--llm", "absent:1b"], client=faux_client(api_complete))
    resultats = json.loads(next((banc / "results").glob("*.json")).read_text(encoding="utf-8"))
    assert resultats["llm"] == [] and resultats["embedding_rag"] == "bge-m3"
    assert [i["tag"] for i in resultats["ignores"] if i["type"] == "llm"] == ["absent:1b"]


@pytest.mark.parametrize("delai", [0, -1, float("nan"), float("inf")])
def test_delai_nul_refuse(banc, monkeypatch, capsys, delai):
    monkeypatch.setattr(config, "BENCH_TIMEOUT", delai)
    assert run.main([], client=faux_client(api_complete)) == 1
    assert "BENCH_TIMEOUT" in capsys.readouterr().out


def test_delai_restaure_le_gestionnaire_et_la_minuterie():
    avant = signal.getsignal(signal.SIGALRM)
    with mesures.delai(5):
        assert signal.getitimer(signal.ITIMER_REAL)[0] > 0
    assert signal.getsignal(signal.SIGALRM) is avant
    assert signal.getitimer(signal.ITIMER_REAL)[0] == 0


def test_index_du_banc_sans_la_base_helpdesk(helpdesk_db, tmp_path, monkeypatch):
    dossier = tmp_path / "documents"
    dossier.mkdir()
    (dossier / "a.txt").write_text("Texte.", encoding="utf-8")
    monkeypatch.setattr(config, "DOCUMENTS_DIR", str(dossier))
    monkeypatch.setattr(config, "DATABASE_URL", helpdesk_db)
    _, backend = mesures.index_en_memoire(MockEmbedding(embed_dim=config.EMBED_DIM))

    assert backend.client.count("bench").count == 1
    assert config.DATABASE_URL == helpdesk_db  # rétabli ensuite


def test_rag_seuil_neutralise_bon_embedding_et_utilisateur(monkeypatch):
    vus = {}
    monkeypatch.setattr(mesures, "index_en_memoire", lambda e: (None, "backend"))
    monkeypatch.setattr(mesures, "get_embed_model", lambda: "embed")

    class Moteur:
        def __init__(self, backend):
            vus["reglages"] = (config.OLLAMA_MODEL, config.EMBED_MODEL, config.SIMILARITY_CUTOFF,
                               backend)

        def ask(self, question, user):
            vus["user"] = user.login
            return type("R", (), {"text": "3 jours"})()

    monkeypatch.setattr("app.rag.RagEngine", Moteur)
    mesures.mesurer_rag("m:1", "e:1", [
        {"question": "q", "source": "a.md", "section": "s", "mots_cles": ["3"]}])
    assert vus == {"reglages": ("m:1", "e:1", 0.0, "backend"), "user": "david"}


# --- Nettoyage ---------------------------------------------------------------
def test_nettoyer_demande_et_garde_meilleurs_et_defauts():
    supprimes = []

    def handler(requete):
        supprimes.append(json.loads(requete.content)["model"])
        return httpx.Response(200)

    def llm(nom, rag, **extra):
        return {"tag": nom, "nom": nom, "rag": rag, "sans_reponse": 1, "outils": 1, "tokens_s": 1,
                **extra}

    resultats = {"embeddings": [], "llm": [
        llm("bon:1", 0.9), llm("moyen:1", 0.5), llm("defaut:1", 0.1),
        llm("echec:1", 0.0, erreur="x")]}
    client = faux_client(handler)
    for reponse in ("", "n"):
        run.nettoyer(resultats, client, ("defaut:1", "e"), demander=lambda _, r=reponse: r)
    assert supprimes == []
    run.nettoyer(resultats, client, ("defaut:1", "e"), demander=lambda _: "o")
    assert supprimes == ["moyen:1"]


def test_nettoyer_protege_casse_alias_et_erreur_gagnante():
    ligne = {"rag": 0.1, "sans_reponse": 0, "outils": 0, "tokens_s": 1}
    resultats = {"embeddings": [], "llm": [
        {"tag": "mistral:7b", "nom": "mistral:latest", **ligne},
        {"tag": "Qwen:9b", "nom": "Qwen:9b", **ligne},
        {"tag": "llama3.2:3b", "nom": "llama3.2:latest", **ligne},
        {"tag": "gagnant:1", "nom": "gagnant:1", **ligne, "rag": 1},
        {"tag": "echec:1", "nom": "echec:1", "erreur": "x"}]}
    assert run.a_supprimer(resultats, ("MISTRAL:7b", "qwen:9B", "llama3.2")) == []


def test_nettoyage_seulement_sur_option_et_sans_rapide(banc, monkeypatch):
    appels = []
    monkeypatch.setattr(run, "nettoyer", lambda *a: appels.append(a))
    for options in ([], ["--rapide", "--nettoyer"]):
        run.main(options, client=faux_client(api_complete))
    assert appels == []
    monkeypatch.setattr(config, "OLLAMA_MODEL", "mon-llm")
    run.main(["--nettoyer"], client=faux_client(api_complete))
    assert appels[0][2] == ("mon-llm", config.EMBED_MODEL)


def test_meilleur_llm_qualite_puis_outils_puis_vitesse():
    base = {"rag": 0.5, "sans_reponse": 1, "outils": 0.5, "tokens_s": 10}
    for cle, mieux in (("rag", 0.6), ("outils", 0.6), ("tokens_s", 11)):
        gagnant = run.meilleur([base, {**base, cle: mieux}], run.cle_llm)
        assert gagnant[cle] == mieux
    lent = {**base, "tokens_s": 1, "rag": 1.0}
    assert run.meilleur([base, lent], run.cle_llm) is lent
    assert run.meilleur([{**base, "erreur": "x"}], run.cle_llm) is None


# --- Rapport -----------------------------------------------------------------
def resultats_factices(tokens_s=20.0):
    return {
        "date": "2026-12-01", "rapide": False,
        "materiel": {"puce": "Apple M3", "memoire_go": 16, "macos": "15.7", "ollama": "0.40"},
        "embeddings": [{"tag": "bge-m3", "taille_go": 1.2, "hit@1": 1.0, "hit@3": 1.0, "mrr": 1.0,
                        "indexation_s": 1.5, "requete_s": 0.04}],
        "llm": [{"tag": "a:1", "taille_go": 6.6, "memoire_octets": 8e9, "chargement_s": 3.0,
                 "tokens_s": tokens_s, "rag": 0.75, "sans_reponse": 1.0, "reponse_s": 4.0,
                 "outils": 0.8},
                {"tag": "b:1", "taille_go": 2.0, "erreur": "x | y\nz"}],
        "ignores": [{"tag": "c:70b", "type": "llm", "raison": "trop gros : 40.0 Go"}],
        "questions_ignorees": [{"question": "Q ?", "raison": "f.pdf absent"}],
    }


def test_rapport_markdown():
    texte = rapport.markdown(resultats_factices())
    assert "- Puce : Apple M3" in texte and "- Mémoire : 16 Go" in texte
    assert "| a:1 | 6.6 Go | 8.0 Go | 3.0 s | 20.0 | 75% | 100% | 4.0 s | 80% |" in texte
    assert "x \\| y z" in texte  # une erreur ne casse pas le tableau
    assert "`c:70b` (llm) : trop gros" in texte and "f.pdf absent" in texte


def test_rapport_compare_au_banc_precedent(tmp_path):
    sorties, journal = tmp_path / "r", tmp_path / "j"
    rapport.ecrire(resultats_factices(), sorties, journal, "cmd")
    assert "Premier banc" in (journal / "2026-12-01-bench.md").read_text(encoding="utf-8")
    # Relancé le même jour : on compare avec le premier banc, qui n'est pas écrasé.
    rapport.ecrire(resultats_factices(25.0), sorties, journal, "cmd")
    texte = (journal / "2026-12-01-bench-2.md").read_text(encoding="utf-8")
    assert "tokens/s 20.00 → 25.00 (+5.00)" in texte
    assert len(list(sorties.glob("*.json"))) == 2  # le premier banc n'est pas écrasé


def test_precedent_meme_machine_le_plus_recent_et_fichiers_casses(tmp_path):
    def banc(nom, puce, horodatage):
        (tmp_path / nom).write_text(json.dumps({
            "materiel": {"puce": puce, "memoire_go": 16}, "horodatage": horodatage}))

    banc("a.json", "Apple M3", "2026-12-02T10:00:00")
    banc("z.json", "Apple M3", "2026-12-01T10:00:00")
    banc("zz.json", "Apple M9", "2026-12-09T10:00:00")
    (tmp_path / "liste.json").write_text("[]")
    (tmp_path / "casse.json").write_text("{")
    trouve = rapport.banc_precedent(tmp_path, {"puce": "Apple M3", "memoire_go": 16})
    assert trouve["horodatage"] == "2026-12-02T10:00:00"


def test_comparaison_signale_ce_qui_a_change():
    ancien = {**resultats_factices(), "embedding_rag": "a", "nb_questions": 9}
    nouveau = {**resultats_factices(), "rapide": True, "embedding_rag": "b", "nb_questions": 16}
    nouveau["materiel"] = {**nouveau["materiel"], "ollama": "0.41"}
    texte = "\n".join(rapport.comparer(nouveau, ancien))
    assert "mode différent" in texte and "embedding du RAG" in texte
    assert "questions" in texte and "Ollama différente" in texte


def test_comparaison_garde_les_modeles_en_echec_interrompus_ou_absents():
    ancien, nouveau = resultats_factices(), resultats_factices()
    ancien["llm"].append({"tag": "parti:1", "taille_go": 1.0, "tokens_s": 3.0})
    nouveau["llm"][0] = {"tag": "a:1", "taille_go": 6.6, "erreur": "banc interrompu"}
    nouveau["llm"].append({"tag": "neuf:1", "taille_go": 1.0, "erreur": "cassé"})
    texte = "\n".join(rapport.comparer(nouveau, ancien))
    assert "`a:1` : échec : banc interrompu" in texte
    assert "`b:1` : échec : x \\| y z, échec au banc précédent : x \\| y z" in texte
    assert "`neuf:1` : nouveau dans le banc (échec : cassé)" in texte
    assert "`parti:1` : non mesuré cette fois (non demandé)" in texte
    nouveau["llm"] *= 2  # --llm répété : chaque ligne est comparée à l'ancien banc
    assert "\n".join(rapport.comparer(nouveau, ancien)).count("nouveau dans le banc") == 2


# --- TKT-35 : le banc lit aussi eval/questions.json -------------------------------------------
EVAL_QUESTIONS = run.RACINE.parent / "eval" / "questions.json"


def test_option_questions():
    assert run.arguments([]).questions == run.RACINE / "questions.json"
    assert run.arguments(["--questions", "eval/questions.json"]).questions.as_posix() == (
        "eval/questions.json"
    )


def test_garder_questions_du_fichier_d_evaluation():
    questions = json.loads(EVAL_QUESTIONS.read_text(encoding="utf-8"))
    gardees, ignorees = mesures.garder_questions(questions, config.DOCUMENTS_DIR)
    assert all(q["categorie"] != "interdit" and q["source"] != "Base helpdesk" for q in gardees)
    raisons = Counter(i["raison"] for i in ignorees)
    assert raisons == {
        "question de droits : le banc pose tout en tant que david": 4,
        "base helpdesk : le banc n'indexe que les documents": 5,
    }
    assert len(gardees) + len(ignorees) == len(questions)
    # Le banc garde les autres catégories, avec et sans réponse.
    assert {q["categorie"] for q in gardees} == {"directe", "lexicale", "paraphrase",
                                                 "sans_reponse"}


def test_questions_d_evaluation_titres_exacts_et_bareme():
    """Chaque question gardée par le banc retrouve sa section ; sa référence a ses mots-clés."""
    from pathlib import Path

    from app.ingest import split
    from app.loaders import load_docx, load_pdf, load_text, load_xlsx

    dossier = Path(config.DOCUMENTS_DIR)
    documents = [
        *load_text(dossier / "exemple_guide_interne.md"),
        *load_pdf(dossier / "charte_informatique.pdf"),
        *load_docx(dossier / "procedure_arrivee.docx"),
        *load_xlsx(dossier / "annuaire_et_baremes.xlsx"),
    ]
    chunks = [(n.get_content(), n.metadata) for n in split(documents)]
    chunks.append((NOTE_OCR, {"source": "note_service_scannee.pdf", "page": 1}))
    questions = json.loads(EVAL_QUESTIONS.read_text(encoding="utf-8"))
    avec_document = [q for q in questions if q["source"] not in (None, "Base helpdesk")]
    assert avec_document
    for q in avec_document:
        assert scores.rang_attendu(chunks, q["source"], q["section"]), q["question"]
    for q in questions:
        if q["mots_cles"]:
            assert scores.score_reponse(q, q["reference"]) == 1, q["question"]
        elif q["source"] is None:  # les questions « interdit » ne passent pas au banc
            assert scores.score_reponse(q, config.NOT_FOUND) == 1, q["question"]


def test_lancer_lit_le_fichier_donne(banc, tmp_path, monkeypatch):
    fichier = tmp_path / "q.json"
    fichier.write_text(json.dumps([
        {"question": "Capitale ?", "source": None, "section": None, "mots_cles": []},
        {"question": "Interdite ?", "categorie": "interdit", "source": "a.md", "section": "A",
         "mots_cles": []},
    ]), encoding="utf-8")
    vues = {}
    monkeypatch.setattr(
        run, "_mesurer_tout",
        lambda args, client, embeds, llms, questions, resultats: vues.update(q=questions),
    )
    args = run.arguments(["--rapide", "--questions", str(fichier)])
    resultats = run.lancer(args, faux_client(api_complete))
    assert [q["question"] for q in vues["q"]] == ["Capitale ?"]
    assert resultats["nb_questions"] == 1
    assert [i["question"] for i in resultats["questions_ignorees"]] == ["Interdite ?"]


# Texte entier du scan, lu par Tesseract sur le Mac (TKT-35) ; NOTE_OCR n'en garde qu'une partie.
NOTE_COMPLETE = (
    "NORDELIA — Note de service n° 2026-14\n\nObjet : fermeture des locaux en fin d'année\n"
    "Les locaux de Nordelia seront fermés du 24 décembre\nau 1er janvier inclus. Les salariés "
    "devront poser\n\ndes congés ou des RTT sur cette période.\n\nPendant la fermeture, une "
    "astreinte informatique\n\nest assurée au poste 4250, de 9h à 17h.\n\nLa réouverture aura "
    "lieu le 2 janvier à 8h30.\n\nLa Direction"
)


@pytest.mark.needs_ocr
def test_note_complete_est_le_vrai_texte_du_scan():
    from pathlib import Path

    from app.loaders import load_pdf

    [page] = load_pdf(Path(config.DOCUMENTS_DIR) / "note_service_scannee.pdf")
    assert " ".join(NOTE_COMPLETE.split()) in " ".join(page.text.split())


def test_mots_cles_presents_dans_la_source():
    """Chaque mot-clé attendu (une variante au moins) est dans le texte de la source : un
    mot-clé absent des documents rendrait la question impossible à réussir au banc."""
    import sqlite3
    from pathlib import Path

    from app.loaders import load_docx, load_pdf, load_text, load_xlsx

    dossier = Path(config.DOCUMENTS_DIR)
    textes = {
        "exemple_guide_interne.md": load_text(dossier / "exemple_guide_interne.md"),
        "charte_informatique.pdf": load_pdf(dossier / "charte_informatique.pdf"),
        "procedure_arrivee.docx": load_docx(dossier / "procedure_arrivee.docx"),
        "annuaire_et_baremes.xlsx": load_xlsx(dossier / "annuaire_et_baremes.xlsx"),
    }
    textes = {nom: " ".join(d.text for d in docs) for nom, docs in textes.items()}
    textes["note_service_scannee.pdf"] = NOTE_COMPLETE
    base = sqlite3.connect(":memory:")
    base.executescript((run.RACINE.parent / "data/helpdesk.sql").read_text(encoding="utf-8"))
    # Seuls les tickets que l'index lit (résolus, avec une solution).
    for numero, probleme, solution in base.execute(HELPDESK_QUERY):
        textes[f"ticket {numero}"] = f"{probleme} {solution}"
    for q in json.loads(EVAL_QUESTIONS.read_text(encoding="utf-8")):
        if not q["mots_cles"]:
            continue
        texte = textes[q["section"] if q["source"] == "Base helpdesk" else q["source"]]
        for mot in q["mots_cles"]:
            assert scores.contient(texte, mot), (q["question"], mot)


def test_rapide_prend_une_question_par_categorie(banc, tmp_path, monkeypatch):
    vues = {}
    monkeypatch.setattr(
        run, "_mesurer_tout",
        lambda args, client, embeds, llms, questions, resultats: vues.update(q=questions),
    )
    args = run.arguments(["--rapide", "--questions", str(EVAL_QUESTIONS)])
    resultats = run.lancer(args, faux_client(api_complete))
    categories = [q["categorie"] for q in vues["q"]]
    assert categories == ["directe", "lexicale", "paraphrase", "directe", "sans_reponse"]
    assert resultats["questions"] == "eval/questions.json"  # jamais le chemin absolu
    # Sans --questions : le fichier du banc, noté sous un nom stable.
    assert run.lancer(run.arguments(["--rapide"]), faux_client(api_complete))["questions"] == (
        "bench/questions.json"
    )


def test_nom_questions(tmp_path, monkeypatch):
    monkeypatch.chdir(run.RACINE.parent)
    assert run.nom_questions(Path("eval/questions.json")) == "eval/questions.json"
    assert run.nom_questions(EVAL_QUESTIONS) == "eval/questions.json"
    assert run.nom_questions(tmp_path / "perso.json") == "perso.json"


def test_une_par_categorie_sans_categorie_garde_l_ordre():
    questions = [{"question": str(i)} for i in range(3)]
    assert run._une_par_categorie(questions) == [questions[0], questions[1], questions[2]]


def test_comparaison_signale_un_autre_fichier_de_questions():
    ancien = resultats_factices()  # banc d'avant TKT-35 : pas de clé « questions »
    meme = {**resultats_factices(), "questions": "bench/questions.json"}
    assert "fichier de questions" not in "\n".join(rapport.comparer(meme, ancien))
    autre = {**resultats_factices(), "questions": "eval/questions.json"}
    texte = "\n".join(rapport.comparer(autre, ancien))
    assert "fichier de questions différent(es) (bench/questions.json puis eval/questions.json)" in (
        texte
    )


# --- TKT-38 : les trois modes de recherche ----------------------------------------------------

def test_options_de_recherche_du_banc():
    assert run.arguments([]).recherche is None and run.arguments([]).reranker is None
    args = run.arguments(["--recherche", "hybride", "--reranker", "llm"])
    assert (args.recherche, args.reranker) == ("hybride", "llm")
    with pytest.raises(SystemExit):
        run.arguments(["--recherche", "bm25"])


def test_main_applique_le_mode(banc, monkeypatch):
    monkeypatch.setattr(config, "RECHERCHE", "vectoriel")
    monkeypatch.setattr(config, "RERANKER", "")
    assert run.main(["--rapide", "--recherche", "hybride", "--reranker", "llm"],
                    client=faux_client(api_complete)) == 0
    [brut] = (banc / "results").glob("*.json")
    resultats = json.loads(brut.read_text(encoding="utf-8"))
    assert (resultats["recherche"], resultats["reranker"]) == ("hybride", "llm")
    rapport_md = next((banc / "results").glob("*.md")).read_text(encoding="utf-8")
    assert "- Recherche : hybride, reranker : llm" in rapport_md


def test_comparaison_signale_un_autre_mode_de_recherche():
    ancien = resultats_factices()  # banc d'avant TKT-38 : vectoriel, sans reranker
    meme = {**resultats_factices(), "recherche": "vectoriel", "reranker": "aucun"}
    texte = "\n".join(rapport.comparer(meme, ancien))
    assert "recherche différent" not in texte and "reranker différent" not in texte
    autre = {**resultats_factices(), "recherche": "hybride", "reranker": "llm"}
    texte = "\n".join(rapport.comparer(autre, ancien))
    assert "recherche différent(es) (vectoriel puis hybride)" in texte
    assert "reranker différent(es) (aucun puis llm)" in texte


def test_mesurer_embedding_en_hybride(tmp_path, monkeypatch):
    """Un terme exact suffit en hybride, même quand la dense ne départage rien."""
    (tmp_path / "a.md").write_text(
        "# A\n\n## Frais\n\nTexte.\n\n## Poste\n\nAppeler le 4246.", encoding="utf-8")
    monkeypatch.setattr(config, "DOCUMENTS_DIR", str(tmp_path))
    monkeypatch.setattr(config, "RECHERCHE", "hybride")
    questions = [{"question": "Qui répond au 4246 ?", "source": "a.md", "section": "Poste",
                  "mots_cles": ["x"]}]
    mesure = mesures.mesurer_embedding("faux", questions, MockEmbedding(embed_dim=8))
    assert mesure["hit@1"] == 1.0
    assert config.SIMILARITY_CUTOFF == 0.35  # remis après la mesure


def test_mesurer_embedding_avec_reranker(tmp_path, monkeypatch):
    from llama_index.core.postprocessor.types import BaseNodePostprocessor

    class Inverse(BaseNodePostprocessor):
        def _postprocess_nodes(self, nodes, query_bundle=None):
            return list(reversed(nodes))

    (tmp_path / "a.md").write_text("# A\n\nIntro.\n\n## Frais\n\nTexte.", encoding="utf-8")
    monkeypatch.setattr(config, "DOCUMENTS_DIR", str(tmp_path))
    questions = [{"question": "q", "source": "a.md", "section": "A", "mots_cles": ["x"]}]
    # MockEmbedding : scores égaux, deux chunks dans un ordre fixe ; le reranker qui inverse
    # l'ordre change donc le rang du chunk attendu (sans changer hit@3).
    sans = mesures.mesurer_embedding("faux", questions, MockEmbedding(embed_dim=8))
    monkeypatch.setattr(mesures, "get_reranker", lambda top_n: Inverse())
    avec = mesures.mesurer_embedding("faux", questions, MockEmbedding(embed_dim=8))
    assert sans["hit@1"] + avec["hit@1"] == 1.0
    assert sans["hit@3"] == avec["hit@3"] == 1.0
