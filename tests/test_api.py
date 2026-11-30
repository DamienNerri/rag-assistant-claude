"""API, avec un faux moteur et un faux modèle : ni Ollama, ni Qdrant, ni Notion."""

import json
import time
from pathlib import Path

import jwt
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app import api, config
from app.audit import JOURNAL, AuditLog
from app.rag import Answer
from tests.test_agents import appel, modele
from tests.test_auth import RACINE, SECRET, dans, jeton
from tests.test_clients import FakeNotion


class FauxMoteur:
    def __init__(self):
        self.appels = []

    def ask(self, question, user):
        self.appels.append((question, user.login, user.niveaux))
        if question == "panne":
            time.sleep(0.03)
            raise ConnectionError("adresse interne secrète")
        return Answer("Trois jours.", ["guide.md (score 0.62)"], ["extrait"])


@pytest.fixture(autouse=True)
def reglages(monkeypatch):
    monkeypatch.setattr(config, "JWT_SECRET", SECRET)
    monkeypatch.setattr(config, "ACCOUNTS_FILE", str(RACINE / "comptes.json"))
    monkeypatch.setattr(config, "NOTION_DATABASE_ID", "base")
    monkeypatch.setattr(config, "NOTION_TOKEN", "")


@pytest.fixture
def moteur():
    return FauxMoteur()


@pytest.fixture
def audit():
    return AuditLog()


@pytest.fixture
def client(moteur, audit):
    app = api.create_app(moteur, audit, modele(), FakeNotion())
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def connecter(client, login):
    reponse = client.post("/token", data={"username": login, "password": f"{login}-demo-2026"})
    assert reponse.status_code == 200
    return {"Authorization": f"Bearer {reponse.json()['access_token']}"}


def porteur(texte):
    return {"Authorization": f"Bearer {texte}"}


def journal(audit):
    with audit.engine.connect() as connexion:
        return [
            (e.login, e.question, json.loads(e.agents), json.loads(e.sources), e.duree_ms)
            for e in connexion.execute(select(JOURNAL))
        ]


def test_sante_publique(client):
    reponse = client.get("/health")
    assert reponse.status_code == 200
    assert reponse.json() == {"status": "ok", "vector_store": config.VECTOR_STORE}


@pytest.mark.parametrize("login", ["alice", "bruno", "chloe", "david"])
def test_connexion_et_me(client, login):
    from app.access import get_user

    user = get_user(login)
    assert client.get("/me", headers=connecter(client, login)).json() == {
        "login": login, "role": user.role, "niveaux": list(user.niveaux),
    }


def test_jeton_jamais_mis_en_cache(client):
    reponse = client.post("/token", data={"username": "alice", "password": "alice-demo-2026"})
    assert reponse.json()["token_type"] == "bearer"
    assert reponse.headers["cache-control"] == "no-store"


@pytest.mark.parametrize(("login", "mot_de_passe"), [
    ("alice", "faux"), ("intrus", "intrus-demo-2026"), ("alice", "david-demo-2026"),
])
def test_mauvais_mot_de_passe(client, login, mot_de_passe):
    """Même réponse que le compte existe ou non."""
    reponse = client.post("/token", data={"username": login, "password": mot_de_passe})
    assert reponse.status_code == 401
    assert reponse.json() == {"detail": "Identifiant ou mot de passe incorrect"}
    assert reponse.headers["www-authenticate"] == "Bearer"


def test_ask_as_user_and_audited(client, moteur, audit):
    """Le corps ne peut pas changer d'utilisateur : seul le jeton compte."""
    reponse = client.post(
        "/ask?user=david", headers=connecter(client, "alice"),
        json={"question": " Télétravail ? ", "user": "david", "login": "david"},
    )
    assert reponse.status_code == 200
    assert reponse.json() == {"answer": "Trois jours.", "sources": ["guide.md (score 0.62)"]}
    assert moteur.appels == [("Télétravail ?", "alice", ("public",))]
    (entree,) = journal(audit)
    assert entree[:4] == ("alice", "Télétravail ?", ["documents"], ["guide.md (score 0.62)"])


def test_ask_en_panne_journalise_sans_detail(client, audit):
    reponse = client.post("/ask", headers=connecter(client, "alice"), json={"question": "panne"})
    assert reponse.status_code == 500
    assert "secrète" not in reponse.text
    (entree,) = journal(audit)
    assert entree[:4] == ("alice", "panne", ["documents"], [])
    assert entree[4] >= 30


PROTEGEES = [("GET", "/me"), ("POST", "/ask"), ("POST", "/chat")]


@pytest.mark.parametrize(("methode", "chemin"), PROTEGEES)
def test_sans_jeton(client, audit, moteur, methode, chemin):
    reponse = client.request(methode, chemin, json={"question": "Télétravail ?"})
    assert reponse.status_code == 401
    assert reponse.json() == {"detail": "Not authenticated"}
    assert moteur.appels == [] and journal(audit) == []


@pytest.mark.parametrize(("methode", "chemin"), PROTEGEES)
@pytest.mark.parametrize("mauvais", [
    lambda: jeton(secret="un-autre-secret-" + "y" * 32, sub="david", exp=dans(5)),
    lambda: jeton(sub="david", exp=dans(-1)),
    lambda: jeton(sub="intrus", exp=dans(5)),
    lambda: jwt.encode({"sub": "david", "exp": dans(5)}, None, algorithm="none"),
    lambda: "pas-un-jeton",
], ids=["forge", "expire", "utilisateur_supprime", "alg_none", "illisible"])
def test_jeton_refuse(client, audit, moteur, methode, chemin, mauvais):
    reponse = client.request(
        methode, chemin, headers=porteur(mauvais()), json={"question": "Télétravail ?"}
    )
    assert reponse.status_code == 401
    assert reponse.json() == {"detail": "Jeton invalide ou expiré"}
    assert reponse.headers["www-authenticate"] == "Bearer"
    assert moteur.appels == [] and journal(audit) == []


@pytest.mark.parametrize("chemin", ["/ask", "/chat"])
@pytest.mark.parametrize("question", ["", "ab", "  a  ", "x" * 2001, None, 3, ["abc"]])
def test_question_invalide(client, audit, moteur, chemin, question):
    reponse = client.post(chemin, headers=connecter(client, "alice"), json={"question": question})
    assert reponse.status_code == 422
    assert moteur.appels == [] and journal(audit) == []


def test_secret_obligatoire(client, monkeypatch):
    entetes = connecter(client, "alice")
    monkeypatch.setattr(config, "JWT_SECRET", "")
    for reponse in (
        client.get("/me", headers=entetes),
        client.post("/token", data={"username": "alice", "password": "alice-demo-2026"}),
    ):
        assert reponse.status_code == 503
        assert reponse.json() == {"detail": "Authentification non configurée"}
    assert client.get("/health").status_code == 200


def test_chat_as_user(moteur, audit):
    """Alice ne reçoit pas l'agent Clients, Chloé si : la différence vient du seul jeton."""
    faux = modele(
        appel("agent_clients"), appel("rechercher_clients", licence_payee="Non"),
        appel("agent_documents"), appel("rechercher_documents"),
    )
    with TestClient(api.create_app(moteur, audit, faux, FakeNotion())) as client:
        chloe = client.post("/chat", headers=connecter(client, "chloe"),
                            json={"question": "Impayés ?", "user": "alice"})
        alice = client.post("/chat", headers=connecter(client, "alice"),
                            json={"question": "Impayés ?", "user": "chloe"})
    assert chloe.json()["answer"].startswith("4 client(s)")
    assert chloe.json()["sources"] == [config.SOURCE_CLIENTS]
    assert alice.json() == {"answer": "Trois jours.", "sources": ["guide.md (score 0.62)"]}
    assert faux.outils[0] == ["calculer", "agent_documents", "agent_clients"]
    assert faux.outils[2] == ["calculer", "agent_documents"]
    assert moteur.appels == [("Impayés ?", "alice", ("public",))]
    assert [e[:3] for e in journal(audit)] == [
        ("chloe", "Impayés ?", ["clients"]), ("alice", "Impayés ?", ["documents"]),
    ]


def test_moteur_cree_au_demarrage(monkeypatch):
    crees = []
    for nom in ("RagEngine", "AuditLog", "get_chat_model"):
        monkeypatch.setattr(api, nom, lambda nom=nom: crees.append(nom) or nom)
    app = api.create_app()
    assert crees == []  # rien à l'import
    with TestClient(app):
        assert crees == ["RagEngine", "AuditLog", "get_chat_model"]
        assert app.state.engine == "RagEngine"


def test_aucun_secret_dans_le_depot():
    exemple = (Path(RACINE) / ".env.example").read_text(encoding="utf-8")
    assert "\nJWT_SECRET=\n" in exemple
