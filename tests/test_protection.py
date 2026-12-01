"""Protections de l'API : taille du corps et débit, sans réseau."""

import asyncio
import functools
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app import access, api, config
from app.audit import ECHECS
from app.protection import Debit, LimiteCorps, reseau
from tests.test_agents import modele
from tests.test_api import (  # noqa: F401 (fixtures)
    audit,
    client,
    connecter,
    journal,
    moteur,
    reglages,
)
from tests.test_auth import RACINE
from tests.test_clients import FakeNotion


@pytest.fixture(autouse=True)
def vider_cache():
    yield
    access._rules.cache_clear()
    access._niveaux.cache_clear()


def echecs(audit):  # noqa: F811
    with audit.engine.connect() as connexion:
        return [(e.login, e.adresse, e.motif) for e in connexion.execute(select(ECHECS))]


def essayer(client, login, mot_de_passe="faux"):  # noqa: F811
    return client.post("/token", data={"username": login, "password": mot_de_passe})


# --- Taille du corps ---------------------------------------------------------

def envoyer(entetes, morceaux):
    """Passe des morceaux au middleware ; renvoie (statut, corps vu par l'app, lectures)."""
    vus, statuts, restants = [], [], list(morceaux)

    async def app(scope, receive, send):
        vus.append((await receive())["body"])
        await send({"type": "http.response.start", "status": 200, "headers": []})

    async def receive():
        corps = restants.pop(0)
        if corps is None:
            return {"type": "http.disconnect"}
        return {"type": "http.request", "body": corps, "more_body": bool(restants)}

    async def send(message):
        if message["type"] == "http.response.start":
            statuts.append(message["status"])

    scope = {"type": "http", "headers": entetes}
    asyncio.run(LimiteCorps(app)(scope, receive, send))
    return statuts, vus, len(morceaux) - len(restants)


def test_deconnexion_transmise_apres_le_corps():
    """Après le corps rejoué, l'application lit la vraie connexion."""
    messages = [{"type": "http.request", "body": b"abc", "more_body": False},
                {"type": "http.disconnect"}]
    vus = []

    async def app(scope, receive, send):
        vus.extend([await receive(), await receive()])

    async def receive():
        return messages.pop(0)

    asyncio.run(LimiteCorps(app)({"type": "http", "headers": []}, receive, None))
    assert [m["type"] for m in vus] == ["http.request", "http.disconnect"]
    assert messages == []


@pytest.fixture
def petit(monkeypatch):
    monkeypatch.setattr(config, "MAX_BODY_BYTES", 10)


@pytest.mark.parametrize(("entetes", "morceaux", "attendu"), [
    ([], [b""], ([200], [b""], 1)),
    ([], [b"x" * 10], ([200], [b"x" * 10], 1)),
    ([], [b"abc", b"def"], ([200], [b"abcdef"], 2)),
    ([], [b"x" * 11], ([413], [], 1)),
    # Par morceaux, sans taille annoncée : on s'arrête de lire dès le dépassement.
    ([], [b"x" * 6] * 5, ([413], [], 2)),
    # Taille annoncée trop grande : rien n'est lu.
    ([(b"content-length", b"11")], [b"x" * 11], ([413], [], 0)),
    ([(b"content-length", b"9" * 5000)], [b"x"], ([413], [], 0)),
    # Taille annoncée fausse ou illisible : la lecture reste bornée.
    ([(b"content-length", b"1")], [b"x" * 11], ([413], [], 1)),
    ([(b"content-length", b"abc")], [b"x" * 11], ([413], [], 1)),
    ([], [b"abc", None], ([], [], 2)),
])
def test_corps_borne(petit, entetes, morceaux, attendu):
    assert envoyer(entetes, morceaux) == attendu


@pytest.mark.parametrize("chemin", ["/ask", "/chat", "/token", "/me", "/inconnu"])
def test_corps_trop_gros_refuse_avant_l_authentification(client, audit, moteur, chemin):  # noqa: F811
    corps = b"x" * (config.MAX_BODY_BYTES + 1)
    for contenu in (corps, iter([corps])):
        reponse = client.post(chemin, content=contenu)
        assert reponse.status_code == 413
        assert reponse.json() == {"detail": "Corps de requête trop volumineux"}
        assert reponse.headers["connection"] == "close"
    assert moteur.appels == [] and journal(audit) == [] and echecs(audit) == []


def test_question_maximale_acceptee(client):  # noqa: F811
    """Le pire JSON d'une question permise (12 octets par caractère) tient dans la limite."""
    entetes = {**connecter(client, "alice"), "Content-Type": "application/json"}
    corps = b'{"question": "' + b"\\ud83d\\ude00" * config.QUESTION_MAX_CHARS + b'"}'
    assert client.post("/ask", headers=entetes, content=corps).status_code == 200


# --- Débit -------------------------------------------------------------------

def test_fenetre_de_debit():
    heure = [100.0]
    debit = Debit(2, 60, lambda: heure[0])
    assert [debit.tenter("a") for _ in range(4)] == [
        (0, False), (0, False), (60, True), (60, False),
    ]
    assert debit.tenter("b") == (0, False)
    heure[0] = 159.5  # insister n'a pas prolongé le blocage
    assert debit.tenter("a") == (1, False)
    heure[0] = 160.0
    assert debit.tenter("a") == (0, False)


def test_compteurs_expires_oublies():
    heure = [0.0]
    debit = Debit(2, 60, lambda: heure[0])
    for i in range(1000):
        debit.tenter(f"login{i}\ud800")
    heure[0] = 61.0
    debit.tenter("a")
    assert len(debit._compteurs) == 1


@pytest.mark.parametrize(("adresse", "cle"), [
    ("192.0.2.1", "192.0.2.1"), ("::ffff:192.0.2.1", "192.0.2.1"),
    ("2001:db8:1:2:3:4:5:6", "2001:db8:1:2::/64"), ("2001:db8:1:2::9", "2001:db8:1:2::/64"),
    ("fe80::1%en0", "fe80::/64"), ("testclient", "testclient"),
])
def test_adresse_ramenee_a_son_reseau(adresse, cle):
    assert reseau(adresse) == cle


@pytest.mark.parametrize("login", ["alice", "intrus"])
def test_debit_par_login(client, audit, login):  # noqa: F811
    """Même comportement que le compte existe ou non ; le bon mot de passe est bloqué aussi."""
    for _ in range(config.TOKEN_RATE_PER_LOGIN):
        assert essayer(client, login).status_code == 401
    for _ in range(3):
        reponse = essayer(client, login, f"{login}-demo-2026")
        assert reponse.status_code == 429
        assert reponse.json() == {"detail": "Trop de tentatives, réessayez plus tard"}
        assert 1 <= int(reponse.headers["retry-after"]) <= config.TOKEN_RATE_SECONDS
    nom = "alice" if login == "alice" else "(compte inconnu)"
    refus = (nom, "testclient", "identifiants refusés")
    assert echecs(audit) == [refus] * config.TOKEN_RATE_PER_LOGIN + [
        (nom, "testclient", "débit par login")
    ]
    connecter(client, "bruno")  # les autres logins passent


def test_debit_par_adresse(client, audit):  # noqa: F811
    for i in range(config.TOKEN_RATE_PER_ADDRESS):
        assert essayer(client, f"login{i}").status_code == 401
    for _ in range(config.TOKEN_RATE_PER_LOGIN + 1):
        assert essayer(client, "alice", "alice-demo-2026").status_code == 429
    traces = echecs(audit)
    assert len(traces) == config.TOKEN_RATE_PER_ADDRESS + 1
    assert traces[-1] == ("alice", "testclient", "débit par adresse")
    # L'adresse bloquée n'a pas usé le quota d'alice.
    with TestClient(client.app, client=("198.51.100.7", 1)) as ailleurs:
        connecter(ailleurs, "alice")


def test_bloque_avant_de_verifier_le_mot_de_passe(client, monkeypatch):  # noqa: F811
    for _ in range(config.TOKEN_RATE_PER_LOGIN):
        essayer(client, "alice")
    monkeypatch.setattr(api, "check_password", lambda *a: pytest.fail("Argon2 ne doit pas servir"))
    assert essayer(client, "alice").status_code == 429


def test_echec_trace_sans_le_mot_de_passe(client, audit):  # noqa: F811
    essayer(client, "alice", "motdepasse-secret")
    essayer(client, "motdepasse-secret", "x")  # tapé dans le mauvais champ
    connecter(client, "alice")  # un succès n'est pas un échec
    assert echecs(audit) == [
        ("alice", "testclient", "identifiants refusés"),
        ("(compte inconnu)", "testclient", "identifiants refusés"),
    ]
    with audit.engine.connect() as connexion:
        lignes = connexion.execute(select(ECHECS)).all()
    assert "motdepasse-secret" not in str(lignes)
    assert abs((datetime.now(UTC).replace(tzinfo=None) - lignes[0].horodatage).total_seconds()) < 60
    assert journal(audit) == []
    assert audit.stats() == "Aucune question enregistrée sur les 7 derniers jours."


def test_debit_par_reseau_ipv6(client):  # noqa: F811
    """Deux adresses du même /64 partagent le quota, un autre /64 a le sien."""
    def statut(adresse, login):
        with TestClient(client.app, client=(adresse, 1)) as depuis:
            return essayer(depuis, login).status_code

    for i in range(config.TOKEN_RATE_PER_ADDRESS):
        assert statut("2001:db8::1", f"login{i}") == 401
    assert statut("2001:db8::2", "autre") == 429
    assert statut("2001:db8:0:1::1", "autre") == 401


def test_debit_exact_en_parallele():
    """Sans verrou, des tentatives simultanées liraient le même compteur."""
    class Lent(dict):
        def get(self, *a):
            valeur = super().get(*a)
            time.sleep(0.001)
            return valeur

    debit = Debit(10, 60)
    debit._compteurs = Lent()
    with ThreadPoolExecutor(8) as pool:
        resultats = list(pool.map(lambda _: debit.tenter("a"), range(40)))
    assert sum(attente == 0 for attente, _ in resultats) == 10
    assert sum(premier for _, premier in resultats) == 1


def test_journal_en_panne_ne_change_pas_la_reponse(client, audit, caplog):  # noqa: F811
    ECHECS.drop(audit.engine)  # vraie erreur SQL, qui recopie ses paramètres dans les logs
    codes = [essayer(client, "alice", "motdepasse-secret").status_code for _ in range(6)]
    assert codes == [401] * 5 + [429]
    assert essayer(client, "motdepasse-secret", "x").status_code == 401
    assert caplog.text.count("Échec de connexion non journalisé") == 7
    assert "'alice', 'testclient', 'identifiants refusés'" in caplog.text  # paramètres SQL
    assert "motdepasse-secret" not in caplog.text


# --- /docs et droits ---------------------------------------------------------

@pytest.mark.parametrize(("actif", "statut"), [(True, 200), (False, 404)])
def test_docs_desactivables(monkeypatch, moteur, audit, actif, statut):  # noqa: F811
    monkeypatch.setattr(config, "API_DOCS", actif)
    with TestClient(api.create_app(moteur, audit, modele(), FakeNotion())) as client:  # noqa: F811
        for chemin in ("/docs", "/redoc", "/openapi.json", "/docs/oauth2-redirect"):
            assert client.get(chemin).status_code == statut


@pytest.fixture
def acces(monkeypatch, tmp_path):
    fichier = tmp_path / "acces.json"
    shutil.copy(RACINE / "acces.json", fichier)
    monkeypatch.setattr(config, "ACCESS_FILE", str(fichier))
    return fichier


def test_utilisateur_retire_sans_redemarrage(client, moteur, acces):  # noqa: F811
    alice, david = connecter(client, "alice"), connecter(client, "david")
    assert client.get("/me", headers=alice).status_code == 200
    acces.write_text(acces.read_text("utf-8").replace('"alice"', '"partie"'), "utf-8")
    for methode, chemin in (("GET", "/me"), ("POST", "/ask"), ("POST", "/chat")):
        reponse = client.request(methode, chemin, headers=alice, json={"question": "Télétravail ?"})
        assert reponse.status_code == 401
    assert moteur.appels == []
    assert client.get("/me", headers=david).status_code == 200


def test_relire_ne_passe_pas_par_le_cache(acces, monkeypatch):
    """Même si une requête concurrente remet l'ancien fichier en cache, il ne compte pas."""
    anciennes = access._lire()
    monkeypatch.setattr(access, "_rules", functools.lru_cache(lambda: anciennes))
    acces.write_text(acces.read_text("utf-8").replace('"alice"', '"partie"'), "utf-8")
    with pytest.raises(access.UnknownUserError):
        access.get_user("alice", relire=True)


def test_niveau_retire_sans_redemarrage(client, moteur, acces):  # noqa: F811
    entetes = connecter(client, "bruno")
    assert client.get("/me", headers=entetes).json()["niveaux"] == ["public", "rh"]
    acces.write_text(acces.read_text("utf-8").replace('["public", "rh"]', '["public"]'), "utf-8")
    client.post("/ask", headers=entetes, json={"question": "Salaires ?"})
    assert moteur.appels == [("Salaires ?", "bruno", ("public",))]


@pytest.mark.parametrize("contenu", ["", "{", "{}"])
def test_droits_illisibles_tout_est_refuse(client, moteur, acces, contenu):  # noqa: F811
    entetes = connecter(client, "david")
    acces.write_text(contenu, "utf-8")
    reponse = client.post("/ask", headers=entetes, json={"question": "Salaires ?"})
    assert reponse.status_code == 500 and moteur.appels == []


@pytest.mark.parametrize("nom", [
    "\u3164", "\u2800", "\u115f", "\u1160", "\uffa0", "\U0001d159", "\u034f", "\ufe0f",
    "\U00013441", "\U00013442",
])
def test_caracteres_sans_dessin_refuses(client, moteur, nom):  # noqa: F811
    reponse = client.post(
        "/ask", headers=connecter(client, "alice"), json={"question": f"a{nom * 50}"}
    )
    assert reponse.status_code == 422 and moteur.appels == []


def test_question_accentuee_decomposee_acceptee(client):  # noqa: F811
    reponse = client.post(
        "/ask", headers=connecter(client, "alice"), json={"question": "e\u0301te\u0301 2€"}
    )
    assert reponse.status_code == 200
