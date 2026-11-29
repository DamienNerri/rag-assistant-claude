import json

import pytest

from app import access, config


@pytest.fixture(autouse=True)
def vider_cache():
    access._rules.cache_clear()
    yield
    access._rules.cache_clear()


def test_users_and_levels():
    alice = access.get_user("alice")
    assert alice == access.User("alice", "Salariée", ("public",))
    assert access.get_user("bruno").niveaux == ("public", "rh")
    assert access.get_user("chloe").niveaux == ("public", "finance")
    assert access.get_user("david").niveaux == ("public", "rh", "finance", "direction")

    assert access.niveau_document("procedure_arrivee.docx") == "rh"
    assert access.niveau_document("charte_informatique.pdf") == "public"
    assert access.niveau_document("fichier_non_liste.txt") == "public"
    # un chemin ne contourne pas le niveau du document
    assert access.niveau_document("documents/procedure_arrivee.docx") == "rh"
    assert access.niveau_document("/abs/documents/procedure_arrivee.docx") == "rh"
    assert access.niveau_sql() == "public"


def test_user_is_frozen():
    alice = access.get_user("alice")
    with pytest.raises(AttributeError):
        alice.niveaux = ("public", "direction")


def test_agents_rights():
    def agents(login):
        user = access.get_user(login)
        return {a for a in ("documents", "clients", "audit") if access.peut_utiliser(user, a)}

    assert agents("alice") == {"documents"}
    assert agents("bruno") == {"documents"}
    assert agents("chloe") == {"documents", "clients"}
    assert agents("david") == {"documents", "clients", "audit"}
    assert not access.peut_utiliser(access.get_user("david"), "agent_inconnu")


@pytest.mark.parametrize("login", ["mallory", "", "Alice"])
def test_unknown_user_is_refused(login):
    with pytest.raises(access.UnknownUserError):
        access.get_user(login)


def test_fichier_lu_une_seule_fois(tmp_path, monkeypatch):
    regles = {
        "niveau_par_defaut": "public",
        "documents": {},
        "sql": "rh",
        "agents": {},
        "utilisateurs": {"eve": {"role": "Test", "niveaux": ["public"]}},
    }
    fichier = tmp_path / "acces.json"
    fichier.write_text(json.dumps(regles), encoding="utf-8")
    monkeypatch.setattr(config, "ACCESS_FILE", str(fichier))

    assert access.niveau_sql() == "rh"
    fichier.unlink()  # le fichier n'est plus relu : le cache suffit
    assert access.get_user("eve").role == "Test"
