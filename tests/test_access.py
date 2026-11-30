import json

import pytest
from llama_index.core import Settings
from llama_index.core.embeddings import MockEmbedding

from app import access, config, ingest
from app.loaders import make_document
from app.rag import RagEngine


@pytest.fixture(autouse=True)
def vider_cache():
    access._rules.cache_clear()
    access._niveaux.cache_clear()
    yield
    access._rules.cache_clear()
    access._niveaux.cache_clear()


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


def _regles(tmp_path, monkeypatch, documents):
    fichier = tmp_path / "acces.json"
    fichier.write_text(
        json.dumps({"niveau_par_defaut": "public", "documents": documents}), encoding="utf-8"
    )
    monkeypatch.setattr(config, "ACCESS_FILE", str(fichier))
    access._rules.cache_clear()
    access._niveaux.cache_clear()


def test_level_ignores_case_and_unicode_form(tmp_path, monkeypatch):
    """Un nom écrit autrement ne doit pas faire retomber un document au niveau public."""
    assert access.niveau_document("Procedure_Arrivee.DOCX") == "rh"
    _regles(tmp_path, monkeypatch, {"Conge\u0301s.DOCX": "rh"})
    assert access.niveau_document("cong\u00e9s.docx") == "rh"
    assert access.niveau_document("conge\u0301s.docx") == "rh"


def test_conflicting_levels_for_one_name_are_refused(tmp_path, monkeypatch):
    _regles(tmp_path, monkeypatch, {"Paie.docx": "rh", "paie.docx": "public"})
    with pytest.raises(ValueError, match="deux niveaux différents"):
        access.niveau_document("Paie.docx")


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


def test_search_never_returns_a_forbidden_chunk(engine, alice, david, monkeypatch):
    """LE test du projet : un chunk interdit n'est jamais renvoyé, donc jamais lu par le LLM."""
    # Seuil nul et top_k large : seul le filtre de droits peut écarter un chunk.
    monkeypatch.setattr(config, "SIMILARITY_CUTOFF", 0.0)
    monkeypatch.setattr(config, "TOP_K", 50)

    for_alice = engine.ask("Quel est le salaire secret ?", alice)
    assert for_alice.contexts == ["Télétravail : 3 jours."]
    assert "rh.txt" not in " ".join(for_alice.sources)
    # MockLLM recopie le prompt reçu : le texte interdit n'y figure pas.
    assert "Salaire secret" not in for_alice.text

    # Témoin : le chunk existe bien, et un utilisateur habilité le reçoit.
    for_david = engine.ask("Quel est le salaire secret ?", david)
    assert "Salaire secret : 99999." in for_david.contexts
    assert "rh.txt" in " ".join(for_david.sources)


class EmbeddingParMot(MockEmbedding):
    """Le texte secret est le plus proche de la question, qui contient « secret »."""

    def _vecteur(self, texte):
        return [1.0, 0.0] if "secret" in texte.lower() else [0.8, 0.6]

    def _get_text_embedding(self, text):
        return self._vecteur(text)

    def _get_query_embedding(self, query):
        return self._vecteur(query)


def test_filter_is_applied_during_the_search(mock_models, memory_backend, alice, monkeypatch):
    """Avec TOP_K = 1, un filtrage APRÈS la recherche ne laisserait rien à alice."""
    documents = [
        make_document("Télétravail : 3 jours.", ("pub",), source="pub.txt", niveau="public"),
        make_document("Le secret.", ("rh",), source="rh.txt", niveau="rh"),
    ]
    monkeypatch.setattr(ingest, "load_all", lambda: documents)
    Settings.embed_model = EmbeddingParMot(embed_dim=2)
    monkeypatch.setattr(config, "TOP_K", 1)
    moteur = RagEngine(reindex=True, configure_models=False, backend=memory_backend)

    assert moteur.ask("Quel secret ?", alice).contexts == ["Télétravail : 3 jours."]


def test_user_without_level_never_searches(engine, monkeypatch):
    def interdit(*args, **kwargs):
        raise AssertionError("aucune recherche ne doit partir sans niveau")

    monkeypatch.setattr(engine.index, "as_query_engine", interdit)
    personne = access.User("zoe", "Sans droits", ())
    assert engine.ask("Télétravail ?", personne).text == config.NOT_FOUND
