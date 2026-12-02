"""Tokens comptés par question, avec des faux modèles qui annoncent un usage connu.

Ni Ollama, ni réseau : MockLLM (LlamaIndex) et un faux modèle de chat (LangChain).
"""

import importlib
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from llama_index.core import Settings
from llama_index.core.base.llms.types import (
    ChatMessage,
    ChatResponse,
    CompletionResponse,
    LLMMetadata,
)
from llama_index.core.instrumentation import get_dispatcher
from llama_index.core.llms import MockLLM
from llama_index.core.llms.callbacks import llm_chat_callback, llm_completion_callback
from llama_index.core.prompts import PromptTemplate
from llama_index.llms.ollama import Ollama
from sqlalchemy import select

from app import api, config, consommation
from app.access import get_user
from app.agents import Orchestrator
from app.audit import JOURNAL, AuditLog
from app.consommation import compter
from tests.test_agents import FauxModele, ensemble
from tests.test_api import connecter
from tests.test_api import reglages as reglages_api  # noqa: F401  (fixture autouse)
from tests.test_clients import FakeNotion

USAGE_RAG = {"prompt_tokens": 120, "completion_tokens": 30}


class MockLLMAvecUsage(MockLLM):
    """MockLLM qui annonce un usage, comme Ollama ou OpenAI dans `raw["usage"]`."""

    @llm_completion_callback()
    def complete(self, prompt, formatted=False, **kwargs):
        return CompletionResponse(text="Trois jours de télétravail.", raw={"usage": USAGE_RAG})


def appel_avec_usage(outil, entree, sortie, **arguments):
    return AIMessage(
        "", tool_calls=[{"name": outil, "args": arguments, "id": f"{outil}-{entree}"}],
        usage_metadata={"input_tokens": entree, "output_tokens": sortie,
                        "total_tokens": entree + sortie},
    )


def faux(*messages):
    return FauxModele(messages=iter(messages), vus=[], outils=[])


@pytest.fixture
def journal(tmp_path):
    log = AuditLog(f"sqlite:///{tmp_path / 'journal.db'}")
    yield log
    log.engine.dispose()


@pytest.fixture
def qwen(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(config, "OLLAMA_MODEL", "qwen-test")


@pytest.fixture
def rag(engine):
    Settings.llm = MockLLMAvecUsage()  # remis par la fixture mock_models
    return engine


def entrees(journal):
    with journal.engine.connect() as connexion:
        return connexion.execute(select(JOURNAL).order_by(JOURNAL.c.id)).all()


def test_orchestrateur_compte_langchain_et_llamaindex(journal, rag, qwen):
    """Orchestrateur 500/7, agent Documents 400/5, RAG (MockLLM) 120/30."""
    modele = faux(appel_avec_usage("agent_documents", 500, 7),
                  appel_avec_usage("rechercher_documents", 400, 5))
    reponse = Orchestrator(rag, get_user("alice"), journal, modele).ask("Télétravail ?")
    assert reponse.text == "Trois jours de télétravail."
    [entree] = entrees(journal)
    assert (entree.tokens_entree, entree.tokens_sortie) == (1020, 42)
    assert (entree.fournisseur, entree.modele) == ("ollama", "qwen-test")


def test_delegations_paralleles_comptees(journal, rag, qwen):
    """Deux délégations dans deux threads : tous les usages arrivent au même compteur."""
    deux = ensemble(appel_avec_usage("agent_documents", 0, 0),
                    appel_avec_usage("agent_documents", 1, 1))
    deux.usage_metadata = {"input_tokens": 3, "output_tokens": 3, "total_tokens": 6}
    modele = faux(
        deux,
        appel_avec_usage("rechercher_documents", 10, 1),
        appel_avec_usage("rechercher_documents", 20, 2),
    )
    Orchestrator(rag, get_user("alice"), journal, modele).ask("Télétravail ?")
    [entree] = entrees(journal)
    # Orchestrateur 3, agents 10 et 20, RAG 120 deux fois.
    assert (entree.tokens_entree, entree.tokens_sortie) == (3 + 10 + 20 + 240, 3 + 1 + 2 + 60)


def test_sans_usage_annonce_tokens_nuls(journal, qwen):
    """Le faux modèle n'annonce rien : tokens inconnus, fournisseur et modèle connus."""
    from tests.test_agents import FauxMoteur, appel

    Orchestrator(FauxMoteur(), get_user("alice"), journal,
                 faux(appel("agent_documents"), appel("rechercher_documents"))).ask("?")
    [entree] = entrees(journal)
    assert (entree.tokens_entree, entree.tokens_sortie) == (None, None)
    assert (entree.fournisseur, entree.modele) == ("ollama", "qwen-test")


def test_fournisseur_invalide_journalise_quand_meme(journal, monkeypatch):
    from tests.test_agents import FauxMoteur

    monkeypatch.setattr(config, "LLM_PROVIDER", "inconnu")
    Orchestrator(FauxMoteur(), get_user("alice"), journal, faux(AIMessage("rien"))).ask("?")
    [entree] = entrees(journal)
    assert (entree.fournisseur, entree.modele) == (None, None)


def test_api_ask_compte_le_rag(journal, rag, qwen):
    app = api.create_app(rag, journal, faux(), FakeNotion())
    with TestClient(app) as client:
        reponse = client.post("/ask", headers=connecter(client, "alice"),
                              json={"question": "Télétravail ?"})
    assert reponse.status_code == 200
    [entree] = entrees(journal)
    assert (entree.tokens_entree, entree.tokens_sortie) == (120, 30)
    assert (entree.fournisseur, entree.modele) == ("ollama", "qwen-test")


class Abonnable:
    """Comme une réponse d'ollama : se lit par crochets, sans être un dict."""

    def __init__(self, **valeurs):
        self.valeurs = valeurs

    def __getitem__(self, cle):
        return self.valeurs[cle]


@pytest.mark.parametrize(("usage", "attendu"), [
    ({"prompt_tokens": 3, "completion_tokens": 4}, (3, 4)),  # Ollama via LlamaIndex, OpenAI
    (SimpleNamespace(prompt_tokens=5, completion_tokens=6), (5, 6)),  # objet OpenAI
    (Abonnable(prompt_tokens=7, completion_tokens=8), (7, 8)),
    ({"inputTokens": 9, "outputTokens": 10, "totalTokens": 19}, (9, 10)),  # Bedrock
    ({"input_tokens": 11, "output_tokens": 12}, (11, 12)),  # LangChain
    ({"prompt_tokens": 3}, (3, None)),
    # Ni booléen, ni texte, ni négatif : ce ne sont pas des nombres de tokens.
    ({"prompt_tokens": True, "completion_tokens": "4"}, (None, None)),
    ({"prompt_tokens": -1, "completion_tokens": 2.5}, (None, None)),
    ({}, (None, None)),
    (None, (None, None)),
])
def test_formes_de_l_usage(usage, attendu):
    with compter() as total:
        consommation._compter(usage)
    assert (total.entree, total.sortie) == attendu


def test_hors_question_rien_n_est_compte():
    consommation._compter({"prompt_tokens": 3, "completion_tokens": 4})  # aucune erreur
    with compter() as total:
        pass
    assert (total.entree, total.sortie) == (None, None)


def test_usage_additionne():
    with compter() as total:
        consommation._compter({"prompt_tokens": 3, "completion_tokens": 4})
        consommation._compter({"prompt_tokens": 10})
    assert (total.entree, total.sortie) == (13, 4)


def test_questions_successives_independantes():
    with compter() as premiere:
        consommation._compter({"prompt_tokens": 3, "completion_tokens": 4})
    with compter() as seconde:
        consommation._compter({"prompt_tokens": 1, "completion_tokens": 1})
    assert (premiere.entree, seconde.entree) == (3, 1)


def test_apres_la_question_plus_rien_n_est_compte():
    with compter() as total:
        consommation._compter({"prompt_tokens": 3, "completion_tokens": 4})
    consommation._compter({"prompt_tokens": 100, "completion_tokens": 100})
    assert (total.entree, total.sortie) == (3, 4)


class MockChatAvecUsage(MockLLM):
    """Modèle de chat, comme Ollama et OpenAI : LlamaIndex passe par chat(), pas complete()."""

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(is_chat_model=True)

    @llm_chat_callback()
    def chat(self, messages, **kwargs):
        return ChatResponse(
            message=ChatMessage(role="assistant", content="Trois jours de télétravail."),
            raw={"usage": USAGE_RAG},
        )


def test_rag_d_un_modele_de_chat(engine, journal, qwen):
    Settings.llm = MockChatAvecUsage()
    with compter() as total:
        reponse = engine.ask("Télétravail ?", get_user("alice"))
    assert reponse.text == "Trois jours de télétravail."
    assert (total.entree, total.sortie) == (120, 30)


class FauxClientOllama:
    def chat(self, **kwargs):
        return {"message": {"role": "assistant", "content": "ok"},
                "prompt_eval_count": 100, "eval_count": 10}


@pytest.mark.parametrize("appel", ["chat", "complete", "predict"])
def test_vrai_ollama_compte_une_seule_fois(appel):
    """Ollama.complete() appelle chat() : deux événements pour la même réponse."""
    llm = Ollama(model="x", context_window=4096, client=FauxClientOllama(),
                 async_client=object())
    with compter() as total:
        if appel == "chat":
            llm.chat([ChatMessage(role="user", content="q")])
        elif appel == "complete":
            llm.complete("q")
        else:
            llm.predict(PromptTemplate("q"))
    assert (total.entree, total.sortie) == (100, 10)


def test_module_recharge_compte_une_seule_fois():
    module = importlib.reload(consommation)
    llm = Ollama(model="x", context_window=4096, client=FauxClientOllama(),
                 async_client=object())
    with module.compter() as total:
        llm.chat([ChatMessage(role="user", content="q")])
    assert (total.entree, total.sortie) == (100, 10)
    inscrits = [h for h in get_dispatcher().event_handlers
                if h.class_name() == "CompteurDeTokens"]
    assert len(inscrits) == 1
