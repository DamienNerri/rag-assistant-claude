"""Tokens consommés par UNE question, tous appels de LLM confondus.

Deux bibliothèques appellent le LLM : LlamaIndex (moteur RAG) et LangChain (orchestrateur et
agents). Chacune annonce l'usage réel renvoyé par le fournisseur ; on l'additionne ici.

Le compteur de la question en cours est porté par une ContextVar : les agents tournent dans
des threads qui reçoivent une copie du contexte (LangGraph, et anyio pour FastAPI), et voient
donc le même compteur. Un thread lancé sans `contextvars.copy_context()` ne compterait rien.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Lock

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.tracers.context import register_configure_hook
from llama_index.core.instrumentation import get_dispatcher
from llama_index.core.instrumentation.event_handlers import BaseEventHandler
from llama_index.core.instrumentation.events.llm import LLMChatEndEvent, LLMCompletionEndEvent

from app import models

# Clés de l'usage selon le fournisseur : OpenAI et Ollama (via LlamaIndex), Bedrock.
CLES_ENTREE = ("prompt_tokens", "inputTokens", "input_tokens")
CLES_SORTIE = ("completion_tokens", "outputTokens", "output_tokens")


@dataclass
class Consommation:
    """Tokens d'une question. `None` tant qu'aucun appel n'a annoncé son usage."""

    entree: int | None = None
    sortie: int | None = None
    verrou: Lock = field(default_factory=Lock, repr=False, compare=False)
    # Réponses brutes déjà comptées : Ollama.complete() appelle chat(), et LlamaIndex annonce
    # alors deux fois la même réponse (fin de chat, puis fin de complétion). Hypothèse : chaque
    # appel renvoie un nouvel objet (vrai pour Ollama, OpenAI, Bedrock et les mocks).
    vues: list = field(default_factory=list, repr=False, compare=False)

    def ajouter(self, entree: int | None, sortie: int | None, reponse=None) -> None:
        with self.verrou:  # plusieurs agents peuvent finir en même temps
            if reponse is not None:
                if any(vue is reponse for vue in self.vues):
                    return
                self.vues.append(reponse)
            if entree is not None:
                self.entree = (self.entree or 0) + entree
            if sortie is not None:
                self.sortie = (self.sortie or 0) + sortie


_COURANTE: ContextVar[Consommation | None] = ContextVar("consommation", default=None)


def _nombre(valeur) -> int | None:
    """Un nombre de tokens, ou None : un booléen ou un texte ne compte pas."""
    if type(valeur) is int and valeur >= 0:
        return valeur
    return None


def _lire(objet, cle: str):
    """`objet[cle]` ou `objet.cle` : l'usage est un dict (Ollama) ou un objet (OpenAI)."""
    if objet is None:
        return None
    if isinstance(objet, dict):
        return objet.get(cle)
    try:
        return objet[cle]
    except (KeyError, TypeError, IndexError, AttributeError):
        return getattr(objet, cle, None)


def _premier(usage, cles: tuple[str, ...]) -> int | None:
    for cle in cles:
        nombre = _nombre(_lire(usage, cle))
        if nombre is not None:
            return nombre
    return None


def _compter(usage, reponse=None) -> None:
    """Ajoute l'usage au compteur de la question en cours. `reponse` : la réponse brute,
    pour ne jamais compter deux fois la même."""
    consommation = _COURANTE.get()
    if consommation is None or usage is None:
        return
    consommation.ajouter(_premier(usage, CLES_ENTREE), _premier(usage, CLES_SORTIE), reponse)


class _CompteurLangChain(BaseCallbackHandler):
    """Lit `usage_metadata` de chaque réponse d'un modèle de chat LangChain."""

    def on_llm_end(self, response, **kwargs) -> None:
        for generations in response.generations:
            for generation in generations:
                message = getattr(generation, "message", None)
                _compter(getattr(message, "usage_metadata", None))


class _CompteurLlamaIndex(BaseEventHandler):
    """Lit l'usage brut (`raw["usage"]`) de chaque réponse d'un LLM LlamaIndex."""

    @classmethod
    def class_name(cls) -> str:
        return "CompteurDeTokens"

    def handle(self, event, **kwargs) -> None:
        if isinstance(event, LLMChatEndEvent | LLMCompletionEndEvent):
            brute = getattr(event.response, "raw", None)
            _compter(_lire(brute, "usage"), brute)


# Le hook LangChain lit cette variable à chaque appel : le compteur n'agit que pendant `compter`.
_HANDLER_LANGCHAIN: ContextVar[_CompteurLangChain | None] = ContextVar(
    "compteur_langchain", default=None
)
_COMPTEUR_LANGCHAIN = _CompteurLangChain()
register_configure_hook(_HANDLER_LANGCHAIN, inheritable=True)
_DISPATCHER = get_dispatcher()
# Une seule fois, même si le module est rechargé : sinon chaque usage compterait double.
if not any(isinstance(h, BaseEventHandler) and h.class_name() == _CompteurLlamaIndex.class_name()
           for h in _DISPATCHER.event_handlers):
    _DISPATCHER.add_event_handler(_CompteurLlamaIndex())


@contextmanager
def compter() -> Iterator[Consommation]:
    """Compte les tokens de tous les appels de LLM faits dans ce bloc (et ses threads)."""
    consommation = Consommation()
    jeton = _COURANTE.set(consommation)
    jeton_handler = _HANDLER_LANGCHAIN.set(_COMPTEUR_LANGCHAIN)
    try:
        yield consommation
    finally:
        _HANDLER_LANGCHAIN.reset(jeton_handler)
        _COURANTE.reset(jeton)


def qui_repond() -> tuple[str | None, str | None]:
    """Fournisseur et modèle configurés, pour le journal ; (None, None) si LLM_PROVIDER est
    invalide : la question est journalisée quand même."""
    try:
        return models.fournisseur_et_modele()
    except ValueError:
        return None, None
