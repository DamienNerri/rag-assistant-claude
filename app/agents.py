"""Orchestrateur multi-agents : Documents (RAG), Clients (Notion) et Audit (journal).

Les droits sont appliqués par le code : l'orchestrateur ne reçoit que les agents auxquels
l'utilisateur a droit. Une injection de prompt ne peut pas appeler un outil qui n'existe pas,
et aucun outil ne prend l'utilisateur en argument.
"""

import ast
import math
import operator
import time
from dataclasses import dataclass, field

from langchain.agents import create_agent
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool

from app import config
from app.access import User, peut_utiliser
from app.audit import AuditLog
from app.clients import search_clients
from app.models import get_chat_model
from app.rag import Answer, RagEngine

OPERATIONS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
EXPRESSION_MAX = 200


def _calculer(noeud):
    if isinstance(noeud, ast.Constant) and type(noeud.value) in (int, float):
        return noeud.value
    if isinstance(noeud, ast.BinOp) and type(noeud.op) in OPERATIONS:
        return OPERATIONS[type(noeud.op)](_calculer(noeud.left), _calculer(noeud.right))
    if isinstance(noeud, ast.UnaryOp) and isinstance(noeud.op, ast.USub):
        return -_calculer(noeud.operand)
    raise ValueError


def safe_eval(expression: str) -> int | float:
    """Nombres, + - * /, parenthèses et signe moins ; tout le reste lève ValueError."""
    try:
        if len(expression) > EXPRESSION_MAX:
            raise ValueError
        resultat = _calculer(ast.parse(expression.strip(), mode="eval").body)
        if not math.isfinite(resultat):
            raise ValueError
    except (ValueError, SyntaxError, ArithmeticError, RecursionError, MemoryError):
        raise ValueError(f"Expression refusée : {expression[:50]!r}") from None
    return resultat


@dataclass
class Trace:
    """Ce qui s'est réellement passé pour UNE question : c'est elle qui part au journal."""

    question: str = ""
    agents: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    reponses: dict[str, str] = field(default_factory=dict)  # par agent
    calcul: bool = False

    def ajouter_sources(self, sources) -> None:
        self.sources += [s for s in sources if s not in self.sources]


def documents_agent(model, engine: RagEngine, user: User, trace: Trace):
    """Agent Documents, pour un utilisateur fixé par le code."""

    @tool(return_direct=True)
    def rechercher_documents(question: str = "") -> str:
        """Cherche la réponse à la question dans les documents internes et le helpdesk."""
        # La question d'origine, pas celle recopiée par le modèle (accents cassés).
        reponse = engine.ask(trace.question or question, user)
        trace.ajouter_sources(reponse.sources)
        return reponse.text

    return create_agent(model, [rechercher_documents], system_prompt=config.DOCUMENTS_PROMPT)


def clients_agent(model, trace: Trace, notion_client=None):
    """Agent Clients : la base Notion en direct. Le total vient du code, pas du LLM."""

    @tool(return_direct=True)
    def rechercher_clients(
        nom: str | None = "", statut: str | None = "", licence_payee: str | None = ""
    ) -> str:
        """Liste les clients et le total de leurs montants. Laisser vide un critère non demandé.

        nom : nom exact du client. statut : statut exact du client.
        licence_payee : « Oui » ou « Non » (« Non » pour les impayés).
        """
        try:
            texte = search_clients(nom, statut, licence_payee, client=notion_client)
        except ValueError as erreur:
            return str(erreur)
        trace.ajouter_sources([config.SOURCE_CLIENTS])
        # Affichés : un petit modèle ajoute parfois un critère qui n'est pas dans la question.
        criteres = {"nom": nom, "statut": statut, "licence payée": licence_payee}
        appliques = ", ".join(f"{c} = {v.strip()}" for c, v in criteres.items() if v and v.strip())
        return f"{texte}\nCritères appliqués : {appliques or 'aucun'}"

    return create_agent(model, [rechercher_clients], system_prompt=config.CLIENTS_PROMPT)


def audit_agent(model, audit: AuditLog):
    """Agent Audit : seulement les requêtes prévues par AuditLog."""

    @tool(return_direct=True)
    def statistiques_questions(jours: int | None = 7) -> str:
        """Nombre de questions posées, par utilisateur et par agent."""
        try:
            return audit.stats(7 if jours is None else jours)
        except ValueError as erreur:
            return str(erreur)

    @tool(return_direct=True)
    def consultations(agent: str, jours: int | None = 7) -> str:
        """Qui a utilisé un agent (documents, clients ou audit), quand et pour quelle question."""
        try:
            return audit.consultations(
                agent.strip().removeprefix("agent_"), 7 if jours is None else jours
            )
        except ValueError as erreur:
            return str(erreur)

    return create_agent(
        model, [statistiques_questions, consultations], system_prompt=config.AUDIT_PROMPT
    )


def _poser(agent, question: str) -> list:
    return agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        {"recursion_limit": config.AGENT_MAX_STEPS},
    )["messages"]


def delegate(nom: str, agent, trace: Trace) -> str:
    """Pose la question d'ORIGINE à l'agent ; sa réponse vient de ses outils, telle quelle."""
    trace.agents.append(nom)  # avant l'appel : un échec doit se voir dans le journal
    textes = [
        m.content for m in _poser(agent, trace.question)
        if isinstance(m, ToolMessage) and m.status != "error"
    ]
    # Sans résultat d'outil, la réponse serait une invention du modèle.
    trace.reponses[nom] = "\n".join(dict.fromkeys(textes)) or config.NOT_FOUND
    return trace.reponses[nom]


class Orchestrator:
    """Routeur : choisit un agent parmi ceux de l'utilisateur, et journalise chaque question."""

    def __init__(self, engine, user: User, audit: AuditLog, model=None, notion_client=None):
        self.engine = engine
        self.user = user
        self.audit = audit
        self.model = model or get_chat_model()
        self.notion_client = notion_client
        self.tool_names = [t.name for t in self._outils(Trace())]

    def _outils(self, trace: Trace) -> list:
        @tool
        def calculer(expression: str) -> str:
            """Calcule une expression : nombres, + - * / et parenthèses."""
            try:
                resultat = safe_eval(expression)
            except ValueError as erreur:
                return str(erreur)
            trace.calcul = True
            return str(resultat)

        # `question` est ignorée : le modèle ne peut ni la reformuler, ni choisir l'utilisateur.
        # L'argument existe car mistral n'appelle pas un outil qui n'en a aucun.
        @tool(return_direct=True)
        def agent_documents(question: str = "") -> str:
            """Documents internes : règles, procédures, télétravail, matériel, helpdesk…"""
            agent = documents_agent(self.model, self.engine, self.user, trace)
            return delegate("documents", agent, trace)

        @tool(return_direct=True)
        def agent_clients(question: str = "") -> str:
            """Base clients : clients, statuts, licences payées ou impayées, montants, totaux."""
            agent = clients_agent(self.model, trace, self.notion_client)
            return delegate("clients", agent, trace)

        @tool(return_direct=True)
        def agent_audit(question: str = "") -> str:
            """Journal d'audit : qui a consulté quoi et quand, nombre de questions posées."""
            return delegate("audit", audit_agent(self.model, self.audit), trace)

        agents = {"documents": agent_documents, "clients": agent_clients, "audit": agent_audit}
        autorises = [outil for nom, outil in agents.items() if peut_utiliser(self.user, nom)]
        return [calculer, *autorises]

    def ask(self, question: str) -> Answer:
        """Répond, et écrit TOUJOURS la question au journal, même en cas d'échec."""
        trace = Trace(question=question)
        debut = time.perf_counter()
        try:
            return self._repondre(trace)
        finally:
            duree_ms = (time.perf_counter() - debut) * 1000
            self.audit.record(self.user.login, question, trace.agents, trace.sources, duree_ms)

    def _repondre(self, trace: Trace) -> Answer:
        if not trace.question.strip():
            return Answer(config.NOT_FOUND)
        agent = create_agent(
            self.model, self._outils(trace), system_prompt=config.ORCHESTRATOR_PROMPT
        )
        dernier = _poser(agent, trace.question)[-1]
        if trace.reponses:
            # Les réponses des agents partent telles quelles, sans réécriture par le modèle.
            texte = "\n\n".join(dict.fromkeys(trace.reponses.values()))
            return Answer(texte, trace.sources)
        # Sans agent ni calcul, le modèle répond de mémoire : rien ne le prouve.
        return Answer(dernier.text if trace.calcul else config.NOT_FOUND)
