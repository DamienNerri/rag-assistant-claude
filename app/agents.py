"""Orchestrateur multi-agents : Documents (RAG), Clients (Notion) et Audit (journal).

Les droits sont appliqués par le code : l'orchestrateur ne reçoit que les agents auxquels
l'utilisateur a droit. Une injection de prompt ne peut pas appeler un outil qui n'existe pas,
et aucun outil ne prend l'utilisateur en argument.
"""

import ast
import json
import math
import operator
import re
import time
import unicodedata
from dataclasses import dataclass, field
from threading import Lock
from typing import Annotated, Any
from uuid import uuid4

import httpx
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call, wrap_tool_call
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.errors import GraphRecursionError
from notion_client.errors import NotionClientErrorBase
from pydantic import WithJsonSchema

from app import config, pii
from app.access import User, peut_utiliser
from app.audit import AuditLog
from app.clients import (
    COL_NOM,
    COL_STATUT,
    comparable,
    fetch_clients,
    search_clients,
    une_ligne,
)
from app.consommation import compter, qui_repond
from app.garde_fou import detecter, encadrer, signaler
from app.models import get_chat_model
from app.rag import Answer, RagEngine

OPERATIONS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
EXPRESSION_MAX = 200
# Ni lettre, ni commentaire, ni retour à la ligne : l'expression affichée n'est jamais du texte.
EXPRESSION_REFUSEE = "Expression refusée : nombres, + - * / et parenthèses seulement."
EXPRESSION = re.compile(r"[0-9. ()+\-*/]+")
EXPRESSION_VIRGULE = (
    "Expression refusée : écrivez les décimales avec un point (12.5), pas une virgule."
)
EXPRESSION_ESPACE = "Expression refusée : écrivez les nombres sans espace (12000)."
JOURS = 7
# Extraits des erreurs de lecture d'une réponse d'Ollama (nombre géant, « {{}} », « 99…9+1j »).
ILLISIBLES = ("integer string conversion", "unhashable type", "int too large to convert to float")
CRITERE_MAX = 100
# Facultatifs dans un nom : « Garage Lemaire et Fils », « Garage de M. Lemaire », « l'Europe ».
# « Garage M » n'en souffre pas : à une liaison près, deux noms se retirent mot à mot.
LIAISONS = frozenset(("et", "de", "du", "des", "d", "la", "le", "les", "l", "m", "mme"))
# Entre un nom et un statut, ces mots en font deux demandes (« Garage Lemaire et les résiliés »).
CONJONCTIONS = frozenset(("et", "ou"))
# Début des mots qui parlent de paiement : sans l'un d'eux, la question ne porte pas dessus.
MOTS_LICENCE = (
    "licen", "paye", "payant", "paie", "impay", "factur", "regl", "dette", "solde",
    "retard", "doit", "doiv",
)

# Annoncés au modèle avec leur type, mais jamais refusés par Pydantic : avec return_direct,
# une erreur de validation finirait la question sans nouvel essai. Le code convertit.
Texte = Annotated[Any, WithJsonSchema({"type": "string"})]
Entier = Annotated[Any, WithJsonSchema({"type": "integer"})]


def _affichable(valeur):
    """None si Python refuse de l'écrire : entier de plus de 4300 chiffres, imbrication extrême."""
    try:
        str(valeur)
    except (ValueError, RecursionError):
        return None
    return valeur


class ReponseIllisibleError(Exception):
    """Le modèle a envoyé des arguments d'outil que le client ne sait pas lire."""


@wrap_model_call
def _reponse_lisible(request, handler):
    """Ollama : un nombre géant, « {{}} »… font échouer la lecture, avant tout outil."""
    try:
        return handler(request)
    except (RecursionError, MemoryError) as erreur:  # MemoryError : pile de l'analyseur
        raise ReponseIllisibleError from erreur
    except (ValueError, TypeError, OverflowError) as erreur:
        # Seulement ces messages : un réglage faux doit rester visible.
        if not any(m in str(erreur) for m in ILLISIBLES):
            raise
        raise ReponseIllisibleError from erreur


@wrap_model_call
def _resultats_encadres(request, handler):
    """Un résultat d'outil renvoyé au modèle est une donnée : encadré, et déclaré comme tel.

    Aujourd'hui les outils répondent directement (return_direct) : seul un appel en erreur
    revient au modèle. Ce cadre vaut pour tout ce qui reviendrait au modèle si cela changeait.
    Sans résultat d'outil, la requête n'est pas touchée.
    """
    if not any(isinstance(m, ToolMessage) for m in request.messages):
        return handler(request)
    # Le modèle revoit tout l'historique à chaque appel de la boucle : seuls les résultats
    # arrivés depuis sa dernière réponse sont nouveaux et journalisés. Chaque tool_call_id
    # n'a qu'un résultat, qui n'est donc journalisé qu'une fois (les plus anciens l'ont été
    # à l'appel précédent ; chaque question repart d'un historique vide).
    derniere = max(
        (i for i, m in enumerate(request.messages) if isinstance(m, AIMessage)), default=-1
    )
    messages = []
    for i, message in enumerate(request.messages):
        if isinstance(message, ToolMessage):
            contenu = message.content
            texte = contenu if isinstance(contenu, str) else str(message.text)
            motifs = detecter(texte) if i > derniere else []
            if motifs:
                signaler(f"le résultat de l'outil {message.name or 'inconnu'}", motifs)
            message = message.model_copy(update={"content": encadrer(texte)})
        messages.append(message)
    consignes = "\n\n".join(filter(None, [request.system_prompt, config.TOOL_DATA_PROMPT]))
    return handler(request.override(messages=messages, system_prompt=consignes))


@wrap_tool_call
def _sans_entier_geant(request, handler):
    """Avant l'outil : LangChain écrit lui-même les arguments en texte, et lèverait."""
    appel = request.tool_call
    args = {nom: _affichable(valeur) for nom, valeur in appel["args"].items()}
    return handler(request.override(tool_call={**appel, "args": args}))


def _critere(valeur) -> str:
    """Texte court, sur une ligne ; None, « null », un objet ou un booléen comptent comme vide."""
    if isinstance(valeur, list):
        valeur = valeur[0] if len(valeur) == 1 else None
    if isinstance(valeur, str | int | float) and not isinstance(valeur, bool):
        texte = une_ligne(str(valeur))[:CRITERE_MAX].strip()
        return "" if texte.casefold() in ("null", "none") else texte
    return ""


def _oui_non(valeur) -> str:
    """Critère Oui/Non : un modèle peut aussi envoyer un booléen, ou « true » et « false »."""
    if isinstance(valeur, list) and len(valeur) == 1:
        valeur = valeur[0]
    if isinstance(valeur, bool):
        valeur = str(valeur)
    texte = _critere(valeur)
    return {"true": "Oui", "false": "Non"}.get(texte.casefold(), texte)


def _mots(texte: str) -> list[str]:
    """Mots en minuscules, sans accent."""
    sans_accent = unicodedata.normalize("NFKD", texte.casefold())
    return re.findall(r"\w+", "".join(c for c in sans_accent if not unicodedata.combining(c)))


def _debuts(valeur: str) -> list[str]:
    """Début de chaque mot : « actifs » se reconnaît dans la question pour Actif."""
    return [mot[: max(4, len(mot) - 2)] for mot in _mots(valeur)]


def _utiles(mots: list[str]) -> list[str]:
    """Les mots d'un nom sans ses liaisons."""
    return [m for m in mots if m not in LIAISONS]


def _sans(mots: list[str], valeur: str, exact: bool) -> list[str]:
    """Les mots de la question sans la valeur, où qu'elle soit.

    `exact` : mots à la suite ; sinon une liaison peut manquer ou s'ajouter.
    """
    debuts = _debuts(valeur if exact else " ".join(_utiles(_mots(valeur))))
    reste, i = [], 0
    while i < len(mots):
        fin, trouves = i, 0
        while fin < len(mots) and trouves < len(debuts):
            if mots[fin].startswith(debuts[trouves]):
                trouves += 1
            elif exact or not trouves or mots[fin] not in LIAISONS:
                break
            fin += 1
        if debuts and trouves == len(debuts):
            i = fin
        else:
            reste.append(mots[i])
            i += 1
    return reste


def _dans_la_question(critere: str, valeur: str, question: str) -> bool:
    """Le critère se retrouve-t-il dans la question ? Approximatif : sert à prévenir, pas à filtrer.

    Le début des mots suffit (« actifs » pour Actif) ; la licence se reconnaît à son vocabulaire.
    """
    mots = _mots(question)
    if critere == "licence payée":
        return any(mot.startswith(MOTS_LICENCE) for mot in mots)
    debuts = _debuts(valeur)
    # Un critère sans mot (« * ») n'est jamais dans la question.
    return bool(debuts) and all(any(m.startswith(d) for m in mots) for d in debuts)


def _oublies(
    lignes: list[dict], noms: list[str], statuts: list[str], question: str
) -> list[str]:
    """« statut = Résilié » : les valeurs de la base présentes dans la question, non appliquées.

    `noms` et `statuts` : ce que tous les appels ont appliqué, ensemble.
    """
    oublies = []
    for critere, colonne, appliques in (("nom", COL_NOM, noms), ("statut", COL_STATUT, statuts)):
        # Inconnue de la base, la valeur appliquée ne trouve rien : elle ne couvre rien.
        connues = {comparable(ligne[colonne]) for ligne in lignes}
        couvertes = [a for a in dict.fromkeys(appliques) if comparable(a) in connues]
        valeurs = list(dict.fromkeys(une_ligne(ligne[colonne]) for ligne in lignes))
        signalees = []
        # Les plus longues d'abord : un nom signalé ne signale pas aussi celui qu'il contient.
        for valeur in sorted(valeurs, key=lambda v: len(_mots(v)), reverse=True):
            mots = set(_mots(valeur))
            if any(set(_mots(a)) == mots for a in couvertes):
                continue
            # « Garage Lemaire » n'est oublié, à côté de « Garage Lemaire Fils », que s'il est
            # encore dans la question une fois ce nom retiré.
            reste = _mots(question)
            plus_longues = [v for v in (*couvertes, *signalees) if mots < set(_mots(v))]
            for autre in sorted(plus_longues, key=lambda v: len(_mots(v)), reverse=True):
                # Un nom seulement signalé est peut-être une énumération (« Dupont et Martin »).
                # Deux noms à une liaison près (« Hotel Gare », « Hotel de la Gare ») aussi.
                exact = autre not in couvertes or _utiles(_mots(autre)) == _utiles(_mots(valeur))
                reste = _sans(reste, autre, exact)
            if _compose(valeur, couvertes) and _sans(reste, valeur, exact=True) == reste:
                continue  # « Dupont et Martin » : deux noms appliqués, pas « Dupont Martin »
            if _dans_la_question(critere, valeur, " ".join(reste)):
                signalees.append(valeur)
        oublies += [f"{critere} = {v[:CRITERE_MAX]}" for v in valeurs if v in signalees]
    return oublies


def _compose(valeur: str, couvertes: list[str]) -> bool:
    """« Dupont Martin » est-il fait de noms plus courts appliqués (Dupont, Martin) ?"""
    mots = set(_mots(valeur))
    parties = [set(_mots(a)) for a in couvertes if set(_mots(a)) < mots]
    return len(parties) > 1 and set(_utiles(_mots(valeur))) <= set().union(*parties)


def _occurrences(mots: list[str], valeur: str) -> list[tuple[int, int]]:
    """Début et fin de chaque passage de la question où la valeur est écrite d'un bloc."""
    debuts = _debuts(valeur)
    n = len(debuts)
    return [
        (i, i + n) for i in range(len(mots) - n + 1)
        if n and all(mots[i + j].startswith(d) for j, d in enumerate(debuts))
    ]


def _decoupe(question: str) -> tuple[list[str], list[bool]]:
    """Les mots de la question (comme `_mots`, à la ponctuation près), et pour chacun :
    est-ce « et » ou « ou » ?

    Chaque mot est lu avec ses accents : « où » n'est pas une conjonction.
    """
    mots, conjonctions = [], []
    for brut in re.findall(r"\w+", unicodedata.normalize("NFC", question.casefold())):
        morceaux = _mots(brut)
        mots += morceaux
        conjonctions += [brut in CONJONCTIONS] * len(morceaux)
    return mots, conjonctions


def _apres(conjonction: list[bool], pos: int, limite: int, occurrences: list) -> int:
    """Avance sur l'énumération accolée (« et Cabinet Vasseur ») : valeurs du même critère."""
    while True:
        suite = pos + 1 if pos < limite and conjonction[pos] else pos
        fins = [b for a, b in occurrences if a == suite and b <= limite]
        if not fins:
            return pos
        pos = max(fins)  # la plus longue : « Garage Lemaire Fils », pas « Garage Lemaire »


def _avant(conjonction: list[bool], pos: int, limite: int, occurrences: list) -> int:
    """Recule sur l'énumération accolée (« Cabinet Vasseur et ») : valeurs du même critère."""
    while True:
        suite = pos - 1 if pos > limite and conjonction[pos - 1] else pos
        debuts = [a for a, b in occurrences if b == suite and a >= limite]
        if not debuts:
            return pos
        pos = min(debuts)


def _qualifie(
    mots: list[str], conjonction: list[bool], nom: str, statut: str,
    autres: dict[str, list[str]],
) -> bool:
    """Le statut porte-t-il sur le nom ? Oui si, quelque part, aucun « et » ni « ou » ne les
    sépare. `autres` : les autres noms et statuts appliqués.

    « Garage Lemaire est-il résilié ? » : oui. « Garage Lemaire et les résiliés ? » : non.
    Une énumération accolée ne sépare pas : dans « Garage Lemaire et Cabinet Vasseur sont-ils
    résiliés ? », le « et » entre les deux noms ne coupe pas Garage Lemaire du statut. Dans
    « Garage Lemaire est-il actif et Cabinet Vasseur résilié ? », il le coupe de Résilié.
    """
    occurrences = {
        critere: [o for valeur in valeurs for o in _occurrences(mots, valeur)]
        for critere, valeurs in autres.items()
    }
    for debut_n, fin_n in _occurrences(mots, nom):
        for debut_s, fin_s in _occurrences(mots, statut):
            if fin_n <= debut_s:
                debut, fin, gauche, droite = fin_n, debut_s, "nom", "statut"
            elif fin_s <= debut_n:
                debut, fin, gauche, droite = fin_s, debut_n, "statut", "nom"
            else:
                continue  # statut écrit dans le nom (« Garage Actif ») : pas demandé là
            # On retire l'énumération accolée à chaque élément, puis on cherche au milieu.
            debut = _apres(conjonction, debut, fin, occurrences[gauche])
            fin = _avant(conjonction, fin, debut, occurrences[droite])
            if not any(conjonction[debut:fin]):
                return True
    return False


def _separes(lignes: list[dict], appels: list[tuple[str, str]], question: str) -> list[str]:
    """« nom = Garage Lemaire et statut = Résilié » : cherchés par deux appels, jamais ensemble.

    L'union des deux réponses couvre la question, pas leur intersection.
    """
    noms = {comparable(ligne[COL_NOM]): une_ligne(ligne[COL_NOM]) for ligne in lignes}
    statuts = {comparable(ligne[COL_STATUT]): une_ligne(ligne[COL_STATUT]) for ligne in lignes}
    ensemble = {(comparable(n), comparable(s)) for n, s in appels}
    mots, conjonction = _decoupe(question)

    def ordre(valeurs: dict, appliquees) -> list[str]:
        """Dans l'ordre de la question, pas des appels : des délégations parallèles finissent
        dans un ordre qui varie."""
        cles = dict.fromkeys(comparable(a) for a in appliquees if comparable(a) in valeurs)
        premiere = {c: min((d for d, _ in _occurrences(mots, valeurs[c])), default=len(mots))
                    for c in cles}
        return sorted(cles, key=lambda c: premiere[c])

    seuls_noms = ordre(noms, (n for n, _ in appels))
    seuls_statuts = ordre(statuts, (s for _, s in appels))
    separes = []
    for n in seuls_noms:
        for s in seuls_statuts:
            autres = {
                "nom": [noms[a] for a in seuls_noms if a != n],
                "statut": [statuts[a] for a in seuls_statuts if a != s],
            }
            if (n, s) not in ensemble and _qualifie(mots, conjonction, noms[n], statuts[s], autres):
                separes.append(
                    f"nom = {noms[n][:CRITERE_MAX]} et statut = {statuts[s][:CRITERE_MAX]}"
                )
    return separes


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
    # Message précis seulement pour un calcul mal écrit, jamais pour du texte.
    if (isinstance(expression, str) and len(expression) <= EXPRESSION_MAX
            and re.fullmatch(r"[0-9.,()+\-*/\s]+", expression)):
        if re.search(r"[0-9]\s*,\s*[0-9]", expression):
            raise ValueError(EXPRESSION_VIRGULE)
        if re.search(r"[0-9]\s+[0-9]", expression):
            raise ValueError(EXPRESSION_ESPACE)
    try:
        if (not isinstance(expression, str) or len(expression) > EXPRESSION_MAX
                or not EXPRESSION.fullmatch(expression)):
            raise ValueError
        resultat = _calculer(ast.parse(expression.strip(), mode="eval").body)
        if not math.isfinite(resultat):
            raise ValueError
    except (ValueError, SyntaxError, ArithmeticError, RecursionError, MemoryError):
        raise ValueError(EXPRESSION_REFUSEE) from None
    return resultat


@dataclass
class Trace:
    """Ce qui s'est réellement passé pour UNE question : c'est elle qui part au journal."""

    question: str = ""
    agents: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    # Résultats d'outils, par agent (ou « calculer ») : la réponse vient d'eux seuls.
    resultats: dict[str, list[str]] = field(default_factory=dict)
    # Agents qui n'ont rien compris, ou répondu sans appeler leur outil.
    echecs: set[str] = field(default_factory=set)
    # La base clients, lue une seule fois par question. Jamais dans un message : le traçage
    # (LangSmith) y verrait toute la base.
    base: list[dict] | None = field(default=None, repr=False)
    # Par appel Clients : nom et statut appliqués. Le message n'en porte que la clé.
    lectures: dict[str, tuple[str, str]] = field(default_factory=dict)
    gardees: list[str] = field(default_factory=list)  # clés des appels allés au bout
    verrou: Lock = field(default_factory=Lock, repr=False)
    verrou_notion: Lock = field(default_factory=Lock, repr=False)
    # Lectures en échec, et la dernière erreur : un appel qui attendait pendant une panne
    # reçoit la même erreur, sans relire.
    pannes: int = 0
    panne: Exception | None = field(default=None, repr=False)

    def lire_clients(self, notion_client=None) -> list[dict]:
        """La base clients, lue au premier appel ; les appels suivants, même parallèles, la
        reprennent. Une lecture en échec n'est pas gardée : un appel arrivé après réessaie."""
        # Lu hors du verrou : atomique avec le GIL de CPython.
        vues = self.pannes
        with self.verrou_notion:
            if self.base is None:
                if self.pannes != vues:  # en panne pendant qu'on attendait
                    # Même objet pour tous : sans sa pile, elle ne s'allonge pas à chaque levée.
                    raise self.panne.with_traceback(None)
                try:
                    self.base = fetch_clients(notion_client)
                except Exception as erreur:
                    self.pannes += 1
                    self.panne = erreur
                    raise
            return self.base

    def ajouter(self, nom: str, texte: str) -> None:
        self.resultats.setdefault(nom, []).append(texte)

    def reponse(self) -> str:
        """Textes sans doublon, dans un ordre fixe, puis les agents en échec.

        NOT_FOUND seulement s'il n'y a pas d'autre réponse.
        """
        noms = ("calculer", "documents", "clients", "audit")
        textes = dict.fromkeys(t for nom in noms for t in self.resultats.get(nom, []))
        oublis = self._oublis()
        utiles = [t for t in textes if t not in (config.NOT_FOUND, config.NOT_UNDERSTOOD)]
        if not utiles and config.NOT_FOUND in textes:
            utiles = [config.NOT_FOUND]
        if utiles:
            clients = self.resultats.get("clients", [])
            avant = next((i for i, t in enumerate(utiles) if t in clients), 0)
            utiles[avant:avant] = oublis
            return "\n\n".join([*utiles, *self._echecs()])
        return next(iter(textes), config.NOT_FOUND)

    def _oublis(self) -> list[str]:
        """Une phrase si les appels Clients, pris ensemble, ne couvrent pas la question.

        Signalé, pas appliqué : la reconnaissance est approximative.
        """
        if not self.gardees:
            return []
        appels = [self.lectures[cle] for cle in self.gardees]
        lignes = self.base or []
        phrases = []
        oublies = ", ".join(_oublies(
            lignes, [nom for nom, _ in appels], [statut for _, statut in appels], self.question
        ))
        if oublies:
            phrases.append(f"Attention, critère de la question non appliqué : {oublies}.")
        separes = ", ".join(_separes(lignes, appels, self.question))
        if separes:
            phrases.append(
                f"Attention, critères de la question cherchés séparément, jamais ensemble : "
                f"{separes}."
            )
        return phrases

    def _echecs(self) -> list[str]:
        """Une phrase par agent en échec sans réponse à montrer, à côté d'un autre résultat."""
        vides = {config.NOT_FOUND, config.NOT_UNDERSTOOD}
        rates = [
            nom for nom in ("documents", "clients", "audit")
            if nom in self.echecs and vides.issuperset(self.resultats.get(nom, []))
        ]
        if not set(self.resultats).difference(rates):
            return []  # aucun autre résultat à compléter
        return [config.AGENT_FAILED.format(nom.capitalize()) for nom in rates]

    def ajouter_sources(self, sources) -> None:
        with self.verrou:  # les agents peuvent tourner dans des threads différents
            self.sources = list(dict.fromkeys([*self.sources, *sources]))


def _agent(model, outils: list, prompt: str):
    return create_agent(
        model, outils, system_prompt=prompt,
        middleware=[_reponse_lisible, _resultats_encadres, _sans_entier_geant],
    )


def documents_agent(model, engine: RagEngine, user: User, trace: Trace):
    """Agent Documents, pour un utilisateur fixé par le code."""

    @tool(return_direct=True)
    def rechercher_documents(question: Texte = "") -> str:
        """Cherche la réponse à la question dans les documents internes et le helpdesk."""
        # La question d'origine, pas celle recopiée par le modèle (accents cassés).
        reponse = engine.ask(trace.question, user)
        trace.ajouter_sources(reponse.sources)
        return reponse.text

    return _agent(model, [rechercher_documents], config.DOCUMENTS_PROMPT)


def clients_agent(model, trace: Trace, notion_client=None):
    """Agent Clients : la base Notion en direct. Le total vient du code, pas du LLM."""

    # Artifact : la clé de la lecture, jamais montrée au modèle ; `delegate` dit si elle compte.
    @tool(return_direct=True, response_format="content_and_artifact")
    def rechercher_clients(
        nom: Texte = "", statut: Texte = "", licence_payee: Texte = ""
    ) -> tuple[str, str | None]:
        """Liste les clients et le total de leurs montants. Laisser vide un critère non demandé.

        nom : nom exact du client. statut : statut exact du client.
        licence_payee : « Oui » ou « Non » (« Non » pour les impayés).
        """
        nom, statut, licence_payee = _critere(nom), _critere(statut), _oui_non(licence_payee)
        try:
            texte = search_clients(
                nom, statut, licence_payee, lire=lambda: trace.lire_clients(notion_client)
            )
        # Avant ValueError : leur texte technique ne doit pas être affiché.
        except (NotionClientErrorBase, httpx.HTTPError, httpx.InvalidURL,
                json.JSONDecodeError, UnicodeError):
            return config.NOTION_DOWN, None
        except ValueError as erreur:
            return str(erreur), None
        trace.ajouter_sources([config.SOURCE_CLIENTS])
        # Affichés : un petit modèle ajoute parfois un critère qui n'est pas dans la question.
        criteres = {"nom": nom, "statut": statut, "licence payée": licence_payee}
        appliques = ", ".join(f"{c} = {v}" for c, v in criteres.items() if v)
        absents = ", ".join(
            c for c, v in criteres.items() if v and not _dans_la_question(c, v, trace.question)
        )
        alerte = f"Attention, critère absent de la question : {absents}. " if absents else ""
        reponse = f"{texte}\n{alerte}Critères appliqués : {appliques or 'aucun'}"
        cle = uuid4().hex
        trace.lectures[cle] = (nom, statut)
        return reponse, cle

    return _agent(model, [rechercher_clients], config.CLIENTS_PROMPT)


def audit_agent(model, audit: AuditLog):
    """Agent Audit : seulement les requêtes prévues par AuditLog."""

    @tool(return_direct=True)
    def statistiques_questions(jours: Entier = JOURS) -> str:
        """Nombre de questions posées, par utilisateur et par agent ; latence p50 et p95 ;
        tokens et coût estimé par fournisseur."""
        try:
            return audit.stats(JOURS if jours is None else jours)
        except ValueError as erreur:
            return str(erreur)

    @tool(return_direct=True)
    def consultations(agent: Texte = "", jours: Entier = JOURS) -> str:
        """Qui a utilisé un agent (documents, clients ou audit), quand et pour quelle question."""
        try:
            return audit.consultations(
                _critere(agent).removeprefix("agent_"), JOURS if jours is None else jours
            )
        except ValueError as erreur:
            return str(erreur)

    return _agent(model, [statistiques_questions, consultations], config.AUDIT_PROMPT)


def _poser(agent, question: str) -> list:
    return agent.invoke(
        # Le modèle (parfois dans le cloud) voit la question masquée selon PII_ENTREE.
        {"messages": [{"role": "user", "content": pii.entree(question)}]},
        {"recursion_limit": config.AGENT_MAX_STEPS},
    )["messages"]


def delegate(nom: str, agent, trace: Trace) -> str:
    """Pose la question d'ORIGINE à l'agent ; sa réponse vient de ses outils, telle quelle."""
    trace.agents.append(nom)  # avant l'appel : un échec doit se voir dans le journal
    try:
        messages = _poser(agent, trace.question)
    except (GraphRecursionError, ReponseIllisibleError):
        # Ici et pas plus haut : l'erreur d'un autre agent, lancé en même temps, reste visible.
        # Ce qui est déjà obtenu par cet agent n'est pas gardé : il n'est pas allé au bout.
        trace.ajouter(nom, config.NOT_UNDERSTOOD)
        trace.echecs.add(nom)
        return config.NOT_UNDERSTOOD
    appels = [m for m in messages if isinstance(m, ToolMessage)]
    textes = [m.content for m in appels if m.status != "error"]
    # Seuls les appels gardés comptent : un appel en échec ne couvre pas la question.
    trace.gardees += [m.artifact for m in appels if m.artifact]
    if not textes:
        trace.echecs.add(nom)
    # Sans résultat d'outil, la réponse serait une invention du modèle.
    for texte in textes or [config.NOT_UNDERSTOOD if appels else config.NOT_FOUND]:
        trace.ajouter(nom, texte)
    return "\n".join(textes)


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
        @tool(return_direct=True)
        def calculer(expression: Texte) -> str:  # obligatoire, pour mistral
            """Calcule une expression : nombres, + - * / et parenthèses."""
            try:
                texte = f"{expression} = {safe_eval(expression)}"
            except ValueError as erreur:
                texte = str(erreur)
            # Le résultat vient du code : le modèle ne peut pas le recopier de travers.
            trace.ajouter("calculer", texte)
            return texte

        # `question` est ignorée : le modèle ne peut ni la reformuler, ni choisir l'utilisateur.
        # L'argument existe car mistral n'appelle pas un outil qui n'en a aucun.
        @tool(return_direct=True)
        def agent_documents(question: Texte = "") -> str:
            """Documents internes : règles, procédures, télétravail, matériel, helpdesk…"""
            agent = documents_agent(self.model, self.engine, self.user, trace)
            return delegate("documents", agent, trace)

        @tool(return_direct=True)
        def agent_clients(question: Texte = "") -> str:
            """Base clients : clients, statuts, licences payées ou impayées, montants, totaux."""
            agent = clients_agent(self.model, trace, self.notion_client)
            return delegate("clients", agent, trace)

        @tool(return_direct=True)
        def agent_audit(question: Texte = "") -> str:
            """Journal d'audit : qui a consulté quoi et quand, nombre de questions posées."""
            return delegate("audit", audit_agent(self.model, self.audit), trace)

        agents = {"documents": agent_documents, "clients": agent_clients, "audit": agent_audit}
        autorises = [outil for nom, outil in agents.items() if peut_utiliser(self.user, nom)]
        return [calculer, *autorises]

    def ask(self, question: str) -> Answer:
        """Répond, et écrit TOUJOURS la question au journal, même en cas d'échec."""
        trace = Trace(question=question)
        debut = time.perf_counter()
        with compter() as usage:
            try:
                return self._repondre(trace)
            finally:
                duree_ms = (time.perf_counter() - debut) * 1000
                self.audit.record(
                    self.user.login, question, trace.agents, trace.sources, duree_ms,
                    usage.entree, usage.sortie, *qui_repond(),
                )

    def _repondre(self, trace: Trace) -> Answer:
        if not trace.question.strip():
            return Answer(config.NOT_FOUND)
        agent = _agent(self.model, self._outils(trace), config.ORCHESTRATOR_PROMPT)
        try:
            _poser(agent, trace.question)
        except (GraphRecursionError, ReponseIllisibleError):
            # Le modèle boucle ou répond n'importe quoi : on garde ce qui est déjà obtenu.
            if not trace.resultats:
                return Answer(config.NOT_UNDERSTOOD)
        # Les résultats partent tels quels, sans réécriture par le modèle. Sans aucun
        # résultat d'outil, il répondrait de mémoire : rien ne le prouve.
        return Answer(pii.sortie(trace.reponse()), trace.sources)
