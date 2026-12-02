"""Moteur RAG : recherche filtrée par les droits, seuil de similarité, puis réponse du LLM.

Recherche vectorielle par défaut ; RECHERCHE=hybride y ajoute une recherche creuse BM25
(app/creux.py), RERANKER reclasse les extraits trouvés avant d'en garder TOP_K.

Le filtre de droits est appliqué par la base vectorielle PENDANT la recherche : un chunk
interdit n'est jamais renvoyé, donc il ne peut jamais atteindre le LLM. Demander au LLM
de « ne pas révéler » un contenu ne protégerait de rien.
"""

from dataclasses import dataclass, field

from llama_index.core import ChatPromptTemplate, QueryBundle, Settings
from llama_index.core.llms import MessageRole
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.response_synthesizers import ResponseMode
from llama_index.core.vector_stores import FilterOperator, MetadataFilter, MetadataFilters
from llama_index.core.vector_stores.types import VectorStoreQueryMode

from app import config, pii
from app.access import User
from app.garde_fou import BALISE_EXTRAITS, neutraliser
from app.ingest import build_index
from app.models import cle_reranker, get_embed_model, get_llm, get_reranker

# Piège : as_query_engine(system_prompt=...) est ignoré sans erreur par LlamaIndex, qui
# garde son gabarit anglais. Nos consignes passent donc par text_qa_template.
# Gabarits de chat : les consignes dans un vrai message système, les extraits et la question
# dans le message utilisateur. Une consigne cachée dans un extrait n'est donc jamais dans le
# même message que les règles. Un LLM qui n'est pas de chat reçoit les deux messages mis bout
# à bout (messages_to_prompt), dans le même ordre ; une ligne d'extrait qui commence par
# « assistant: » y imite un tour de parole, mais reste dans le cadre (aucun LLM du projet
# n'est concerné : Ollama, Bedrock et OpenAI sont des LLM de chat).
# Les extraits sont des données : entre deux balises. Tout chevron d'un document est
# neutralisé, pour qu'il ne puisse pas refermer le cadre lui-même. La réponse provisoire
# aussi : elle vient d'extraits.
_OUVRE, _FERME = f"<{BALISE_EXTRAITS}>", f"</{BALISE_EXTRAITS}>"


def _neutre(variable: str):
    return lambda **valeurs: neutraliser(valeurs.get(variable, ""))


def _gabarit(utilisateur: str, neutralises: tuple[str, ...]) -> ChatPromptTemplate:
    """SYSTEM_PROMPT en rôle system, `utilisateur` en rôle user, variables neutralisées."""
    return ChatPromptTemplate.from_messages(
        [
            (MessageRole.SYSTEM, config.SYSTEM_PROMPT),
            (MessageRole.USER, utilisateur),
        ],
        function_mappings={variable: _neutre(variable) for variable in neutralises},
    )


QA_PROMPT = _gabarit(
    f"Extraits :\n{_OUVRE}\n{{context_str}}\n{_FERME}\nQuestion : {{query_str}}\nRéponse : ",
    ("context_str",),
)
# Utilisé seulement si les extraits débordent du contexte : sans lui, LlamaIndex
# prendrait son gabarit anglais, sans nos consignes.
REFINE_PROMPT = _gabarit(
    "Réponse provisoire : {existing_answer}\n\nAutres extraits :\n"
    f"{_OUVRE}\n{{context_msg}}\n{_FERME}\n"
    "Question : {query_str}\nRéponse complétée : ",
    ("context_msg", "existing_answer"),
)
# Ce que le LLM peut mettre autour de NOT_FOUND (guillemets, gras, espaces insécables).
HABILLAGE = " \t\n\u00a0\u202f«»“”\"'*."


@dataclass
class Answer:
    text: str
    sources: list[str] = field(default_factory=list)
    contexts: list[str] = field(default_factory=list)


def format_source(metadata: dict, score: float | None = None) -> str:
    """« fichier, p. N, section, onglet X, ligne N (score 0.62) », selon ce qui est présent.

    Un ticket de la base helpdesk donne « Base helpdesk : ticket 101 ».
    """
    parties = [str(metadata.get("source", "source inconnue"))]
    if metadata.get("ticket") not in (None, ""):
        parties[0] += f" : ticket {metadata['ticket']}"
    for cle, gabarit in (
        ("page", "p. {}"),
        ("section", "{}"),
        ("onglet", "onglet {}"),
        ("ligne", "ligne {}"),
    ):
        valeur = metadata.get(cle)
        if valeur not in (None, ""):
            parties.append(gabarit.format(valeur))
    texte = ", ".join(parties)
    return texte if score is None else f"{texte} (score {score:.2f})"


def access_filter(user: User) -> MetadataFilters:
    """Filtre appliqué par la base vectorielle : seuls les niveaux de l'utilisateur."""
    return MetadataFilters(
        filters=[
            MetadataFilter(key="niveau", value=list(user.niveaux), operator=FilterOperator.IN)
        ]
    )


def options_recherche(top_k: int) -> dict:
    """Arguments de as_retriever / as_query_engine selon RECHERCHE et RERANKER.

    Avec un reranker, on récupère RERANK_CANDIDATS extraits (au moins top_k) : il en gardera
    top_k. En hybride, autant de candidats par la recherche creuse que par la dense.
    """
    candidats = max(config.RERANK_CANDIDATS, top_k) if config.RERANKER else top_k
    options = {"similarity_top_k": candidats}
    if config.RECHERCHE == "hybride":
        options |= {
            "vector_store_query_mode": VectorStoreQueryMode.HYBRID,
            "sparse_top_k": candidats,
            "hybrid_top_k": candidats,
        }
    return options


def postprocesseurs(top_k: int, rerankers: dict | None = None) -> list:
    """Seuil puis reranker. En hybride, le seuil (un cosinus) est déjà appliqué aux résultats
    denses avant la fusion (app/creux.py) : les scores fusionnés ne sont pas des cosinus.

    `rerankers` garde les rerankers déjà construits : un cross-encoder n'est chargé qu'une fois.
    """
    liste = []
    if config.RECHERCHE == "vectoriel":
        liste.append(SimilarityPostprocessor(similarity_cutoff=config.SIMILARITY_CUTOFF))
    if not config.RERANKER:
        return liste
    cle = cle_reranker(top_k)
    rerankers = {} if rerankers is None else rerankers
    if cle not in rerankers:
        rerankers[cle] = get_reranker(top_k)
    if rerankers[cle] is not None:
        liste.append(rerankers[cle])
    return liste


class RagEngine:
    """Index vectoriel + LLM. Les droits sont appliqués à chaque question."""

    def __init__(self, reindex: bool = False, configure_models: bool = True, backend=None):
        if configure_models:
            Settings.llm = get_llm()
            Settings.embed_model = get_embed_model()
        self.index = build_index(
            reindex=reindex, backend=backend, embed_model=Settings.embed_model
        )
        self._rerankers: dict = {}

    def ask(self, question: str, user: User) -> Answer:
        """Répond à partir des seuls extraits accessibles à `user` et au-dessus du seuil."""
        # Sans aucun niveau, pas de recherche du tout : un filtre vide ne doit rien ouvrir.
        if self.index is None or not user.niveaux or not question.strip():
            return Answer(config.NOT_FOUND)

        moteur = self.index.as_query_engine(
            llm=Settings.llm,
            filters=access_filter(user),
            node_postprocessors=postprocesseurs(config.TOP_K, self._rerankers),
            **options_recherche(config.TOP_K),
            text_qa_template=QA_PROMPT,
            refine_template=REFINE_PROMPT,
            # Pas SIMPLE_SUMMARIZE : il envoie les extraits comme une liste Python.
            response_mode=ResponseMode.COMPACT,
        )
        # Le LLM voit la question masquée selon PII_ENTREE. La recherche est locale (embedding
        # Ollama, BM25, seuil, cross-encoder) : elle garde la question d'origine, sauf avec le
        # reranker llm, qui la lit aussi. Alors seul l'embedding dense garde l'originale.
        masquee = pii.entree(question)
        if config.RERANKER.lower() == "llm":
            recherche = QueryBundle(masquee, custom_embedding_strs=[question])
        else:
            recherche = QueryBundle(question)
        requete = QueryBundle(masquee)
        noeuds = moteur.retrieve(recherche)
        if not noeuds:
            return Answer(config.NOT_FOUND)  # sans appeler le LLM

        reponse = moteur.synthesize(requete, noeuds)
        texte = str(reponse).strip()
        # Message introuvable (même habillé par le LLM) ou réponse vide, que LlamaIndex
        # remplace par « Empty Response » : message exact, sans sources.
        if texte.strip(HABILLAGE) in (config.NOT_FOUND.rstrip("."), "", "Empty Response"):
            return Answer(config.NOT_FOUND)
        # Une ligne par source, avec le score de son premier extrait (ordre du reranker, ou
        # de la recherche). Un extrait repris par le reranker llm n'a pas de score (TKT-41).
        sources = {}
        for n in noeuds:
            sources.setdefault(format_source(n.node.metadata), n)
        return Answer(
            text=pii.sortie(texte),
            sources=[format_source(n.node.metadata, n.score) for n in sources.values()],
            contexts=[n.node.get_content() for n in noeuds],
        )
