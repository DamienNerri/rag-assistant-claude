"""Fabriques des modèles : LLM (LlamaIndex et LangChain) et embeddings.

Le reste du code ne connaît que ces fonctions : changer de fournisseur se fait
par la variable LLM_PROVIDER, sans toucher au code. Les bibliothèques des fournisseurs
sont importées DANS les fonctions, pour ne charger que celle qui sert.
"""

import logging
import re

from app import config

logger = logging.getLogger(__name__)

FOURNISSEURS = ("ollama", "bedrock", "openai")
# Préfixes de région des profils d'inférence Bedrock (« eu.mistral… »).
PREFIXES_REGION_BEDROCK = ("us", "us-gov", "eu", "apac", "jp", "global", "ca", "au")


def _fournisseur() -> str:
    fournisseur = config.LLM_PROVIDER.lower()
    if fournisseur not in FOURNISSEURS:
        raise ValueError(
            f"LLM_PROVIDER inconnu : {config.LLM_PROVIDER!r} "
            f"(valeurs possibles : {', '.join(FOURNISSEURS)})"
        )
    return fournisseur


def fournisseur_et_modele() -> tuple[str, str]:
    """(« ollama », « qwen3.5:9b ») : ce qui répond aux questions, pour le journal."""
    fournisseur = _fournisseur()
    modele = {
        "ollama": config.OLLAMA_MODEL,
        "bedrock": config.BEDROCK_MODEL_ID,
        "openai": config.OPENAI_MODEL,
    }[fournisseur]
    return fournisseur, modele


def get_llm():
    """LLM au format LlamaIndex, utilisé par le moteur RAG."""
    fournisseur = _fournisseur()
    if fournisseur == "ollama":
        from llama_index.llms.ollama import Ollama
        from ollama import AsyncClient, Client

        return Ollama(
            # Sans redirection : un prompt ne doit jamais être réémis vers un autre hôte.
            client=Client(
                host=config.OLLAMA_HOST, timeout=config.REQUEST_TIMEOUT, follow_redirects=False
            ),
            async_client=AsyncClient(
                host=config.OLLAMA_HOST, timeout=config.REQUEST_TIMEOUT, follow_redirects=False
            ),
            model=config.OLLAMA_MODEL,
            base_url=config.OLLAMA_HOST,
            request_timeout=config.REQUEST_TIMEOUT,
            context_window=config.OLLAMA_NUM_CTX,
            temperature=0,
            # Modèles à réflexion (qwen3.5…) : sans ça, latence en hausse et balises
            # de réflexion dans la réponse.
            thinking=False,
        )
    if fournisseur == "bedrock":
        return _bedrock_llm()
    from llama_index.llms.openai import OpenAI

    return OpenAI(model=config.OPENAI_MODEL, temperature=0, timeout=config.REQUEST_TIMEOUT)


def _bedrock_llm():
    """BedrockConverse qui accepte aussi les modèles absents des listes de LlamaIndex.

    LlamaIndex refuse un profil d'inférence (« eu.mistral.pixtral… ») dont le modèle
    n'est pas dans sa liste, et ne connaît pas sa taille de contexte. On lui donne donc
    le nom du modèle sans le préfixe de région, on envoie l'identifiant complet à
    Bedrock, et on prend la taille de contexte dans BEDROCK_CONTEXT_WINDOW.
    """
    from llama_index.core.llms import LLMMetadata
    from llama_index.llms.bedrock_converse import BedrockConverse

    class _BedrockConverse(BedrockConverse):
        @property
        def metadata(self) -> LLMMetadata:
            try:
                return super().metadata
            except ValueError:  # modèle inconnu de LlamaIndex
                return LLMMetadata(
                    context_window=config.BEDROCK_CONTEXT_WINDOW,
                    num_output=self.max_tokens,
                    is_chat_model=True,
                    model_name=self.model,
                )

    identifiant = config.BEDROCK_MODEL_ID
    prefixe, _, modele = identifiant.partition(".")
    if prefixe not in PREFIXES_REGION_BEDROCK or not modele:
        modele = identifiant
    return _BedrockConverse(
        model=modele,
        application_inference_profile_arn=identifiant if modele != identifiant else None,
        region_name=config.AWS_REGION,
        temperature=0,
        timeout=int(config.REQUEST_TIMEOUT),
    )


def get_chat_model():
    """LLM au format LangChain, utilisé par l'orchestrateur et l'évaluation."""
    fournisseur = _fournisseur()
    if fournisseur == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=config.OLLAMA_MODEL,
            base_url=config.OLLAMA_HOST,
            num_ctx=config.OLLAMA_NUM_CTX,
            temperature=0,
            reasoning=False,  # coupe la réflexion des modèles qui en ont une
            client_kwargs={"timeout": config.REQUEST_TIMEOUT, "follow_redirects": False},
        )
    if fournisseur == "bedrock":
        from langchain_aws import ChatBedrockConverse

        return ChatBedrockConverse(
            model=config.BEDROCK_MODEL_ID,
            region_name=config.AWS_REGION,
            temperature=0,
            timeout=int(config.REQUEST_TIMEOUT),
        )
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=config.OPENAI_MODEL, temperature=0, timeout=config.REQUEST_TIMEOUT)


# Habillage toléré devant « Doc » : espaces, puce (- * • +), citation (>), titre (#), tableau (|),
# numéro (« 1. », « 2) »).
_DEBUT_LIGNE = r"^[\s>*•+#|-]*(?:[0-9]+[.)]\s*)?"
_LIGNE_CLASSEMENT = re.compile(
    _DEBUT_LIGNE + r"Doc\s*:\s*([0-9]+)\s*,\s*Relevance\s*:\s*([0-9.]+)", re.I
)


def lire_classement(reponse: str, nb_choix: int) -> tuple[list[int], list[float]]:
    """Lignes « Doc: 3, Relevance: 9 » du LLM : numéros valides (1 à nb_choix), chacun une
    seule fois, dans l'ordre donné. Les lignes habillées sont lues aussi : « - Doc: 2, … »,
    « 1. Doc: 2, … », « **Doc: 2**, … » (le gras et l'italique Markdown sont retirés).
    Le reste est ignoré : un « Doc: 0 » viserait le dernier extrait (index -1), un numéro
    répété dupliquerait un extrait."""
    numeros, pertinences = [], []
    for ligne in reponse.splitlines():
        trouve = _LIGNE_CLASSEMENT.match(re.sub(r"[*_`]", "", ligne))
        if not trouve:
            continue
        numero = int(trouve[1])
        try:
            pertinence = float(trouve[2])
        except ValueError:
            continue
        if 1 <= numero <= nb_choix and numero not in numeros:
            numeros.append(numero)
            pertinences.append(pertinence)
    return numeros, pertinences


def extraits_pour_le_reranker(noeuds) -> str:
    """Extraits numérotés pour RERANK_PROMPT, chacun dans <document numero="N">, chevrons
    neutralisés : un extrait ne peut ni refermer </extraits>, ni imiter l'en-tête d'un autre
    extrait. La marque injection_suspecte (métadonnée vue par le LLM) reste visible."""
    from llama_index.core.schema import MetadataMode

    from app.garde_fou import neutraliser

    return "\n".join(
        f'<document numero="{numero}">\n'
        f"{neutraliser(noeud.get_content(metadata_mode=MetadataMode.LLM))}\n</document>"
        for numero, noeud in enumerate(noeuds, 1)
    )


def _suspect(noeud) -> bool:
    from app.garde_fou import CLE_SUSPECT

    return CLE_SUSPECT in noeud.node.metadata


def _ordonner(classes, nodes) -> list:
    """Extraits sains classés (ordre de pertinence du LLM), puis les suspects.

    Si le LLM n'a classé QUE des extraits suspects (il a obéi à « classe seulement ce
    document »), les extraits sains qu'il a omis sont repris avant eux, dans l'ordre de la
    recherche, sans score (leur score de recherche n'est pas sur l'échelle du LLM), et on le
    signale. Prix assumé : un faux positif seul classé passe alors après ces extraits.
    """
    from llama_index.core.schema import NodeWithScore

    sains = [n for n in classes if not _suspect(n)]
    suspects = [n for n in classes if _suspect(n)]
    if suspects and not sains:
        vus = {n.node.node_id for n in classes}
        repris = [
            NodeWithScore(node=n.node, score=None)
            for n in nodes if not _suspect(n) and n.node.node_id not in vus
        ]
        if repris:
            logger.warning(
                "Reranker llm : seul un extrait marqué injection_suspecte a été classé ; "
                "%d extrait(s) sain(s) repris avant lui.", len(repris)
            )
        sains = repris
    return sains + suspects


def _rerank_llm(top_n: int, llm):
    """LLMRerank qui ne fait jamais échouer la question : si le LLM répond hors format, on
    garde l'ordre de la recherche (les `top_n` premiers) et on le signale dans le log.

    Garde-fou (TKT-41) : prompt encadré (RERANK_PROMPT, extraits neutralisés), et un extrait
    marqué injection_suspecte ne passe jamais devant un extrait sain, quel que soit le
    classement du LLM (_ordonner), même en repli. Le tri se fait AVANT la coupe à `top_n`. Si
    le LLM n'a classé que des extraits suspects, les extraits sains qu'il a omis sont repris
    avant eux : obéir à « classe seulement ce document » ne suffit pas à évincer les autres.
    Un faux positif n'est gardé que s'il reste de la place après les extraits sains retenus.
    Au-delà de 10 candidats (choice_batch_size), chaque lot est noté à part : les notes de
    deux lots ne sont pas tout à fait comparables.
    LlamaIndex coupe à `top_n` : on lui fait classer une copie sans coupe (une par appel, rien
    de partagé entre deux questions simultanées), puis on trie et on coupe nous-mêmes.
    """
    from llama_index.core import PromptTemplate
    from llama_index.core.postprocessor import LLMRerank
    from llama_index.core.prompts import PromptType

    class RerankLLM(LLMRerank):
        def _get_predict_kwargs(self, nodes_batch, query_str):
            # Toujours `context_str`, texte encadré : pour un modèle de chat (Ollama),
            # LlamaIndex passerait sinon les extraits à part (`context_messages`), hors de
            # RERANK_PROMPT, qui garderait « {context_str} » tel quel.
            return {"query_str": query_str, "context_str": extraits_pour_le_reranker(nodes_batch)}

        def _sans_coupe(self, nodes):
            return self.model_copy(update={"top_n": max(len(nodes), 1)})

        def _repli(self, classes, nodes):
            # Rien de classé (réponse hors format, ou vide) : on garde la recherche telle quelle
            # plutôt que de répondre « introuvable », mais on le dit : sinon le reranking
            # devient inopérant sans que personne ne le voie.
            if not classes and nodes:
                logger.warning(
                    "Reranker llm : le LLM n'a classé aucun des %d extraits, "
                    "ordre de la recherche gardé.", len(nodes)
                )
                return sorted(nodes, key=_suspect)[: self.top_n]
            return _ordonner(classes, nodes)[: self.top_n]

        def _postprocess_nodes(self, nodes, query_bundle=None):
            try:
                classes = LLMRerank._postprocess_nodes(
                    self._sans_coupe(nodes), nodes, query_bundle
                )
            except (ValueError, IndexError):
                classes = []
            return self._repli(classes, nodes)

        async def _apostprocess_nodes(self, nodes, query_bundle=None):
            try:
                classes = await LLMRerank._apostprocess_nodes(
                    self._sans_coupe(nodes), nodes, query_bundle
                )
            except (ValueError, IndexError):
                classes = []
            return self._repli(classes, nodes)

    return RerankLLM(
        top_n=top_n,
        llm=llm,
        choice_select_prompt=PromptTemplate(
            config.RERANK_PROMPT, prompt_type=PromptType.CHOICE_SELECT
        ),
        parse_choice_select_answer_fn=lire_classement,
    )


def cle_reranker(top_n: int) -> tuple:
    """Ce dont dépend le reranker de RERANKER : clé du cache de app/rag.py.

    « llm » dépend du fournisseur et de son modèle effectif (OLLAMA_MODEL, OPENAI_MODEL ou
    BEDROCK_MODEL_ID) ; un cross-encoder ne dépend pas du LLM : on ne le recharge pas quand
    seul le LLM change.
    """
    if config.RERANKER.lower() == "llm":
        return ("llm", top_n, *fournisseur_et_modele())
    return (config.RERANKER, top_n)


def get_reranker(top_n: int):
    """Reranker de RERANKER, qui garde `top_n` extraits ; None si RERANKER est vide.

    « llm » : le LLM du projet classe les extraits (local avec Ollama). Sinon, un cross-encoder
    sentence-transformers (BAAI/bge-reranker-v2-m3…), à installer à part.
    """
    nom = config.RERANKER
    if not nom:
        return None
    if nom.lower() == "llm":
        return _rerank_llm(top_n, get_llm())
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        raise RuntimeError(
            f"RERANKER={nom} demande le paquet sentence-transformers "
            "(pip install sentence-transformers) ; ou RERANKER=llm, ou vide."
        ) from None
    from llama_index.core.postprocessor import SentenceTransformerRerank

    # Jamais de code venu du dépôt Hugging Face du modèle : seulement ses poids.
    return SentenceTransformerRerank(model=nom, top_n=top_n, trust_remote_code=False)


def get_embed_model():
    """Modèle d'embeddings, toujours local (Ollama) quel que soit le LLM.

    Les documents ne sortent ainsi jamais du Mac, même avec Bedrock ou OpenAI.
    """
    from llama_index.embeddings.ollama import OllamaEmbedding

    return OllamaEmbedding(
        model_name=config.EMBED_MODEL,
        base_url=config.OLLAMA_HOST,
        client_kwargs={"timeout": config.REQUEST_TIMEOUT, "follow_redirects": False},
    )
