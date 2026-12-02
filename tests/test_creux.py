"""Recherche hybride (BM25 + vecteurs) et reranker : Qdrant en mémoire, faux modèles."""

import sys

import pytest
from llama_index.core import MockEmbedding
from llama_index.core.llms import MockLLM
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.core.vector_stores import VectorStoreQueryResult
from llama_index.core.vector_stores.types import VectorStoreQueryMode

from app import config, creux, ingest, models, rag
from app.loaders import make_document
from app.rag import RagEngine, access_filter
from app.vector_stores import PgVectorBackend, QdrantBackend, RechercheError

SECRET = "Sécurité : appeler Nadia Perrin au poste 4246, code d'astreinte ZX-77."


class FauxEmbedding(MockEmbedding):
    """La dense ne trouve jamais le document rh (cosinus 0) : seul BM25 peut le remonter."""

    def _vecteur(self, texte):
        tete = [0.0, 1.0] if "Perrin" in texte else [1.0, 0.0]
        return tete + [0.0] * (self.embed_dim - 2)

    def _get_query_embedding(self, query):
        return [1.0, 0.0] + [0.0] * (self.embed_dim - 2)

    def _get_text_embedding(self, text):
        return self._vecteur(text)


@pytest.fixture
def hybride(monkeypatch):
    monkeypatch.setattr(config, "RECHERCHE", "hybride")
    monkeypatch.setattr(config, "SIMILARITY_CUTOFF", 0.35)


@pytest.fixture
def documents(monkeypatch):
    documents = [
        make_document("Télétravail : 3 jours par semaine.", ("pub",), source="pub.txt",
                      niveau="public"),
        make_document("Congés : 25 jours par an.", ("pub2",), source="pub2.txt",
                      niveau="public"),
        make_document(SECRET, ("rh",), source="rh.txt", niveau="rh"),
    ]
    monkeypatch.setattr(ingest, "load_all", lambda: documents)
    return documents


@pytest.fixture
def moteur(hybride, documents, memory_backend):
    from llama_index.core import Settings

    Settings.llm = MockLLM()
    Settings.embed_model = FauxEmbedding(embed_dim=8)
    return RagEngine(reindex=True, configure_models=False, backend=memory_backend)


# --- Encodeur ------------------------------------------------------------------------------

def test_termes_minuscules_sans_accents_ni_mots_vides():
    assert creux.termes("Où est la Sécurité de l'entreprise ?") == ["securite", "entreprise"]


def test_termes_composes_gardes_entiers_et_en_parties():
    assert creux.termes("Version 5.2, note 2026-14") == [
        "version", "5.2", "5", "2", "note", "2026-14", "2026", "14"]
    assert "password.nordelia.example" in creux.termes("password.nordelia.example")
    assert "nordelia" in creux.termes("Nordelia-Invités")


def test_indice_stable_et_sur_32_bits():
    assert creux.indice("4246") == creux.indice("4246")
    assert creux.indice("4246") != creux.indice("4245")
    assert all(0 <= creux.indice(t) < 2**32 for t in ("a", "é", "x" * 500))


def test_encoder_documents_bm25():
    [indices], [valeurs] = creux.encoder_documents(["poste poste 4246"])
    poids = dict(zip(indices, valeurs, strict=True))
    assert indices == sorted(indices)
    # Saturation : deux occurrences pèsent plus qu'une, mais moins du double.
    assert poids[creux.indice("4246")] < poids[creux.indice("poste")]
    assert poids[creux.indice("poste")] < 2 * poids[creux.indice("4246")]
    # Plus le chunk est long, moins chaque terme pèse.
    [court], [v_court] = creux.encoder_documents(["4246"])
    [long_], [v_long] = creux.encoder_documents(["4246 " + "mot " * 300])
    assert v_court[court.index(creux.indice("4246"))] > v_long[long_.index(creux.indice("4246"))]


def test_encoder_textes_vides():
    assert creux.encoder_documents(["", "le la"]) == ([[], []], [[], []])
    assert creux.encoder_requete(["?"]) == ([[]], [[]])


def test_encoder_requete_un_par_terme_distinct():
    [indices], [valeurs] = creux.encoder_requete(["poste 4246 poste"])
    assert sorted(indices) == sorted({creux.indice("poste"), creux.indice("4246")})
    assert valeurs == [1.0, 1.0]


# --- Fusion --------------------------------------------------------------------------------

def _resultat(*paires):
    noeuds = [TextNode(id_=i, text=i) for i, _ in paires]
    return VectorStoreQueryResult(nodes=noeuds, similarities=[s for _, s in paires],
                                  ids=[i for i, _ in paires])


def test_fusion_rrf(monkeypatch):
    monkeypatch.setattr(config, "SIMILARITY_CUTOFF", 0.35)
    dense = _resultat(("a", 0.9), ("b", 0.5), ("sous_le_seuil", 0.2))
    clairsemee = _resultat(("c", 7.0), ("b", 3.0))
    fusion = creux.fusion_rrf(dense, clairsemee, alpha=0.5, top_k=3)
    # b est dans les deux listes : premier. Le dense sous le seuil est écarté.
    assert fusion.ids == ["b", "a", "c"]
    assert [n.node_id for n in fusion.nodes] == fusion.ids
    assert all(0 < s <= 1 for s in fusion.similarities)
    assert fusion.similarities[0] > fusion.similarities[1]
    assert creux.fusion_rrf(dense, clairsemee, top_k=1).ids == ["b"]


def test_fusion_rrf_alpha(monkeypatch):
    monkeypatch.setattr(config, "SIMILARITY_CUTOFF", 0.0)
    dense, clairsemee = _resultat(("a", 0.9)), _resultat(("c", 7.0))
    assert creux.fusion_rrf(dense, clairsemee, alpha=1.0, top_k=2).ids[0] == "a"
    assert creux.fusion_rrf(dense, clairsemee, alpha=0.0, top_k=2).ids[0] == "c"
    # Premier des deux listes avec alpha=0,5 : score 1.
    assert creux.fusion_rrf(_resultat(("a", 1.0)), _resultat(("a", 1.0))).similarities == [
        pytest.approx(1.0)]


def test_fusion_rrf_vide():
    vide = VectorStoreQueryResult(nodes=[], similarities=[], ids=[])
    assert creux.fusion_rrf(vide, vide).nodes == []


# --- Index hybride et droits ---------------------------------------------------------------

def test_collection_hybride(moteur, memory_backend):
    nom = memory_backend._cible()
    params = memory_backend.client.get_collection(nom).config.params
    assert "text-sparse-new" in params.sparse_vectors
    assert params.sparse_vectors["text-sparse-new"].modifier.value == "idf"


def test_hybride_remonte_un_terme_exact_que_la_dense_rate(moteur, david):
    reponse = moteur.ask("Qui appeler au poste 4246 ?", david)
    assert reponse.sources[0].startswith("rh.txt")
    assert SECRET in reponse.contexts


def test_vectoriel_seul_rate_ce_terme(documents, memory_backend, david, monkeypatch):
    from llama_index.core import Settings

    Settings.llm = MockLLM()
    Settings.embed_model = FauxEmbedding(embed_dim=8)
    moteur = RagEngine(reindex=True, configure_models=False, backend=memory_backend)
    assert SECRET not in moteur.ask("Qui appeler au poste 4246 ?", david).contexts


@pytest.mark.parametrize("question", [
    "poste 4246",
    "Nadia Perrin",
    "code d'astreinte ZX-77",
    SECRET,  # le document recopié mot pour mot
])
def test_hybride_jamais_de_chunk_interdit(moteur, alice, question):
    """Critère : alice n'a pas le niveau rh ; même un terme exact ne fait rien remonter."""
    reponse = moteur.ask(question, alice)
    assert SECRET not in reponse.contexts
    assert not any(s.startswith("rh.txt") for s in reponse.sources)


def test_recherche_creuse_seule_filtree(moteur, alice, david):
    """La requête creuse reçoit le même filtre que la dense (pas seulement après la fusion)."""
    for user, attendu in ((alice, False), (david, True)):
        chercheur = moteur.index.as_retriever(
            similarity_top_k=3, filters=access_filter(user),
            vector_store_query_mode=VectorStoreQueryMode.SPARSE,
        )
        trouves = [n.node.metadata["source"] for n in chercheur.retrieve("4246 Perrin ZX-77")]
        assert ("rh.txt" in trouves) is attendu, user.login


def test_hybride_question_sans_terme_commun(moteur, alice, monkeypatch):
    """Hors sujet : la dense est sous le seuil et BM25 ne trouve aucun terme : rien."""
    monkeypatch.setattr(config, "SIMILARITY_CUTOFF", 1.01)
    assert moteur.ask("Capitale du Pérou ?", alice).text == config.NOT_FOUND


def test_index_vectoriel_lu_en_hybride_erreur_claire(documents, memory_backend, monkeypatch):
    from llama_index.core import Settings

    Settings.embed_model = FauxEmbedding(embed_dim=8)
    RagEngine(reindex=True, configure_models=False, backend=memory_backend)
    monkeypatch.setattr(config, "RECHERCHE", "hybride")
    with pytest.raises(RechercheError, match="réindexez"):
        RagEngine(configure_models=False, backend=memory_backend)
    # Réindexer en hybride règle le problème.
    RagEngine(reindex=True, configure_models=False, backend=memory_backend)
    RagEngine(configure_models=False, backend=memory_backend)


def test_index_hybride_lu_en_vectoriel(moteur, memory_backend, david, monkeypatch):
    monkeypatch.setattr(config, "RECHERCHE", "vectoriel")
    vectoriel = RagEngine(configure_models=False, backend=memory_backend)
    assert vectoriel.ask("Télétravail ?", david).sources


def test_pgvector_refuse_l_hybride(monkeypatch):
    monkeypatch.setattr(config, "RECHERCHE", "hybride")
    with pytest.raises(RechercheError, match="VECTOR_STORE=qdrant"):
        PgVectorBackend(engine=object())


def test_main_affiche_l_erreur_de_recherche(documents, monkeypatch, capsys):
    import main

    def refuse(*args, **kwargs):
        raise RechercheError("RECHERCHE=hybride, mais …")

    monkeypatch.setattr("app.rag.RagEngine", refuse)
    assert main.main(["-u", "alice", "-q", "x"]) == 1
    assert "RECHERCHE=hybride" in capsys.readouterr().out


# --- Options et reranker -------------------------------------------------------------------

def test_options_recherche(monkeypatch):
    assert rag.options_recherche(3) == {"similarity_top_k": 3}
    monkeypatch.setattr(config, "RERANKER", "llm")
    monkeypatch.setattr(config, "RERANK_CANDIDATS", 10)
    assert rag.options_recherche(3) == {"similarity_top_k": 10}
    monkeypatch.setattr(config, "RERANK_CANDIDATS", 2)
    assert rag.options_recherche(3) == {"similarity_top_k": 3}  # jamais moins que TOP_K
    monkeypatch.setattr(config, "RECHERCHE", "hybride")
    assert rag.options_recherche(3) == {
        "similarity_top_k": 3, "vector_store_query_mode": VectorStoreQueryMode.HYBRID,
        "sparse_top_k": 3, "hybrid_top_k": 3,
    }


def test_postprocesseurs(monkeypatch):
    from llama_index.core.postprocessor import SimilarityPostprocessor

    [seuil] = rag.postprocesseurs(3)
    assert isinstance(seuil, SimilarityPostprocessor)
    monkeypatch.setattr(config, "RECHERCHE", "hybride")
    assert rag.postprocesseurs(3) == []  # le seuil est appliqué avant la fusion


class FauxReranker(BaseNodePostprocessor):
    """Inverse l'ordre et garde top_n : un ordre qu'aucune recherche ne donnerait."""

    top_n: int = 2
    vus: list = []

    def _postprocess_nodes(self, nodes, query_bundle=None):
        self.vus.append([n.node.metadata["source"] for n in nodes])
        return [NodeWithScore(node=n.node, score=10.0 - i)
                for i, n in enumerate(reversed(nodes))][: self.top_n]


def test_reranker_reordonne_et_garde_top_k(mock_models, memory_backend, alice, monkeypatch):
    documents = [make_document(f"Texte {i}.", (i,), source=f"{i}.txt", niveau="public")
                 for i in range(6)]
    monkeypatch.setattr(ingest, "load_all", lambda: documents)
    moteur = RagEngine(reindex=True, configure_models=False, backend=memory_backend)
    faux = FauxReranker(top_n=2, vus=[])
    tailles = []
    monkeypatch.setattr(config, "TOP_K", 2)
    monkeypatch.setattr(config, "RERANKER", "faux")
    monkeypatch.setattr(config, "RERANK_CANDIDATS", 5)
    monkeypatch.setattr(rag, "get_reranker", lambda top_n: tailles.append(top_n) or faux)
    reponse = moteur.ask("Texte ?", alice)
    [candidats] = faux.vus
    assert len(candidats) == 5  # RERANK_CANDIDATS récupérés
    assert tailles == [2]  # le reranker garde TOP_K
    assert len(reponse.contexts) == 2
    # Les deux derniers candidats de la recherche, dans l'ordre du reranker.
    assert [s.split(" ")[0] for s in reponse.sources] == [candidats[-1], candidats[-2]]


def test_reranker_respecte_les_droits(moteur, alice, monkeypatch):
    faux = FauxReranker(top_n=3, vus=[])
    monkeypatch.setattr(config, "RERANKER", "faux")
    monkeypatch.setattr(rag, "get_reranker", lambda top_n: faux)
    moteur.ask("poste 4246 Perrin", alice)
    assert all("rh.txt" not in vus for vus in faux.vus)


def test_get_reranker(monkeypatch):
    assert models.get_reranker(3) is None
    monkeypatch.setattr(config, "RERANKER", "llm")
    monkeypatch.setattr(models, "get_llm", MockLLM)
    reranker = models.get_reranker(3)
    assert reranker.top_n == 3


def llm_fixe(texte: str):
    """Faux LLM qui répond toujours `texte`."""
    from llama_index.core.llms import CompletionResponse

    class LLMFixe(MockLLM):
        def complete(self, prompt, formatted=False, **kwargs):
            return CompletionResponse(text=texte)

    return LLMFixe()


@pytest.mark.parametrize("reponse", ["Aucun document pertinent.", "Doc: x, Relevance: ?", ""])
def test_reranker_llm_hors_format_garde_l_ordre(monkeypatch, reponse):
    """Un LLM qui ne classe rien ne doit pas faire perdre les extraits trouvés."""
    monkeypatch.setattr(config, "RERANKER", "llm")
    monkeypatch.setattr(models, "get_llm", lambda: llm_fixe(reponse))
    noeuds = [NodeWithScore(node=TextNode(text=f"t{i}"), score=1.0) for i in range(5)]
    garde = models.get_reranker(2).postprocess_nodes(noeuds, query_str="q")
    assert [n.node.text for n in garde] == ["t0", "t1"]


def test_reranker_llm_suit_le_classement(monkeypatch):
    monkeypatch.setattr(config, "RERANKER", "llm")
    monkeypatch.setattr(
        models, "get_llm", lambda: llm_fixe("Doc: 3, Relevance: 9\nDoc: 1, Relevance: 4")
    )
    noeuds = [NodeWithScore(node=TextNode(text=f"t{i}"), score=1.0) for i in range(1, 6)]
    garde = models.get_reranker(2).postprocess_nodes(noeuds, query_str="q")
    assert [(n.node.text, n.score) for n in garde] == [("t3", 9.0), ("t1", 4.0)]


def test_cross_encoder_sans_le_paquet(monkeypatch):
    monkeypatch.setattr(config, "RERANKER", "BAAI/bge-reranker-v2-m3")
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # import impossible
    with pytest.raises(RuntimeError, match="pip install sentence-transformers"):
        models.get_reranker(3)


# --- Réglages ------------------------------------------------------------------------------

def test_recherche_invalide(monkeypatch):
    import importlib

    monkeypatch.setenv("RECHERCHE", "bm25")
    try:
        with pytest.raises(ValueError, match="RECHERCHE"):
            importlib.reload(config)
    finally:
        monkeypatch.undo()
        importlib.reload(config)
    assert (config.RECHERCHE, config.RERANKER, config.RERANK_CANDIDATS) == ("vectoriel", "", 10)


def test_backend_qdrant_vectoriel_par_defaut(memory_backend):
    store = QdrantBackend(client=memory_backend.client, collection_name="x")._store("x")
    assert not store.enable_hybrid


# --- Corrections de la review 1 ------------------------------------------------------------

def test_reranker_construit_une_seule_fois(mock_models, memory_backend, alice, monkeypatch):
    documents = [make_document(f"Texte {i}.", (i,), source=f"{i}.txt", niveau="public")
                 for i in range(4)]
    monkeypatch.setattr(ingest, "load_all", lambda: documents)
    moteur = RagEngine(reindex=True, configure_models=False, backend=memory_backend)
    construits = []
    monkeypatch.setattr(config, "RERANKER", "faux")
    monkeypatch.setattr(
        rag, "get_reranker", lambda top_n: construits.append(top_n) or FauxReranker(top_n=top_n)
    )
    for _ in range(3):
        moteur.ask("Texte ?", alice)
    assert construits == [config.TOP_K]
    # Un cross-encoder ne dépend pas du LLM : changer de LLM ne le recharge pas (TKT-40).
    monkeypatch.setattr(config, "OLLAMA_MODEL", "autre")
    moteur.ask("Texte ?", alice)
    assert construits == [config.TOP_K]


def test_hybride_question_hors_sujet_avec_un_terme_commun(moteur, alice, monkeypatch):
    """Limite documentée : un seul terme commun suffit à BM25, le seuil ne filtre que la dense.
    L'extrait atteint le LLM, qui doit refuser ; il ne vient jamais d'un document interdit."""
    monkeypatch.setattr(config, "SIMILARITY_CUTOFF", 1.01)  # la dense ne garde rien
    reponse = moteur.ask("Combien de jours de congés sur Mars ?", alice)
    assert reponse.sources and reponse.sources[0].startswith("pub2.txt")
    assert SECRET not in reponse.contexts


@pytest.mark.parametrize(("reponse", "attendu"), [
    ("Doc: 2, Relevance: 8\nDoc: 1, Relevance: 3", ([2, 1], [8.0, 3.0])),
    ("Doc: 0, Relevance: 9\nDoc: 4, Relevance: 9\nDoc: 1, Relevance: 2", ([1], [2.0])),
    ("Doc: 1, Relevance: 5\nDoc: 1, Relevance: 9", ([1], [5.0])),
    ("doc : 3 , relevance : 7.5\nbla\nDoc: x, Relevance: 1", ([3], [7.5])),
    ("", ([], [])),
    # Lignes habillées (TKT-40) : tiret, puce, numéro, gras, italique, citation
    ("- Doc: 2, Relevance: 8\n- Doc: 1, Relevance: 3", ([2, 1], [8.0, 3.0])),
    ("* Doc: 3, Relevance: 6\n• Doc: 1, Relevance: 2", ([3, 1], [6.0, 2.0])),
    ("1. Doc: 2, Relevance: 8\n2) Doc: 3, Relevance: 4", ([2, 3], [8.0, 4.0])),
    ("**Doc: 2**, Relevance: 8\n**Doc: 1, Relevance: 5**", ([2, 1], [8.0, 5.0])),
    ("  - 1. *Doc: 3*, _Relevance: 9_\n> Doc: 1, Relevance: 1", ([3, 1], [9.0, 1.0])),
    # Habillés, mais toujours refusés : Doc: 0, doublon, hors bornes
    ("- Doc: 0, Relevance: 9\n1. Doc: 4, Relevance: 9\n**Doc: 2**, Relevance: 1\n"
     "- Doc: 2, Relevance: 7", ([2], [1.0])),
    # Un texte libre qui cite « Doc: 2 » au milieu d'une phrase n'est pas un classement
    ("Je pense que Doc: 2, Relevance: 8 est le meilleur", ([], [])),
])
def test_lire_classement(reponse, attendu):
    assert models.lire_classement(reponse, 3) == attendu


def test_reranker_llm_lignes_habillees(monkeypatch):
    """Scénario du ticket : un modèle qui préfixe ses lignes d'un tiret est bien suivi."""
    monkeypatch.setattr(config, "RERANKER", "llm")
    monkeypatch.setattr(
        models, "get_llm", lambda: llm_fixe("- Doc: 3, Relevance: 9\n- Doc: 1, Relevance: 4")
    )
    noeuds = [NodeWithScore(node=TextNode(text=f"t{i}"), score=1.0) for i in range(1, 4)]
    garde = models.get_reranker(2).postprocess_nodes(noeuds, query_str="q")
    assert [n.node.text for n in garde] == ["t3", "t1"]


def test_reranker_llm_rien_classe_avertit(monkeypatch, caplog):
    monkeypatch.setattr(config, "RERANKER", "llm")
    monkeypatch.setattr(models, "get_llm", lambda: llm_fixe("Je ne sais pas."))
    noeuds = [NodeWithScore(node=TextNode(text=f"t{i}"), score=1.0) for i in range(1, 4)]
    with caplog.at_level("WARNING", logger="app.models"):
        garde = models.get_reranker(2).postprocess_nodes(noeuds, query_str="q")
    assert [n.node.text for n in garde] == ["t1", "t2"]  # ordre de la recherche
    assert "aucun des 3 extraits" in caplog.text


def test_reranker_llm_classement_valide_sans_avertissement(monkeypatch, caplog):
    monkeypatch.setattr(config, "RERANKER", "llm")
    monkeypatch.setattr(models, "get_llm", lambda: llm_fixe("Doc: 2, Relevance: 8"))
    noeuds = [NodeWithScore(node=TextNode(text=f"t{i}"), score=1.0) for i in range(1, 4)]
    with caplog.at_level("WARNING", logger="app.models"):
        models.get_reranker(2).postprocess_nodes(noeuds, query_str="q")
    assert "Reranker llm" not in caplog.text


@pytest.mark.parametrize(("fournisseur", "variable"), [
    ("ollama", "OLLAMA_MODEL"), ("openai", "OPENAI_MODEL"), ("bedrock", "BEDROCK_MODEL_ID"),
])
def test_cle_reranker_llm_suit_le_modele_effectif(monkeypatch, fournisseur, variable):
    monkeypatch.setattr(config, "RERANKER", "LLM")
    monkeypatch.setattr(config, "LLM_PROVIDER", fournisseur)
    avant = models.cle_reranker(3)
    assert avant[:3] == ("llm", 3, fournisseur)
    monkeypatch.setattr(config, variable, "un-autre-modele")
    assert models.cle_reranker(3) == ("llm", 3, fournisseur, "un-autre-modele")
    assert models.cle_reranker(3) != avant


def test_cle_reranker_cross_encoder_ignore_le_llm(monkeypatch):
    monkeypatch.setattr(config, "RERANKER", "BAAI/bge-reranker-v2-m3")
    avant = models.cle_reranker(3)
    assert avant == ("BAAI/bge-reranker-v2-m3", 3)
    for variable in ("OLLAMA_MODEL", "OPENAI_MODEL", "BEDROCK_MODEL_ID"):
        monkeypatch.setattr(config, variable, "autre")
    monkeypatch.setattr(config, "LLM_PROVIDER", "openai")
    assert models.cle_reranker(3) == avant
    assert models.cle_reranker(5) != avant


def test_reranker_llm_reconstruit_quand_le_modele_change(
    mock_models, memory_backend, alice, monkeypatch
):
    documents = [make_document(f"Texte {i}.", (i,), source=f"{i}.txt", niveau="public")
                 for i in range(4)]
    monkeypatch.setattr(ingest, "load_all", lambda: documents)
    moteur = RagEngine(reindex=True, configure_models=False, backend=memory_backend)
    construits = []
    monkeypatch.setattr(config, "RERANKER", "llm")
    monkeypatch.setattr(config, "LLM_PROVIDER", "openai")
    monkeypatch.setattr(
        rag, "get_reranker", lambda top_n: construits.append(top_n) or FauxReranker(top_n=top_n)
    )
    moteur.ask("Texte ?", alice)
    moteur.ask("Texte ?", alice)
    assert len(construits) == 1
    monkeypatch.setattr(config, "OPENAI_MODEL", "autre")  # n'était pas dans la clé avant
    moteur.ask("Texte ?", alice)
    assert len(construits) == 2


def test_reranker_llm_partiellement_valide(monkeypatch):
    monkeypatch.setattr(config, "RERANKER", "llm")
    monkeypatch.setattr(
        models, "get_llm", lambda: llm_fixe("Doc: 0, Relevance: 9\nDoc: 2, Relevance: 7\n"
                                            "Doc: 2, Relevance: 7\nDoc: 9, Relevance: 9")
    )
    noeuds = [NodeWithScore(node=TextNode(text=f"t{i}"), score=1.0) for i in range(1, 4)]
    garde = models.get_reranker(2).postprocess_nodes(noeuds, query_str="q")
    assert [n.node.text for n in garde] == ["t2"]  # ni le dernier (Doc: 0), ni de doublon


def test_cross_encoder_sans_code_distant(monkeypatch):
    import types

    recus = {}

    class FauxCrossEncoder:
        def __init__(self, model, **kwargs):
            recus.update(kwargs, model=model)

    module = types.ModuleType("sentence_transformers")
    module.CrossEncoder = FauxCrossEncoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    # Sans torch dans les tests : pas de détection du processeur graphique.
    monkeypatch.setattr(
        "llama_index.core.postprocessor.sbert_rerank.infer_torch_device", lambda: "cpu"
    )
    monkeypatch.setattr(config, "RERANKER", "BAAI/bge-reranker-v2-m3")
    reranker = models.get_reranker(3)
    assert reranker.top_n == 3
    assert recus["model"] == "BAAI/bge-reranker-v2-m3"
    assert recus["trust_remote_code"] is False


def test_reranker_aucun(monkeypatch):
    import importlib

    monkeypatch.setenv("RERANKER", "Aucun")
    try:
        assert importlib.reload(config).RERANKER == ""
    finally:
        monkeypatch.undo()
        importlib.reload(config)


def test_longueur_moyenne_suit_chunk_size(monkeypatch):
    texte = "4246 " + "mot " * 200
    avant = creux.encoder_documents([texte])[1][0]
    monkeypatch.setattr(config, "CHUNK_SIZE", 1024)
    apres = creux.encoder_documents([texte])[1][0]
    assert all(a < b for a, b in zip(avant, apres, strict=True))  # chunk relativement plus court


def test_run_eval_et_calibrage_messages_de_recherche(monkeypatch, capsys):
    from eval import calibrer_seuil, run_eval

    def refuse():
        raise RechercheError("RECHERCHE=hybride demande VECTOR_STORE=qdrant")

    monkeypatch.setattr("app.vector_stores.get_backend", refuse)
    assert run_eval.main() == 1
    assert calibrer_seuil.main() == 1
    assert capsys.readouterr().out.count("VECTOR_STORE=qdrant") == 2
