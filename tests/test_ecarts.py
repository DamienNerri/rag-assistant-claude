"""Diagnostic des écarts vectoriel / hybride / reranker (bench/ecarts.py), sans Ollama ni Qdrant."""

import pytest
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.core.vector_stores import VectorStoreQueryResult

from app import config, creux
from bench import ecarts

CONGES = "# Congés\nLes congés de plus de deux semaines sont validés par le manager."
ARRIVEE = "# Arrivée\nTrois semaines avant l'arrivée, le manager prépare le poste."
FRAIS = "# Frais\nLe plafond d'un repas d'affaires est de 30 euros."
QUESTION = {
    "question": "Partir trois semaines en vacances : qui valide ?",
    "categorie": "paraphrase",
    "source": "guide.md",
    "section": "Congés",
}


def chunk(cle, texte, source="guide.md", **scores):
    return {"id": cle, "texte": texte, "meta": {"source": source}, **scores}


def noeud(cle, texte, score=0.5, source="guide.md"):
    return NodeWithScore(node=TextNode(id_=cle, text=texte, metadata={"source": source}),
                         score=score)


def test_percentile():
    assert ecarts.percentile([], 50) is None
    assert ecarts.percentile([3.0, 1.0, 2.0], 50) == 2.0
    assert ecarts.percentile([float(i) for i in range(1, 21)], 95) == 19.0
    assert ecarts.percentile([5.0], 95) == 5.0


def test_termes_partages_sans_mots_vides_ni_accents():
    assert ecarts.termes_partages("Les congés d'été", "CONGES pour l'ete") == ["conges", "ete"]
    assert ecarts.termes_partages("le la les", "le la les") == []


def test_etiquette():
    assert ecarts.etiquette(CONGES, {"source": "guide.md"}) == "guide.md › conges"
    assert ecarts.etiquette("sans titre", {"source": "a.pdf", "page": 2}) == "a.pdf › p. 2"


def test_fusion_identique_a_creux_fusion_rrf(monkeypatch):
    """La fusion rejouée donne le même ordre que celle de l'application."""
    monkeypatch.setattr(config, "SIMILARITY_CUTOFF", 0.0)
    dense = [chunk("a", CONGES), chunk("b", ARRIVEE), chunk("c", FRAIS)]
    creuse = [chunk("b", ARRIVEE), chunk("d", "# Autre\nx"), chunk("a", CONGES)]

    def resultat(liste):
        noeuds = [TextNode(id_=c["id"], text=c["texte"]) for c in liste]
        return VectorStoreQueryResult(nodes=noeuds, similarities=[0.5] * len(noeuds),
                                      ids=[c["id"] for c in liste])

    for alpha in (0.5, 0.9):
        attendu = creux.fusion_rrf(resultat(dense), resultat(creuse), alpha=alpha, top_k=3).ids
        assert [c["id"] for c in ecarts.fusion(dense, creuse, alpha)] == attendu


def test_score_rrf():
    dense, creuse = [chunk("a", CONGES), chunk("b", ARRIVEE)], [chunk("b", ARRIVEE)]
    assert ecarts.score_rrf("a", dense, creuse) == pytest.approx(0.5 / 61)
    assert ecarts.score_rrf("b", dense, creuse) == pytest.approx(0.5 / 62 + 0.5 / 61)
    assert ecarts.score_rrf("z", dense, creuse) == 0.0


def test_analyser_explique_une_perte():
    """Bon chunk premier en dense mais absent de BM25 ; l'intrus est dans les deux listes."""
    dense = [chunk("a", CONGES, dense=0.33), chunk("b", ARRIVEE, "arrivee.docx", dense=0.29)]
    creuse = [chunk("b", ARRIVEE, "arrivee.docx", creux=3.3), chunk("c", FRAIS, creux=1.0)]
    hybride = ecarts.fusion(dense, creuse, 0.5)
    ligne = ecarts.analyser(QUESTION, dense, creuse, hybride, rerank=[dense[0]])
    assert (ligne["rang_vectoriel"], ligne["rang_creux"], ligne["rang_hybride"]) == (1, None, 2)
    assert ligne["rang_rerank"] == 1
    perte = ligne["perte"]
    assert perte["intrus"] == "arrivee.docx › arrivee"
    assert perte["termes_intrus"] == ["semaines", "trois"]
    assert perte["termes_bon"] == ["semaines"]
    assert (perte["dense_intrus"], perte["dense_bon"]) == (0.29, 0.33)
    assert perte["rrf_intrus"] > perte["rrf_bon"]
    assert "présent deux fois" in perte["cause"]


def test_analyser_sans_perte():
    dense = [chunk("a", CONGES)]
    ligne = ecarts.analyser(QUESTION, dense, [], dense, None)
    assert ligne["rang_hybride"] == 1 and ligne["rang_rerank"] is None
    assert "perte" not in ligne


def test_cause_intrus_mieux_place_en_moyenne():
    dense = [chunk("a", CONGES), chunk("b", ARRIVEE, "arrivee.docx")]
    creuse = [chunk("b", ARRIVEE, "arrivee.docx"), chunk("c", FRAIS, "x.md"), chunk("a", CONGES)]
    texte = ecarts.cause(QUESTION, dense, creuse, dense[1])
    assert texte.startswith("bon chunk dense 1, BM25 3 ; l'intrus dense 2, BM25 1")


def test_sensibilite_alpha_dense_seule_retrouve_le_vectoriel():
    dense = [chunk("a", CONGES), chunk("b", ARRIVEE, "arrivee.docx")]
    creuse = [chunk("b", ARRIVEE, "arrivee.docx")]
    resultat = ecarts.sensibilite_alpha([(QUESTION, dense, creuse)])
    # Le chunk présent dans les deux listes gagne tant que la liste dense pèse moins de ~0,99.
    assert resultat["0.5"] == resultat["0.9"] == resultat["0.95"] == 0.0
    assert resultat["0.99"] == resultat["1"] == 1.0


def test_diagnostiquer_avec_faux_chercheur_et_faux_reranker(monkeypatch):
    monkeypatch.setattr(config, "RERANK_CANDIDATS", 10)
    appels = []

    def chercher(mode, texte, top_k):
        appels.append((mode, top_k))
        bon, intrus = noeud("a", CONGES, 0.33), noeud("b", ARRIVEE, 0.29, "arrivee.docx")
        return {"dense": [bon, intrus], "creux": [intrus], "hybride": [intrus, bon]}[mode]

    class FauxReranker:
        def postprocess_nodes(self, noeuds, query_str):
            return sorted(noeuds, key=lambda n: n.node.node_id)

    sans_source = {**QUESTION, "source": None}
    resultat = ecarts.diagnostiquer([QUESTION, sans_source], chercher, FauxReranker())
    # Chauffe du reranker d'abord, hors mesure.
    assert appels == [("hybride", 10), ("dense", 10), ("creux", 10), ("hybride", 3),
                      ("hybride", 10)]
    assert resultat["fusion_rejouee_differente"] == 0
    assert resultat["resume"]["vectoriel"]["hit@1"] == 1.0
    assert resultat["resume"]["hybride"]["hit@1"] == 0.0
    assert resultat["resume"]["hybride_rerank"]["hit@1"] == 1.0
    assert resultat["candidats_reranker"] == 10
    assert resultat["latence"]["rerank_p50_s"] >= resultat["latence"]["reranker_seul_p50_s"]
    ligne = resultat["lignes"][0]
    assert ligne["perte"]["creux_intrus"] == 0.29 and ligne["perte"]["dense_bon"] == 0.33
    markdown = ecarts.tableau(resultat["lignes"])
    assert "| 1 | paraphrase |" in markdown and "Pertes du hit@1" in markdown


def test_diagnostiquer_sans_reranker():
    def chercher(mode, texte, top_k):
        return [noeud("a", CONGES)]

    resultat = ecarts.diagnostiquer([QUESTION], chercher)
    assert "hybride_rerank" not in resultat["resume"]
    assert resultat["latence"]["rerank_p50_s"] is None
    assert resultat["candidats_reranker"] is None
    assert "Pertes" not in ecarts.tableau(resultat["lignes"])


def test_cause_bon_absent_de_bm25_et_egalite_rrf():
    """Bon 1er en dense seulement, intrus 1er en BM25 seulement : scores RRF égaux."""
    dense = [chunk("a", CONGES), chunk("c", FRAIS, "x.md")]
    creuse = [chunk("b", ARRIVEE, "arrivee.docx")]
    texte = ecarts.cause(QUESTION, dense, creuse, creuse[0])
    assert texte.startswith("bon chunk absent du top 3 BM25 ; l'intrus (dense –, BM25 1)")
    assert "départagés par l'identifiant" in texte


def test_diagnostiquer_signale_une_fusion_differente():
    def chercher(mode, texte, top_k):
        bon, intrus = noeud("a", CONGES), noeud("b", ARRIVEE, source="arrivee.docx")
        return {"dense": [bon], "creux": [bon], "hybride": [intrus]}[mode]

    assert ecarts.diagnostiquer([QUESTION], chercher)["fusion_rejouee_differente"] == 1
