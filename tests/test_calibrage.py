"""Calibrage du seuil : scores factices, faux embeddings et Qdrant en mémoire."""

import pytest
from llama_index.core import MockEmbedding

from app import config, ingest, vector_stores
from app.access import User
from app.ingest import build_index
from app.loaders import make_document
from eval import calibrer_seuil
from eval.calibrer_seuil import (
    AUCUN,
    SANS_REPONSE,
    Mesure,
    _tronquer,
    lire_questions,
    main,
    mesurer,
    proposer_seuil,
    rapport,
)


class FauxEmbedding(MockEmbedding):
    """Trois directions : « proche », « direction » et le reste (cosinus 0,6 ; 0 ; 0,8)."""

    def _vecteur(self, texte):
        if "proche" in texte:
            tete = [1.0, 0.0]
        elif "direction" in texte:
            tete = [0.0, 1.0]
        else:
            tete = [0.6, 0.8]
        return tete + [0.0] * (self.embed_dim - 2)

    def _get_query_embedding(self, query):
        return self._vecteur(query)

    def _get_text_embedding(self, text):
        return self._vecteur(text)


@pytest.fixture
def embed():
    return FauxEmbedding(embed_dim=8)


@pytest.fixture
def index(embed, memory_backend, monkeypatch):
    documents = [
        make_document("Texte public.", ("pub",), source="pub.txt", niveau="public"),
        make_document("Texte proche.", ("rh",), source="rh.txt", niveau="rh"),
        make_document("La direction.", ("dir",), source="dir.txt", niveau="direction"),
    ]
    monkeypatch.setattr(ingest, "load_all", lambda: documents)
    return build_index(reindex=True, backend=memory_backend, embed_model=embed)


def test_questions_bien_formees():
    questions = lire_questions()
    assert len(questions) == 15
    assert all(q.keys() == {"question", "reference"} for q in questions)
    assert all(isinstance(v, str) and v.strip() for q in questions for v in q.values())
    assert len({q["question"] for q in questions}) == 15
    assert [q["question"] for q in questions if q["reference"] == SANS_REPONSE] == [
        "Quelle est la politique de Nordelia sur les voitures de fonction ?"
    ]


def test_seuil_entre_les_deux_groupes():
    p = proposer_seuil([0.80, 0.61, 0.70], [0.30, 0.40])
    assert not p.chevauchement
    assert (p.plus_faible_avec, p.plus_fort_sans) == (0.61, 0.40)
    assert p.seuil == 0.5  # milieu 0,505, arrondi vers le bas


@pytest.mark.parametrize(
    "valeur, decimales, attendu",
    # En flottant, 0.57 * 100 et 0.29 * 100 tombent juste sous l'entier.
    [(0.57, 2, 0.57), (0.29, 2, 0.29), (0.5699, 2, 0.56), (-0.003, 2, -0.01)],
)
def test_tronquer(valeur, decimales, attendu):
    assert _tronquer(valeur, decimales) == attendu


def test_milieu_sans_erreur_flottante():
    assert proposer_seuil([0.6], [0.3]).seuil == 0.45


@pytest.mark.parametrize("score", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("rang", [0, 1])
@pytest.mark.parametrize("a_reponse", [True, False])
def test_un_score_invalide_est_refuse(score, rang, a_reponse):
    groupes = {True: [0.6], False: [0.3]}
    groupes[a_reponse].insert(rang, score)
    with pytest.raises(ValueError, match="score invalide"):
        proposer_seuil(groupes[True], groupes[False])
    mesures = [Mesure("Q ?", g, s, "a.md") for g in groupes for s in groupes[g]]
    with pytest.raises(ValueError, match="score invalide"):
        rapport(mesures)


@pytest.mark.parametrize(
    "avec, sans, attendu",
    [
        ([0.5049, 0.9], [0.5012], 0.503),  # 0,50 laisserait passer la question sans réponse
        ([0.5703], [0.57], 0.5701),
        ([0.50019], [0.5], 0.500095),  # le milieu, pas le score de la bonne réponse
        ([0.45084503], [0.45080554], 0.450825),  # égaux à quatre décimales
        ([0.45080559], [0.45080554], 0.45080559),  # égaux à six décimales
    ],
)
def test_ecart_trop_mince_pour_deux_decimales(avec, sans, attendu):
    p = proposer_seuil(avec, sans)
    assert p.seuil == attendu
    assert max(sans) < p.seuil <= min(avec) and not p.chevauchement


@pytest.mark.parametrize("sans", [[0.60], [0.559], [0.75, 0.1]])
def test_chevauchement_garde_toutes_les_questions_avec_reponse(sans):
    p = proposer_seuil([0.559, 0.8], sans)
    assert p.chevauchement
    assert p.seuil == 0.55


@pytest.mark.parametrize("avec, sans", [([], [0.4]), ([0.6], [])])
def test_un_groupe_vide_est_refuse(avec, sans):
    with pytest.raises(ValueError, match="au moins une question"):
        proposer_seuil(avec, sans)


def test_mesurer_sans_seuil_et_avec_les_droits(index, david, alice, monkeypatch):
    monkeypatch.setattr(config, "SIMILARITY_CUTOFF", 0.99)  # ne doit rien écarter
    questions = [
        {"question": "proche", "reference": "x"},
        {"question": "autre", "reference": SANS_REPONSE},
    ]
    proche, autre = mesurer(index, questions, david)
    assert (proche.score, proche.source) == (pytest.approx(1.0), "rh.txt")
    assert (proche.a_reponse, autre.a_reponse) == (True, False)
    # Alice ne voit pas le document rh : il lui reste le document public.
    proche, _ = mesurer(index, questions, alice)
    assert (proche.score, proche.source) == (pytest.approx(0.6), "pub.txt")


def test_mesurer_sans_extrait(index):
    personne = User(login="x", role="x", niveaux=("inconnu",))
    [m] = mesurer(index, [{"question": "q", "reference": "r"}], personne)
    assert (m.score, m.source) == (0.0, "aucun extrait")


def test_rapport_affiche_les_groupes_et_signale_le_chevauchement():
    avec, sans = Mesure("Q1 ?", True, 0.61, "a.md"), Mesure("Q2 ?", False, 0.4, "b.md")
    plus_forte, plus_faible = Mesure("Q4 ?", True, 0.9, "a.md"), Mesure("Q5 ?", False, 0.1, "b.md")
    texte = rapport([plus_forte, plus_faible, sans, avec])
    ordre = ["Avec réponse (2)", "Q1 ?", "Q4 ?", "Sans réponse (2)", "Q5 ?", "Q2 ?"]
    positions = [texte.index(morceau) for morceau in ordre]
    assert positions == sorted(positions)
    assert "SIMILARITY_CUTOFF=0.5 " in texte
    assert "ATTENTION" not in texte
    assert "ATTENTION : chevauchement" in rapport([avec, Mesure("Q3 ?", False, 0.7, "b.md")])


def test_rapport_et_proposition_tronquent_pareil():
    # Affiché 0,5281 dans le groupe mais 0,5280 dans le résumé, le rapport serait incohérent.
    texte = rapport([Mesure("Q1 ?", True, 0.7, "a.md"), Mesure("Q2 ?", False, 0.52808, "b.md")])
    assert texte.count("0.5280") == 2 and "0.5281" not in texte
    texte = rapport([Mesure("Q1 ?", True, 0.70008, "a.md"), Mesure("Q2 ?", False, 0.5, "b.md")])
    assert texte.count("0.7000") == 2 and "0.7001" not in texte


def test_rapport_n_arrondit_pas_le_seuil():
    # Arrondi à 0.450806, il dépasserait le score de la bonne réponse et l'écarterait.
    mesures = [Mesure("Q1 ?", True, 0.45080559, "a"), Mesure("Q2 ?", False, 0.45080554, "b")]
    assert "SIMILARITY_CUTOFF=0.45080559 " in rapport(mesures)


def test_main_lit_l_index_en_tant_que_david(index, embed, memory_backend, monkeypatch, capsys):
    monkeypatch.setattr(vector_stores, "get_backend", lambda: memory_backend)
    monkeypatch.setattr(ingest, "get_embed_model", lambda: embed)
    monkeypatch.setattr(ingest, "load_all", lambda: pytest.fail("l'index ne doit pas être refait"))
    monkeypatch.setattr(
        calibrer_seuil,
        "lire_questions",
        lambda: [
            {"question": "La direction ?", "reference": "x"},
            {"question": "proche", "reference": SANS_REPONSE},
        ],
    )
    assert main() == 0
    sortie = capsys.readouterr().out
    # Seul david voit le niveau direction : bruno n'aurait que pub.txt.
    assert "La direction ?  [dir.txt]" in sortie
    assert "SIMILARITY_CUTOFF=" in sortie


def test_main_refuse_un_index_vide(index, embed, memory_backend, monkeypatch, capsys):
    client, nom = memory_backend.client, memory_backend.collection_name
    vecteurs = client.get_collection(nom).config.params.vectors
    memory_backend.reset()  # le nom est un alias : il ne se supprime pas comme une collection
    client.create_collection(nom, vectors_config=vecteurs)
    monkeypatch.setattr(vector_stores, "get_backend", lambda: memory_backend)
    monkeypatch.setattr(ingest, "get_embed_model", lambda: embed)
    assert main() == 1
    sortie = capsys.readouterr().out
    assert "réindexez" in sortie and "SIMILARITY_CUTOFF" not in sortie


def test_main_sans_index_ne_cree_rien(memory_backend, monkeypatch, capsys):
    monkeypatch.setattr(vector_stores, "get_backend", lambda: memory_backend)
    monkeypatch.setattr(ingest, "load_all", lambda: pytest.fail("rien ne doit être indexé"))
    assert main() == 1
    assert "--reindex" in capsys.readouterr().out
    assert not memory_backend.exists()


def test_main_refuse_une_seule_question_sans_extrait(
    index, embed, memory_backend, monkeypatch, capsys
):
    monkeypatch.setattr(vector_stores, "get_backend", lambda: memory_backend)
    monkeypatch.setattr(ingest, "get_embed_model", lambda: embed)
    mesures = [Mesure("Q1 ?", True, 0.6, "a.md"), Mesure("Q2 ?", False, 0.0, AUCUN)]
    monkeypatch.setattr(calibrer_seuil, "mesurer", lambda *args: mesures)
    assert main() == 1
    sortie = capsys.readouterr().out
    assert "niveaux de david" in sortie and "SIMILARITY_CUTOFF" not in sortie
