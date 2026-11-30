"""Lecture des formats PDF, Word et Excel, sur les documents Nordelia du dépôt."""

import shutil
from datetime import datetime
from pathlib import Path

import docx
import openpyxl
import pytesseract
import pytest
from pdf2image.exceptions import PDFInfoNotInstalledError

from app import config, loaders
from app.ingest import split
from app.loaders import (
    load_docx,
    load_folder,
    load_pdf,
    load_xlsx,
    row_to_text,
)

DOCUMENTS = Path(__file__).resolve().parent.parent / "documents"


def test_pdf_text_page_by_page(monkeypatch):
    def interdit(*args):
        raise AssertionError("jamais d'OCR sur une page qui a son texte")

    monkeypatch.setattr(loaders, "ocr_page", interdit)
    pages = load_pdf(DOCUMENTS / "charte_informatique.pdf")

    assert [p.metadata["page"] for p in pages] == [1, 2]
    assert {p.metadata["methode"] for p in pages} == {"texte"}
    assert "12 caractères" in pages[0].text
    assert pages[0].id_ != pages[1].id_
    assert {p.metadata["niveau"] for p in pages} == {"public"}


@pytest.mark.needs_ocr
def test_scanned_pdf_goes_through_ocr():
    [page] = load_pdf(DOCUMENTS / "note_service_scannee.pdf")

    assert page.metadata["methode"] == "ocr"
    assert page.metadata["page"] == 1
    assert "4250" in page.text


def test_scanned_page_without_text_is_sent_to_ocr(monkeypatch):
    """Même sans Tesseract : la page vide, et elle seule, passe par ocr_page."""
    appels = []
    monkeypatch.setattr(loaders, "ocr_page", lambda *args: appels.append(args) or "Texte lu.")
    note = DOCUMENTS / "note_service_scannee.pdf"
    [page] = load_pdf(note)

    assert appels == [(note, 1)]
    assert page.text == "Texte lu." and page.metadata["methode"] == "ocr"


def test_ocr_reads_the_requested_page_in_the_configured_language(monkeypatch):
    monkeypatch.undo()  # la vraie fonction ocr_page, même sans Tesseract
    appels = []
    monkeypatch.setattr(config, "OCR_LANG", "deu")
    monkeypatch.setattr(
        loaders, "convert_from_path", lambda *a, **k: appels.append(k) or ["image"]
    )
    monkeypatch.setattr(pytesseract, "image_to_string", lambda image, lang: f"{image} {lang}")

    assert loaders.ocr_page(Path("x.pdf"), 2) == "image deu"
    assert appels == [{"first_page": 2, "last_page": 2}]


@pytest.mark.parametrize("erreur", [
    pytesseract.TesseractNotFoundError(),
    pytesseract.TesseractError(1, "langue absente"),
    PDFInfoNotInstalledError(),
])
def test_unavailable_ocr_skips_the_page(monkeypatch, capsys, erreur):
    def absent(*args, **kwargs):
        raise erreur

    monkeypatch.undo()  # même sans Tesseract, on veut ici la vraie fonction ocr_page
    monkeypatch.setattr(loaders, "convert_from_path", lambda *a, **k: ["image"])
    monkeypatch.setattr(pytesseract, "image_to_string", absent)

    assert load_pdf(DOCUMENTS / "note_service_scannee.pdf") == []
    assert "OCR impossible pour note_service_scannee.pdf, p. 1" in capsys.readouterr().out


@pytest.mark.parametrize("nom", ["charte_informatique.pdf", "annuaire_et_baremes.xlsx"])
def test_level_comes_from_the_access_rules(monkeypatch, nom):
    monkeypatch.setattr(loaders, "niveau_document", lambda n: "rh" if n == nom else "public")
    documents = loaders.LOADERS[Path(nom).suffix](DOCUMENTS / nom)

    assert {d.metadata["niveau"] for d in documents} == {"rh"}


def test_docx_by_section():
    sections = load_docx(DOCUMENTS / "procedure_arrivee.docx")

    assert [s.metadata["section"] for s in sections] == [
        "Procédure d'arrivée d'un nouveau salarié",
        "Avant l'arrivée", "Le premier jour", "Le premier mois",
    ]
    assert {s.metadata["niveau"] for s in sections} == {"rh"}
    assert "poste 4200" in sections[2].text
    assert len({s.id_ for s in sections}) == 4


def test_docx_with_an_endless_heading_can_be_indexed(tmp_path, monkeypatch):
    document = docx.Document()
    document.add_heading("mot accentué " * 100, 1)
    document.save(tmp_path / "t.docx")
    [section] = load_docx(tmp_path / "t.docx")

    assert len(section.metadata["section"]) == config.SECTION_MAX_CHARS
    # Texte court : on teste la longueur des métadonnées, pas le découpage en phrases
    # (qui charge NLTK, dont la CI refuse le cache).
    section.set_content("Texte.")
    assert split([section])
    monkeypatch.setattr(config, "SECTION_MAX_CHARS", 10)
    assert load_docx(tmp_path / "t.docx")[0].metadata["section"] == "mot accent"


def test_docx_without_default_style(tmp_path):
    document = docx.Document()
    document.add_paragraph("Texte.")
    for style in list(document.styles.element.style_lst):
        document.styles.element.remove(style)
    document.save(tmp_path / "t.docx")

    assert [s.text for s in load_docx(tmp_path / "t.docx")] == ["Texte."]


def test_docx_keeps_tables_and_leading_text(tmp_path):
    document = docx.Document()
    document.add_paragraph("Avant tout titre.")
    document.add_heading("Tarifs", 1)
    table = document.add_table(rows=3, cols=2)
    table.cell(2, 0).text = table.cell(2, 1).text = "Oui"
    table.cell(1, 0).merge(table.cell(1, 1)).text = "Fusion"
    table.cell(0, 0).text, table.cell(0, 1).text = "Repas", "25 euros"
    document.add_paragraph("Après le tableau.")
    document.save(tmp_path / "t.docx")

    intro, tarifs = load_docx(tmp_path / "t.docx")
    assert (intro.metadata["section"], intro.text) == ("", "Avant tout titre.")
    assert tarifs.text == "Tarifs\nRepas | 25 euros\nFusion\nOui | Oui\nAprès le tableau."


def test_xlsx_one_sentence_per_row():
    lignes = load_xlsx(DOCUMENTS / "annuaire_et_baremes.xlsx")
    [paie] = [x for x in lignes if "Service : Paie" in x.text]

    assert len(lignes) == 11
    assert paie.text == (
        "Annuaire — Service : Paie ; Responsable : Léa Fontaine ; Poste : 4244 ; "
        "E-mail : paie@nordelia.example ; Horaires : 9h-12h"
    )
    assert (paie.metadata["onglet"], paie.metadata["ligne"]) == ("Annuaire", 4)
    assert len({x.id_ for x in lignes}) == 11


def test_xlsx_skips_empty_rows_and_sheets(tmp_path):
    classeur = openpyxl.Workbook()
    classeur.active.title = "T"
    for ligne in ([" "], ["Nom", None], ["A", "note"], [None, " "], ["B", None]):
        classeur.active.append(ligne)
    classeur.create_sheet("Vide")
    classeur.save(tmp_path / "t.xlsx")

    lignes = load_xlsx(tmp_path / "t.xlsx")
    assert [(x.text, x.metadata["ligne"]) for x in lignes] == [
        ("T — Nom : A ; note", 3), ("T — Nom : B", 5)
    ]


def test_row_to_text_values():
    assert row_to_text("T", list("ABCDE"), [0, 2.0, 0.4, datetime(2026, 12, 1),
                                                 datetime(2026, 12, 1, 9, 30)]) == (
        "T — A : 0 ; B : 2 ; C : 0.4 ; D : 01/12/2026 ; E : 01/12/2026 09:30"
    )


@pytest.mark.parametrize("nom", [
    "charte_informatique.pdf", "procedure_arrivee.docx", "annuaire_et_baremes.xlsx",
])
def test_niveau_is_excluded_from_llm_and_embeddings(nom):
    documents = loaders.LOADERS[Path(nom).suffix](DOCUMENTS / nom)
    for noeud in [*documents, *split(documents)]:
        assert "niveau" in noeud.metadata
        assert "niveau" in noeud.excluded_llm_metadata_keys
        assert "niveau" in noeud.excluded_embed_metadata_keys


def test_folder_reads_every_format(tmp_path, monkeypatch):
    monkeypatch.setattr(loaders, "ocr_page", lambda path, page: "Texte lu.")
    for nom in ("annuaire_et_baremes.xlsx", "charte_informatique.pdf",
                "exemple_guide_interne.md", "note_service_scannee.pdf", "procedure_arrivee.docx"):
        shutil.copy(DOCUMENTS / nom, tmp_path)
    (tmp_path / "~$ouvert.docx").write_bytes(b"verrou Word")
    documents = load_folder(tmp_path)

    assert {Path(d.metadata["source"]).suffix for d in documents} == {
        ".md", ".pdf", ".docx", ".xlsx"
    }
    assert len(documents) == 19
