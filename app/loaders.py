"""Lecture des documents : un Document LlamaIndex par fichier, page ou ligne.

Chaque document a un identifiant stable (calculé à partir de sa source) et un niveau
d'accès, recopié ensuite sur tous ses chunks. Pour lire un nouveau format, il suffit
d'ajouter une fonction de lecture dans LOADERS.
"""

import hashlib
import os
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import docx
import openpyxl
import pytesseract
from docx.table import Table
from llama_index.core import Document
from pdf2image import convert_from_path
from pdf2image.exceptions import PDFInfoNotInstalledError
from pypdf import PdfReader
from sqlalchemy import create_engine, text

from app import config
from app.access import niveau_document, niveau_sql

# Métadonnées techniques : utiles au filtrage et au suivi, pas au sens. Elles sont
# exclues du texte vectorisé ET du texte envoyé au LLM.
TECHNICAL_KEYS = ["niveau", "methode", "url"]


class DocumentsDirError(Exception):
    """DOCUMENTS_DIR ou sous-dossier illisible : à ne pas confondre avec un dossier vide."""


def doc_id(*parts) -> str:
    """Identifiant stable : SHA-256 de la source (fichier, page, ligne…), 32 caractères."""
    source = "|".join(str(part) for part in parts)
    return hashlib.sha256(source.encode("utf-8")).hexdigest()[:32]


def make_document(text: str, id_parts: tuple, **metadata) -> Document:
    """Document à l'identifiant stable, dont les clés techniques restent hors du texte."""
    return Document(
        text=text,
        id_=doc_id(*id_parts),
        metadata=metadata,
        excluded_embed_metadata_keys=list(TECHNICAL_KEYS),
        excluded_llm_metadata_keys=list(TECHNICAL_KEYS),
    )


def load_text(path: Path) -> list[Document]:
    """Fichier .md ou .txt : un document, ou aucun si le fichier est vide."""
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")  # -sig : retire un éventuel BOM
    if not text.strip():
        return []
    return [
        make_document(
            text,
            (path.as_posix(),),
            source=path.name,
            niveau=niveau_document(path.name),
        )
    ]


def ocr_page(path: Path, page: int) -> str:
    """Texte lu par OCR sur une page (numérotée à partir de 1) d'un PDF scanné.

    Sans Tesseract, sa langue ou Poppler, on prévient et on renvoie un texte vide : un scan
    illisible ne doit pas empêcher d'indexer tout le reste.
    """
    try:
        [image] = convert_from_path(path, first_page=page, last_page=page)
        return pytesseract.image_to_string(image, lang=config.OCR_LANG)
    except (
        pytesseract.TesseractNotFoundError,
        pytesseract.TesseractError,
        PDFInfoNotInstalledError,
    ) as erreur:
        print(f"OCR impossible pour {path.name}, p. {page} : {erreur}")
        return ""


def load_pdf(path: Path) -> list[Document]:
    """PDF : un document par page, par le texte du PDF, sinon par OCR (page scannée)."""
    path = Path(path)
    documents = []
    for numero, page in enumerate(PdfReader(path).pages, start=1):
        text, methode = page.extract_text(), "texte"
        if not text.strip():
            # L'OCR est lent et fait des fautes : seulement si la page n'a pas de texte.
            text, methode = ocr_page(path, numero), "ocr"
        if not text.strip():
            continue
        documents.append(
            make_document(
                text,
                (path.as_posix(), numero),
                source=path.name,
                page=numero,
                methode=methode,
                niveau=niveau_document(path.name),
            )
        )
    return documents


def load_docx(path: Path) -> list[Document]:
    """Word : un document par section, selon les styles de titre (« Heading 1 »…).

    Ce qui précède le premier titre forme une section à part, nommée d'après le titre
    du document (style « Title ») s'il existe. Les lignes de tableau sont gardées.
    """
    path = Path(path)
    sections: list[tuple[str, list[str]]] = [("", [])]
    for bloc in docx.Document(path).iter_inner_content():
        if isinstance(bloc, Table):
            for row in bloc.rows:
                # Une cellule fusionnée revient une fois par colonne couverte.
                cellules = {cell._tc: cell.text.strip() for cell in row.cells}.values()
                if any(cellules):
                    sections[-1][1].append(" | ".join(c for c in cellules if c))
            continue
        text = bloc.text.strip()
        style = bloc.style.name if bloc.style is not None else ""
        if text and (style.startswith("Heading") or style == "Title"):
            sections.append((text, [text]))
        elif text:
            sections[-1][1].append(text)
    return [
        make_document(
            "\n".join(lignes),
            (path.as_posix(), i),
            source=path.name,
            section=titre[: config.SECTION_MAX_CHARS],
            niveau=niveau_document(path.name),
        )
        for i, (titre, lignes) in enumerate(sections)
        if lignes
    ]


def row_to_text(titre: str, en_tetes, valeurs) -> str:
    """Ligne de tableau en phrase autonome : « Titre — En-tête : valeur ; … »."""
    parties = []
    for en_tete, valeur in zip(en_tetes, valeurs, strict=True):
        if valeur is None or not str(valeur).strip():
            continue
        if isinstance(valeur, datetime):
            valeur = valeur.strftime("%d/%m/%Y %H:%M").removesuffix(" 00:00")
        elif isinstance(valeur, float) and valeur.is_integer():
            valeur = int(valeur)
        nom = str(en_tete).strip() if en_tete is not None else ""
        parties.append(f"{nom} : {str(valeur).strip()}" if nom else str(valeur).strip())
    return f"{titre} — {' ; '.join(parties)}" if parties else ""


def load_xlsx(path: Path) -> list[Document]:
    """Excel : un document par ligne, les en-têtes étant la première ligne non vide."""
    path = Path(path)
    documents = []
    for feuille in openpyxl.load_workbook(path, data_only=True).worksheets:
        en_tetes = None
        for numero, valeurs in enumerate(feuille.iter_rows(values_only=True), start=1):
            if not any(str(v).strip() for v in valeurs if v is not None):
                continue
            if en_tetes is None:
                en_tetes = valeurs
                continue
            text = row_to_text(feuille.title, en_tetes, valeurs)
            documents.append(
                make_document(
                    text,
                    (path.as_posix(), feuille.title, numero),
                    source=path.name,
                    onglet=feuille.title,
                    ligne=numero,
                    niveau=niveau_document(path.name),
                )
            )
    return documents


# Source des extraits du helpdesk (aussi citée par eval/questions.json)
SOURCE_HELPDESK = "Base helpdesk"

# Jamais de SELECT * ni de colonne demandeur : donnée personnelle, elle ne doit même pas
# être lue. Seuls les tickets résolus ont une solution à proposer.
HELPDESK_QUERY = """
    SELECT id, probleme, solution FROM tickets
    WHERE statut = 'résolu' AND TRIM(solution) <> ''
    ORDER BY id
"""


def load_sql(url: str | None = None) -> list[Document]:
    """Base helpdesk : un document par ticket résolu, sans aucune donnée personnelle."""
    engine = create_engine(url or config.DATABASE_URL)
    try:
        with engine.connect() as connexion:
            tickets = connexion.execute(text(HELPDESK_QUERY)).all()
    finally:
        engine.dispose()
    return [
        make_document(
            f"Problème : {ticket.probleme}\nSolution : {ticket.solution}",
            ("helpdesk", ticket.id),
            source=SOURCE_HELPDESK,
            ticket=ticket.id,
            niveau=niveau_sql(),
        )
        for ticket in tickets
    ]


# Extension (en minuscules) vers fonction de lecture.
LOADERS: dict[str, Callable[[Path], list[Document]]] = {
    ".md": load_text,
    ".txt": load_text,
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".xlsx": load_xlsx,
}


def load_folder(directory) -> list[Document]:
    """Lit récursivement, dans l'ordre alphabétique, les fichiers d'un format connu."""

    def echec(erreur: OSError):
        raise erreur  # sans on_error, walk ignorerait un dossier illisible

    try:
        os.listdir(directory)  # Path("") serait le dossier courant
        chemins = sorted(
            dossier / nom
            for dossier, _, noms in Path(directory).walk(on_error=echec)
            for nom in noms
            # « ~$… » : verrou laissé par Word ou Excel quand le fichier est ouvert.
            if Path(nom).suffix.lower() in LOADERS and not nom.startswith("~$")
            if (dossier / nom).is_file()
        )
    except OSError as erreur:
        raise DocumentsDirError(
            f"Dossier des documents illisible : {str(erreur.filename or directory)!r} "
            f"({erreur.strerror}). Vérifiez DOCUMENTS_DIR."
        ) from erreur
    documents = []
    for path in chemins:
        print(f"Lecture : {path.name}")
        documents.extend(LOADERS[path.suffix.lower()](path))
    return documents


def load_all() -> list[Document]:
    """Les fichiers de DOCUMENTS_DIR, plus la base helpdesk si DATABASE_URL est défini."""
    documents = load_folder(config.DOCUMENTS_DIR)
    if config.DATABASE_URL:
        print("Lecture : base helpdesk")
        documents.extend(load_sql())
    return documents
