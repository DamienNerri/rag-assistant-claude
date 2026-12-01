"""Scores du banc : recherche (hit@k, MRR), mots-clés des réponses et appels d'outils."""

import ast
import operator
import re
import unicodedata

from app import config

OPERATIONS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
}


def normaliser(texte: str) -> str:
    """Minuscules, sans accents ni espaces multiples (insécables compris)."""
    plat = unicodedata.normalize("NFD", texte.lower().replace("’", "'"))
    sans = "".join(c for c in plat if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", sans).strip()


def contient(texte: str, variantes: str) -> bool:
    """Vrai si une des variantes (« 3|trois ») est un mot entier du texte.

    Mot entier : « 25 » ne doit pas être trouvé dans « 4250 ».
    """
    texte = normaliser(texte)
    return any(
        re.search(rf"(?<!\w){re.escape(normaliser(v))}(?!\w)", texte)
        for v in variantes.split("|")
    )


def score_mots_cles(texte: str, mots_cles: list[str]) -> float:
    """Part des mots-clés attendus présents dans la réponse."""
    return sum(contient(texte, m) for m in mots_cles) / len(mots_cles)


def score_reponse(question: dict, texte: str) -> float:
    """1 si la réponse est complète ; sans réponse attendue, 1 si le LLM dit ne pas trouver."""
    if question["source"] is None:
        return float(texte == config.NOT_FOUND)
    return score_mots_cles(texte, question["mots_cles"])


def titres(texte: str, meta: dict) -> set[str]:
    """Titres portés par un chunk, normalisés, selon son format.

    Word : métadonnée « section » ; Excel : première cellule de la ligne ; Markdown : lignes
    « # … » ; PDF : lignes « 1. … » et « Objet : … » (une page a souvent plusieurs titres).
    """
    if "section" in meta:
        trouves = [meta["section"]]
    elif "onglet" in meta:
        # « Annuaire — Service : Paie ; … » (texte écrit par app.loaders.row_to_text)
        premiere = texte.partition(" — ")[2].split(" ; ")[0]
        trouves = [premiere.partition(" : ")[2] or premiere]
    elif "page" in meta:
        trouves = re.findall(r"^(?:\d+\.|Objet :)[ \t]+(.+)$", texte, re.MULTILINE)
    else:
        trouves = re.findall(r"^#+[ \t]+(.+)$", texte, re.MULTILINE)
    return {normaliser(t) for t in trouves}


def rang_attendu(chunks: list[tuple[str, dict]], source: str, section: str) -> int | None:
    """Rang (à partir de 1) du premier chunk de la bonne source et de la bonne section."""
    for rang, (texte, meta) in enumerate(chunks, start=1):
        if meta.get("source") == source and normaliser(section) in titres(texte, meta):
            return rang
    return None


def hit_a(rangs: list[int | None], k: int) -> float:
    return sum(r is not None and r <= k for r in rangs) / len(rangs)


def mrr(rangs: list[int | None]) -> float:
    return sum(1 / r for r in rangs if r is not None) / len(rangs)


def calculer_expression(expression: str) -> float | None:
    """Valeur d'une expression arithmétique (+ - * / et parenthèses), sinon None. Jamais d'eval."""

    def valeur(noeud):
        if isinstance(noeud, ast.Constant) and type(noeud.value) in (int, float):
            return noeud.value
        if isinstance(noeud, ast.BinOp) and type(noeud.op) in OPERATIONS:
            return OPERATIONS[type(noeud.op)](valeur(noeud.left), valeur(noeud.right))
        if isinstance(noeud, ast.UnaryOp) and isinstance(noeud.op, ast.USub):
            return -valeur(noeud.operand)
        raise ValueError("expression non prise en charge")

    try:
        # Écritures courantes d'un modèle : « 137 x 24 », « 1 250 + 399 », « 3 * 49,90 € ».
        propre = re.sub(r"€|\beuros?\b", "", expression)
        propre = re.sub(r"(?<=[\d)])\s*[xX]\s*(?=[\d(])", "*", propre)
        propre = re.sub(r"(?<=\d)[^\S\n]+(?=\d{3}(?![\d.,]))", "", propre)
        propre = propre.replace(",", ".").replace("×", "*").replace("÷", "/").strip()
        return valeur(ast.parse(propre, mode="eval").body)
    except (ValueError, SyntaxError, ZeroDivisionError, RecursionError, OverflowError, MemoryError):
        return None


def outil_correct(appels: list[dict], attendu: dict) -> bool:
    """Un seul appel, le bon outil, et des arguments valides (résultat ou texte attendu).

    Outil attendu None : la demande ne doit déclencher aucun appel.
    """
    if attendu["outil"] is None:
        return not appels
    if len(appels) != 1 or appels[0].get("name") != attendu["outil"]:
        return False
    args = appels[0].get("args") or {}
    valeur = args.get(attendu["argument"])
    if not isinstance(valeur, str):
        return False
    if "resultat" in attendu:
        resultat = calculer_expression(valeur)
        return resultat is not None and abs(resultat - attendu["resultat"]) < 0.01
    return contient(valeur, attendu["texte"])
