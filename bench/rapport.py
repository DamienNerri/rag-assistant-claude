"""Sorties du banc : JSON brut, rapport Markdown et entrée de journal."""

import json
import re
from pathlib import Path


def nom_base(resultats: dict) -> str:
    materiel = resultats["materiel"]
    puce = re.sub(r"[^a-z0-9]+", "-", materiel["puce"].lower()).strip("-")
    return f"{resultats['date']}-{puce}-{materiel['memoire_go']}go"


def _nombre(valeur, gabarit: str) -> str:
    return "—" if valeur is None else gabarit.format(valeur)


def _pct(valeur) -> str:
    return _nombre(valeur, "{:.0%}")


def _cellule(texte) -> str:
    return str(texte).replace("|", "\\|").replace("\n", " ")


def _tableau(entetes: list[str], lignes: list[list]) -> list[str]:
    return [
        "| " + " | ".join(entetes) + " |",
        "|" + " --- |" * len(entetes),
        *("| " + " | ".join(_cellule(c) for c in ligne) + " |" for ligne in lignes),
    ]


def _go(octets) -> str:
    return _nombre(None if octets is None else octets / 1e9, "{:.1f} Go")


def markdown(resultats: dict) -> str:
    m = resultats["materiel"]
    parties = [
        f"# Banc d'essai des modèles — {resultats['date']}",
        "",
        f"- Puce : {m['puce']}",
        f"- Mémoire : {m['memoire_go']} Go",
        f"- macOS {m['macos']}, Ollama {m['ollama']}",
        "- Mode : " + ("rapide" if resultats["rapide"] else "complet")
        + (" (interrompu)" if resultats.get("interrompu") else ""),
        f"- Questions : {resultats.get('questions', 'bench/questions.json')} "
        f"({resultats.get('nb_questions', '?')})",
        f"- Recherche : {resultats.get('recherche', 'vectoriel')}, "
        f"reranker : {resultats.get('reranker', 'aucun')}",
        "",
        "## Embeddings",
        "",
        *_tableau(
            ["Modèle", "Taille", "hit@1", "hit@3", "MRR", "Indexation", "Requête", "Erreur"],
            [[e["tag"], _nombre(e["taille_go"], "{:.1f} Go"), _pct(e.get("hit@1")),
              _pct(e.get("hit@3")), _nombre(e.get("mrr"), "{:.2f}"),
              _nombre(e.get("indexation_s"), "{:.2f} s"),
              _nombre(e.get("requete_s"), "{:.3f} s"), e.get("erreur", "")]
             for e in resultats["embeddings"]],
        ),
        "",
        "## LLM",
        "",
        "Qualité RAG : part des mots-clés attendus trouvés. "
        "« Ne trouve pas » : bon refus sur les questions sans réponse (seuil de similarité à 0, "
        "pour mesurer le modèle et non le seuil).",
        "",
        *_tableau(
            ["Modèle", "Taille", "Mémoire", "Chargement", "Tokens/s", "Qualité RAG",
             "Ne trouve pas", "Réponse", "Outils", "Erreur"],
            [[r["tag"], _nombre(r["taille_go"], "{:.1f} Go"), _go(r.get("memoire_octets")),
              _nombre(r.get("chargement_s"), "{:.1f} s"), _nombre(r.get("tokens_s"), "{:.1f}"),
              _pct(r.get("rag")), _pct(r.get("sans_reponse")),
              _nombre(r.get("reponse_s"), "{:.1f} s"), _pct(r.get("outils")),
              r.get("erreur", "")]
             for r in resultats["llm"]],
        ),
        "",
        "## Modèles ignorés",
        "",
        *([f"- `{i['tag']}` ({i['type']}) : {i['raison']}" for i in resultats["ignores"]]
          or ["Aucun."]),
        "",
        "## Questions ignorées",
        "",
        *([f"- {q['question']} — {q['raison']}" for q in resultats["questions_ignorees"]]
          or ["Aucune."]),
        "",
    ]
    return "\n".join(parties)


def banc_precedent(dossier: Path, materiel: dict) -> dict | None:
    """Dernier banc de la même machine, par horodatage (à lire AVANT d'écrire le nouveau)."""
    bancs = []
    for fichier in dossier.glob("*.json"):
        try:
            banc = json.loads(fichier.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue  # fichier illisible : on ne perd pas les mesures pour autant
        if isinstance(banc, dict) and isinstance(banc.get("materiel"), dict):
            lu = banc["materiel"]
            if all(lu.get(c) == materiel[c] for c in ("puce", "memoire_go")):
                bancs.append(banc)
    return max(bancs, key=lambda b: str(b.get("horodatage", b.get("date", ""))), default=None)


def chemin_libre(dossier: Path, nom: str, *extensions: str) -> str:
    """« nom », ou « nom-2 », « nom-3 »… si un banc du même jour existe déjà."""
    numero, libre = 1, nom
    while any((dossier / f"{libre}{ext}").exists() for ext in extensions):
        numero += 1
        libre = f"{nom}-{numero}"
    return libre


def _ecart(nouveau: dict, ancien: dict, cle: str, unite: str) -> str | None:
    a, b = ancien.get(cle), nouveau.get(cle)
    if a is None or b is None:
        return None
    return f"{unite} {a:.2f} → {b:.2f} ({b - a:+.2f})"


def _comparer_modele(nouveau: dict, ancien: dict | None, cles) -> list[str]:
    """Une ligne, jamais zéro : un échec ne doit pas faire disparaître le modèle."""
    if ancien is None:
        suite = f" (échec : {_cellule(nouveau['erreur'])})" if "erreur" in nouveau else ""
        return [f"- `{nouveau['tag']}` : nouveau dans le banc{suite}."]
    parties = [e for c, u in cles if (e := _ecart(nouveau, ancien, c, u))]
    if "erreur" in nouveau:
        parties.append(f"échec : {_cellule(nouveau['erreur'])}")
    if "erreur" in ancien:
        parties.append(f"échec au banc précédent : {_cellule(ancien['erreur'])}")
    return [f"- `{nouveau['tag']}` : " + (", ".join(parties) or "aucune mesure comparable")]


def comparer(resultats: dict, precedent: dict | None) -> list[str]:
    """Lignes de comparaison, modèle par modèle, avec le banc précédent."""
    if precedent is None:
        return ["Premier banc : pas de comparaison."]
    lignes = [f"Banc précédent : {precedent.get('date', 'date inconnue')}."]
    if precedent.get("interrompu"):
        lignes.append("Attention : le banc précédent a été interrompu.")
    if precedent.get("rapide") != resultats["rapide"]:
        lignes.append("Attention : mode différent (rapide ou complet).")
    # Avant TKT-35, le fichier de questions n'était pas noté : c'était toujours celui du banc.
    # Avant TKT-38, la recherche était toujours vectorielle, sans reranker.
    defauts = {"questions": "bench/questions.json", "recherche": "vectoriel", "reranker": "aucun"}
    for cle, libelle in (("embedding_rag", "embedding du RAG"), ("nb_questions", "questions"),
                         ("questions", "fichier de questions"), ("recherche", "recherche"),
                         ("reranker", "reranker")):
        avant, apres = precedent.get(cle, defauts.get(cle)), resultats.get(cle, defauts.get(cle))
        if avant != apres:
            lignes.append(f"Attention : {libelle} différent(es) ({avant} puis {apres}).")
    if precedent["materiel"].get("ollama") != resultats["materiel"]["ollama"]:
        lignes.append("Attention : version d'Ollama différente.")
    mesures = {
        "llm": (("tokens_s", "tokens/s"), ("rag", "qualité RAG"),
                ("sans_reponse", "refus"), ("outils", "outils")),
        "embeddings": (("hit@1", "hit@1"), ("mrr", "MRR"), ("requete_s", "requête (s)")),
    }
    for genre, cles in mesures.items():
        anciens = {e["tag"]: e for e in precedent.get(genre, [])}
        for nouveau in resultats[genre]:
            lignes += _comparer_modele(nouveau, anciens.get(nouveau["tag"]), cles)
        # Reste : mesuré la dernière fois, absent cette fois (désinstallé, écarté par une option…).
        raisons = {i["tag"]: i["raison"] for i in resultats["ignores"]}
        mesures_ici = {e["tag"] for e in resultats[genre]}
        lignes += [
            f"- `{tag}` : non mesuré cette fois ({_cellule(raisons.get(tag, 'non demandé'))})."
            for tag in anciens if tag not in mesures_ici
        ]
    return lignes


def _comparer_sans_echec(resultats: dict, precedent: dict | None) -> list[str]:
    try:
        return comparer(resultats, precedent)
    except (AttributeError, KeyError, TypeError, ValueError):
        return ["Banc précédent illisible : pas de comparaison."]


def journal(resultats: dict, precedent: dict | None, commande: str, fichier: str) -> str:
    return "\n".join([
        f"# {resultats['date']} — Banc d'essai des modèles",
        "",
        "## Contexte",
        "",
        "Banc d'essai lancé sur le Mac. Les modèles par défaut ne changent pas ici : c'est le "
        "ticket « Choisir les modèles ».",
        "",
        "## Commandes lancées",
        "",
        "```bash",
        commande,
        "```",
        "",
        "## Résultats",
        "",
        markdown(resultats).split("\n", 2)[2],
        "## Comparaison",
        "",
        *_comparer_sans_echec(resultats, precedent),
        "",
        "## Non vérifié dans le cloud",
        "",
        f"Tout est mesuré sur le Mac. Rapport brut : `bench/results/{fichier}`.",
        "",
    ])


def ecrire(resultats: dict, dossier: Path, dossier_journal: Path, commande: str) -> list[Path]:
    """Écrit JSON, Markdown et journal, et renvoie les trois chemins."""
    precedent = banc_precedent(dossier, resultats["materiel"])
    dossier.mkdir(parents=True, exist_ok=True)
    dossier_journal.mkdir(parents=True, exist_ok=True)
    nom = chemin_libre(dossier, nom_base(resultats), ".json", ".md")
    nom_journal = chemin_libre(dossier_journal, f"{resultats['date']}-bench", ".md")
    chemins = [
        dossier / f"{nom}.json",
        dossier / f"{nom}.md",
        dossier_journal / f"{nom_journal}.md",
    ]
    chemins[0].write_text(json.dumps(resultats, ensure_ascii=False, indent=2) + "\n", "utf-8")
    chemins[1].write_text(markdown(resultats), "utf-8")
    chemins[2].write_text(journal(resultats, precedent, commande, f"{nom}.json"), "utf-8")
    return chemins
