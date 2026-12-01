"""Base clients Notion (« Suivi clients »), interrogée en direct à chaque question.

Ces données sont structurées et vivantes : elles ne sont pas indexées. « Quels clients
n'ont pas payé ? » exige une liste complète et à jour, ce qu'un top-k ne garantit pas.
Le filtre est exact et le total est calculé ici : un petit LLM se trompe dans les additions.
"""

import logging
import unicodedata
from decimal import Decimal

from notion_client import Client

from app import config

COL_NOM = "Client"
COL_STATUT = "Statut"
COL_LICENCE = "Licence payée"
COL_MONTANT = "Montant annuel (€)"

# Colonnes indispensables et types acceptés
COLONNES = {
    COL_NOM: ("title",),
    COL_STATUT: ("select", "status"),
    COL_LICENCE: ("checkbox",),
    COL_MONTANT: ("number",),
}

# Muet : notion_client écrirait sinon ses avertissements dans la console, en ajoutant un
# gestionnaire à chaque client créé. Les erreurs, elles, sont levées puis expliquées.
_JOURNAL_NOTION = logging.getLogger(f"{__name__}.notion")
_JOURNAL_NOTION.addHandler(logging.NullHandler())
_JOURNAL_NOTION.propagate = False

AUCUN_CLIENT = "Aucun client ne correspond à ces critères."
MANQUE = "{} manque dans le .env : la base clients est inaccessible."


def _nombre(nombre: Decimal) -> str:
    """« 12000 » plutôt que « 12000.0 », « 99.5 » tel quel."""
    return f"{nombre.quantize(1) if nombre == int(nombre) else nombre:f}"


def property_to_text(prop: dict) -> str:
    """Texte d'une propriété Notion ; vide si elle n'a pas de valeur ou un type inconnu."""
    type_ = prop["type"]
    valeur = prop.get(type_)
    if type_ == "checkbox":
        return "Oui" if valeur else "Non"
    if valeur is None:
        return ""
    if type_ in ("title", "rich_text"):
        return "".join(morceau["plain_text"] for morceau in valeur)
    if type_ == "number":
        return _nombre(Decimal(str(valeur)))
    if type_ in ("select", "status"):
        return valeur["name"]
    if type_ == "date":
        debut, fin = valeur["start"], valeur.get("end")
        return f"{debut} → {fin}" if fin else debut
    if type_ in ("email", "phone_number", "url"):
        return valeur
    return ""


def get_client() -> Client:
    """Client de l'API Notion, ou une erreur claire si un réglage manque."""
    for nom in ("NOTION_TOKEN", "NOTION_DATABASE_ID"):
        if not getattr(config, nom):
            raise ValueError(MANQUE.format(nom))
    return Client(auth=config.NOTION_TOKEN, logger=_JOURNAL_NOTION)


def _verifier(proprietes: dict) -> None:
    """Refuse une ligne dont une colonne utile manque ou a changé de type.

    Sans cela, une colonne renommée ou devenue une formule donnerait « aucun client »
    ou un total de 0 €, sans erreur.
    """
    for colonne, types in COLONNES.items():
        type_ = proprietes.get(colonne, {}).get("type")
        if type_ not in types:
            raise ValueError(
                f"La colonne « {colonne} » de la base clients Notion manque ou n'est pas "
                f"du type attendu ({' ou '.join(types)})."
            )


def fetch_clients(client=None) -> list[dict[str, str]]:
    """Toutes les lignes de la base, relues à chaque appel : colonne → texte."""
    if client is None:
        with get_client() as client:
            return fetch_clients(client)
    if not config.NOTION_DATABASE_ID:
        raise ValueError(MANQUE.format("NOTION_DATABASE_ID"))
    sources = client.databases.retrieve(config.NOTION_DATABASE_ID).get("data_sources", [])
    if len(sources) != 1:  # les clients d'une seconde source seraient oubliés sans erreur
        raise ValueError(
            f"La base clients Notion doit avoir une seule source de données, pas {len(sources)}."
        )
    lignes, options = [], {}
    while True:
        page = client.data_sources.query(sources[0]["id"], result_type="page", **options)
        for resultat in page["results"]:
            proprietes = resultat.get("properties", {})
            _verifier(proprietes)
            ligne = {nom: property_to_text(prop) for nom, prop in proprietes.items()}
            # Ligne vierge : sa case décochée la ferait passer pour impayée. Une case et un
            # statut ont toujours une valeur dans Notion : ils ne disent rien.
            if any(
                ligne[nom].strip()
                for nom, prop in proprietes.items()
                if prop["type"] not in ("checkbox", "status")
            ):
                lignes.append(ligne)
        if not page["has_more"]:
            return lignes
        if not page["next_cursor"]:
            raise ValueError("Notion annonce une suite sans curseur : liste incomplète.")
        options = {"start_cursor": page["next_cursor"]}


def comparable(texte: str | None) -> str:
    """Ni casse, ni espaces (même insécables), ni encodage Unicode, ni caractère invisible."""
    # NFC après le retrait : un caractère invisible peut séparer une lettre de son accent.
    return unicodedata.normalize("NFC", " ".join(une_ligne(texte or "").split())).casefold()


def une_ligne(texte: str) -> str:
    """Sur une ligne, espaces réduits, sans caractère non imprimable (ESC, surrogate…)."""
    return "".join(c for c in " ".join(texte.split()) if c.isprintable())


def _ligne(ligne: dict[str, str]) -> str:
    """Une seule ligne de texte par client, nom d'abord.

    Une note ne peut imiter ni une ligne (sauts de ligne) ni une colonne (point-virgule).
    """
    colonnes = [COL_NOM, *(colonne for colonne in ligne if colonne != COL_NOM)]
    valeurs = [(c, une_ligne(ligne[c].replace(";", ","))) for c in colonnes]
    return "- " + " ; ".join(f"{une_ligne(colonne)} : {v}" for colonne, v in valeurs if v)


def search_clients(nom: str = "", statut: str = "", licence_payee: str = "", client=None) -> str:
    """TOUS les clients qui correspondent exactement aux critères, et le total des montants."""
    return chercher(nom, statut, licence_payee, client)[0]


def chercher(nom: str, statut: str, licence_payee: str, client=None) -> tuple[str, list[dict]]:
    """Texte de search_clients, et toutes les lignes lues, même hors critères.

    Un critère vide n'est pas appliqué ; `licence_payee` vaut « Oui » ou « Non ».
    """
    criteres = {
        COL_NOM: comparable(nom),
        COL_STATUT: comparable(statut),
        COL_LICENCE: comparable(licence_payee),
    }
    if criteres[COL_LICENCE] not in ("", "oui", "non"):
        # « No » ou « impayé » donneraient « aucun client » alors qu'il y a des impayés.
        raise ValueError(f"licence_payee doit valoir « Oui » ou « Non », reçu {licence_payee!r}")
    lues = fetch_clients(client)
    trouves = [
        ligne for ligne in lues
        if all(not v or comparable(ligne[colonne]) == v for colonne, v in criteres.items())
    ]
    if not trouves:
        return AUCUN_CLIENT, lues
    total = sum((Decimal(ligne[COL_MONTANT] or 0) for ligne in trouves), Decimal(0))
    lignes = [
        f"{len(trouves)} client(s) trouvé(s), total des montants annuels : {_nombre(total)} €",
        *map(_ligne, trouves),
    ]
    sans_montant = sum(not ligne[COL_MONTANT] for ligne in trouves)
    if sans_montant:
        lignes.append(
            f"Attention : montant non renseigné pour {sans_montant} client(s), total partiel."
        )
    return "\n".join(lignes), lues
