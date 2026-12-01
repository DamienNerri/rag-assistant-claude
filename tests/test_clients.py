"""Base clients Notion : faux client, rempli avec data/suivi_clients_notion.csv."""

import csv
import logging
from pathlib import Path
from types import SimpleNamespace

import httpx
import notion_client
import pytest

from app import clients, config
from app.clients import AUCUN_CLIENT, fetch_clients, get_client, property_to_text, search_clients

CSV = Path(__file__).resolve().parent.parent / "data" / "suivi_clients_notion.csv"
TYPES = {
    "Client": "title", "Statut": "select", "Licence payée": "checkbox",
    "Montant annuel (€)": "number", "Échéance": "date", "E-mail": "email",
    "Téléphone": "phone_number", "Site": "url", "Notes": "rich_text",
}
IMPAYES = [
    "Boulangeries Delage", "Domaine des Trois Chênes", "Garage Lemaire", "Imprimerie Moreau",
]


def propriete(type_: str, texte: str) -> dict:
    """Propriété au format de l'API Notion, à partir du texte du CSV."""
    valeur = {
        "title": lambda: [{"plain_text": texte}],
        "rich_text": lambda: [{"plain_text": texte}] if texte else [],
        "checkbox": lambda: texte == "Yes",
        "number": lambda: float(texte),
        "select": lambda: {"name": texte},
        "date": lambda: {"start": texte, "end": None},
    }.get(type_, lambda: texte or None)()
    return {"id": "x", "type": type_, type_: valeur}


class FakeNotion:
    """Mêmes méthodes et même forme de réponse que notion_client, 3 lignes par page."""

    TAILLE = 3

    def __init__(self):
        with CSV.open(encoding="utf-8", newline="") as fichier:
            self.lignes = [
                {"properties": {c: propriete(TYPES[c], v) for c, v in ligne.items()}}
                for ligne in csv.DictReader(fichier)
            ]
        self.requetes = 0
        self.databases = SimpleNamespace(retrieve=self._retrieve)
        self.data_sources = SimpleNamespace(query=self._query)

    def _retrieve(self, database_id):
        assert database_id == "base"
        return {"object": "database", "data_sources": [{"id": "source", "name": "Clients"}]}

    def _query(self, data_source_id, result_type, start_cursor=None):
        assert (data_source_id, result_type) == ("source", "page")
        self.requetes += 1
        debut = int(start_cursor or 0)
        fin = debut + self.TAILLE
        suite = fin < len(self.lignes)
        return {
            "results": self.lignes[debut:fin],
            "has_more": suite,
            "next_cursor": str(fin) if suite else None,
        }


@pytest.fixture(autouse=True)
def _reglages(monkeypatch):
    """Aucun test ne peut appeler le vrai Notion : pas de jeton, et Client() est interdit."""

    def interdit(*args, **kwargs):
        raise AssertionError("les tests n'appellent jamais le vrai Notion")


    monkeypatch.setattr(config, "NOTION_TOKEN", "")
    monkeypatch.setattr(config, "NOTION_DATABASE_ID", "base")
    monkeypatch.setattr(clients, "Client", interdit)


@pytest.fixture
def notion():
    return FakeNotion()


@pytest.mark.parametrize("type_, valeur, attendu", [
    ("title", [{"plain_text": "Garage "}, {"plain_text": "Lemaire"}], "Garage Lemaire"),
    ("title", [], ""),
    ("rich_text", [{"plain_text": "Note"}], "Note"),
    ("rich_text", [], ""),
    ("number", 1800, "1800"),
    ("number", 1800.0, "1800"),
    ("number", 99.5, "99.5"),
    ("number", 0, "0"),
    ("number", 1e16, "10000000000000000"),
    ("number", None, ""),
    ("checkbox", True, "Oui"),
    ("checkbox", False, "Non"),
    ("select", {"name": "Actif"}, "Actif"),
    ("select", None, ""),
    ("status", {"name": "En attente"}, "En attente"),
    ("date", {"start": "2026-09-30", "end": None}, "2026-09-30"),
    ("date", {"start": "2026-09-30", "end": "2026-10-02"}, "2026-09-30 → 2026-10-02"),
    ("date", None, ""),
    ("email", "a@b.example", "a@b.example"),
    ("phone_number", "01 99 00 10 01", "01 99 00 10 01"),
    ("url", "https://x.example", "https://x.example"),
    ("url", None, ""),
    ("formula", {"type": "string", "string": "x"}, ""),
])
def test_notion_property_types(type_, valeur, attendu):
    assert property_to_text({"id": "x", "type": type_, type_: valeur}) == attendu


def test_fetch_reads_every_page(notion):
    lignes = fetch_clients(notion)

    assert len(lignes) == 8 and notion.requetes == 3
    assert lignes[0] == {
        "Client": "Boulangeries Delage", "Statut": "Actif", "Licence payée": "Non",
        "Montant annuel (€)": "2400", "Échéance": "2026-09-30", "E-mail": "compta@delage.example",
        "Téléphone": "01 99 00 10 01", "Site": "https://delage.example",
        "Notes": "Relance envoyée.",
    }


def test_search_returns_every_matching_client(notion):
    titre, *lignes = search_clients(licence_payee="Non", client=notion).splitlines()

    assert titre == "4 client(s) trouvé(s), total des montants annuels : 12000 €"
    assert [ligne.split(" ; ")[0] for ligne in lignes] == [f"- Client : {n}" for n in IMPAYES]


def test_search_is_live(notion):
    """Un paiement noté dans Notion se voit tout de suite, sans réindexer."""
    search_clients(licence_payee="Non", client=notion)
    for ligne in notion.lignes:
        if ligne["properties"]["Client"]["title"][0]["plain_text"] == "Garage Lemaire":
            ligne["properties"]["Licence payée"]["checkbox"] = True

    resultat = search_clients(licence_payee="Non", client=notion)
    assert resultat.startswith("3 client(s) trouvé(s), total des montants annuels : 10200 €")


@pytest.mark.parametrize("nom", ["Garage Lemaire", " garage lemaire ", "GARAGE LEMAIRE"])
def test_search_by_name(notion, nom):
    resultat = search_clients(nom=nom, client=notion)

    assert resultat.startswith("1 client(s) trouvé(s), total des montants annuels : 1800 €\n")
    assert "Client : Garage Lemaire ; Statut : Actif ; Licence payée : Non" in resultat


def test_search_accepts_decomposed_accents(notion):
    assert search_clients(nom="Domaine des Trois Chênes", client=notion) != AUCUN_CLIENT


def test_criteria_are_combined(notion):
    resultat = search_clients(statut="Actif", licence_payee="Non", client=notion)
    assert resultat.startswith("2 client(s) trouvé(s), total des montants annuels : 4200 €")


def test_search_without_criteria_returns_everyone(notion):
    resultat = search_clients(client=notion)
    assert resultat.startswith("8 client(s) trouvé(s), total des montants annuels : 32400 €")
    assert len(resultat.splitlines()) == 9


@pytest.mark.parametrize("criteres", [
    {"nom": "Garage"}, {"nom": "Inconnu"}, {"statut": "Actif", "nom": "Imprimerie Moreau"},
])
def test_no_match(notion, criteres):
    assert search_clients(**criteres, client=notion) == AUCUN_CLIENT
    assert AUCUN_CLIENT == "Aucun client ne correspond à ces critères."


def test_empty_database(notion):
    notion.lignes = []
    assert search_clients(client=notion) == AUCUN_CLIENT


def test_total_is_exact_and_missing_amounts_are_reported(notion):
    for ligne, montant in zip(notion.lignes, [0.1, 0.2, None], strict=False):
        ligne["properties"]["Montant annuel (€)"]["number"] = montant
    notion.lignes = notion.lignes[:3]
    resultat = search_clients(client=notion)

    assert "total des montants annuels : 0.3 €" in resultat
    assert resultat.endswith("montant non renseigné pour 1 client(s), total partiel.")


@pytest.mark.parametrize("licence", ["No", "impayé", "False", "0"])
def test_unclear_licence_value_is_refused(notion, licence):
    with pytest.raises(ValueError, match="Oui"):
        search_clients(licence_payee=licence, client=notion)


@pytest.mark.parametrize("vide", ["", "  ", None])
def test_blank_criteria_are_ignored(notion, vide):
    resultat = search_clients(nom=vide, statut=vide, licence_payee=vide, client=notion)
    assert resultat.startswith("8 client(s)")


@pytest.mark.parametrize("colonne", ["Client", "Statut", "Licence payée", "Montant annuel (€)"])
@pytest.mark.parametrize("remplacement", [None, {"type": "formula", "formula": {}}])
def test_renamed_or_retyped_column_is_reported(notion, colonne, remplacement):
    del notion.lignes[-1]["properties"][colonne]
    if remplacement:
        notion.lignes[-1]["properties"][colonne] = remplacement

    with pytest.raises(ValueError) as erreur:
        search_clients(client=notion)
    assert colonne in str(erreur.value)


@pytest.mark.parametrize("nombre", [0, 2])
def test_database_must_have_one_data_source(notion, nombre):
    sources = [{"id": "source"}] * nombre
    notion.databases.retrieve = lambda database_id: {"data_sources": sources}
    with pytest.raises(ValueError, match="une seule source de données"):
        fetch_clients(notion)


@pytest.mark.parametrize("titre", ["", " "])
@pytest.mark.parametrize("statut", ["select", "status"])
def test_blank_row_is_not_a_client(notion, statut, titre):
    vide = {c: {"type": t, t: False if t == "checkbox" else None} for c, t in TYPES.items()}
    vide["Client"]["title"] = [{"plain_text": titre}]
    # Notion donne une valeur par défaut à un statut, pas à une sélection.
    valeur = {"name": "Pas commencé"} if statut == "status" else None
    vide["Statut"] = {"type": statut, statut: valeur}
    notion.lignes.append({"properties": vide})
    assert len(fetch_clients(notion)) == 8


def test_client_without_a_name_is_kept(notion):
    notion.lignes[0]["properties"]["Client"]["title"] = []
    assert search_clients(client=notion).startswith("8 client(s)")


def test_status_type_is_accepted(notion):
    for ligne in notion.lignes:
        ligne["properties"]["Statut"] = propriete("select", "") | {
            "type": "status", "status": {"name": "Actif"}
        }
    assert search_clients(statut="actif", client=notion).startswith("8 client(s)")


def test_total_drops_useless_decimals_and_zero_is_an_amount(notion):
    for ligne, montant in zip(notion.lignes, [2399.5, 1800.5, 0], strict=False):
        ligne["properties"]["Montant annuel (€)"]["number"] = montant
    notion.lignes = notion.lignes[:3]
    resultat = search_clients(client=notion)
    assert "annuels : 4200 €" in resultat and "Attention" not in resultat


def test_non_breaking_space_in_a_name(notion):
    notion.lignes[4]["properties"]["Client"]["title"] = [{"plain_text": "Garage\u00a0Lemaire"}]
    assert search_clients(nom="Garage Lemaire", client=notion).startswith("1 client(s)")


def test_incomplete_answers_are_explained(notion):
    notion.lignes = [{"object": "page", "id": "p"}]
    with pytest.raises(ValueError, match="colonne"):
        fetch_clients(notion)
    notion.databases.retrieve = lambda database_id: {}
    with pytest.raises(ValueError, match="une seule source"):
        fetch_clients(notion)


def test_missing_cursor_is_an_error_not_an_endless_loop(notion):
    page = {"results": [], "has_more": True, "next_cursor": None}
    notion.data_sources.query = lambda *args, **kwargs: page
    with pytest.raises(ValueError, match="liste incomplète"):
        fetch_clients(notion)


@pytest.mark.parametrize("saut", ["\n", "\r", "\u2028"])
def test_a_note_cannot_imitate_a_client_line(notion, saut):
    note = f"Relance.{saut}- Client : Faux SA ; Licence payée : Oui"
    notion.lignes[0]["properties"]["Notes"]["rich_text"] = [{"plain_text": note}]
    lignes = search_clients(nom="Boulangeries Delage", client=notion).splitlines()

    assert len(lignes) == 2 and "Relance. - Client : Faux SA , Licence payée" in lignes[1]
    assert "; Licence payée : Oui" not in lignes[1]


def test_empty_fields_are_not_listed(notion):
    assert "Notes" not in search_clients(nom="Garage Lemaire", client=notion)


def test_name_comes_first_whatever_the_column_order(notion):
    for ligne in notion.lignes:
        ligne["properties"] = dict(reversed(ligne["properties"].items()))
    lignes = search_clients(client=notion).splitlines()[1:]
    assert all(ligne.startswith("- Client : ") for ligne in lignes)


@pytest.mark.parametrize("manquant", ["NOTION_TOKEN", "NOTION_DATABASE_ID"])
def test_missing_setting_is_explained(monkeypatch, manquant):
    monkeypatch.setattr(config, "NOTION_TOKEN", "faux-jeton")
    monkeypatch.setattr(config, manquant, "")

    with pytest.raises(ValueError, match=manquant) as erreur:
        search_clients()
    assert "faux-jeton" not in str(erreur.value)


def test_injected_client_still_needs_the_database_id(notion, monkeypatch):
    monkeypatch.setattr(config, "NOTION_DATABASE_ID", "")
    with pytest.raises(ValueError, match="NOTION_DATABASE_ID"):
        fetch_clients(notion)


def test_default_client_is_closed(notion, monkeypatch):
    fermes = []
    notion.__class__ = type("F", (FakeNotion,), {
        "__enter__": lambda self: self, "__exit__": lambda self, *args: fermes.append(1),
    })
    monkeypatch.setattr(clients, "get_client", lambda: notion)
    assert len(fetch_clients()) == 8 and fermes == [1]


def test_client_uses_the_configured_token(monkeypatch):
    monkeypatch.setattr(config, "NOTION_TOKEN", "faux-jeton")
    monkeypatch.setattr(clients, "Client", lambda auth, logger: f"client {auth}")

    assert get_client() == "client faux-jeton"


def test_http_error_writes_nothing_to_the_console(monkeypatch, capfd):
    """Vrai notion_client, mais transport simulé : une erreur 401 est levée sans avertissement."""
    reponse = {"object": "error", "status": 401, "code": "unauthorized", "message": "secret"}
    vrai_client = httpx.Client
    transport = httpx.MockTransport(lambda requete: httpx.Response(401, json=reponse))
    # `with Client()` recrée un httpx.Client : c'est là qu'il faut brancher le faux transport.
    monkeypatch.setattr(httpx, "Client", lambda: vrai_client(transport=transport))
    monkeypatch.setattr(config, "NOTION_TOKEN", "faux-jeton")
    monkeypatch.setattr(clients, "Client", notion_client.Client)

    with pytest.raises(notion_client.APIResponseError, match="secret"):
        search_clients()
    assert capfd.readouterr() == ("", "")


def test_unprintable_characters_are_never_shown(notion):
    proprietes = notion.lignes[0]["properties"]
    proprietes["Notes"]["rich_text"] = [{"plain_text": "a\x1b[31mb\ud800c\u202e"}]
    proprietes["Colonne\x1b"] = propriete("rich_text", "z")
    texte = search_clients(nom="Boulangeries Delage", client=notion)

    assert "a[31mbc" in texte and "Colonne : z" in texte
    assert all(ligne.isprintable() for ligne in texte.splitlines())


def test_notion_logger_is_silent():
    """Sans gestionnaire ou en remontant à la racine, les avertissements s'afficheraient."""
    journal = clients._JOURNAL_NOTION
    assert journal.propagate is False
    # pytest ajoute ses propres gestionnaires pendant le test
    assert logging.NullHandler in [type(h) for h in journal.handlers]
    assert logging.StreamHandler not in [type(h) for h in journal.handlers]


@pytest.mark.parametrize("nom", ["Garage\u200b Lemaire", "Garage \u200b Lemaire"])
def test_invisible_character_in_a_name_does_not_prevent_the_match(notion, nom):
    notion.lignes[[r["properties"]["Client"]["title"][0]["plain_text"]
                   for r in notion.lignes].index("Garage Lemaire")]["properties"]["Client"] = (
        propriete("title", nom)
    )
    for demande in (nom, "Garage Lemaire"):
        assert "1 client(s)" in search_clients(nom=demande, client=notion)


def test_invisible_character_between_a_letter_and_its_accent(notion):
    notion.lignes[0]["properties"]["Client"] = propriete("title", "e\u200b\u0301t")
    assert "1 client(s)" in search_clients(nom="\u00e9t", client=notion)
