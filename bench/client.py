"""Petit client de l'API locale d'Ollama (httpx, sans passer par un proxy)."""

import json
from urllib.parse import urlparse

import httpx

from app import config

PORT = 11434
DELAI_DECHARGEMENT = 10  # secondes : hors du délai par modèle, donc court
# Sans l'adresse : elle peut contenir un mot de passe.
REFUS = "OLLAMA_HOST refusé (http://localhost:port attendu) : rien ne doit sortir du Mac."
HOTES_LOCAUX = {"localhost", "127.0.0.1", "::1"}


class OllamaError(Exception):
    """Le serveur Ollama ne répond pas, ou n'est pas local."""


def base_locale(url: str) -> str:
    """Adresse complète du serveur (port 11434 par défaut), refusée s'il n'est pas local."""
    try:
        adresse = urlparse(url if "://" in url else f"http://{url}")
        port = adresse.port or PORT
    except ValueError:
        raise OllamaError(REFUS) from None
    suspect = "@" in adresse.netloc or "\\" in url or adresse.scheme != "http"
    if suspect or adresse.hostname not in HOTES_LOCAUX:
        raise OllamaError(REFUS)
    hote = f"[{adresse.hostname}]" if ":" in adresse.hostname else adresse.hostname
    return f"http://{hote}:{port}"


def est_cloud(modele: dict | str) -> bool:
    """Vrai pour un modèle qu'Ollama exécute dans le cloud (étiquette « -cloud »)."""
    if isinstance(modele, str):
        return modele.lower().endswith(("-cloud", ":cloud"))
    return est_cloud(modele.get("name", "")) or bool(
        modele.get("remote_host") or modele.get("remote_model")
    )


class OllamaClient:
    def __init__(self, transport=None):
        self.http = httpx.Client(
            base_url=base_locale(config.OLLAMA_HOST),
            timeout=config.REQUEST_TIMEOUT,
            trust_env=False,  # pas de proxy : les requêtes restent sur le Mac
            transport=transport,
        )

    def _appel(self, methode: str, chemin: str, **kwargs) -> httpx.Response:
        try:
            reponse = self.http.request(methode, chemin, **kwargs)
        except (httpx.ConnectError, httpx.ConnectTimeout):
            raise OllamaError(
                f"Ollama ne répond pas sur {config.OLLAMA_HOST} : lance l'application Ollama "
                "(ou `ollama serve`), puis relance le banc."
            ) from None
        reponse.raise_for_status()
        return reponse

    def version(self) -> str:
        return self._appel("GET", "/api/version").json()["version"]

    def modeles(self) -> dict[str, dict]:
        """Modèles installés : nom complet vers sa fiche, sans ceux du cloud."""
        fiches = self._appel("GET", "/api/tags").json()["models"]
        return {f["name"]: f for f in fiches if not est_cloud(f)}

    def generer(self, tag: str, prompt: str, num_predict: int) -> dict:
        corps = {
            "model": tag,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0, "num_ctx": config.OLLAMA_NUM_CTX, "num_predict": num_predict
            },
        }
        return self._appel("POST", "/api/generate", json=corps).json()

    def decharger(self, tag: str) -> None:
        """Libère la mémoire du modèle (keep_alive 0) : rien à décharger n'est pas une erreur."""
        try:
            self._appel("POST", "/api/generate", json={"model": tag, "keep_alive": 0},
                        timeout=DELAI_DECHARGEMENT)
        except (OllamaError, httpx.HTTPError):
            pass

    def memoire_octets(self, tag: str) -> int | None:
        """Mémoire occupée par un modèle chargé (/api/ps), ou None s'il ne l'est pas."""
        for fiche in self._appel("GET", "/api/ps").json()["models"]:
            if fiche.get("name") == tag or fiche.get("model") == tag:
                return fiche.get("size")
        return None

    def telecharger(self, tag: str, afficher=print) -> None:
        dernier = ""
        with self.http.stream("POST", "/api/pull", json={"model": tag}) as reponse:
            reponse.raise_for_status()
            for ligne in reponse.iter_lines():
                etat = json.loads(ligne) if ligne.strip() else {}
                if "error" in etat:
                    raise RuntimeError(etat["error"])
                if etat.get("status", "") != dernier:
                    dernier = etat.get("status", "")
                    afficher(f"  {dernier}")

    def supprimer(self, tag: str) -> None:
        self._appel("DELETE", "/api/delete", json={"model": tag})
