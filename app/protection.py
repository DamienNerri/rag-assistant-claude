"""Protections de l'API avant l'authentification : taille du corps et débit."""

import hashlib
import ipaddress
import math
import threading
import time

from fastapi.responses import JSONResponse

from app import config


class LimiteCorps:
    """Middleware ASGI : lit le corps au plus jusqu'à MAX_BODY_BYTES, sinon répond 413.

    Le corps est lu ici, avant FastAPI : la taille annoncée (Content-Length) peut mentir ou
    manquer (envoi par morceaux).
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        annonce = dict(scope["headers"]).get(b"content-length", b"")
        corps = bytearray()
        # Un Content-Length non numérique est laissé au serveur ; la lecture reste bornée.
        trop_gros = annonce.isdigit() and int(annonce[:20]) > config.MAX_BODY_BYTES
        suite = True
        while suite and not trop_gros:
            message = await receive()
            if message["type"] == "http.disconnect":
                return None
            corps += message.get("body", b"")
            suite = message.get("more_body", False)
            trop_gros = len(corps) > config.MAX_BODY_BYTES
        if trop_gros:
            reponse = JSONResponse(
                {"detail": "Corps de requête trop volumineux"}, 413, {"Connection": "close"}
            )
            return await reponse(scope, receive, send)

        rendu = False

        async def rejouer():
            nonlocal rendu
            if rendu:
                return await receive()
            rendu = True
            return {"type": "http.request", "body": bytes(corps), "more_body": False}

        return await self.app(scope, rejouer, send)


class Debit:
    """Compte les tentatives par clé, sur une fenêtre fixe, en mémoire du processus.

    La fenêtre part de la première tentative : insister pendant un blocage ne le prolonge pas.
    """

    def __init__(self, limite: int, secondes: int, horloge=time.monotonic):
        self.limite, self.secondes, self.horloge = limite, secondes, horloge
        self._verrou = threading.Lock()
        self._compteurs: dict[bytes, tuple[float, int]] = {}
        self._purge = horloge()

    def tenter(self, cle: str) -> tuple[int, bool]:
        """(secondes à attendre, 0 si accepté ; vrai au premier refus de la fenêtre)."""
        # Haché : un login de 60 Ko ne reste pas en mémoire.
        cle = hashlib.sha256(cle.encode("utf-8", "surrogatepass")).digest()
        with self._verrou:
            maintenant = self.horloge()
            if maintenant - self._purge >= self.secondes:
                self._purge = maintenant
                self._compteurs = {
                    c: v for c, v in self._compteurs.items() if maintenant - v[0] < self.secondes
                }
            debut, nombre = self._compteurs.get(cle, (maintenant, 0))
            if maintenant - debut >= self.secondes:
                debut, nombre = maintenant, 0
            nombre += 1
            self._compteurs[cle] = (debut, nombre)
        if nombre <= self.limite:
            return 0, False
        return max(1, math.ceil(debut + self.secondes - maintenant)), nombre == self.limite + 1


def reseau(adresse: str) -> str:
    """Clé de débit d'une adresse : un /64 entier en IPv6, car un client en a des milliards."""
    try:
        ip = ipaddress.ip_address(adresse)
    except ValueError:
        return adresse
    if ip.version == 4:
        return str(ip)
    if ip.ipv4_mapped:
        return str(ip.ipv4_mapped)
    return str(ipaddress.ip_network((int(ip), 64), strict=False))
