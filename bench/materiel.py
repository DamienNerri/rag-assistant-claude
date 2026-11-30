"""Matériel du Mac et filtre des modèles trop gros pour sa mémoire."""

import platform
import subprocess
from dataclasses import asdict, dataclass

GO = 10**9
# Règle du filtre : sur Apple Silicon, le GPU adresse par défaut environ les 2/3 de la
# mémoire unifiée, et le modèle d'embeddings en occupe jusqu'à 1,5 Go. Un modèle est
# retenu si : taille sur disque <= 2/3 × mémoire - 1,5 Go.
PART_GPU = 2 / 3
RESERVE_GO = 1.5


@dataclass(frozen=True)
class Materiel:
    puce: str
    memoire_octets: int
    macos: str
    ollama: str

    @property
    def memoire_go(self) -> int:
        """Mémoire telle qu'Apple l'annonce (16 Go = 16 Gio)."""
        return round(self.memoire_octets / 2**30)

    def dict(self) -> dict:
        return {**asdict(self), "memoire_go": self.memoire_go}


def _sysctl(cle: str) -> str:
    return subprocess.run(
        ["sysctl", "-n", cle], capture_output=True, text=True, check=True, timeout=10
    ).stdout.strip()


def lire_materiel(version_ollama: str, sysctl=_sysctl) -> Materiel:
    return Materiel(
        puce=sysctl("machdep.cpu.brand_string"),
        memoire_octets=int(sysctl("hw.memsize")),
        macos=platform.mac_ver()[0],
        ollama=version_ollama,
    )


def limite_go(memoire_octets: int) -> float:
    """Taille maximale d'un modèle (Go) : la règle décrite en tête de fichier."""
    return memoire_octets / GO * PART_GPU - RESERVE_GO


def raison_trop_gros(taille_go: float, memoire_octets: int) -> str | None:
    """Raison d'écarter un modèle de cette taille, ou None s'il tient en mémoire."""
    limite = limite_go(memoire_octets)
    if taille_go <= limite:
        return None
    return f"trop gros : {taille_go:.1f} Go, limite {limite:.1f} Go (2/3 de la mémoire - 1,5 Go)"
