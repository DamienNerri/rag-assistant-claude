"""Le verrou réseau de conftest.py : sans lui, un test pourrait joindre un vrai service."""

import socket
from concurrent.futures import ThreadPoolExecutor

import pytest


def _connect():
    with socket.socket() as s:
        s.connect(("127.0.0.1", 9))  # port fermé, si le verrou disparaît


def _connect_ex():
    with socket.socket() as s:
        s.connect_ex(("127.0.0.1", 9))


@pytest.mark.parametrize("appel", [
    _connect, _connect_ex, lambda: socket.getaddrinfo("localhost", 9),
    lambda: socket.create_connection(("127.0.0.1", 9)),
], ids=["connect", "connect_ex", "getaddrinfo", "create_connection"])
@pytest.mark.parametrize("fil", [False, True], ids=["direct", "thread"])
def test_aucun_test_ne_joint_le_reseau(appel, fil):
    with pytest.raises(AssertionError, match="jamais au réseau"):
        if fil:
            with ThreadPoolExecutor(1) as executeur:
                executeur.submit(appel).result()
        else:
            appel()
