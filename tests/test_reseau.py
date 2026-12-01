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


def _sendto():
    with socket.socket(type=socket.SOCK_DGRAM) as s:
        s.sendto(b"", ("127.0.0.1", 9))


def _sendmsg():
    with socket.socket(type=socket.SOCK_DGRAM) as s:
        s.sendmsg([b""], [], 0, ("127.0.0.1", 9))


APPELS = {
    "connect": _connect,
    "connect_ex": _connect_ex,
    "create_connection": lambda: socket.create_connection(("127.0.0.1", 9)),
    "sendto": _sendto,
    "sendmsg": _sendmsg,
    "getaddrinfo": lambda: socket.getaddrinfo("localhost", 9),
    "gethostbyname": lambda: socket.gethostbyname("localhost"),
    "gethostbyname_ex": lambda: socket.gethostbyname_ex("localhost"),
    "gethostbyaddr": lambda: socket.gethostbyaddr("127.0.0.1"),
    "getnameinfo": lambda: socket.getnameinfo(("127.0.0.1", 9), 0),
}


@pytest.mark.parametrize("appel", APPELS.values(), ids=APPELS)
@pytest.mark.parametrize("fil", [False, True], ids=["direct", "thread"])
def test_aucun_test_ne_joint_le_reseau(appel, fil):
    with pytest.raises(AssertionError, match="jamais au réseau"):
        if fil:
            with ThreadPoolExecutor(1) as executeur:
                executeur.submit(appel).result()
        else:
            appel()
