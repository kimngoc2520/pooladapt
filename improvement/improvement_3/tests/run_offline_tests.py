"""Run backend tests with outbound socket connections disabled before collection.

Usage: python -B -m improvement.improvement_3.tests.run_offline_tests [pytest args]
No provider/model installation, resource registration or benchmark loading occurs.
"""
from __future__ import annotations

import socket
import sys
import threading


def install_network_guard() -> None:
    """Fail closed on network attempts, including accidental provider transports."""
    original = socket.socket.connect
    original_ex = socket.socket.connect_ex
    original_pair = socket.socketpair
    local_pair = threading.local()

    def socketpair(*args: object, **kwargs: object) -> object:
        # Windows implements asyncio's private wakeup pair with a loopback TCP
        # connection. Permit only this synchronous stdlib operation, per thread.
        local_pair.creating = True
        try:
            return original_pair(*args, **kwargs)
        finally:
            local_pair.creating = False

    def blocked_connect(sock: socket.socket, address: object) -> object:
        if sock.family in (socket.AF_INET, socket.AF_INET6) and not getattr(local_pair, 'creating', False):
            raise RuntimeError('OFFLINE_TEST_NETWORK_DISABLED')
        return original(sock, address)

    def blocked_connect_ex(sock: socket.socket, address: object) -> object:
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            raise RuntimeError('OFFLINE_TEST_NETWORK_DISABLED')
        return original_ex(sock, address)

    def blocked_lookup(*args: object, **kwargs: object) -> object:
        raise RuntimeError('OFFLINE_TEST_NETWORK_DISABLED')

    socket.socket.connect = blocked_connect
    socket.socket.connect_ex = blocked_connect_ex
    socket.create_connection = blocked_lookup
    socket.getaddrinfo = blocked_lookup
    socket.socketpair = socketpair


def main() -> int:
    """Install the guard before importing pytest or collecting application code."""
    install_network_guard()
    import pytest
    return pytest.main(sys.argv[1:] or ['improvement/improvement_3/tests', '-q'])


if __name__ == '__main__':
    raise SystemExit(main())
