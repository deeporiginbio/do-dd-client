"""Check that the mock server does not close an idle connection before a client does."""

import socket

from tests.mock_server.server import MockServer

# A client keeps an idle connection for five seconds and polls at that interval,
# and five seconds is also what the server keeps one by default. A server that
# closes first can do so just as the client sends a request on the connection,
# which the client sees as a server that disconnected without an answer.
_CLIENT_KEEP_ALIVE_SECONDS = 5.0


def _free_port() -> int:
    """Return a port that no process is listening on.

    Returns:
        The port number.
    """
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_the_mock_server_keeps_an_idle_connection_longer_than_a_client_does() -> None:
    """The server's keep-alive time is well above the five seconds a client keeps a connection idle."""
    server = MockServer(port=_free_port())
    server.start()
    try:
        assert (
            server.server.config.timeout_keep_alive >= 10 * _CLIENT_KEEP_ALIVE_SECONDS
        )
    finally:
        server.stop()
