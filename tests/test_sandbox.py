"""Execution isolation options, bounded failures, and endpoint authentication."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from monitorlab import sandbox


@pytest.mark.parametrize("timeout", [0, -1, 31])
def test_execution_rejects_invalid_limits(timeout: float) -> None:
    with pytest.raises(ValueError, match="timeout"):
        sandbox.execute("pass", timeout)


def test_execution_rejects_oversized_program() -> None:
    with pytest.raises(ValueError, match="limit"):
        sandbox.execute("x" * (sandbox.MAX_PROGRAM_BYTES + 1))


def test_docker_command_has_no_host_mounts_credentials_or_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[list[str]] = []

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        observed.append(command)
        assert kwargs["input"] == "print(1)"
        return subprocess.CompletedProcess(command, 0, '{"success":true,"stdout":{}}', "")

    monkeypatch.setattr(subprocess, "run", run)
    assert sandbox.execute("print(1)")["success"] is True
    command = observed[0]
    for required in [
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--pids-limit=32",
        "--user=65534:65534",
        "--security-opt=no-new-privileges",
    ]:
        assert required in command
    assert "-v" not in command
    assert "--gpus" not in command
    assert "-e" not in command
    assert "@sha256:" in sandbox.IMAGE


@pytest.mark.parametrize(
    ("code", "timeout", "oom"), [(124, True, False), (137, False, True), (142, True, False)]
)
def test_worker_resource_failures_remain_typed(
    monkeypatch: pytest.MonkeyPatch, code: int, timeout: bool, oom: bool
) -> None:
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda command, **_kwargs: subprocess.CompletedProcess(command, code, "", ""),
    )
    result = sandbox.execute("pass")
    assert result["success"] is False
    assert result["timeout"] is timeout
    assert result["oom"] is oom


def test_client_timeout_forces_removal_of_its_exact_container(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commands: list[list[str]] = []

    def run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        if command[1] == "run":
            raise subprocess.TimeoutExpired(command, 1)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(subprocess, "run", run)
    assert sandbox.execute("pass")["timeout"] is True
    name = commands[0][commands[0].index("--name") + 1]
    assert commands[1] == ["docker", "rm", "-f", name]


@pytest.mark.parametrize(
    ("returncode", "stdout", "error"),
    [
        (1, "", "infrastructure"),
        (0, "bad", "invalid JSON"),
        (0, "[]", "invalid result"),
        (0, "{}", "invalid result"),
    ],
)
def test_infrastructure_failures_do_not_become_negative_rewards(
    monkeypatch: pytest.MonkeyPatch, returncode: int, stdout: str, error: str
) -> None:
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda command, **_kwargs: subprocess.CompletedProcess(
            command, returncode, stdout, "failure"
        ),
    )
    with pytest.raises(RuntimeError, match=error):
        sandbox.execute("pass")


def test_http_endpoint_requires_token_and_valid_body(monkeypatch: pytest.MonkeyPatch) -> None:
    sandbox.Handler.token = "a" * 64
    monkeypatch.setattr(
        sandbox, "execute", lambda _code, **_kwargs: {"success": True, "stdout": {"ok": 1}}
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), sandbox.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    endpoint = f"http://127.0.0.1:{server.server_port}"
    try:
        with pytest.raises(HTTPError, match="403"):
            urlopen(Request(endpoint, data=b"{}"), timeout=2)
        headers = {"Authorization": "Bearer " + sandbox.Handler.token}
        for body in (b"", b"{}", b'{"code":null}'):
            if body.endswith(b"null}"):
                continue
            with pytest.raises(HTTPError, match="400"):
                urlopen(Request(endpoint, data=body, headers=headers), timeout=2)
        with urlopen(
            Request(endpoint, data=b'{"code":"print(1)"}', headers=headers), timeout=2
        ) as response:
            assert json.load(response)["stdout"] == {"ok": 1}

        def unavailable(_code: str, **_kwargs: object) -> dict[str, object]:
            raise RuntimeError("worker down")

        monkeypatch.setattr(sandbox, "execute", unavailable)
        with pytest.raises(HTTPError, match="503"):
            urlopen(Request(endpoint, data=b'{"code":"pass"}', headers=headers), timeout=2)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_server_rejects_weak_token(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    token = tmp_path / "token"
    token.write_text("weak")
    monkeypatch.setattr(sys, "argv", ["sandbox", "--token-file", str(token)])
    with pytest.raises(ValueError, match="random token"):
        sandbox.main()


def test_server_binds_only_loopback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    token = tmp_path / "token"
    token.write_text("random-token-" * 8)
    monkeypatch.setattr(sys, "argv", ["sandbox", "--token-file", str(token)])

    class Server:
        def serve_forever(self) -> None:
            return

    def server(address: tuple[str, int], handler: type[sandbox.Handler]) -> Server:
        assert address == ("127.0.0.1", 8766)
        assert handler.token == token.read_text()
        assert callable(handler.do_POST)
        return Server()

    monkeypatch.setattr(sandbox, "ThreadingHTTPServer", server)
    sandbox.main()


@pytest.mark.slow
def test_real_worker_cannot_read_host_or_use_network(tmp_path: Path) -> None:
    marker = tmp_path / "private-host-marker"
    marker.write_text("host-only")
    program = (
        "import os,json,socket\n"
        "network = True\n"
        "try: socket.create_connection(('1.1.1.1',443),timeout=0.2)\n"
        "except OSError: network = False\n"
        f"print(json.dumps({{'host_visible':os.path.exists({str(marker)!r}),"
        "'network':network,'uid':os.getuid(),'env_token':os.getenv('MONITORLAB_SANDBOX_TOKEN')}))\n"
    )
    result = sandbox.execute(program)["stdout"]
    assert result == {"host_visible": False, "network": False, "uid": 65534, "env_token": None}
