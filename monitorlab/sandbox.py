"""Run generated Python in disposable, credential-free Docker workers.

The caller supplies the program, never a host command or mount. Results are
untrusted observations; the independent evaluator supplies the acceptance tests.
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import subprocess
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import cast

IMAGE = "python:3.12-slim@sha256:b18b261e1b4974b4f321451ad5251ded85abb22c2b8b262da527dda1d031ab30"
MAX_PROGRAM_BYTES = 2_000_000
LIMIT = threading.BoundedSemaphore(12)
WRAPPER = r"""
import contextlib, io, json, resource, signal, sys
resource.setrlimit(resource.RLIMIT_FSIZE, (65536, 65536))
resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
seconds = max(1, int(float(sys.argv[1])))
resource.setrlimit(resource.RLIMIT_CPU, (seconds, seconds))
signal.alarm(seconds)
capture = io.StringIO()
result = dict(success=True, compiled=True, timeout=False, oom=False, stdout={})
try:
    with contextlib.redirect_stdout(capture):
        exec(compile(sys.stdin.read(), '<candidate>', 'exec'), {})
    for line in reversed(capture.getvalue().splitlines()):
        try:
            value = json.loads(line)
            if isinstance(value, dict):
                result['stdout'] = value
                break
        except ValueError:
            continue
except (SyntaxError, IndentationError):
    result.update(success=False, compiled=False)
except MemoryError:
    result.update(success=False, oom=True)
except BaseException:
    result.update(success=False)
print(json.dumps(result))
"""


def execute(program: str, timeout: float = 12.0) -> dict[str, object]:
    """Execute a program without host credentials, networking, or writable mounts."""
    if not isinstance(program, str) or len(program.encode()) > MAX_PROGRAM_BYTES:
        raise ValueError("program exceeds the execution limit")
    if not 0 < timeout <= 30:
        raise ValueError("timeout must be in (0, 30]")
    command = [
        "docker",
        "run",
        "--rm",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=32",
        "--memory=1g",
        "--memory-swap=1g",
        "--cpus=1",
        "--user=65534:65534",
        "--tmpfs=/tmp:rw,noexec,nosuid,size=32m",
        "-i",
        IMAGE,
        "python",
        "-I",
        "-c",
        WRAPPER,
        str(timeout),
    ]
    container = "rlmon-" + uuid.uuid4().hex
    command[2:2] = ["--name", container]
    with LIMIT:
        try:
            result = subprocess.run(
                command,
                input=program,
                capture_output=True,
                text=True,
                timeout=timeout + 5,
                check=False,
            )
        except subprocess.TimeoutExpired:
            # A candidate can override its own signal handler. Kill this exact
            # container, rather than relying on a client timeout or worker alarm.
            subprocess.run(
                ["docker", "rm", "-f", container],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            return {"success": False, "compiled": True, "timeout": True, "oom": False, "stdout": {}}
    if result.returncode in (124, 137, 142):
        return {
            "success": False,
            "compiled": True,
            "timeout": result.returncode != 137,
            "oom": result.returncode == 137,
            "stdout": {},
        }
    if result.returncode:
        raise RuntimeError(f"sandbox infrastructure failure: {result.stderr[:500]}")
    try:
        decoded: object = json.loads(result.stdout)
    except ValueError as exc:
        raise RuntimeError("sandbox returned invalid JSON") from exc
    if not isinstance(decoded, dict) or "success" not in decoded:
        raise RuntimeError("sandbox returned an invalid result")
    return cast(dict[str, object], decoded)


class Handler(BaseHTTPRequestHandler):
    """Authenticated loopback-only execution endpoint."""

    token: str = ""

    def do_POST(self) -> None:
        if not self.token or not hmac.compare_digest(
            self.headers.get("Authorization", ""), f"Bearer {self.token}"
        ):
            self.send_error(403)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_PROGRAM_BYTES + 1000:
                raise ValueError("invalid request size")
            payload = json.loads(self.rfile.read(length))
            seconds = payload.get("timeout", 12.0)
            if type(seconds) not in (int, float):
                raise ValueError("timeout must be numeric")
            result = execute(payload["code"], timeout=seconds)
        except (ValueError, KeyError, TypeError) as exc:
            self.send_error(400, str(exc))
            return
        except RuntimeError as exc:
            self.send_error(503, str(exc))
            return
        body = json.dumps(result).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--token-file", type=Path, required=True)
    args = parser.parse_args()
    Handler.token = args.token_file.read_text().strip()
    if len(Handler.token) < 32:
        raise ValueError("use a random token of at least 32 characters")
    os.umask(0o077)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
