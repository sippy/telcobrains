"""Integration test: unlock a lease socket through a bwrap read-only bind.

Exercises the production mount shape built by ``nanobot.execution.sandbox``
(``_bwrap``): the lease directory is the only secret-leases path visible to
the sandbox, bound read-only (exactly what the shell tool does when the bwrap
backend is active). The test proves that (a) a client inside the sandbox can
still connect to the per-lease unix socket, send the key and receive the
*exact* value bytes (byte contract), and (b) the read-only bind blocks any
write into the lease directory.

Skipped clearly (not failed) when Linux/bwrap is unavailable.
"""

from __future__ import annotations

import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from nanobot.secrets.audit import AuditLogger
from nanobot.secrets.leases import LeaseManager

pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("bwrap") is None,
    reason="requires Linux and the bwrap binary",
)

# Stdlib-only client run *inside* the sandbox: connect, send key, read value.
_UNLOCK_PY = (
    "import os, socket, sys\n"
    "s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n"
    "s.settimeout(10)\n"
    "s.connect(os.environ['NB_SOCK'])\n"
    "s.sendall(os.environ['NB_KEY'].encode('ascii') + b'\\n')\n"
    "data = b''\n"
    "while True:\n"
    "    c = s.recv(65536)\n"
    "    if not c:\n"
    "        break\n"
    "    data += c\n"
    "sys.stdout.buffer.write(data)\n"
)


def _bwrap_argv(ws: Path, media: Path, command: str, lease_dir: Path) -> list[str]:
    """Build the same bwrap argv the production sandbox launcher builds."""
    from nanobot.execution.sandbox import _bwrap

    args = _bwrap(
        command, ws, str(ws), media=media,
        ro_binds=[str(lease_dir)], rw_binds=[],
    )
    return [shutil.which("bwrap"), *args]


def _run(argv: list[str], **env: str) -> subprocess.CompletedProcess:
    # bwrap inherits the caller environment (no --clearenv), so the key and
    # socket path are handed to the sandboxed client via env, never argv.
    proc_env = {"PATH": "/usr/bin:/bin", **env}
    return subprocess.run(argv, capture_output=True, timeout=30, env=proc_env)


def test_ro_bind_socket_unlock_delivers_exact_bytes(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    media = tmp_path / "media"
    media.mkdir()

    mgr = LeaseManager(tmp_path / "leases", AuditLogger(tmp_path / "audit.jsonl"))
    value = bytes(range(256))  # arbitrary bytes incl. NUL / non-UTF-8
    sock, key = mgr.create_lease("api", "test", 30, value=value, session_key="s")
    try:
        proc = _run(
            _bwrap_argv(ws, media, f"python3 -c {shlex.quote(_UNLOCK_PY)}", mgr.lease_dir),
            NB_SOCK=str(sock), NB_KEY=key,
        )
    finally:
        mgr.stop()
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    assert proc.stdout == value  # exact byte contract through the ro bind
    assert not sock.exists()  # single use: consumed inside the sandbox
    audit = (tmp_path / "audit.jsonl").read_text()
    assert '"outcome": "success"' in audit


def test_ro_bind_blocks_writes_into_lease_dir(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    media = tmp_path / "media"
    media.mkdir()

    mgr = LeaseManager(tmp_path / "leases", AuditLogger(tmp_path / "audit.jsonl"))
    try:
        lease_dir = str(mgr.lease_dir)
        proc = _run(
            _bwrap_argv(
                ws, media,
                f"touch {shlex.quote(lease_dir)}/probe && echo WROTE",
                mgr.lease_dir,
            ),
        )
    finally:
        mgr.stop()
    assert proc.returncode != 0
    assert b"WROTE" not in proc.stdout
    assert not (mgr.lease_dir / "probe").exists()
