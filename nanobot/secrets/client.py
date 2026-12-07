"""``nbsecret`` -- the client side of a secret lease.

Works from plain shell and from Python without special libraries. The key is
never taken from argv: by default it is read from stdin, or (discouraged) from
the short-lived ``NBSECRET_KEY`` environment variable when ``--from-env`` is
given.

Shell::

    printf '%s\\n' "$KEY" | nbsecret get "$SOCK" > value

Python::

    from nanobot.secrets import fetch
    value = fetch("/path/to/lease.sock", key)
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
from pathlib import Path

from nanobot.secrets.errors import ClientError

_MAX_VALUE_BYTES = 1 << 20
_CONNECT_TIMEOUT_S = 10.0


def fetch(sock: "str | Path", key: "str | bytes") -> bytes:
    """Unlock a lease: connect, send the key, and read the secret back once.

    Raises :class:`ClientError` on connect/read failure, a closed lease, or an
    over-large value.
    """
    key_token = (key if isinstance(key, str) else key.decode("ascii")).strip()
    if not key_token:
        raise ClientError("key must not be empty")
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        client.settimeout(_CONNECT_TIMEOUT_S)
        try:
            client.connect(str(Path(sock).expanduser()))
        except (FileNotFoundError, ConnectionRefusedError) as exc:
            raise ClientError(f"cannot connect to lease socket {sock!r}: {exc}") from exc
        except OSError as exc:
            raise ClientError(f"cannot connect to lease socket {sock!r}: {exc}") from exc
        client.sendall(key_token.encode("ascii") + b"\n")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = client.recv(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > _MAX_VALUE_BYTES:
                raise ClientError("secret value too large to deliver")
            chunks.append(chunk)
        value = b"".join(chunks)
        if not value:
            # The server closed without sending anything: the unlock was
            # rejected (bad key / peer uid / already consumed / expired).
            raise ClientError(f"unlock failed for lease socket {sock!r}")
        return value
    except (socket.timeout, TimeoutError) as exc:
        raise ClientError(f"lease socket {sock!r} timed out") from exc
    except OSError as exc:
        raise ClientError(f"lease socket {sock!r} error: {exc}") from exc
    finally:
        client.close()


def _read_key() -> str:
    data = sys.stdin.read()
    if data and not data.endswith("\n"):
        data += "\n"
    return data.rstrip("\n").strip()


def main(argv: "list[str] | None" = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nbsecret",
        description="Unlock a nanobot secret lease. The key is read from stdin "
        "(or $NBSECRET_KEY with --from-env), never from argv.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    get_p = sub.add_parser("get", help="read the key from stdin and print the secret")
    get_p.add_argument("socket", help="path to the lease unix socket")
    get_p.add_argument(
        "--from-env", action="store_true",
        help="read the key from $NBSECRET_KEY instead of stdin",
    )

    # Standalone entrypoint boundary: lease sockets are AF_UNIX, which is a
    # POSIX feature. Fail clearly on other platforms instead of relying on a
    # per-call capability probe deeper in fetch().
    if os.name != "posix":
        print(
            "nbsecret: lease sockets require a POSIX host (AF_UNIX); "
            f"this platform ({os.name}) is not supported",
            file=sys.stderr,
        )
        return 3
    args = parser.parse_args(argv)
    if args.command != "get":
        parser.error("only 'get' is supported")
    try:
        if args.from_env:
            key = os.environ.get("NBSECRET_KEY", "").strip()
        else:
            key = _read_key()
        if not key:
            print("nbsecret: no key provided (pass it on stdin or set NBSECRET_KEY)", file=sys.stderr)
            return 2
        value = fetch(args.socket, key)
    except ClientError as exc:
        print(f"nbsecret: {exc}", file=sys.stderr)
        return 1
    sys.stdout.buffer.write(value)
    if value and not value.endswith(b"\n"):
        sys.stdout.buffer.write(b"\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
