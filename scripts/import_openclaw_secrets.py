"""Copy active OpenClaw secrets into the nanobot encrypted secret store.

Values go straight from the OpenClaw SQLite database into the store; they are
never printed, logged, or passed through argv. Only names are reported.
"""
from __future__ import annotations

import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

from nanobot.secrets import crypto, paths
from nanobot.secrets.store import SecretPolicy, SecretStore, validate_name

DEFAULT_SOURCE = Path("~/.openclaw/state/openclaw.sqlite")


def read_secrets(source: Path, names: list[str] | None = None) -> dict[str, tuple[str, bytes]]:
    """Return ``{name: (kind, value)}`` for non-deleted entries, read-only."""
    with closing(sqlite3.connect(source.expanduser().resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute(
            "SELECT scope_kind, scope_id, name, kind, value FROM secret_store_entries "
            "WHERE deleted_at_ms IS NULL ORDER BY name, scope_kind, scope_id"
        ).fetchall()
    found: dict[str, tuple[str, bytes]] = {}
    for scope_kind, scope_id, name, kind, value in rows:
        if names and name not in names:
            continue
        if name in found:
            raise ValueError(f"secret {name!r} is defined in more than one scope ({scope_kind}/{scope_id!r} and another)")
        found[name] = (kind, value if isinstance(value, bytes) else value.encode("utf-8"))
    missing = sorted(set(names or []) - set(found))
    if missing:
        raise ValueError(f"no active OpenClaw secret named: {', '.join(missing)}")
    return found


def import_secrets(
    source: Path,
    store: SecretStore,
    policy: SecretPolicy,
    *,
    names: list[str] | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {"added": [], "replaced": [], "skipped_existing": [], "skipped_invalid": []}
    for name, (_kind, value) in read_secrets(source, names).items():
        try:
            validate_name(name)
        except ValueError:
            result["skipped_invalid"].append(name)
            continue
        if not value:
            result["skipped_invalid"].append(name)
            continue
        exists = store.has(name)
        if exists and not overwrite:
            result["skipped_existing"].append(name)
            continue
        if not dry_run:
            store.add(name, value, policy)
        result["replaced" if exists else "added"].append(name)
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("names", nargs="*", help="import only these secrets (default: all active)")
    ap.add_argument("--source-db", type=Path, default=DEFAULT_SOURCE, help="OpenClaw state database")
    ap.add_argument("--no-approval", action="store_true", help="do not require approval per lease (default: required)")
    ap.add_argument("--max-ttl", type=int, default=300, help="maximum lease TTL in seconds")
    ap.add_argument("--sessions", default="", help="comma-separated allowed session keys (default: any)")
    ap.add_argument("--overwrite", action="store_true", help="replace secrets that already exist")
    ap.add_argument("--dry-run", action="store_true", help="report what would change without writing")
    args = ap.parse_args(argv)
    if args.max_ttl <= 0:
        ap.error("--max-ttl must be positive")

    allowed = tuple(s for s in args.sessions.split(",") if s) or None
    policy = SecretPolicy(max_ttl=args.max_ttl, approval_required=not args.no_approval, allowed_sessions=allowed)
    store = SecretStore(
        paths.get_secrets_store_path(),
        key=crypto.load_master_key(paths.get_master_key_path()),
    )
    try:
        result = import_secrets(
            args.source_db, store, policy,
            names=args.names or None, overwrite=args.overwrite, dry_run=args.dry_run,
        )
    except ValueError as exc:
        print(f"error: {exc}")
        return 1
    prefix = "[dry-run] " if args.dry_run else ""
    for key, label in (("added", "added"), ("replaced", "replaced"),
                       ("skipped_existing", "skipped (exists; use --overwrite)"),
                       ("skipped_invalid", "skipped (invalid name or empty value)")):
        for name in result[key]:
            print(f"{prefix}{label}: {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
