"""The ``nanobot secret`` CLI: add, list, and remove encrypted secrets.

Values are read from stdin (piped) or a hidden prompt -- never from argv -- so
they never appear in shell history or process listings. The encrypted store and
the 0600 master key live outside the agent workspace.

Pre-approvals (``approve`` / ``unapprove`` / ``approvals``) persist, encrypted
under the same master key, grants that the running service honors without an
interactive ``/secret approve`` round-trip. They are scoped to one secret name
and one session key; ``/secret revoke`` from the WebUI removes them as well.
"""

# pyright: reportConstantRedefinition=false, reportMissingTypeStubs=false

from __future__ import annotations

import sys
import time
from pathlib import Path

import typer  # noqa: E402
from rich.console import Console  # noqa: E402
from rich.table import Table  # noqa: E402

console = Console()
secret_app = typer.Typer(help="Manage secrets for the agent's lease system.", no_args_is_help=False)


def _ensure_config(config: str | None) -> None:
    from nanobot.config.loader import set_config_path

    if config:
        path = Path(config).expanduser().resolve()
        if not path.exists():
            console.print(f"[red]Error: config file not found: {path}[/red]")
            raise typer.Exit(1)
        set_config_path(path)


def _read_value() -> str:
    """Read a secret value from stdin, or a hidden prompt when interactive."""
    if sys.stdin.isatty():
        import getpass

        return getpass.getpass("Secret value (hidden): ")
    return sys.stdin.read().rstrip("\n")


def _open_store(key: "bytes | None" = None, config: str | None = None, key_path_only: bool = False):
    from nanobot.secrets import crypto, paths
    from nanobot.secrets.errors import MasterKeyError
    from nanobot.secrets.store import SecretStore

    _ensure_config(config)
    store_path = paths.get_secrets_store_path()
    key_path = paths.get_master_key_path()
    if key is not None:
        return SecretStore(store_path, key=key)
    if key_path_only:
        return SecretStore(store_path, key_path=key_path)
    try:
        loaded = crypto.load_master_key(key_path)
        return SecretStore(store_path, key=loaded)
    except MasterKeyError:
        fresh = crypto.create_master_key_file(key_path)
        console.print(f"[dim]Created master key at {key_path} (mode 0600)[/dim]")
        return SecretStore(store_path, key=fresh)


@secret_app.command("add")
def secret_add(
    name: str = typer.Argument(..., help="Secret name ([A-Za-z0-9._-], no path separators)."),
    approval: bool = typer.Option(False, "--approval", help="Require user approval for each use."),
    max_ttl: int = typer.Option(300, "--max-ttl", "-t", help="Maximum lease TTL in seconds."),
    sessions: str = typer.Option("", "--sessions", help="Comma-separated allowed session keys (default: any)."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace an existing secret of the same name."),
    config: str | None = typer.Option(None, "--config", "-c", help="Path to config file."),
):
    """Add a secret. The value is read from stdin (or a hidden prompt), never argv."""
    from nanobot.secrets.store import SecretPolicy, validate_name

    try:
        validate_name(name)
    except ValueError as exc:
        console.print(f"[red]Invalid name:[/red] {exc}")
        raise typer.Exit(1)
    if max_ttl <= 0:
        console.print("[red]--max-ttl must be positive.[/red]")
        raise typer.Exit(1)

    value = _read_value()
    if not value:
        console.print("[red]No value provided (pipe it on stdin or answer the prompt).[/red]")
        raise typer.Exit(1)

    store = _open_store(config=config)
    if store.has(name) and not overwrite:
        console.print(f"[red]Secret {name!r} already exists; use --overwrite to replace.[/red]")
        raise typer.Exit(1)

    allowed = [s for s in sessions.split(",") if s] if sessions else None
    policy = SecretPolicy(
        max_ttl=max_ttl,
        approval_required=approval,
        allowed_sessions=tuple(allowed) if allowed else None,
    )
    store.add(name, value.encode("utf-8"), policy)
    flag = "approval-required" if approval else "auto"
    console.print(f"[green]Added secret[/green] [cyan]{name}[/cyan] (max_ttl {max_ttl}s, {flag}).")


@secret_app.command("list")
def secret_list(
    config: str | None = typer.Option(None, "--config", "-c", help="Path to config file."),
):
    """List configured secrets (names and policy only -- never values)."""
    from nanobot.secrets import paths
    from nanobot.secrets.errors import MasterKeyError

    _ensure_config(config)
    key_path = paths.get_master_key_path()
    if not key_path.exists():
        console.print("No secrets configured (no master key yet).")
        return
    store = _open_store(config=config, key_path_only=True)
    try:
        entries = store.list()
    except MasterKeyError as exc:
        console.print(f"[red]Cannot read secret store:[/red] {exc}")
        raise typer.Exit(1)
    if not entries:
        console.print("No secrets configured.")
        return
    table = Table(title="Secrets")
    table.add_column("Name", style="cyan")
    table.add_column("Max TTL (s)")
    table.add_column("Approval")
    table.add_column("Sessions")
    for entry in entries:
        table.add_row(
            entry.name,
            str(entry.policy.max_ttl),
            "required" if entry.policy.approval_required else "auto",
            ",".join(entry.policy.allowed_sessions) if entry.policy.allowed_sessions else "any",
        )
    console.print(table)


@secret_app.command("remove")
def secret_remove(
    name: str = typer.Argument(..., help="Secret name to remove."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Do not prompt for confirmation."),
    config: str | None = typer.Option(None, "--config", "-c", help="Path to config file."),
):
    """Remove a secret (its value is destroyed; the key file is kept)."""
    from nanobot.secrets.store import validate_name

    try:
        validate_name(name)
    except ValueError as exc:
        console.print(f"[red]Invalid name:[/red] {exc}")
        raise typer.Exit(1)

    store = _open_store(config=config)
    if not store.has(name):
        console.print(f"[red]No such secret:[/red] {name}")
        raise typer.Exit(1)
    if not yes:
        answer = typer.confirm(f"Remove secret {name!r} permanently?")
        if not answer:
            console.print("Aborted.")
            return
    store.remove(name)
    console.print(f"[green]Removed secret[/green] [cyan]{name}[/cyan].")


@secret_app.command("key")
def secret_key(
    config: str | None = typer.Option(None, "--config", "-c", help="Path to config file."),
):
    """Show the master-key path (never its contents)."""
    from nanobot.secrets import paths

    _ensure_config(config)
    key_path = paths.get_master_key_path()
    state = "exists" if key_path.exists() else "not created yet"
    console.print(f"Master key: {key_path} ({state}, mode 0600)")


def _preapproval_store(config: str | None):
    """Open the encrypted pre-approval store (same master key as the secrets)."""
    from nanobot.secrets import paths
    from nanobot.secrets.preapprovals import PreapprovalStore

    _ensure_config(config)
    return PreapprovalStore(paths.get_preapprovals_path(), key_path=paths.get_master_key_path())


@secret_app.command("approve")
def secret_approve(
    name: str = typer.Argument(..., help="Secret name to pre-approve."),
    session: str = typer.Option(..., "--session", "-s", help="Session key to pre-approve (e.g. websocket:<chat_id>)."),
    ttl: int = typer.Option(None, "--ttl", "-t", help="Grant lifetime in seconds (default: until revoked). Must not exceed the secret's max TTL."),
    config: str | None = typer.Option(None, "--config", "-c", help="Path to config file."),
):
    """Pre-approve a secret for one session (persisted; honored by the running service)."""
    from nanobot.secrets.errors import MasterKeyError, SecretError, UnknownSecretError
    from nanobot.secrets.store import SecretStore, validate_name

    try:
        validate_name(name)
    except ValueError as exc:
        console.print(f"[red]Invalid name:[/red] {exc}")
        raise typer.Exit(1)
    if ttl is not None and ttl <= 0:
        console.print("[red]--ttl must be positive.[/red]")
        raise typer.Exit(1)
    if not session.strip():
        console.print("[red]--session must not be empty.[/red]")
        raise typer.Exit(1)

    from nanobot.secrets import paths

    _ensure_config(config)
    store_path = paths.get_secrets_store_path()
    key_path = paths.get_master_key_path()
    store = SecretStore(store_path, key_path=key_path)
    try:
        policy = store.get_policy(name)
    except UnknownSecretError:
        console.print(f"[red]No such secret:[/red] {name}")
        raise typer.Exit(1)
    except MasterKeyError as exc:
        console.print(f"[red]Cannot read secret store:[/red] {exc}")
        raise typer.Exit(1)

    # Policy checks, same rules the running service applies at lease time.
    if not policy.allows_session(session):
        console.print(
            f"[red]Policy check failed:[/red] {name!r} is not allowed for session "
            f"{session!r} (allowed_sessions: {', '.join(policy.allowed_sessions) if policy.allowed_sessions else 'any'})."
        )
        raise typer.Exit(1)
    if ttl is not None and ttl > policy.max_ttl:
        console.print(
            f"[red]Policy check failed:[/red] --ttl {ttl}s exceeds the secret's max TTL ({policy.max_ttl}s)."
        )
        raise typer.Exit(1)

    try:
        item = _preapproval_store(config).add(
            name, session, scope="ttl" if ttl is not None else "session", ttl=ttl,
        )
    except (MasterKeyError, SecretError) as exc:
        console.print(f"[red]Pre-approval failed:[/red] {exc}")
        raise typer.Exit(1)
    scope_text = f"for {ttl}s" if item.scope == "ttl" else "until revoked"
    console.print(
        f"[green]Pre-approved[/green] [cyan]{name}[/cyan] for session [cyan]{session}[/cyan] "
        f"({scope_text}; visible to the running service)."
    )


@secret_app.command("unapprove")
def secret_unapprove(
    name: str = typer.Argument(..., help="Secret name to remove the pre-approval for."),
    session: str = typer.Option(None, "--session", "-s", help="Limit removal to one session key (default: all sessions)."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Do not prompt for confirmation."),
    config: str | None = typer.Option(None, "--config", "-c", help="Path to config file."),
):
    """Remove pre-approval(s) for a secret (also removed by `/secret revoke`)."""
    from nanobot.secrets.errors import MasterKeyError, SecretError
    from nanobot.secrets.store import validate_name

    try:
        validate_name(name)
    except ValueError as exc:
        console.print(f"[red]Invalid name:[/red] {exc}")
        raise typer.Exit(1)

    try:
        existing = [item for item in _preapproval_store(config).list() if item.name == name and (session is None or item.session_key == session)]
    except (MasterKeyError, SecretError) as exc:
        console.print(f"[red]Un-approval failed:[/red] {exc}")
        raise typer.Exit(1)
    if not existing:
        console.print(f"[red]No pre-approval found for {name!r}[/red]" + (f" (session {session!r})" if session else ""))
        raise typer.Exit(1)
    if not yes:
        answer = typer.confirm(f"Remove {len(existing)} pre-approval(s) for {name!r}?" + (f" (session {session!r})" if session else ""))
        if not answer:
            console.print("Aborted.")
            return
    try:
        _preapproval_store(config).remove(name, session)
    except (MasterKeyError, SecretError) as exc:
        console.print(f"[red]Un-approval failed:[/red] {exc}")
        raise typer.Exit(1)
    console.print(f"[green]Removed {len(existing)} pre-approval(s)[/green] for [cyan]{name}[/cyan].")


@secret_app.command("approvals")
def secret_approvals(
    config: str | None = typer.Option(None, "--config", "-c", help="Path to config file."),
):
    """List pre-approvals (secret, session, scope, expiry -- never values)."""
    from nanobot.secrets.errors import IntegrityError, MasterKeyError, SecretError

    try:
        items = _preapproval_store(config).load()
    except (MasterKeyError, IntegrityError, SecretError) as exc:
        console.print(f"[red]Cannot read pre-approvals:[/red] {exc}")
        raise typer.Exit(1)
    if not items:
        console.print("No pre-approvals.")
        return
    table = Table(title="Pre-approvals")
    table.add_column("Secret", style="cyan")
    table.add_column("Session")
    table.add_column("Scope")
    table.add_column("Expires")
    for item in items:
        expires = "-" if item.expires_at is None else time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(item.expires_at))
        table.add_row(item.name, item.session_key, item.scope, expires)
    console.print(table)
