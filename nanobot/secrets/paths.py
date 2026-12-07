"""Filesystem layout for the secret-leases subsystem.

Every secret-leases artefact lives under a ``secrets/`` directory in the
instance data dir (``~/.nanobot``). That directory is *outside* the agent
workspace and is not one of the sandbox bind roots, so the master key and the
encrypted store are never exposed to the bwrap sandbox. The lease-socket
directory is the only secret-leases path that gets bind-mounted, and only when
the bwrap backend is active.
"""

from __future__ import annotations

import os
from pathlib import Path

from nanobot.config.paths import get_data_dir
from nanobot.utils.file_io import ensure_dir

_LEASE_DIR_MODE = 0o700


def get_secrets_dir() -> Path:
    """Return the instance-level secret-leases root (``~/.nanobot/secrets``)."""
    return ensure_dir(get_data_dir() / "secrets")


def get_master_key_path() -> Path:
    """Return the master-key file path.

    ``NANOBOT_SECRET_MASTER_KEY`` may point at an externally managed 0600 key
    file (systemd-creds, OS keyring export, ...). Otherwise the key lives under
    the secret-leases root, outside the workspace and sandbox binds.
    """
    env = os.environ.get("NANOBOT_SECRET_MASTER_KEY")
    if env:
        return Path(env).expanduser()
    return get_secrets_dir() / "master.key"


def get_secrets_store_path() -> Path:
    """Return the encrypted secret store file."""
    return get_secrets_dir() / "secrets.json"


def get_lease_dir() -> Path:
    """Return the per-lease unix-socket directory, created with mode 0700.

    Fails closed: if the directory cannot be made 0700 the error is raised
    (as a :class:`~nanobot.secrets.errors.LeaseError`) so the secret service
    reports itself unavailable instead of serving leases from a directory whose
    permissions cannot be guaranteed.
    """
    from nanobot.secrets.errors import LeaseError

    path = get_secrets_dir() / "leases"
    path.mkdir(parents=True, exist_ok=True)
    try:
        path.chmod(_LEASE_DIR_MODE)
    except OSError as exc:
        raise LeaseError(f"cannot set lease dir {path} to mode 0700: {exc}") from exc
    return path


def get_audit_path() -> Path:
    """Return the secret-leases audit log (never contains values)."""
    return get_secrets_dir() / "audit.jsonl"


def get_preapprovals_path() -> Path:
    """Return the encrypted CLI pre-approval file (no secret values, ever)."""
    return get_secrets_dir() / "preapprovals.json"
