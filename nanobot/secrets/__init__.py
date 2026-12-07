"""Secret leases (v1): scoped, single-use, audited credential access.

The agent names a secret and a purpose; it never needs the plaintext in chat,
files, history or logs. Access is scoped, time-limited, single-use and audited.
"""

from nanobot.secrets.client import fetch
from nanobot.secrets.errors import (
    ApprovalError,
    ClientError,
    IntegrityError,
    LeaseClosedError,
    LeaseError,
    MasterKeyError,
    SecretError,
    UnknownSecretError,
)
from nanobot.secrets.service import (
    LeaseOutcome,
    SecretService,
    get_secret_service,
    reset_secret_service,
)
from nanobot.secrets.store import SecretEntry, SecretPolicy, SecretStore, validate_name

__all__ = [
    "ApprovalError",
    "ClientError",
    "IntegrityError",
    "LeaseClosedError",
    "LeaseError",
    "LeaseOutcome",
    "MasterKeyError",
    "SecretError",
    "SecretEntry",
    "SecretPolicy",
    "SecretService",
    "SecretStore",
    "UnknownSecretError",
    "fetch",
    "get_secret_service",
    "reset_secret_service",
    "validate_name",
]
