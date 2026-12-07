"""Explicit exceptions for the secret-leases subsystem.

These are narrow, named errors so callers can react to a specific failure
instead of a broad ``except Exception``.
"""

from __future__ import annotations


class SecretError(Exception):
    """Base class for all secret-leases failures."""


class MasterKeyError(SecretError):
    """The master key is missing, unreadable, or has a disallowed mode/owner."""


class IntegrityError(SecretError):
    """An AEAD authentication check failed (wrong name/AAD, tampered blob)."""


class UnknownSecretError(SecretError):
    """The requested secret name is not present in the store."""


class LeaseError(SecretError):
    """A lease could not be created, served, or was burned/expired."""


class LeaseClosedError(LeaseError):
    """The lease is no longer available (consumed, expired, or revoked)."""


class ApprovalError(SecretError):
    """An approval request id was unknown, expired, or the grant is not usable."""


class PreapprovalBusyError(SecretError):
    """Another process holds the pre-approval file lease; the write was refused, not raced."""


class ClientError(SecretError):
    """The nbsecret client could not connect, unlock, or read the secret."""


class PeerCredError(SecretError):
    """The SO_PEERCRED peer-credential lookup itself failed.

    Distinct from a peer-uid *mismatch*: the credential could not be read at
    all, so the connection is rejected and counted under its own audit reason
    (no fallback identity is ever substituted).
    """
