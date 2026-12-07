"""AEAD encryption for the secret store and master-key handling.

Each stored value is encrypted with AES-GCM under a fresh random nonce, so two
identical values never produce identical ciphertexts. The secret *name* is
bound as associated data (AAD), so a ciphertext cannot be swapped between two
entries even though it is stored in a shared JSON file.

The master key is a 0600 file owned by the invoking user. Its mode and
ownership are verified on every load; a key that is group/world readable or
owned by another user is refused.
"""

from __future__ import annotations

import os
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from nanobot.secrets.errors import IntegrityError, MasterKeyError

_KEY_LEN = 32
_NONCE_LEN = 12
_KEY_FILE_MODE = 0o600

# File-ownership integrity is a POSIX boundary, decided once here: uid checks
# are only meaningful where the OS reports uids. On platforms without uids the
# ownership check is skipped by design (the mode check still applies) instead
# of being re-probed per file.
_POSIX = os.name == "posix"


def current_uid() -> int | None:
    """This process's uid when uid integrity applies (POSIX), else ``None``."""
    return os.getuid() if _POSIX else None


def generate_master_key() -> bytes:
    """Return 256 random bits for use as an AES-GCM master key."""
    return os.urandom(_KEY_LEN)


def _check_key_file(path: Path, stat: os.stat_result) -> None:
    mode = stat.st_mode & 0o7777
    if mode != _KEY_FILE_MODE:
        raise MasterKeyError(
            f"master key file has mode {oct(mode)}; expected 0600: {path}"
        )
    uid = current_uid()
    if uid is not None and stat.st_uid != uid:
        raise MasterKeyError(
            f"master key file is owned by uid {stat.st_uid}, not the current user: {path}"
        )


def load_master_key(path: Path) -> bytes:
    """Load and validate the master key from *path*.

    Raises :class:`MasterKeyError` if the file is missing, has the wrong
    mode/owner, or is not exactly 32 bytes.
    """
    try:
        stat = path.stat()
    except FileNotFoundError as exc:
        raise MasterKeyError(f"master key file not found: {path}") from exc
    except OSError as exc:
        raise MasterKeyError(f"cannot stat master key file {path}: {exc}") from exc
    _check_key_file(path, stat)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise MasterKeyError(f"cannot read master key file {path}: {exc}") from exc
    if len(data) != _KEY_LEN:
        raise MasterKeyError(
            f"master key file is {len(data)} bytes; expected {_KEY_LEN}: {path}"
        )
    return data


def create_master_key_file(path: Path) -> bytes:
    """Generate a fresh 0600 master key at *path* and return it.

    Refuses to overwrite an existing file so a live key is never clobbered.
    """
    if path.exists():
        raise MasterKeyError(f"master key file already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    key = generate_master_key()
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, _KEY_FILE_MODE)
    try:
        os.write(fd, key)
    finally:
        os.close(fd)
    # Re-apply the mode in case a permissive umask affected O_CREAT.
    os.chmod(path, _KEY_FILE_MODE)
    return key


def encrypt_value(key: bytes, name: str, plaintext: bytes) -> bytes:
    """Encrypt *plaintext* for *name*; returns ``nonce || ciphertext || tag``."""
    if len(key) != _KEY_LEN:
        raise MasterKeyError(f"master key must be {_KEY_LEN} bytes, got {len(key)}")
    nonce = os.urandom(_NONCE_LEN)
    return nonce + AESGCM(key).encrypt(nonce, plaintext, name.encode("utf-8"))


def decrypt_value(key: bytes, name: str, blob: bytes) -> bytes:
    """Decrypt *blob* for *name*.

    Raises :class:`IntegrityError` if the ciphertext does not authenticate
    under the given name (wrong AAD) or key, or if it was tampered with.
    """
    if len(key) != _KEY_LEN:
        raise MasterKeyError(f"master key must be {_KEY_LEN} bytes, got {len(key)}")
    if len(blob) <= _NONCE_LEN:
        raise IntegrityError("ciphertext blob is too short")
    nonce, ciphertext = blob[:_NONCE_LEN], blob[_NONCE_LEN:]
    try:
        return AESGCM(key).decrypt(nonce, ciphertext, name.encode("utf-8"))
    except InvalidTag as exc:
        raise IntegrityError("ciphertext failed to authenticate (wrong name or key)") from exc
