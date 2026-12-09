"""
Keeps a file's name inside its encrypted data, so the encrypted file itself can carry a random name (CS-27).

An encrypted file normally gives itself away by its name ('tax_return_2025.pdf.enc'). With these helpers the name is
packed in front of the file's bytes *before* encryption, the encrypted file is saved under a random name, and on
decryption the real name comes back out of the decrypted data.

Packed layout (all of it is what gets encrypted):

    MAGIC (8 bytes) | name length (2 bytes, big-endian) | name (raw filesystem bytes) | file contents

Data that does not start with MAGIC is a file encrypted the older way (contents only, name kept on disk), and
unpack_named() returns it unchanged with no name - so both kinds decrypt through the same code.

Only a bare file name is stored, never a directory: the decrypted file is restored next to its encrypted copy. A name
read back is checked before use (no '/', no '.' or '..', no NUL), so a crafted file cannot make the decryptor write
anywhere else.

Usage:

    payload = pack_named("notes.txt", data)          # encrypt payload instead of data
    name, data = unpack_named(decrypted_payload)     # name is None for an old-style file
"""
import os
from typing import Optional, Tuple

# Format marker and version. A legacy (contents-only) file is only mistaken for a named one if the original file
# happened to begin with exactly these 8 bytes.
MAGIC = b"AMDNAME\x01"
_LENGTH_BYTES = 2
MAX_NAME_BYTES = 65535


class NamedPayloadError(ValueError):
    """The data has the named-payload marker but its header is damaged, or the stored name is unsafe."""


def check_name(name: str) -> str:
    """
    Checks that a name is a single, plain file name - safe to join onto a directory.

    Args:
        name: The file name.

    Returns:
        str: The name, unchanged.

    Raises:
        NamedPayloadError: If it is empty, '.', '..', or contains a path separator or a NUL byte.
    """
    if name in ("", ".", "..") or "/" in name or "\x00" in name or (os.path.altsep and os.path.altsep in name):
        raise NamedPayloadError(f"unsafe file name stored in the encrypted data: {name!r}")
    return name


def pack_named(name: str, data: bytes) -> bytes:
    """
    Puts a file name in front of the file's contents, ready to be encrypted.

    Args:
        name: The bare file name (no directory). Any name the filesystem allows works, including ones that are not
            valid UTF-8: it is stored as the raw filesystem bytes (os.fsencode).
        data: The file's contents.

    Returns:
        bytes: The packed payload.

    Raises:
        NamedPayloadError: If the name is unsafe or too long.
    """
    raw_name = os.fsencode(check_name(name))
    if len(raw_name) > MAX_NAME_BYTES:
        raise NamedPayloadError(f"file name too long to store ({len(raw_name)} bytes)")
    return MAGIC + len(raw_name).to_bytes(_LENGTH_BYTES, "big") + raw_name + data


def unpack_named(payload: bytes) -> Tuple[Optional[str], bytes]:
    """
    Splits decrypted data back into (name, contents).

    Args:
        payload: The decrypted bytes.

    Returns:
        tuple: (the stored file name, the contents) for a named payload, or (None, payload) for data encrypted the
            older way, with no name inside.

    Raises:
        NamedPayloadError: If the marker is present but the header is cut short or the name is unsafe.
    """
    if not payload.startswith(MAGIC):
        return None, payload
    start = len(MAGIC) + _LENGTH_BYTES
    if len(payload) < start:
        raise NamedPayloadError("damaged header: the name length is missing")
    length = int.from_bytes(payload[len(MAGIC):start], "big")
    if len(payload) < start + length:
        raise NamedPayloadError("damaged header: the stored name is cut short")
    name = os.fsdecode(payload[start:start + length])
    return check_name(name), payload[start + length:]
