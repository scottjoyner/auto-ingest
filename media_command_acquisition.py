"""MC-011A: offline, byte-only acquisition envelope; no production ingestion."""
import hashlib
import hmac
import re
import struct

MAGIC = b'MC-ACQUIRE-V1\x00'
FORMATS = {'wav': (b'W', 46, 4140), 'pgm': (b'P', 12, 1040)}


def encode_acquisition(kind, source, *, expected_sha256):
    """Frame original bytes against a separately trusted source digest.

    This is custody framing, not media validation, authorization or dispatch.
    The consumer must independently check the format and recipe.
    """
    if type(kind) is not str or kind not in FORMATS or type(source) is not bytes:
        raise ValueError('unsupported acquisition input')
    code, low, high = FORMATS[kind]
    if not low <= len(source) <= high:
        raise ValueError('acquisition size exceeded')
    if type(expected_sha256) is not str or not re.fullmatch('[0-9a-f]{64}', expected_sha256):
        raise ValueError('trusted source digest required')
    digest = hashlib.sha256(source).digest()
    if not hmac.compare_digest(digest.hex(), expected_sha256):
        raise ValueError('source digest mismatch')
    return MAGIC + code + struct.pack('>I', len(source)) + digest + source
