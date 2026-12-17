"""Integrity helpers (stdlib only, ASCII). ETAPA8 J1.
All checks raise explicit exceptions (never assert) so they survive python -O.
"""
import hashlib
import re

_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class IntegrityError(Exception):
    pass


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def parse_sha_manifest(text, source="manifest"):
    """Strict parse of 'sha256<two spaces>relative/path' lines. Returns dict path->sha."""
    out = {}
    for n, ln in enumerate(text.split("\n"), 1):
        if ln == "":
            continue
        if len(ln) < 67 or ln[64:66] != "  ":
            raise IntegrityError("%s line %d malformed" % (source, n))
        h, p = ln[:64], ln[66:]
        if not _HEX64.match(h):
            raise IntegrityError("%s line %d bad hash" % (source, n))
        if p in out:
            raise IntegrityError("%s duplicate path %s" % (source, p))
        out[p] = h
    return out


def require_equal(actual, expected, what):
    if actual != expected:
        raise IntegrityError("%s mismatch: got %s expected %s" % (what, actual, expected))
