"""Canonical JSON + hashing (R2 contract section 3). stdlib."""
import json, hashlib, math

def _chk(o):
    if isinstance(o, float) and not math.isfinite(o):
        raise ValueError("non-finite float not allowed in canonical JSON")
    if isinstance(o, dict):
        for k, v in o.items():
            if not isinstance(k, str): raise ValueError("non-string key")
            _chk(v)
    elif isinstance(o, (list, tuple)):
        for v in o: _chk(v)

def cjson(o) -> bytes:
    """sorted keys, no whitespace, ASCII-escaped, UTF-8; NaN/Inf rejected; integers stay integers (times are int ns)."""
    _chk(o)
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")

def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

def chash(o) -> str:
    return sha(cjson(o))

def chain(prev: str, payload_sha: str) -> str:
    return sha((prev + payload_sha).encode("ascii"))
