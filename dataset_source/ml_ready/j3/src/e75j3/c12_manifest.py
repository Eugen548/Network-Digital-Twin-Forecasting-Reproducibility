# c12_manifest.py - component 12: deterministic release writer, provenance and MANIFEST.
import os
from .common import write_excl, npy_bytes, cjson, sha


class ReleaseWriter:
    def __init__(self, root):
        if os.path.exists(root):
            raise SystemExit("FAIL output exists %s" % root)
        os.makedirs(root)
        self.root = root
        self.files = {}

    def put(self, rel, data):
        if rel in self.files:
            raise SystemExit("FAIL duplicate output %s" % rel)
        write_excl(os.path.join(self.root, rel), data)
        self.files[rel] = sha(data)

    def npy(self, rel, flat, shape, dt):
        self.put(rel, npy_bytes(flat, shape, dt))

    def json(self, rel, obj):
        self.put(rel, cjson(obj))

    def jsonl(self, rel, rows):
        self.put(rel, b"".join(cjson(r) for r in rows))

    def finish(self):
        lines = "".join("%s  %s\n" % (self.files[k], k) for k in sorted(self.files))
        b = lines.encode()
        write_excl(os.path.join(self.root, "MANIFEST.sha256"), b)
        return sha(b)


def source_shas(pkg_dir):
    out = {}
    for fn in sorted(os.listdir(pkg_dir)):
        if fn.endswith(".py") or fn.endswith(".json"):
            out[fn] = sha(open(os.path.join(pkg_dir, fn), "rb").read())
    return out
