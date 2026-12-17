"""Fail-closed access guard for the ETAPA8 loader - J2 VALIDATION-STAGE variant (e8loader_tv): ceiling = {training, validation}, testing ALWAYS refused.
Only difference to e8loader (J1): the J1_CEILING constant (see docs/e8loader_to_e8loader_tv.diff). Stdlib only, ASCII.

Layers (none of them is a permission bit or a hardcoded token):
  1. physical: the ML VMs receive a TRAINING-ONLY working copy (no validation/testing files);
  2. allowlist: every readable path must be an exact entry of a pinned allowlist manifest;
  3. split policy: J1 ceiling is TRAINING_ONLY in code; testing is refused in every mode of this bundle;
  4. path hygiene: no absolute path, no '..', no backslash/NUL, no symlink components, realpath inside root;
  5. denylist by purpose: privileged/diagnostic tensors can never be read as model input;
  6. hash-before-parse: bytes are read once, verified against the allowlist, and only then parsed;
  7. append-only JSONL access log (ALLOWED and REFUSED), written before any file is opened.
The decision is taken BEFORE os.open() of the requested file.
"""
import json
import os
import time

from .integrity import IntegrityError, sha_bytes

# Code-level ceiling for this bundle (ETAPA8 J1, MR-P1-ETAPA8-IMPL-001-ADD-001 par.6).
J1_CEILING = frozenset(["training", "validation"])   # S3c / J2 validation stage: ceiling raised by exactly one split; testing stays refused
KNOWN_SPLITS = frozenset(["training", "validation", "testing"])
ALWAYS_FORBIDDEN = frozenset(["testing"])  # until J5 explicit authorization (new bundle + new code)

PURPOSES = ("model_input", "label", "meta", "params", "doc")

# relative-path fragments that can never be read as model input
MODEL_INPUT_DENY = (
    "twin_dtz_asset_CONFOUNDED",
    "vprod_events_SECONDARY",
    "twin_reference_state_LABEL_ONLY",
    "transform_params_train.json",
    "/Y/",
    "/control/",
    "sensor_coverage",
    "examples.jsonl",
)
# files that must never be read by any purpose (parallel parameter source, see v02 par.7)
ALWAYS_DENY = ("transform_params_train.json",)


class AccessDenied(Exception):
    pass


class AccessGuard:
    def __init__(self, root, allowlist, allowed_splits, log_path, session_id="J2_VAL"):
        if not isinstance(root, str) or not os.path.isabs(root):
            raise AccessDenied("root must be an absolute path")
        self.root = os.path.realpath(root)
        if not os.path.isdir(self.root):
            raise AccessDenied("root is not a directory")
        splits = frozenset(allowed_splits)
        if not splits or not splits.issubset(J1_CEILING):
            raise AccessDenied("allowed_splits %s exceeds J1 ceiling %s" % (sorted(splits), sorted(J1_CEILING)))
        if splits & ALWAYS_FORBIDDEN:
            raise AccessDenied("testing is forbidden")
        self.allowed_splits = splits
        self.allowlist = dict(allowlist)
        self.log_path = log_path
        self.session_id = session_id
        self._seq = 0
        # open the log O_APPEND now; failure to log = refuse to operate (fail-closed)
        self._fd = os.open(log_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_CLOEXEC, 0o640)

    # ---- logging -------------------------------------------------------------
    def _log(self, decision, rel, purpose, reason, sha=None):
        self._seq += 1
        rec = {"seq": self._seq, "t_unix": round(time.time(), 3), "session": self.session_id,
               "decision": decision, "purpose": purpose, "rel": rel, "reason": reason}
        if sha:
            rec["sha256"] = sha
        data = (json.dumps(rec, sort_keys=True) + "\n").encode("ascii", "replace")
        os.write(self._fd, data)

    def close(self):
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    # ---- decisions -----------------------------------------------------------
    @staticmethod
    def split_of(rel):
        parts = rel.split("/")
        if len(parts) >= 2 and parts[0] == "splits":
            return parts[1]
        return None

    def check_split(self, split):
        """Pure decision on a split name. Never touches the filesystem."""
        if split not in KNOWN_SPLITS:
            self._log("REFUSED", "split:%s" % split, "meta", "unknown_split")
            raise AccessDenied("unknown split %r" % (split,))
        if split in ALWAYS_FORBIDDEN or split not in self.allowed_splits:
            self._log("REFUSED", "split:%s" % split, "meta", "split_not_allowed")
            raise AccessDenied("split %s not allowed (TESTING_EMBARGO/J1 TRAINING_ONLY)" % split)
        return split

    def decide(self, rel, purpose):
        """Return absolute path if allowed; raise AccessDenied otherwise. No open() of the target."""
        def deny(reason):
            self._log("REFUSED", rel if isinstance(rel, str) else repr(rel), purpose, reason)
            raise AccessDenied("%s: %r" % (reason, rel))

        if purpose not in PURPOSES:
            deny("bad_purpose")
        if not isinstance(rel, str) or rel == "":
            deny("bad_path_type")
        if "\x00" in rel or "\\" in rel or rel.startswith("/") or rel.startswith("~"):
            deny("path_hygiene")
        comps = rel.split("/")
        if any(c in ("", ".", "..") for c in comps):
            deny("path_traversal")
        sp = self.split_of(rel)
        if sp is not None:
            if sp not in KNOWN_SPLITS:
                deny("unknown_split_dir")
            if sp in ALWAYS_FORBIDDEN or sp not in self.allowed_splits:
                deny("split_not_allowed")
        for frag in ALWAYS_DENY:
            if frag in rel:
                deny("always_denied")
        if purpose == "model_input":
            for frag in MODEL_INPUT_DENY:
                if frag in ("/" + rel):
                    deny("denied_for_model_input")
        if rel not in self.allowlist:
            deny("not_in_allowlist")
        full = os.path.join(self.root, rel)
        # symlink check on every component (lstat only; does not open the target)
        cur = self.root
        for c in comps:
            cur = os.path.join(cur, c)
            try:
                st = os.lstat(cur)
            except OSError:
                deny("missing")
            import stat as _st
            if _st.S_ISLNK(st.st_mode):
                deny("symlink")
        if os.path.realpath(full) != os.path.join(self.root, *comps):
            deny("realpath_escape")
        return full

    def read_bytes(self, rel, purpose):
        full = self.decide(rel, purpose)
        fd = os.open(full, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            chunks = []
            while True:
                b = os.read(fd, 1 << 20)
                if not b:
                    break
                chunks.append(b)
        finally:
            os.close(fd)
        data = b"".join(chunks)
        h = sha_bytes(data)
        if h != self.allowlist[rel]:
            self._log("REFUSED", rel, purpose, "sha_mismatch", h)
            raise IntegrityError("sha mismatch for %s" % rel)
        self._log("ALLOWED", rel, purpose, "ok", h)
        return data
