# c01_admission.py - component 1: release admission, split guard, pilot selection
import os, json, collections
from .common import EXPECT, PILOT_C2_FIXED, PILOT_EXPECTED, sha


class Refused(Exception):
    pass


class GuardedRelease:
    """READ_ONLY access to the ETAPA7 canonical release.
    - global index documents: only those in EXPECT (+ RELEASE.json)
    - per-run files: only for run_keys admitted (training AND pilot)
    - every file verified against MANIFEST.sha256; every access logged"""

    def __init__(self, root):
        self.root = root
        self.log = []
        mb = open(os.path.join(root, "MANIFEST.sha256"), "rb").read()
        self.man_sha = sha(mb)
        self.man = {}
        for line in mb.decode().splitlines():
            h, p = line.split("  ", 1)
            self.man[p] = h
        self.allowed_keys = set()
        self.global_allowed = set(EXPECT) | {"RELEASE.json"}

    def read(self, rel, purpose):
        parts = rel.split("/")
        key = parts[1] if rel.startswith("zone_") and len(parts) > 2 else None
        if rel not in self.global_allowed and (key is None or key not in self.allowed_keys):
            self.log.append({"path": rel, "purpose": purpose, "decision": "REFUSED_NOT_ADMITTED"})
            raise Refused(rel)
        b = open(os.path.join(self.root, rel), "rb").read()
        if rel != "MANIFEST.sha256" and self.man.get(rel) != sha(b):
            self.log.append({"path": rel, "purpose": purpose, "decision": "FAIL_MANIFEST_MISMATCH"})
            raise SystemExit("FAIL integrity %s" % rel)
        self.log.append({"path": rel, "purpose": purpose, "decision": "ALLOWED", "sha256": self.man.get(rel, self.man_sha)})
        return b


def admit(G, mode="pilot"):
    """verify baseline hashes; return (selected training rows, info). Raises SystemExit on failure.
    mode=pilot: the 12-run J2 pilot (regression); mode=full: exactly all TRAINING runs (180 = 6 x 30)."""
    got = {"MANIFEST.sha256": G.man_sha}
    for rel in EXPECT:
        if rel != "MANIFEST.sha256":
            got[rel] = sha(G.read(rel, "baseline_verification"))
    if any(got[k] != v for k, v in EXPECT.items()):
        raise SystemExit("FAIL baseline %s" % json.dumps(got))
    ridx = [json.loads(x) for x in G.read("zone_C_control/index/release_index.jsonl", "split_membership").decode().splitlines() if x.strip()]
    train = [r for r in ridx if r["split"] == "training"]
    # deterministic pilot selection rule
    sel = []
    for cfg in ("C1", "C2", "C3", "C4", "C5", "C6"):
        # every training row of the release is an admitted canonical member (CANONICAL or RESERVE replacement);
        # role is not a selection criterion
        rows = sorted((r for r in train if r["configuration"] == cfg), key=lambda r: r["run_id"])
        if cfg == "C2":
            pick = [r for r in rows if r["run_id"] in PILOT_C2_FIXED]
        else:
            pick = rows[:2]
        if len(pick) != 2:
            raise SystemExit("FAIL pilot selection %s: %s" % (cfg, [(r["run_id"], r.get("role")) for r in rows[:4]] +
                                                              [(r["run_id"], r.get("role"), r.get("split")) for r in rows if r["run_id"] in PILOT_C2_FIXED]))
        sel += pick
    ids = tuple(sorted(r["run_id"] for r in sel))
    if ids != tuple(sorted(PILOT_EXPECTED)):
        raise SystemExit("FAIL pilot set differs from expected: %s" % (ids,))
    if mode == "full":
        cc = collections.Counter(r["configuration"] for r in train)
        exp_n = int(os.environ.get("E75_TEST_FULL_PER_CONFIG", "30")) if os.environ.get("E75_TEST_ROOT") else 30
        if len(train) != 6 * exp_n or any(cc[c] != exp_n for c in ("C1", "C2", "C3", "C4", "C5", "C6")):
            raise SystemExit("FAIL full training distribution %s" % dict(cc))
        if len(set(r["run_key"] for r in train)) != len(train):
            raise SystemExit("FAIL duplicate run_key in training")
        tid = set(r["run_id"] for r in train)
        if "P1-S01-TRAINING-00102" in tid or "P1-S01-TRAINING-00162" not in tid:
            raise SystemExit("FAIL C2 exception handling (00102 must be absent, 00162 present)")
        sel = list(train)
    elif mode in ("validation", "testing"):
        # FROZEN-parameter holdout admission (J4): exactly the canonical split, never mixed with other splits
        hold = [r for r in ridx if r["split"] == mode]
        per_default = {"validation": 5, "testing": 15}[mode]
        env_k = {"validation": "E75_TEST_VAL_PER_CONFIG", "testing": "E75_TEST_TEST_PER_CONFIG"}[mode]
        exp_n = int(os.environ.get(env_k, str(per_default))) if os.environ.get("E75_TEST_ROOT") else per_default
        cc = collections.Counter(r["configuration"] for r in hold)
        if len(hold) != 6 * exp_n or any(cc[c] != exp_n for c in ("C1", "C2", "C3", "C4", "C5", "C6")):
            raise SystemExit("FAIL %s distribution %s" % (mode, dict(cc)))
        if len(set(r["run_key"] for r in hold)) != len(hold):
            raise SystemExit("FAIL duplicate run_key in %s" % mode)
        sel = list(hold)
    elif mode != "pilot":
        raise SystemExit("FAIL mode")
    want = mode if mode in ("validation", "testing") else "training"
    if any(r["split"] != want for r in sel):
        raise SystemExit("FAIL selected run outside split %s" % want)
    G.allowed_keys = set(r["run_key"] for r in sel)
    # negative probes: one key of every other split must be refused
    probes = {}
    for sp in [x for x in ("training", "validation", "testing") if x != want]:
        r = sorted((x for x in ridx if x["split"] == sp), key=lambda x: x["run_id"])[0]
        try:
            G.read("zone_B_ground_truth/%s/ground_truth.jsonl" % r["run_key"], "NEGATIVE_PROBE_" + sp)
            probes[sp] = "NOT_REFUSED"
        except Refused:
            probes[sp] = "REFUSED"
    if any(v != "REFUSED" for v in probes.values()):
        raise SystemExit("FAIL access guard")
    sel = sorted(sel, key=lambda r: r["run_id"])
    info = {"baseline": got, "split_counts": dict(collections.Counter(r["split"] for r in ridx)),
            "mode": mode, "pilot_rule": "2 training runs per configuration; C2 fixed {00142,00162}; others first two by run_id",
            "selected_run_ids": [r["run_id"] for r in sel], "negative_probes": probes,
            "split": want, "validation_runs_used": len(sel) if want == "validation" else 0,
            "testing_runs_used": len(sel) if want == "testing" else 0}
    return sel, info
