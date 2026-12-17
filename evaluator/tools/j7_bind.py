"""J7 v04 binding helpers (stdlib only): the documentary gate result is BOUND to the configuration(s) and artifacts actually used by the evaluator."""
import hashlib, json, os, re
REQUIRED_CHECKS = ["SUMS_SHA_PIN", "SUMS_100_FILES", "BASE_AUDITED_lib/e9r2/model_input.py", "BASE_AUDITED_lib/e9r2/model_io.py", "BASE_AUDITED_lib/e9r2/sched_obs.py", "BASE_AUDITED_lib/e9r2/runtime.py",
                   "BASE_AUDITED_lib/e9r2/classic.py", "BASE_AUDITED_lib/e9j3/modelhost.py", "DERIVATION_MANIFEST_SHA_PIN", "DERIVATION_MANIFEST_SUMS_PIN_EQ", "DERIVATION_MANIFEST_100_FILES",
                   "OVERLAY_AUDITED_lib/e9ext/ext_cell.py", "OVERLAY_AUDITED_lib/e9j3/modelhost_ext.py", "REGISTRY_SHA_PIN", "REGISTRY_STRUCTURE_26_CELLS",
                   "X41_OUTBOX_SHA_EQ_ORIGINAL_CONSOLE", "X41_MANIFEST_LISTS_30_LEDGERS", "X41_HDD_LEDGERS_SHA_EQ_MANIFEST_AND_ARCHIVE_SUMS", "X41_APPROVAL_RECORD_IDENTIFIES_PACKAGE_AND_DECISION",
                   "CONFIG_BOUND", "B0_CONFIG_BOUND", "ARTIFACTS_BOUND", "NO_PLACEHOLDERS_IN_CONFIGS", "B0_RESULTS_ASSOCIATED_WITH_VERIFIED_LEDGERS", "STAT_PINS_BOUND_TO_VENDOR_AND_EVALUATOR_VERSION"]
# documented X41/J6 accounting (J5 ERRATUM 001, X41 administrative result): B0 30 runs, 7 R2_EDGE_MISS, 8 missing slots; C1-C6 19 missing slots; 26 cells per slot
EXPECTED_ACCOUNTING = {"b0_runs": 30, "b0_edge_miss_runs": 7, "b0_missing_slots": 8, "c16_missing_slots": 19, "cells_per_slot": 26}
PLACEHOLDER_RE = re.compile(r"^<.*>$|^\.\.\.$|^C1\.\.C6$|^(R2_COMPLETE\|R2_EDGE_MISS|v1\|v2|source\|dest)$")


def find_placeholders(o, path=""):
    """paths of unfilled-template values: '<...>', '...', 'A|B' alternatives, 'C1..C6', NOTE keys declaring a template, grid with k0=k1=0."""
    out = []
    if isinstance(o, dict):
        for k, v in o.items():
            if k == "NOTE" and isinstance(v, str) and ("șablon" in v.lower() or "template" in v.lower()): out.append(path + "/NOTE")
            out += find_placeholders(v, path + "/" + str(k))
        if set(("k0", "k1")) <= set(o) and o["k0"] == 0 and o["k1"] == 0: out.append(path + " (grid k0=k1=0)")
    elif isinstance(o, list):
        for i, v in enumerate(o): out += find_placeholders(v, "%s[%d]" % (path, i))
    elif isinstance(o, str) and PLACEHOLDER_RE.match(o.strip()): out.append(path)
    return out


def tools_and_vendor_digests(here):
    """sha256 of every evaluator tool and vendored file (final evaluator version binding)."""
    root = os.path.dirname(here); t = {f: sha_file(os.path.join(here, f)) for f in sorted(os.listdir(here)) if f.endswith(".py")}
    v = {}
    for dp, dn, fn in os.walk(os.path.join(root, "vendor")):
        dn[:] = [d for d in dn if d != "__pycache__"]
        for f in fn:
            if f.endswith((".py", ".json")): v[os.path.relpath(os.path.join(dp, f), root)] = sha_file(os.path.join(dp, f))
    return t, dict(sorted(v.items()))

def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def referenced_files(cfg, b0cfg=None):
    """every file the evaluation reads (C1-C6 config + B0 config), by role; used for the artifacts digest."""
    out = []
    for tag, c in (("c16", cfg), ("b0", b0cfg)):
        if not c: continue
        for k in ("j4_stats", "admitted_population", "captured_population"):
            if c.get(k): out.append((tag + ":" + k, c[k]))
        for r in c.get("runs", []):
            for k in ("results", "run_result", "gt", "resources"):
                if r.get(k): out.append(("%s:%s:%s" % (tag, r["run_id"], k), r[k]))
            for nd, p in sorted((r.get("node_stats") or {}).items()): out.append(("%s:%s:node_stats:%s" % (tag, r["run_id"], nd), p))
    return sorted(out)
def artifacts_digest(cfg, b0cfg=None):
    lines = ["%s %s" % (role, sha_file(p) if os.path.isfile(p) else "MISSING") for role, p in referenced_files(cfg, b0cfg)]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest(), len(lines), [l for l in lines if l.endswith("MISSING")]
def verify_docgate(path, c16_path, b0_path, expect_mode="CONFIRMATORY"):
    """returns (ok, reason, docgate_sha). Requires verdict PASS in CONFIRMATORY mode, every REQUIRED check present AND ok, and the binding fields equal to the configurations/artifacts in use now."""
    G = json.load(open(path)); names = {c["check"]: c["ok"] for c in G.get("checks", [])}
    miss = [n for n in REQUIRED_CHECKS if names.get(n) is not True]
    if G.get("verdict") != "DOC_GATE_PASS" or G.get("mode") != expect_mode or miss: return False, "docgate not PASS/CONFIRMATORY or required checks missing/failed: %s" % miss[:6], None
    if G.get("config_sha256") != sha_file(c16_path): return False, "docgate config_sha256 != C1-C6 configuration in use", None
    if G.get("b0_config_sha256") != sha_file(b0_path): return False, "docgate b0_config_sha256 != B0 configuration in use", None
    d, n, miss_f = artifacts_digest(json.load(open(c16_path)), json.load(open(b0_path)))
    if miss_f or G.get("artifacts_digest") != d: return False, "docgate artifacts_digest != artifacts in use (or referenced files missing)", None
    t, v = tools_and_vendor_digests(os.path.dirname(os.path.abspath(__file__)))
    if G.get("tools") != t or G.get("vendor") != v: return False, "docgate evaluator tools/vendor digests != evaluator version in use", None
    pins = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "vendor", "PINS.json")))
    c = json.load(open(c16_path))
    if (c.get("pins") or {}).get("j4_stats_sha256") != pins.get("j4_stats.py") or G.get("config_pins_j4_stats_sha256") != pins.get("j4_stats.py"): return False, "statistical pin (j4_stats sha) not bound to vendor PINS / docgate", None
    return True, "OK", sha_file(path)
