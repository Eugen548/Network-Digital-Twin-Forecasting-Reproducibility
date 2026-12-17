#!/usr/bin/env python3
"""J7 documentary gate v03 (read-only; stdlib). CONFIRMATORY mode: EVERY argument is mandatory; a missing argument is a recorded FAIL (never a skipped check) and the verdict can only be DOC_GATE_PASS if all REQUIRED_CHECKS are present and ok.
Two provenance levels (X39): (1) BASE files: audited hashes vs the 100-sums list (sha pinned 22c10167...); (2) OVERLAY files: audited hashes vs the derivation manifest (sha pinned 00ba14c6...) whose own code_payload_sums_sha256 must equal the 100-sums pin.
Registry (pin 1230b285...) is checked STRUCTURALLY (parsed JSON: 26 = 18 original + 8 new DT-EXT cells, exact predictor/profile set), not by text search. X41/B0: outbox sha vs ORIGINAL console value, 30 ledgers vs manifest and HDD archive sums, approval record identifying the package (sha) and the operator decision.
The verdict is BOUND to the configuration(s) and every artifact file the evaluation will read (j7_bind.artifacts_digest).
usage: j7_doc_gate.py --sums F --registry F --derivation-manifest F --x41-outbox F --x41-sha-expected SHA --x41-manifest F --hdd-root DIR --approval-record F --config C16.json --b0-config B0.json --out F"""
import argparse, hashlib, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import j7_bind as BND
SUMS_PIN = "22c10167bb048fd6430daabb1b0e83f1515368455a4546eed7e1c9522de54493"; REG_PIN = "1230b28564bd37e24d8868be9ee11bc1527e6ea0078e54393543f90781608c3f"; DER_PIN = "00ba14c6f2c9f0c6baf6d3497646f24ad64fd505ad0bf8f130b6e57f85e358b0"
X41_PKG_SHA = "140284229b3693daf0202ef768aaa1265861cc51b43a230516fc598430bf0ab3"
BASE_AUDITED = {"lib/e9r2/model_input.py": "508cda89e325ace852f8bda876d5a8c5faf6ddd95101fd268a16a65b8449a08c", "lib/e9r2/model_io.py": "b5da869b3b16be856c7c0e69d89241148782bf2663de77eb5de550074adbba1b",
                "lib/e9r2/sched_obs.py": "aa9c7e2d8c569d6ddb17930b33e00852005ac09ae181758ef18afb9c6c6fa515", "lib/e9r2/runtime.py": "8a4aa0d7da06fb86734cc5717cac70f3824a0777f0afd5e031b979facf40f635",
                "lib/e9r2/classic.py": "d9dfd4647585f02531642c0edb187c72886e79d454afcd98c69ad008d1a9cdc9", "lib/e9j3/modelhost.py": "a6e5ab1c744689e3d8133eb6a8f1dc69f5b5d3c902f675ea7efc6fb8ae997376"}
OVERLAY_AUDITED = {"lib/e9ext/ext_cell.py": "6d4d234df55045abb382cadb5980b644141d2bf05fe668a9548462dfdfecc196", "lib/e9j3/modelhost_ext.py": "d7b9ad5c75b177661874b52cb370edf1a4bd27368d70bf688e3d15f51e26ce06"}
ORIG = ["B_SCHED_OBS", "M1", "M2", "M3", "M4", "RF", "XGB", "GRU", "LSTM"]; NEW = ["RF_DT_N", "XGB_DT_N", "GRU_DT_N", "LSTM_DT_N"]
ap = argparse.ArgumentParser()
for k in ("sums", "registry", "derivation-manifest", "x41-outbox", "x41-sha-expected", "x41-manifest", "hdd-root", "approval-record", "config", "b0-config", "out"): ap.add_argument("--" + k)
ap.add_argument("--b0-expected", type=int, default=30); ap.add_argument("--audited-base"); ap.add_argument("--audited-overlay"); ap.add_argument("--test-pins", help="SYNTHETIC TESTS ONLY: JSON overriding pins; the result carries mode=SYNTHETIC_TEST and can bind ONLY a synthetic-test evaluation, never a confirmatory one")
a = ap.parse_args(); res = []
if a.test_pins:
    tp = json.load(open(a.test_pins)); SUMS_PIN = tp["sums"]; REG_PIN = tp["registry"]; DER_PIN = tp["derivation_manifest"]; X41_PKG_SHA = tp["x41_package_sha256"]
def add(n, ok, d=None): res.append({"check": n, "ok": bool(ok), "detail": d}); print(("PASS " if ok else "FAIL ") + n, d if not ok else "")
def need(k):
    v = getattr(a, k.replace("-", "_"))
    if not v: add("REQUIRED_ARG_%s_MISSING" % k, False, "confirmatory mode: argument mandatory; omission is a FAIL")
    return v
vals = {k: need(k) for k in ("sums", "registry", "derivation-manifest", "x41-outbox", "x41-sha-expected", "x41-manifest", "hdd-root", "approval-record", "config", "b0-config", "out")}
mode = "SYNTHETIC_TEST" if a.test_pins else "CONFIRMATORY"
def ex(p): return bool(p) and os.path.isfile(p)
ent = {}
if ex(vals["sums"]):
    sb = open(vals["sums"], "rb").read(); add("SUMS_SHA_PIN", hashlib.sha256(sb).hexdigest() == SUMS_PIN, hashlib.sha256(sb).hexdigest())
    for l in sb.decode().splitlines():
        m = re.match(r"^([0-9a-f]{64})\s+\*?(.+)$", l.strip())
        if m: ent[m.group(2).lstrip("./")] = m.group(1)
    add("SUMS_100_FILES", len(ent) == 100, len(ent))
    for path, h in sorted((json.load(open(a.audited_base)) if a.audited_base else BASE_AUDITED).items()):
        got = ent.get(path) or next((v for k, v in ent.items() if k.endswith(path)), None); add("BASE_AUDITED_" + path, got == h, {"audited": h, "listed": got} if got != h else None)
if ex(vals["derivation-manifest"]):
    db = open(vals["derivation-manifest"], "rb").read(); D = json.loads(db); add("DERIVATION_MANIFEST_SHA_PIN", hashlib.sha256(db).hexdigest() == DER_PIN, hashlib.sha256(db).hexdigest())
    add("DERIVATION_MANIFEST_SUMS_PIN_EQ", D.get("code_payload_sums_sha256") == SUMS_PIN, D.get("code_payload_sums_sha256")); add("DERIVATION_MANIFEST_100_FILES", D.get("code_payload_files") == 100, D.get("code_payload_files"))
    ov = (D.get("ext_artifacts") or {}).get("overlay_files") or {}
    for path, h in sorted((json.load(open(a.audited_overlay)) if a.audited_overlay else OVERLAY_AUDITED).items()): add("OVERLAY_AUDITED_" + path, ov.get(path) == h, {"audited": h, "manifest": ov.get(path)} if ov.get(path) != h else None)
if ex(vals["registry"]):
    rb = open(vals["registry"], "rb").read(); add("REGISTRY_SHA_PIN", hashlib.sha256(rb).hexdigest() == REG_PIN, hashlib.sha256(rb).hexdigest())
    try:
        R = json.loads(rb); newc = {(c["predictor"], c["profile"], c["window"]) for c in R["event_cells_new"]}; want = {(m, p, "W_E") for m in NEW for p in ("F1", "F2")}
        okr = R.get("event_cells_total") == 26 and R.get("event_cells_original") == 18 and newc == want and len(R["event_cells_new"]) == 8 and len(ORIG) * 2 == 18 and R.get("base_registry_modified") is False
        add("REGISTRY_STRUCTURE_26_CELLS", okr, {"total": R.get("event_cells_total"), "original": R.get("event_cells_original"), "new": sorted(newc ^ want)[:4]} if not okr else None)
    except Exception as e: add("REGISTRY_STRUCTURE_26_CELLS", False, repr(e)[:200])
if ex(vals["x41-outbox"]) and vals["x41-sha-expected"]:
    h = BND.sha_file(vals["x41-outbox"]); add("X41_OUTBOX_SHA_EQ_ORIGINAL_CONSOLE", h == vals["x41-sha-expected"].strip().lower(), {"computed": h, "expected": vals["x41-sha-expected"]})
elif vals["x41-outbox"] or vals["x41-sha-expected"]: add("X41_OUTBOX_SHA_EQ_ORIGINAL_CONSOLE", False, "outbox file or original-console sha absent")
if ex(vals["x41-manifest"]) and vals["hdd-root"] and os.path.isdir(vals["hdd-root"]):
    led = {}
    for l in open(vals["x41-manifest"]):
        m = re.match(r"^([0-9a-f]{64})\s+\./runs/([^/]+)/vm_out/ctl_VM200/ledger_run\.jsonl$", l.strip())
        if m: led[m.group(2)] = m.group(1)
    add("X41_MANIFEST_LISTS_%d_LEDGERS" % a.b0_expected, len(led) == a.b0_expected, len(led)); bad = []
    for e_, sh in sorted(led.items()):
        okd = False
        for d in [d for d in os.listdir(vals["hdd-root"]) if d.startswith("B0_J6_RUN_%s_" % e_)]:
            p = os.path.join(vals["hdd-root"], d, "vm_out", "ctl_VM200", "ledger_run.jsonl")
            if os.path.isfile(p) and BND.sha_file(p) == sh:
                aps = os.path.join(vals["hdd-root"], d, "ARCHIVE_SHA256SUMS"); okd = okd or (os.path.isfile(aps) and any(sh in ln and ln.strip().endswith("ctl_VM200/ledger_run.jsonl") for ln in open(aps)))
        if not okd: bad.append(e_)
    add("X41_HDD_LEDGERS_SHA_EQ_MANIFEST_AND_ARCHIVE_SUMS", not bad and len(led) == a.b0_expected, bad[:5])
elif vals["x41-manifest"] or vals["hdd-root"]: add("X41_HDD_LEDGERS_SHA_EQ_MANIFEST_AND_ARCHIVE_SUMS", False, "manifest file or HDD root absent")
if ex(vals["approval-record"]):
    try:
        A = json.load(open(vals["approval-record"])); ph = BND.find_placeholders(A)
        try: import datetime as _dt; _dt.datetime.strptime(str(A.get("decided_utc", "")).replace("Z", "+0000"), "%Y-%m-%dT%H:%M:%S%z"); okt = True
        except Exception: okt = False
        okA = (not ph) and okt and A.get("package_name") == "dt_ext_x41_v01.tgz" and A.get("package_sha256") == X41_PKG_SHA and bool(str(A.get("decision", "")).strip()) and bool(A.get("decided_by")) and bool(A.get("decided_utc"))
        add("X41_APPROVAL_RECORD_IDENTIFIES_PACKAGE_AND_DECISION", okA, {"placeholders": ph, "decided_utc_valid": okt, "package": [A.get("package_name"), A.get("package_sha256")]} if not okA else None)
    except Exception as e: add("X41_APPROVAL_RECORD_IDENTIFIES_PACKAGE_AND_DECISION", False, "not a JSON approval record: " + repr(e)[:120])
elif vals["approval-record"]: add("X41_APPROVAL_RECORD_IDENTIFIES_PACKAGE_AND_DECISION", False, "file absent")
out = {"checks": res, "mode": mode, "tools": {}, "pins": {"sums": SUMS_PIN, "registry": REG_PIN, "derivation_manifest": DER_PIN, "x41_package_sha256": X41_PKG_SHA}}
if ex(vals["config"]) and ex(vals["b0-config"]):
    c16 = json.load(open(vals["config"])); b0 = json.load(open(vals["b0-config"])); d, n, miss = BND.artifacts_digest(c16, b0)
    out.update({"config_sha256": BND.sha_file(vals["config"]), "b0_config_sha256": BND.sha_file(vals["b0-config"]), "artifacts_digest": d, "n_artifacts": n})
    add("CONFIG_BOUND", True); add("B0_CONFIG_BOUND", True); add("ARTIFACTS_BOUND", not miss and n > 0, miss[:3])
    ph = BND.find_placeholders(c16, "c16") + BND.find_placeholders(b0, "b0"); add("NO_PLACEHOLDERS_IN_CONFIGS", not ph, ph[:5])
    # F04: B0 ledgers verified against the X41 manifest must be the ledgers of the results files actually used
    bad = []; used = set()
    mled = {}
    if ex(vals["x41-manifest"]):
        for l in open(vals["x41-manifest"]):
            m = re.match(r"^([0-9a-f]{64})\s+\./runs/([^/]+)/vm_out/ctl_VM200/ledger_run\.jsonl$", l.strip())
            if m: mled[m.group(2)] = m.group(1)
    for r in b0.get("runs", []):
        e_ = r.get("exec_id"); lp = r.get("ledger"); rp = r.get("results")
        if not (e_ and lp and rp and os.path.isfile(lp) and os.path.isfile(rp)) or mled.get(e_) != BND.sha_file(lp) or os.path.dirname(os.path.abspath(lp)) != os.path.dirname(os.path.abspath(rp)) or e_ in used: bad.append(r.get("run_id"))
        used.add(e_)
    add("B0_RESULTS_ASSOCIATED_WITH_VERIFIED_LEDGERS", not bad and len(used) == a.b0_expected and used == set(mled), {"bad": bad[:5], "n_used": len(used), "n_manifest": len(mled)})
    from_pins = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "vendor", "PINS.json"))); pj = (c16.get("pins") or {}).get("j4_stats_sha256")
    out["config_pins_j4_stats_sha256"] = pj; okp = bool(pj) and pj == from_pins.get("j4_stats.py") and ex(c16.get("j4_stats")) and BND.sha_file(c16["j4_stats"]) == pj
    t_, v_ = BND.tools_and_vendor_digests(os.path.dirname(os.path.abspath(__file__))); out["vendor"] = v_; out["evaluator_version"] = "j7_eval_v04"
    add("STAT_PINS_BOUND_TO_VENDOR_AND_EVALUATOR_VERSION", okp, {"config_pin": pj, "vendor_pin": from_pins.get("j4_stats.py")} if not okp else None)
else:
    add("CONFIG_BOUND", False, "config file absent"); add("B0_CONFIG_BOUND", False, "B0 config file absent"); add("ARTIFACTS_BOUND", False, "no configs")
    for _n in ("NO_PLACEHOLDERS_IN_CONFIGS", "B0_RESULTS_ASSOCIATED_WITH_VERIFIED_LEDGERS", "STAT_PINS_BOUND_TO_VENDOR_AND_EVALUATOR_VERSION"): add(_n, False, "no configs")
here = os.path.dirname(os.path.abspath(__file__)); out["tools"] = {f: BND.sha_file(os.path.join(here, f)) for f in sorted(os.listdir(here)) if f.endswith(".py")}
names = {c["check"]: c["ok"] for c in res}; allok = all(names.get(n) is True for n in BND.REQUIRED_CHECKS) and all(r["ok"] for r in res)
out["verdict"] = "DOC_GATE_PASS" if allok else "DOC_GATE_FAIL"
if vals["out"]: json.dump(out, open(vals["out"], "w"), indent=1)
print(out["verdict"]); sys.exit(0 if out["verdict"] == "DOC_GATE_PASS" else 1)
