"""J7 v04 synthetic tests for the minimal corrections F01..F04 (NO real data). python3 -I test_j7_v04.py WORKDIR"""
import hashlib, json, os, subprocess, sys, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); T = os.path.join(HERE, "..", "tools"); sys.path.insert(0, T)
import numpy as np
import j7_ext as X, j7_labels as LB, j7_b0 as B0, j7_bind as BND
import j7_eval as J
wd = sys.argv[1]; shutil.rmtree(wd, ignore_errors=True); os.makedirs(wd); ok = bad = 0; S = 10**9
def chk(n, c):
    global ok, bad
    print(("PASS " if c else "FAIL ") + n); ok += bool(c); bad += (not c)
def sh(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def raises(f, frag):
    try: f(); return False
    except SystemExit as e: return frag in str(e)
M = X.load_vendor()
# ===== F01 tau + per-run GT mapping uncertainty
st = [(100 * S, "scanning", "VM221")]
rows = [{"run": "ra", "c": 100 * S - 300_000_000, "cells": {"x": (0.5, .5, True, True, True, True)}}, {"run": "rb", "c": 100 * S - 300_000_000, "cells": {"x": (0.5, .5, True, True, True, True)}}]
rows += [{"run": r, "c": (60 + i) * S, "cells": {"x": (0.1 * (i % 3), .5, True, True, True, True)}} for r in ("ra", "rb") for i in range(10)]
rg = {"ra": (st, 130 * S, 0), "rb": (st, 130 * S, 100_000_000)}   # bound 0 and 0.1 s
ts = X.tau_sensitivity(LB, None, rg, rows, ["x"], M, taus=(0.25,))
chk("F01 fixed-tau analysis present and unchanged by the bound", "0.25" in ts and ts["0.25"]["tau_plus_per_run_gt_bound"] is False)
chk("F01 tau + per-run bound analysis present (key '0.25+bound')", "0.25+bound" in ts and ts["0.25+bound"]["tau_plus_per_run_gt_bound"] is True)
chk("F01 uses each run's own bound: row 0.3 s from the start is eligible at tau .25, still eligible for bound 0 (tau_eff .25) but ambiguous for bound 0.1 (tau_eff .35)", ts["0.25"]["n_eligible"] - ts["0.25+bound"]["n_eligible"] == 1)
chk("F01 bound range recorded", ts["0.25+bound"]["bound_ns_min_max"] == [0, 100_000_000])
ts2 = X.tau_sensitivity(LB, None, {k: v[:2] for k, v in rg.items()}, rows, ["x"], M, taus=(0.25,)); chk("F01 without per-run bounds the +bound analysis is not produced (never a default 0)", set(ts2) == {"0.25"})
# ===== F02 prediction-available vs alarm-episode anticipation
POS = (0.9, 0.9, True, True, True, True); NEG = (0.1, 0.1, False, False, False, False); s = 100 * S + 500_000_000
def mk(run, pos_ks, ks=range(90, 101)):
    return [{"run": run, "c": k * S, "cells": {"x": POS if k in pos_ks else NEG}, "cm": k * S + 100_000_000, "uc": 2_000_000} for k in ks]
R_ = mk("rA", {95, 96, 97, 98, 99}) + mk("rB", {96})        # rA: episode at 95 (outside window), 96-99 suppressed by refractory; rB: single positive inside window
RUNGT = {r: ([(s, "scanning", "VM221")], s + 50 * S, 1_000_000) for r in ("rA", "rB")}; GRID = {r: (0, 200) for r in RUNGT}; CFG = {r: "C1" for r in RUNGT}; SLOT = {r: {} for r in RUNGT}
EV = X.events_block(R_, SLOT, RUNGT, GRID, CFG, ["x"]); q = EV["cells"]["x"]["decision"]; ep = q["episode_based"]
chk("F02 prediction-available level counts both events (all positive cutoffs in the window)", q["historical"]["anticipated"] == 2 and q["operational"]["counts"]["DEMONSTRATED"] == 2)
chk("F02 episode-based level: rA's only episode started outside the window (refractory suppresses 96-99) => NOT_PREDICTED; rB anticipated", ep["historical"]["anticipated"] == 1 and ep["operational"]["counts"]["NOT_PREDICTED"] == 1 and ep["operational"]["counts"]["DEMONSTRATED"] == 1)
chk("F02 episodes: 1 (rA) + 1 (rB) = 2 alarm episodes counted", ep["n_alarm_episodes"] == 2)
chk("F02 episode lead time = start - cutoff of the episode row (rB: 4.5 s) reported separately", abs(ep["historical"]["lead_median_s"] - 4.5) < 1e-9 and ep["historical"]["lead_mean_s"] == 4.5)
chk("F02 prediction-level lead uses the earliest positive row inside the window (rA from k=96 => 4.5 s)", abs(q["historical"]["lead_mean_s"] - 4.5) < 1e-9)
chk("F02 definitions distinguish the two levels explicitly", "PREDICTION-AVAILABLE" in EV["definitions"] and "EFFECTIVE ALARM EPISODE" in EV["definitions"])
pins = json.load(open(os.path.join(T, "..", "vendor", "PINS.json"))); chk("F02 historical evaluator (j4_stats) unmodified", sh(os.path.join(T, "..", "vendor", "j4_stats.py")) == pins["j4_stats.py"])
# ===== F03 B0 integrity
cells = J.all_cells(); K0 = 1_800_000_000
def mkb0(d, i, k1=K0 + 70, missing=()):
    rid = "B0_%02d" % i; dd = os.path.join(d, rid); os.makedirs(dd, exist_ok=True); rows = []
    for k in range(K0, k1 + 1):
        if k in missing: continue
        rows.append({"cutoff_ns": k * S, "obs_class": "FULL", "twin_valid": True, "cells": {c: {"raw_p": .1, "calibrated": .1, "decision": "NO_ALARM", "policies": {"argmax_f1": {"decision": "NO_ALARM"}, "precision_ge_0.8": {"decision": "NO_ALARM"}, "recall_ge_0.8": {"decision": "NO_ALARM"}}} for c in cells}})
    open(os.path.join(dd, "r.jsonl"), "w").write("\n".join(json.dumps(x) for x in rows) + "\n"); json.dump({"t_capture_start_ns": K0 * S, "t_close_sources_ns": k1 * S, "capture": {"capture_s_actual": float(k1 - K0)}}, open(os.path.join(dd, "rr.json"), "w"))
    return {"run_id": rid, "results": os.path.join(dd, "r.jsonl"), "run_result": os.path.join(dd, "rr.json"), "r2_status": "R2_COMPLETE"}
def build(tag, edits=None):
    d = os.path.join(wd, tag); os.makedirs(d); runs = [mkb0(d, i) for i in range(30)]
    for i, f in (edits or {}).items(): f(d, runs, i)
    cp = os.path.join(d, "cap.json"); json.dump([{"run_id": r["run_id"]} for r in runs], open(cp, "w")); return {"cells": cells, "runs": runs, "captured_population": cp, "B": 50}, d
E0 = {"b0_runs": 30, "b0_edge_miss_runs": 0, "b0_missing_slots": 0, "c16_missing_slots": 0, "cells_per_slot": 26}
C, d = build("b0ok"); o = B0.run_b0(C, True, E0); chk("F03 B0 accepted when exact 26 ids, R2 classes concordant, accounting equals the expectation", o["x41_reconciliation"]["concordant"] and o["mode"] == "CONFIRMATORY")
chk("F03 B0 default documented accounting (7 edge-miss runs, 8 slots, 208 MISS) refuses a population that does not match it", raises(lambda: B0.run_b0(C, True), "X41 documented"))
C2 = dict(C); C2["cells"] = cells[:25] + ["M1|F1|event|W_E|R2_from_R1_d0.1|s99"]; chk("F03 26 distinct but not the exact registry identifiers refused", raises(lambda: B0.run_b0(C2, True, E0), "exact set of 26"))
def interior(d, runs, i): runs[i].update(mkb0(d, 90 + i, missing=(K0 + 30,))); runs[i]["run_id"] = "B0_%02d" % i
C3, _ = build("b0int", {3: interior}); C3["runs"][3]["r2_status"] = "R2_COMPLETE"; chk("F03 R2_COMPLETE with an effective missing slot refused (class vs slots)", raises(lambda: B0.run_b0(C3, True, E0), "inconsistent"))
C3["runs"][3]["r2_status"] = "R2_EDGE_MISS"; chk("F03 R2_EDGE_MISS with an INTERIOR missing slot refused", raises(lambda: B0.run_b0(C3, True, dict(E0, b0_edge_miss_runs=1, b0_missing_slots=1)), "inconsistent"))
def edge(d, runs, i): runs[i].update(mkb0(d, 90 + i, missing=(K0,))); runs[i]["run_id"] = "B0_%02d" % i; runs[i]["r2_status"] = "R2_EDGE_MISS"
C4, _ = build("b0edge", {5: edge}); E1 = dict(E0, b0_edge_miss_runs=1, b0_missing_slots=1); o4 = B0.run_b0(C4, True, E1)
chk("F03 edge-miss run reconciled: 1 edge run, 1 missing slot = 26 MISS opportunities", o4["x41_reconciliation"]["edge_miss_runs"] == 1 and o4["x41_reconciliation"]["miss_cell_opportunities"] == 26 and o4["exposure_totals"]["miss_cell_opportunities_all"] == 26)
chk("F03 edge-miss reconciliation fails against a different expectation", raises(lambda: B0.run_b0(C4, True, E0), "X41 documented"))
j = B0.j6_total({"runs": [{"grid": {"missing_k": list(range(19))}}]}, {"x41_reconciliation": {"missing_slots": 8}}, True); chk("F03 total J6 = 19 + 8 = 27 slots, 702 MISS opportunities", j["total_slots"] == 27 and j["total_miss_cell_opportunities"] == 702 and j["concordant"])
chk("F03 total J6 discordant (18 + 8) refused", raises(lambda: B0.j6_total({"runs": [{"grid": {"missing_k": list(range(18))}}]}, {"x41_reconciliation": {"missing_slots": 8}}, True), "27 slots / 702"))
Cph = dict(C); Cph["runs"] = [dict(r) for r in C["runs"]]; Cph["runs"][0]["run_result"] = "<.../RUN_RESULT.json>"; chk("F04 B0 configuration with an unfilled template value refused", raises(lambda: B0.run_b0(Cph, True, E0), "unfilled template"))
# ===== F04 provenance
tpl = [os.path.join(HERE, "..", "CONFIG_TEMPLATE.json"), os.path.join(HERE, "..", "docs", "B0_CONFIG_TEMPLATE.json"), os.path.join(HERE, "..", "docs", "X41_APPROVAL_RECORD_TEMPLATE.json")]
chk("F04 the three shipped templates are recognised as unfilled", all(BND.find_placeholders(json.load(open(p))) for p in tpl))
chk("F04 a filled config is not flagged (cell ids with '|' are not placeholders)", BND.find_placeholders({"cells": cells, "grid": {"k0": 5, "k1": 9}, "r2_status": "R2_COMPLETE", "mode": "SYNTHETIC_TEST"}) == [])
chk("F04 alternatives/grid zero/ellipsis flagged", len(BND.find_placeholders({"a": "...", "b": "C1..C6", "c": "v1|v2", "g": {"k0": 0, "k1": 0}, "d": "R2_COMPLETE|R2_EDGE_MISS", "e": "<x>"})) == 6)
# documentary gate fixture (copied tree so that the tool digests can be tampered)
pk = os.path.join(wd, "pkg"); shutil.copytree(os.path.join(HERE, ".."), pk, ignore=shutil.ignore_patterns("__pycache__")); T2 = os.path.join(pk, "tools")
g = os.path.join(wd, "gate"); hdd = os.path.join(g, "hdd"); os.makedirs(hdd); man = []; b0runs = []
base_files = ["lib/e9r2/model_input.py", "lib/e9r2/model_io.py", "lib/e9r2/sched_obs.py", "lib/e9r2/runtime.py", "lib/e9r2/classic.py", "lib/e9j3/modelhost.py"]; ov_files = ["lib/e9ext/ext_cell.py", "lib/e9j3/modelhost_ext.py"]
bh = {p: hashlib.sha256(p.encode()).hexdigest() for p in base_files}; oh = {p: hashlib.sha256(("ov" + p).encode()).hexdigest() for p in ov_files}
ent = dict(bh); [ent.setdefault("lib/f%03d.py" % i, hashlib.sha256(b"%d" % i).hexdigest()) for i in range(94)]
open(os.path.join(g, "sums"), "w").write("\n".join("%s  ./%s" % (h, p) for p, h in ent.items()) + "\n"); sums_sha = sh(os.path.join(g, "sums"))
json.dump({"code_payload_sums_sha256": sums_sha, "code_payload_files": 100, "ext_artifacts": {"overlay_files": oh}}, open(os.path.join(g, "der.json"), "w"))
new = [{"predictor": m, "profile": pr, "regime": "R0", "window": "W_E"} for m in ("RF_DT_N", "XGB_DT_N", "GRU_DT_N", "LSTM_DT_N") for pr in ("F1", "F2")]
json.dump({"event_cells_new": new, "event_cells_original": 18, "event_cells_total": 26, "base_registry_modified": False}, open(os.path.join(g, "reg.json"), "w"))
for i in range(30):
    ex_ = "e9_i7_run_P_S02_B0_%02d_X" % i; dd = os.path.join(hdd, "B0_J6_RUN_%s_20261213T000000Z" % ex_, "vm_out", "ctl_VM200"); os.makedirs(dd); lp = os.path.join(dd, "ledger_run.jsonl"); open(lp, "w").write("ledger %d\n" % i); h = sh(lp)
    man.append("%s  ./runs/%s/vm_out/ctl_VM200/ledger_run.jsonl" % (h, ex_)); open(os.path.join(hdd, "B0_J6_RUN_%s_20261213T000000Z" % ex_, "ARCHIVE_SHA256SUMS"), "w").write("%s  vm_out/ctl_VM200/ledger_run.jsonl\n" % h)
    open(os.path.join(dd, "results_run.jsonl"), "w").write("{}\n"); open(os.path.join(dd, "RUN_RESULT.json"), "w").write("{}")
    b0runs.append({"run_id": "B0_%02d" % i, "exec_id": ex_, "ledger": lp, "results": os.path.join(dd, "results_run.jsonl"), "run_result": os.path.join(dd, "RUN_RESULT.json"), "r2_status": "R2_COMPLETE"})
open(os.path.join(g, "MANIFEST.sha256"), "w").write("\n".join(man) + "\n"); open(os.path.join(g, "outbox.tgz"), "wb").write(b"x"); osha = sh(os.path.join(g, "outbox.tgz"))
PKG = "a" * 64; good = {"package_name": "dt_ext_x41_v01.tgz", "package_sha256": PKG, "decision": "APPROVED_FOR_EXECUTION", "decided_by": "operator", "decided_utc": "2026-12-13T19:00:00Z"}; json.dump(good, open(os.path.join(g, "appr.json"), "w"))
json.dump({"sums": sums_sha, "registry": sh(os.path.join(g, "reg.json")), "derivation_manifest": sh(os.path.join(g, "der.json")), "x41_package_sha256": PKG}, open(os.path.join(g, "pins.json"), "w")); json.dump(bh, open(os.path.join(g, "ab.json"), "w")); json.dump(oh, open(os.path.join(g, "ao.json"), "w"))
fx = os.path.join(wd, "fx"); st_ = os.path.join(pk, "vendor", "j4_stats.py"); subprocess.run([sys.executable, "-I", os.path.join(HERE, "synth_make.py"), fx, "ok", st_, sh(st_)], check=True)
c16 = os.path.join(fx, "config.json"); b0c = os.path.join(fx, "b0.json")
def wb0(path, runs=None): json.dump({"mode": "SYNTHETIC_TEST", "cells": cells, "runs": runs if runs is not None else b0runs}, open(path, "w"))
wb0(b0c)
def gate(over=None, tools=T2, out="dg.json"):
    args = {"sums": "sums", "registry": "reg.json", "derivation-manifest": "der.json", "x41-outbox": "outbox.tgz", "x41-manifest": "MANIFEST.sha256", "hdd-root": "hdd", "approval-record": "appr.json", "audited-base": "ab.json", "audited-overlay": "ao.json"}
    args = {k: os.path.join(g, v) for k, v in args.items()}; args.update({"x41-sha-expected": osha, "config": c16, "b0-config": b0c, "out": os.path.join(g, out)}); args.update(over or {})
    p = subprocess.run([sys.executable, "-I", os.path.join(tools, "j7_doc_gate.py")] + sum([["--" + k, v] for k, v in args.items()], []) + ["--test-pins", os.path.join(g, "pins.json")], capture_output=True, text=True); return p.stdout + p.stderr, p.returncode
o, rc = gate(); chk("F04 baseline synthetic gate PASS (incl. new checks)", rc == 0 and "DOC_GATE_PASS" in o)
G = json.load(open(os.path.join(g, "dg.json"))); nm = {c["check"] for c in G["checks"]}; chk("F04 new required checks recorded", {"NO_PLACEHOLDERS_IN_CONFIGS", "B0_RESULTS_ASSOCIATED_WITH_VERIFIED_LEDGERS", "STAT_PINS_BOUND_TO_VENDOR_AND_EVALUATOR_VERSION"} <= nm and set(BND.REQUIRED_CHECKS) <= nm)
chk("F04 evaluator tools + vendor digests recorded in the gate and match the package in use", G["tools"] == BND.tools_and_vendor_digests(T2)[0] and G["vendor"] == BND.tools_and_vendor_digests(T2)[1] and G["evaluator_version"] == "j7_eval_v04")
# approval records
shutil.copy(tpl[2], os.path.join(g, "appr_tpl.json")); o, rc = gate({"approval-record": os.path.join(g, "appr_tpl.json")}); chk("F04 unfilled approval-record TEMPLATE rejected", rc != 0 and "FAIL X41_APPROVAL_RECORD" in o)
for nm_, mod in (("placeholder decision", {"decision": "<de completat>"}), ("invalid decided_utc", {"decided_utc": "azi"}), ("empty decision", {"decision": ""}), ("placeholder decided_by", {"decided_by": "<operator>"})):
    json.dump(dict(good, **mod), open(os.path.join(g, "appr_x.json"), "w")); o, rc = gate({"approval-record": os.path.join(g, "appr_x.json")}); chk("F04 approval record rejected: " + nm_, rc != 0 and "FAIL X41_APPROVAL_RECORD" in o)
# placeholders in configs
cfg = json.load(open(c16)); cfg["runs"][0]["gt"] = "<GT>"; cp_ = os.path.join(fx, "config_ph.json"); json.dump(cfg, open(cp_, "w")); o, rc = gate({"config": cp_}); chk("F04 unfilled value in the C1-C6 configuration => gate FAIL", rc != 0 and "FAIL NO_PLACEHOLDERS_IN_CONFIGS" in o)
# ledger <-> results association
r2 = [dict(r) for r in b0runs]; r2[4]["results"] = r2[5]["results"]; bp = os.path.join(fx, "b0_assoc1.json"); wb0(bp, r2); o, rc = gate({"b0-config": bp}); chk("F04 results file not located with the verified ledger of its run => FAIL", rc != 0 and "FAIL B0_RESULTS_ASSOCIATED" in o)
r3 = [dict(r) for r in b0runs]; r3[7]["ledger"] = r3[8]["ledger"]; bp = os.path.join(fx, "b0_assoc2.json"); wb0(bp, r3); o, rc = gate({"b0-config": bp}); chk("F04 ledger not matching the manifest sha of its exec_id => FAIL", rc != 0 and "FAIL B0_RESULTS_ASSOCIATED" in o)
r4 = [dict(r) for r in b0runs]; r4[9] = dict(r4[10]); r4[9]["run_id"] = "dup"; bp = os.path.join(fx, "b0_assoc3.json"); wb0(bp, r4); o, rc = gate({"b0-config": bp}); chk("F04 duplicate / missing exec_id in the B0 configuration => FAIL", rc != 0 and "FAIL B0_RESULTS_ASSOCIATED" in o)
r5 = [{k: v for k, v in r.items() if k != "exec_id"} for r in b0runs]; bp = os.path.join(fx, "b0_assoc4.json"); wb0(bp, r5); o, rc = gate({"b0-config": bp}); chk("F04 B0 run without exec_id/ledger declaration => FAIL (no default association)", rc != 0 and "FAIL B0_RESULTS_ASSOCIATED" in o)
# statistical pins and evaluator version binding
cfg = json.load(open(c16)); cfg["pins"]["j4_stats_sha256"] = "0" * 64; cp_ = os.path.join(fx, "config_pin.json"); json.dump(cfg, open(cp_, "w")); o, rc = gate({"config": cp_}); chk("F04 statistical pin differing from the vendored j4_stats => gate FAIL", rc != 0 and "FAIL STAT_PINS_BOUND" in o)
def verify(tools_dir):
    code = "import sys; sys.path.insert(0, %r); import j7_bind as B; print(B.verify_docgate(%r, %r, %r, 'SYNTHETIC_TEST')[:2])" % (tools_dir, os.path.join(g, "dg.json"), c16, b0c); return subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True).stdout
gate(); chk("F04 gate valid for the evaluator version it was produced with", "(True" in verify(T2))
open(os.path.join(T2, "j7_ext.py"), "a").write("\n# tamper\n"); chk("F04 gate invalid once any evaluator tool changes (version binding)", "(False" in verify(T2) and "digests" in verify(T2))
shutil.copy(os.path.join(T, "j7_ext.py"), os.path.join(T2, "j7_ext.py")); chk("F04 gate valid again after restoring the tool", "(True" in verify(T2))
open(os.path.join(pk, "vendor", "PINS.json"), "a").write("\n"); chk("F04 gate invalid once the vendored pins file changes", "(False" in verify(T2))
shutil.copy(os.path.join(T, "..", "vendor", "PINS.json"), os.path.join(pk, "vendor", "PINS.json"))
# end-to-end F01/F02 in the evaluator output
d_ = os.path.join(wd, "ev"); p = subprocess.run([sys.executable, "-I", os.path.join(T, "j7_eval.py"), "--config", c16, "--out", d_, "--B", "100", "--workers", "2"], capture_output=True, text=True); chk("synthetic evaluation runs (v04)", p.returncode == 0 and "J7_DONE" in p.stdout)
R = json.load(open(os.path.join(d_, "J7_RESULT.json"))); ex = R["analyses"]["ALL"]["extended"]; chk("result version j7_eval_v04; tau+bound present with the per-run bound range", R["version"] == "j7_eval_v04" and "0.25+bound" in ex["tau_sensitivity"] and ex["tau_sensitivity"]["0.25+bound"]["bound_ns_min_max"] == [1000000, 1000000])
q = next(iter(ex["events"]["cells"].values()))["decision"]; chk("episode-based block present in the result, never more anticipated than the prediction level", q["episode_based"]["historical"]["anticipated"] <= q["historical"]["anticipated"] and sum(q["episode_based"]["operational"]["counts"].values()) == q["n_events_eligible"])
chk("c16 effective missing-slot total computable (F03)", J.c16_missing_total(json.load(open(c16))["runs"]) >= 0)
print("TESTS_V04 pass=%d fail=%d" % (ok, bad)); sys.exit(1 if bad else 0)
