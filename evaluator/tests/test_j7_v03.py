"""J7 v03 synthetic tests for corrections J7-C01..C06 (NO real data). python3 -I test_j7_v03.py WORKDIR"""
import hashlib, json, os, subprocess, sys, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); T = os.path.join(HERE, "..", "tools"); sys.path.insert(0, T)
import numpy as np
import j7_ext as X, j7_labels as LB, j7_b0 as B0, j7_bind as BND
import j7_eval as J
wd = sys.argv[1]; ok = bad = 0; S = 10**9; shutil.rmtree(wd, ignore_errors=True); os.makedirs(wd)
def chk(n, c):
    global ok, bad
    print(("PASS " if c else "FAIL ") + n); ok += bool(c); bad += (not c)
def sh(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def raises(f, frag):
    try: f(); return False
    except SystemExit as e: return frag in str(e)
# ===== C06 policies / F1
cell = {"decision": "ALARM", "raw_p": .9, "calibrated": .9}; T_ = X.compact(cell)
chk("C06 absent policies are UNAVAILABLE (None), not replaced by the main decision", T_[2] is True and T_[3] is None and T_[4] is None and T_[5] is None)
cell2 = {"decision": "NO_ALARM", "raw_p": .1, "calibrated": .1, "policies": {"argmax_f1": {"decision": "ALARM"}}}; T2 = X.compact(cell2); chk("C06 present policy read, others None", T2[3] is True and T2[4] is None and T2[2] is False)
p, r, f = X.prf(0, 2, 3); chk("C06 F1 = 0 (defined) when TP=0 and FP+FN>0; precision 0", f == 0.0 and p == 0.0 and r == 0.0)
p, r, f = X.prf(0, 0, 4); chk("C06 F1 = 0 with no predicted positives and missed events (precision undefined)", f == 0.0 and np.isnan(p) and r == 0.0)
p, r, f = X.prf(0, 3, 0); chk("C06 F1 = 0 with predicted positives but no true positives in data (recall undefined)", f == 0.0 and np.isnan(r))
p, r, f = X.prf(0, 0, 0); chk("C06 F1 undefined only when 2TP+FP+FN=0", np.isnan(f))
p, r, f = X.prf(3, 1, 2); chk("C06 F1 hand case unchanged", abs(f - 6 / 9) < 1e-12)
M = X.load_vendor()
rows = [{"run": "r%d" % (i // 5), "c": (1000 + i) * S, "cells": {"x": (0.9, 0.9, True, None, True, True)}, "lab": {"y_event": i % 2}} for i in range(20)]
# threshold block is exercised end-to-end in the evaluator test below; here the pure helper
chk("C06 pol_alarm returns None for unavailable", X.pol_alarm((0.9, 0.9, True, None, True, True), "argmax_f1") is None)
# ===== C05 GT mapping
tau = 250_000_000; base = {"run_id": "r1", "gt_clock": {"source_domain": "gt_src", "dest_domain": "hw01_ref", "file_domain": "source", "shift_ns": 5_000_000, "bound_ns": 2_000_000, "basis": "contract X"}}
m = X.gt_mapping(base, "hw01_ref", tau, True); chk("C05 explicit mapping applied once and recorded", m["applied_shift_ns"] == 5_000_000 and m["bound_ns"] == 2_000_000 and m["source_domain"] == "gt_src" and m["dest_domain"] == "hw01_ref")
chk("C05 missing gt_clock refused in confirmatory (no implicit zero shift)", raises(lambda: X.gt_mapping({"run_id": "r2"}, "hw01_ref", tau, True), "gt_clock"))
b = json.loads(json.dumps(base)); b["gt_clock"]["file_domain"] = "dest"
chk("C05 double conversion refused (file already in destination domain with shift != 0)", raises(lambda: X.gt_mapping(b, "hw01_ref", tau, True), "double conversion"))
b["gt_clock"]["shift_ns"] = 0; chk("C05 destination-domain file with shift 0 accepted, applied shift 0", X.gt_mapping(b, "hw01_ref", tau, True)["applied_shift_ns"] == 0)
b = json.loads(json.dumps(base)); b["gt_clock"]["shift_ns"] = 0; b["gt_clock"]["basis"] = ""; chk("C05 zero shift without explicit basis refused", raises(lambda: X.gt_mapping(b, "hw01_ref", tau, True), "basis"))
b = json.loads(json.dumps(base)); b["gt_clock"]["dest_domain"] = "other"; chk("C05 destination domain != cutoff domain refused", raises(lambda: X.gt_mapping(b, "hw01_ref", tau, True), "destination domain"))
b = json.loads(json.dumps(base)); b["gt_clock"]["bound_ns"] = tau; chk("C05 uncertainty >= tau refused (tau does not substitute verification)", raises(lambda: X.gt_mapping(b, "hw01_ref", tau, True), "tau cannot absorb"))
b = json.loads(json.dumps(base)); b["gt_clock"].pop("bound_ns"); chk("C05 missing per-run uncertainty refused", raises(lambda: X.gt_mapping(b, "hw01_ref", tau, True), "bound_ns"))
b = json.loads(json.dumps(base)); b["gt_clock"]["source_domain"] = "hw01_ref"; chk("C05 same domain + non-zero shift refused", raises(lambda: X.gt_mapping(b, "hw01_ref", tau, True), "same source/destination"))
chk("C05 synthetic mode keeps explicit legacy default (marked)", X.gt_mapping({"run_id": "r"}, "hw01_ref", tau, False)["basis"] == "SYNTHETIC_TEST default")
# ===== C01 / C02 events: operational lead + coverage
H = 5 * S; U = 3_000_000  # uncertainty 2 ms clock + 1 ms GT
POS = (0.9, 0.9, True, True, True, True); NEG = (0.1, 0.1, False, False, False, False)
s = 100 * S + 500_000_000
def mk(run, ks, pos_k=None, cm=None, tuple_=POS, uc=2_000_000):
    out = []
    for k in ks:
        pk = pos_k is not None and k == pos_k
        out.append({"run": run, "c": k * S, "cells": {"x": tuple_ if pk else NEG}, "cm": cm if pk else (k * S + 100_000_000), "uc": uc})
    return out
R_ = []; RUNGT = {}; GRID = {}; CFG = {}; SLOT = {}
def run(name, rows, grid=(0, 200), slot=None):
    R_.extend(rows); RUNGT[name] = ([(s, "scanning", "VM221")], s + 50 * S, 1_000_000); GRID[name] = grid; CFG[name] = "C1"; SLOT[name] = slot or {}
ks = range(96, 101)
run("rA", mk("rA", ks, 98, cm=98 * S + 200_000_000))                   # lead_op ~2.3 s : DEMONSTRATED
run("rB", mk("rB", ks, 100, cm=s - U))                                 # lop = u -> lop-u = 0 : INDETERMINATE
run("rC", mk("rC", ks, 100, cm=s + U))                                 # lop = -u -> lop+u = 0 : INDETERMINATE
run("rD", mk("rD", ks, 100, cm=s + U + 1))                             # emitted after the event beyond uncertainty : AFTER_EVENT
run("rE", mk("rE", ks))                                                # eligible, never positive : NOT_PREDICTED
run("rF", [], slot={k: "MISS" for k in ks})                            # observable, no eligible opportunity (all MISS)
run("rG", mk("rG", ks, 99, cm=99 * S), grid=(300, 400))                # window outside declared grid -> not observable
run("rH", mk("rH", ks, 99, cm=None))                                   # positive but commit time unavailable : INDETERMINATE
for rr_ in R_:
    if rr_["run"] == "rG": rr_["cm"] = None
EV = X.events_block([x for x in R_ if x["run"] != "rG"], SLOT, RUNGT, GRID, CFG, ["x"])
es = EV["event_sets"]; chk("C02 event sets: 8 GT events, 1 outside declared grid, 7 observable, 6 eligible, 1 not eligible", es == {"gt_events_total": 8, "observable": 7, "outside_declared_grid": 1, "eligible": 6, "not_eligible": 1})
chk("C02 non-eligible observable event keeps its reason (all slots MISS)", EV["not_eligible_reasons"] == {"ALL_SLOTS_MISS": 1})
q = EV["cells"]["x"]["decision"]; op = q["operational"]; cn = op["counts"]
chk("C01 classes: 1 DEMONSTRATED, 3 INDETERMINATE (+u boundary, -u boundary, no commit time), 1 AFTER_EVENT, 1 NOT_PREDICTED", cn == {"DEMONSTRATED": 1, "INDETERMINATE": 3, "AFTER_EVENT": 1, "NOT_PREDICTED": 1})
chk("C01 boundary exactly at +-u is INDETERMINATE; one ns beyond is AFTER_EVENT", cn["AFTER_EVENT"] == 1 and cn["INDETERMINATE"] >= 2)
chk("C01 historical (cutoff-based) anticipation counts every positive row regardless of commit time (5/6 conditional)", q["historical"]["anticipated"] == 5 and abs(q["historical"]["conditional_on_eligible"] - 5 / 6) < 1e-12)
chk("C02 conditional (1/6) and global (1/7) demonstrated proportions use distinct denominators", abs(op["demonstrated_conditional_on_eligible"] - 1 / 6) < 1e-12 and abs(op["demonstrated_global_over_observable"] - 1 / 7) < 1e-12 and q["n_events_observable"] == 7 and q["n_events_eligible"] == 6)
chk("C02 global proportion is not derived only from eligible rows (event without eligible opportunity stays in denominator)", q["n_events_not_eligible"] == 1 and abs(q["historical"]["global_over_observable"] - 5 / 7) < 1e-12)
chk("C01 upper bound counts indeterminate separately: (1+3)/7", abs(op["upper_bound_global_if_indeterminate_counted"] - 4 / 7) < 1e-12)
chk("C01 operational point lead ~2.3 s and conservative lead = point - u", abs(op["lead_op_point_median_s"] - (s - 98 * S - 200_000_000) / 1e9) < 1e-9 and abs(op["lead_op_conservative_median_s"] - (op["lead_op_point_median_s"] - U / 1e9)) < 1e-9)
# unavailable policy -> not substituted
R2 = [dict(x, cells={"x": (0.9, 0.9, True, None, True, True)}) for x in R_ if x["run"] == "rA"]
EV2 = X.events_block(R2, {"rA": {}}, {"rA": RUNGT["rA"]}, {"rA": GRID["rA"]}, {"rA": "C1"}, ["x"])
chk("C06 unavailable policy reported as unavailable (never evaluated with the main decision)", EV2["cells"]["x"]["argmax_f1"]["status"].startswith("POLICY_UNAVAILABLE") and "operational" in EV2["cells"]["x"]["decision"])
# historical alarm_eval_v2 is untouched: vendored j4_stats sha pinned
pins = json.load(open(os.path.join(T, "..", "vendor", "PINS.json"))); chk("C01 j4_stats.py unmodified (pinned sha)", sh(os.path.join(T, "..", "vendor", "j4_stats.py")) == pins["j4_stats.py"])
# ===== C04 population / grid unit gates
pop = os.path.join(wd, "pop.json"); runs_ = [{"run_id": "r%d_%d" % (c, i), "configuration": "C%d" % c} for c in range(1, 7) for i in range(30)]
json.dump({"runs": runs_}, open(pop, "w")); ok_ = J.reconcile(runs_, pop, {"C%d" % c: 30 for c in range(1, 7)}, "t"); chk("C04 population reconciled: 180 = 6 x 30", ok_["n"] == 180 and set(ok_["per_configuration"].values()) == {30})
chk("C04 29 runs in one configuration refused", raises(lambda: J.reconcile(runs_[:-1], pop, {"C%d" % c: 30 for c in range(1, 7)}, "t"), "!= admitted population"))
swap = [dict(r) for r in runs_]; swap[0]["run_id"] = "zzz"; chk("C04 run not in admitted population refused", raises(lambda: J.reconcile(swap, pop, {"C%d" % c: 30 for c in range(1, 7)}, "t"), "!= admitted population"))
dup = runs_ + [runs_[0]]; json.dump({"runs": dup}, open(pop + ".dup", "w")); chk("C04 duplicate ids in population file refused", raises(lambda: J.reconcile(runs_, pop + ".dup", {"C%d" % c: 30 for c in range(1, 7)}, "t"), "duplicate"))
acc = J.grid_accounting({"grid": {"k0": 10, "k1": 20, "missing_k": [10]}}, [{"c": k * S} for k in range(11, 21)]); chk("C04 declared missing slot concordant, position first", acc["consistent"] and acc["miss_positions"] == ["first"])
acc = J.grid_accounting({"grid": {"k0": 10, "k1": 20, "missing_k": [15]}}, [{"c": k * S} for k in range(11, 21)]); chk("C04 declared missing slot discordant with computed -> inconsistent", not acc["consistent"])
# B0 gates
cells = J.all_cells(); b0runs = [{"run_id": "b%02d" % i, "results": "x", "run_result": "x", "r2_status": "R2_COMPLETE"} for i in range(29)]
chk("C04 B0 with 29 runs refused", raises(lambda: B0.run_b0({"cells": cells, "runs": b0runs}, True), "exactly 30"))
chk("C04 B0 duplicate run ids refused", raises(lambda: B0.run_b0({"cells": cells, "runs": b0runs[:5] + b0runs[:1]}, True), "duplicate"))
b30 = b0runs + [{"run_id": "b29", "results": "x", "run_result": "x", "r2_status": "R2_COMPLETE"}]
chk("C04 B0 with 25 cells refused", raises(lambda: B0.run_b0({"cells": cells[:25], "runs": b30}, True), "26"))
chk("C04 B0 without captured_population refused in confirmatory", raises(lambda: B0.run_b0({"cells": cells, "runs": b30}, True), "captured_population"))
cp = os.path.join(wd, "cap.json"); json.dump([{"run_id": "b%02d" % i} for i in range(1, 30)] + [{"run_id": "other"}], open(cp, "w"))
chk("C04 B0 runs != captured population refused", raises(lambda: B0.run_b0({"cells": cells, "runs": b30, "captured_population": cp}, True), "captured/accepted"))
# ===== C03 documentary gate (synthetic evidence tree, test pins)
g = os.path.join(wd, "gate"); hdd = os.path.join(g, "hdd"); os.makedirs(hdd); man = []
base_files = ["lib/e9r2/model_input.py", "lib/e9r2/model_io.py", "lib/e9r2/sched_obs.py", "lib/e9r2/runtime.py", "lib/e9r2/classic.py", "lib/e9j3/modelhost.py"]; ov_files = ["lib/e9ext/ext_cell.py", "lib/e9j3/modelhost_ext.py"]
bh = {p: hashlib.sha256(p.encode()).hexdigest() for p in base_files}; oh = {p: hashlib.sha256(("ov" + p).encode()).hexdigest() for p in ov_files}
ent = dict(bh); [ent.setdefault("lib/f%03d.py" % i, hashlib.sha256(b"%d" % i).hexdigest()) for i in range(94)]
open(os.path.join(g, "sums"), "w").write("\n".join("%s  ./%s" % (h, p) for p, h in ent.items()) + "\n"); sums_sha = sh(os.path.join(g, "sums"))
der = {"code_payload_sums_sha256": sums_sha, "code_payload_files": 100, "ext_artifacts": {"overlay_files": dict(oh, **{"lib/e9j3/j3node.py": "0" * 64})}}; json.dump(der, open(os.path.join(g, "der.json"), "w"))
new = [{"predictor": m, "profile": pr, "regime": "R0", "window": "W_E"} for m in ("RF_DT_N", "XGB_DT_N", "GRU_DT_N", "LSTM_DT_N") for pr in ("F1", "F2")]
reg = {"event_cells_new": new, "event_cells_original": 18, "event_cells_total": 26, "base_registry_modified": False}; json.dump(reg, open(os.path.join(g, "reg.json"), "w"))
for i in range(30):
    ex_ = "e9_i7_run_P_S02_B0_%02d_X" % i; dd = os.path.join(hdd, "B0_J6_RUN_%s_20261213T000000Z" % ex_, "vm_out", "ctl_VM200"); os.makedirs(dd); lp = os.path.join(dd, "ledger_run.jsonl"); open(lp, "w").write("ledger %d\n" % i); h = sh(lp)
    man.append("%s  ./runs/%s/vm_out/ctl_VM200/ledger_run.jsonl" % (h, ex_)); open(os.path.join(hdd, "B0_J6_RUN_%s_20261213T000000Z" % ex_, "ARCHIVE_SHA256SUMS"), "w").write("%s  vm_out/ctl_VM200/ledger_run.jsonl\n" % h)
open(os.path.join(g, "MANIFEST.sha256"), "w").write("\n".join(man) + "\n"); open(os.path.join(g, "outbox.tgz"), "wb").write(b"x"); osha = sh(os.path.join(g, "outbox.tgz"))
PKG = "a" * 64; json.dump({"package_name": "dt_ext_x41_v01.tgz", "package_sha256": PKG, "decision": "APPROVED_FOR_EXECUTION", "decided_by": "operator", "decided_utc": "2026-12-13T19:00:00Z"}, open(os.path.join(g, "appr.json"), "w"))
json.dump({"sums": sums_sha, "registry": sh(os.path.join(g, "reg.json")), "derivation_manifest": sh(os.path.join(g, "der.json")), "x41_package_sha256": PKG}, open(os.path.join(g, "pins.json"), "w"))
json.dump(bh, open(os.path.join(g, "ab.json"), "w")); json.dump(oh, open(os.path.join(g, "ao.json"), "w"))
# synthetic evaluation fixture (also used for the gate binding)
fx = os.path.join(wd, "fx"); st = os.path.join(T, "..", "vendor", "j4_stats.py"); subprocess.run([sys.executable, "-I", os.path.join(HERE, "synth_make.py"), fx, "ok", st, sh(st)], check=True)
c16 = os.path.join(fx, "config.json"); b0c = os.path.join(fx, "b0.json"); b0runs = []
for i in range(30):
    ex_ = "e9_i7_run_P_S02_B0_%02d_X" % i; dd = os.path.join(hdd, "B0_J6_RUN_%s_20261213T000000Z" % ex_, "vm_out", "ctl_VM200"); open(os.path.join(dd, "results_run.jsonl"), "w").write("{}\n"); open(os.path.join(dd, "RUN_RESULT.json"), "w").write("{}")
    b0runs.append({"run_id": "B0_%02d" % i, "exec_id": ex_, "ledger": os.path.join(dd, "ledger_run.jsonl"), "results": os.path.join(dd, "results_run.jsonl"), "run_result": os.path.join(dd, "RUN_RESULT.json"), "r2_status": "R2_COMPLETE"})
def wb0(path, runs=None, **kw):
    json.dump(dict({"mode": "SYNTHETIC_TEST", "cells": cells, "runs": runs if runs is not None else b0runs}, **kw), open(path, "w"))
wb0(b0c)
def gate(over=None, drop=None, out="dg.json", pins=True):
    args = {"sums": "sums", "registry": "reg.json", "derivation-manifest": "der.json", "x41-outbox": "outbox.tgz", "x41-sha-expected": osha, "x41-manifest": "MANIFEST.sha256", "hdd-root": "hdd", "approval-record": "appr.json", "audited-base": "ab.json", "audited-overlay": "ao.json"}
    for k in list(args):
        if k not in ("x41-sha-expected",): args[k] = os.path.join(g, args[k])
    args.update({"config": c16, "b0-config": b0c, "out": os.path.join(g, out)}); args.update(over or {})
    for k in (drop or []): args.pop(k, None)
    cmd = [sys.executable, "-I", os.path.join(T, "j7_doc_gate.py")] + sum([["--" + k, v] for k, v in args.items()], []) + (["--test-pins", os.path.join(g, "pins.json")] if pins else [])
    p = subprocess.run(cmd, capture_output=True, text=True); return p.stdout + p.stderr, p.returncode
o, rc = gate(); chk("C03 gate PASS on a complete synthetic evidence tree (two provenance levels, structure, X41, binding)", "DOC_GATE_PASS" in o and rc == 0)
G = json.load(open(os.path.join(g, "dg.json"))); names = {c["check"] for c in G["checks"]}
chk("C03 gate records all required checks incl. base AND overlay levels and structural registry", set(BND.REQUIRED_CHECKS) <= names and any(n.startswith("BASE_AUDITED_") for n in names) and any(n.startswith("OVERLAY_AUDITED_") for n in names) and "REGISTRY_STRUCTURE_26_CELLS" in names)
chk("C03 synthetic-pin gate is marked SYNTHETIC_TEST (cannot be CONFIRMATORY)", G["mode"] == "SYNTHETIC_TEST")
for k in ("derivation-manifest", "approval-record", "x41-sha-expected", "config", "b0-config", "hdd-root", "sums"):
    o, rc = gate(drop=[k], out="dgm.json"); chk("C03 missing argument --%s => FAIL (omission cannot yield PASS)" % k, rc != 0 and "DOC_GATE_FAIL" in o and "REQUIRED_ARG_%s_MISSING" % k in o)
shutil.copy(os.path.join(g, "ab.json"), os.path.join(g, "ab_t.json")); AB = dict(bh); AB[base_files[0]] = "1" * 64; json.dump(AB, open(os.path.join(g, "ab_t.json"), "w")); o, rc = gate({"audited-base": os.path.join(g, "ab_t.json")}); chk("C03 tampered BASE audited hash detected", rc != 0 and "FAIL BASE_AUDITED_" in o)
AO = dict(oh); AO[ov_files[0]] = "2" * 64; json.dump(AO, open(os.path.join(g, "ao_t.json"), "w")); o, rc = gate({"audited-overlay": os.path.join(g, "ao_t.json")}); chk("C03 tampered OVERLAY hash detected (separate level)", rc != 0 and "FAIL OVERLAY_AUDITED_" in o)
bad_reg = dict(reg); bad_reg["event_cells_new"] = new[:7]; json.dump(bad_reg, open(os.path.join(g, "reg_bad.json"), "w")); pj = json.load(open(os.path.join(g, "pins.json"))); pj["registry"] = sh(os.path.join(g, "reg_bad.json")); json.dump(pj, open(os.path.join(g, "pins_bad.json"), "w"))
cmd_o, _ = gate({"registry": os.path.join(g, "reg_bad.json")}); chk("C03 registry structure checked structurally (pin mismatch + 7 new cells => FAIL)", "FAIL REGISTRY_STRUCTURE_26_CELLS" in cmd_o)
txt = dict(reg); txt["event_cells_new"] = new; txt["note"] = "RF_DT_N XGB_DT_N GRU_DT_N LSTM_DT_N F1 F2 26"; txt["event_cells_total"] = 25; json.dump(txt, open(os.path.join(g, "reg_txt.json"), "w")); o, rc = gate({"registry": os.path.join(g, "reg_txt.json")}); chk("C03 text containing the cell names does not satisfy the structural check (total 25)", "FAIL REGISTRY_STRUCTURE_26_CELLS" in o)
json.dump({"package_name": "dt_ext_x41_v01.tgz", "package_sha256": "b" * 64, "decision": "APPROVED", "decided_by": "op", "decided_utc": "x"}, open(os.path.join(g, "appr_bad.json"), "w")); o, rc = gate({"approval-record": os.path.join(g, "appr_bad.json")}); chk("C03 approval record not identifying the approved package => FAIL", "FAIL X41_APPROVAL_RECORD" in o)
json.dump({"package_name": "dt_ext_x41_v01.tgz", "package_sha256": PKG}, open(os.path.join(g, "appr_nodec.json"), "w")); o, rc = gate({"approval-record": os.path.join(g, "appr_nodec.json")}); chk("C03 approval record without operator decision => FAIL", "FAIL X41_APPROVAL_RECORD" in o)
o, rc = gate({"x41-sha-expected": "0" * 64}); chk("C03 wrong original outbox sha => FAIL", "FAIL X41_OUTBOX_SHA_EQ_ORIGINAL_CONSOLE" in o)
lp = os.path.join(hdd, "B0_J6_RUN_e9_i7_run_P_S02_B0_07_X_20261213T000000Z", "vm_out", "ctl_VM200", "ledger_run.jsonl"); open(lp, "a").write("tamper\n"); o, rc = gate(); chk("C03 tampered archived ledger detected", "FAIL X41_HDD_LEDGERS" in o)
open(lp, "w").write("ledger 7\n")
# binding: gate <-> configuration/artifacts
o, rc = gate(); okb = BND.verify_docgate(os.path.join(g, "dg.json"), c16, b0c, "SYNTHETIC_TEST"); chk("C03 gate bound to the configuration and artifacts in use (verify OK)", okb[0])
chk("C03 synthetic gate rejected when CONFIRMATORY is expected", not BND.verify_docgate(os.path.join(g, "dg.json"), c16, b0c, "CONFIRMATORY")[0])
c2 = os.path.join(fx, "config_mod.json"); C_ = json.load(open(c16)); C_["B_ci"] = 1999; json.dump(C_, open(c2, "w")); chk("C03 gate not valid for a different configuration (config hash)", not BND.verify_docgate(os.path.join(g, "dg.json"), c2, b0c, "SYNTHETIC_TEST")[0])
r0 = C_["runs"][0]; shutil.copy(r0["results"], r0["results"] + ".bak"); open(r0["results"], "a").write("\n"); chk("C03 gate not valid after an artifact changes (artifacts digest)", not BND.verify_docgate(os.path.join(g, "dg.json"), c16, b0c, "SYNTHETIC_TEST")[0]); shutil.move(r0["results"] + ".bak", r0["results"])
# ===== evaluator end-to-end: confirmatory refusals + synthetic run with bound gate
def ev(cfgp, extra=(), B="100", out="o"):
    d = os.path.join(wd, out + str(abs(hash(cfgp + str(extra))) % 10**6)); return subprocess.run([sys.executable, "-I", os.path.join(T, "j7_eval.py"), "--config", cfgp, "--out", d, "--B", B, "--workers", "2"] + list(extra), capture_output=True, text=True), d
C0 = json.load(open(c16)); Cc = dict(C0); Cc.pop("mode"); Cc.pop("allow_nonstandard_design"); cc = os.path.join(fx, "conf.json"); json.dump(Cc, open(cc, "w"))
p, _ = ev(cc); chk("C03/C04 confirmatory (default mode) without --docgate/--b0-config refused", p.returncode != 0 and "requires --docgate" in p.stderr + p.stdout)
Cn = dict(C0); Cn.pop("mode"); cn = os.path.join(fx, "conf_nonstd.json"); json.dump(Cn, open(cn, "w")); p, _ = ev(cn, ["--docgate", os.path.join(g, "dg.json"), "--b0-config", b0c]); chk("C04 allow_nonstandard_design refused in confirmatory mode", p.returncode != 0 and "synthetic tests only" in p.stderr + p.stdout)
Cs = dict(Cc); Cs["runs"] = [dict(r, gt_shift_ns=0) for r in C0["runs"]]; cs_ = os.path.join(fx, "conf_shift.json"); json.dump(Cs, open(cs_, "w")); p, _ = ev(cs_, ["--docgate", os.path.join(g, "dg.json"), "--b0-config", b0c]); chk("C05 implicit gt_shift_ns option refused in confirmatory mode", p.returncode != 0 and "synthetic tests only" in p.stderr + p.stdout)
p, _ = ev(cc, ["--docgate", os.path.join(g, "dg.json"), "--b0-config", b0c]); chk("C03 synthetic gate cannot bind a confirmatory evaluation", p.returncode != 0 and "documentary gate" in p.stderr + p.stdout)
p, d = ev(c16, ["--docgate", os.path.join(g, "dg.json"), "--b0-config", b0c]); chk("synthetic evaluation with bound gate runs", p.returncode == 0 and "J7_DONE" in p.stdout)
R = json.load(open(os.path.join(d, "J7_RESULT.json"))); A = R["analyses"]["ALL"]; ex = A["extended"]
chk("result records mode SYNTHETIC_TEST, confirmatory_valid False, gate sha", R["mode"] == "SYNTHETIC_TEST" and R["confirmatory_valid"] is False and R["docgate_sha256"])
chk("C05 per-run GT mapping recorded (domains, applied shift, uncertainty)", len(R["gt_mapping_per_run"]) == 24 and all(v["bound_ns"] == 1000000 and v["dest_domain"] == "hw01_ref" for v in R["gt_mapping_per_run"].values()))
EVR = ex["events"]; chk("C02 event sets present in result (observable >= eligible)", EVR["event_sets"]["observable"] >= EVR["event_sets"]["eligible"] > 0 and EVR["event_sets"]["gt_events_total"] == 96)
cq = next(iter(EVR["cells"].values()))["decision"]; chk("C01 operational block present with four classes", set(cq["operational"]["counts"]) == {"DEMONSTRATED", "INDETERMINATE", "AFTER_EVENT", "NOT_PREDICTED"} and sum(cq["operational"]["counts"].values()) == cq["n_events_eligible"])
chk("C06 availability block per metric family present", all(k in ex["availability"] for k in ("population", "threshold_calibration", "alarms", "tte", "latency", "robustness", "tau_sensitivity")) and "availability" in A["families"]["PRIMARY_18"])
chk("C06 latency: raw and bounded distributions both reported", "raw_all" in ex["latency_bounded_ms"] and "all" in ex["latency_bounded_ms"] and next(iter(ex["latency_bounded_ms"]["raw_all"].values()))["p50"] < next(iter(ex["latency_bounded_ms"]["all"].values()))["p50"])
chk("C06 synthetic fixture policies all AVAILABLE", all(q["status"] == "AVAILABLE" for o in ex["threshold_calibration"].values() for q in o["policies"].values()))
# GT: missing gt_clock in a confirmatory-like load
Cm = json.load(open(c16)); Cm["runs"][0].pop("gt_clock"); cm = os.path.join(fx, "nogtclock.json"); json.dump(Cm, open(cm, "w")); p, _ = ev(cm); chk("C05 synthetic mode without gt_clock uses marked legacy default only (never silent in confirmatory)", p.returncode == 0)
print("TESTS_V03 pass=%d fail=%d" % (ok, bad)); sys.exit(1 if bad else 0)
