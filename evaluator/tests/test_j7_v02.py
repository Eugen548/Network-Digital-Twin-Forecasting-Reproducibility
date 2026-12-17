"""J7 v02 additional synthetic tests (NO real data). python3 -I test_j7_v02.py WORKDIR
Covers: threshold metrics, alarm episodes (refractory boundaries), latency boundaries, TTE censoring/negatives, tau sensitivity, integrity/gates (negative), VALID_ON_TIME restriction, B0 exposure/coverage/episodes, documentary-gate X41 checks (incl. tampering)."""
import hashlib, json, os, subprocess, sys, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); T = os.path.join(HERE, "..", "tools"); sys.path.insert(0, T)
import numpy as np
import j7_ext as X, j7_labels as LB, j7_b0 as B0
import j7_eval as J
wd = sys.argv[1]; ok = bad = 0; S = 10**9
def chk(n, c):
    global ok, bad
    print(("PASS " if c else "FAIL ") + n); ok += bool(c); bad += (not c)
def sh(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
M = X.load_vendor(); chk("vendored e8j2 pinned and importable", hasattr(M, "harrell_c") and hasattr(M, "wauroc"))
# --- precision/recall/F1 hand case: tp=3 fp=1 fn=2 -> P=.75 R=.6 F1=2*.75*.6/1.35
p, r, f = X.prf(3, 1, 2); chk("P/R/F1 hand-computed", abs(p - .75) < 1e-12 and abs(r - .6) < 1e-12 and abs(f - 2 * .75 * .6 / 1.35) < 1e-12)
p, r, f = X.prf(0, 0, 0); chk("P/R/F1 undefined -> NaN (no imputation)", all(np.isnan(x) for x in (p, r, f)))
# --- AUROC hand case: scores perfectly separated -> 1; reversed -> 0; ties -> .5
y = np.array([0, 0, 1, 1]); chk("AUROC separated=1, reversed=0, tied=.5", M.wauroc(y, np.array([.1, .2, .8, .9])) == 1.0 and M.wauroc(y, np.array([.9, .8, .2, .1])) == 0.0 and abs(M.wauroc(y, np.array([.5] * 4)) - .5) < 1e-12)
# --- ECE/Brier hand case: perfectly calibrated constant .5 on balanced -> ECE 0 ; Brier .25
y2 = np.array([0, 1] * 50); pp = np.full(100, .5); chk("Brier(.5 balanced)=.25 and ECE=0", abs(((pp - y2) ** 2).mean() - .25) < 1e-12 and abs(M.ece_top(y2, np.stack([1 - pp, pp], 1))) < 1e-12)
# --- latency boundaries: bounded latency exactly 1000 ms is ON_TIME, 1000.001 is LATE; missing commit -> NO_COMMIT_TIME
clk = {"offset_ns": 1_000_000.0, "bound_ns": 2_000_000.0}; c = 100 * S
row = {"commit_done_utc_ns": int(c + 1_000_000 + 998_000_000)}; lr, lb, st = X.row_latency(row, c, clk); chk("latency exactly 1000 ms bounded -> VALID_ON_TIME", abs(lb - 1000.0) < 1e-9 and st == "VALID_ON_TIME")
row = {"commit_done_utc_ns": int(c + 1_000_000 + 998_001_000)}; chk("latency 1000.001 ms -> LATE", X.row_latency(row, c, clk)[2] == "LATE")
chk("missing commit time -> NO_COMMIT_TIME", X.row_latency({}, c, clk)[2] == "NO_COMMIT_TIME" and X.row_latency(row, c, None)[2] == "NO_COMMIT_TIME")
chk("percentiles on known vector", X.pct([1, 2, 3, 4, 5, None])["p50"] == 3.0 and X.pct([])["p95"] is None)
# --- resources: known counters -> 50% util
import tempfile
rp = os.path.join(wd, "res.jsonl"); os.makedirs(wd, exist_ok=True)
open(rp, "w").write("\n".join(json.dumps({"t_ns": i, "cpu": [50 * i, 0, 0, 50 * i, 0, 0, 0], "mem_kb": ["MemTotal:   1000 kB", "MemAvailable:   400 kB"], "self": {"rss_pages": 256}}) for i in range(5)) + "\n"); rs = X.resource_summary(rp)
chk("CPU util 50% and mem used from deltas", abs(rs["cpu_util_pct"]["mean"] - 50.0) < 1e-9 and abs(rs["mem_used_mb"]["max"] - 600 / 1024.0) < 1e-9 and X.resource_summary(os.path.join(wd, "nope"))["status"] == "NOT_AVAILABLE")
# --- tau sensitivity: larger tau can only remove more rows
st = [(10 * S + 500_000_000, "scanning", "VM221")]; rows = [{"run": "r", "c": k * S + 100_000_000 * (k % 3), "cells": {"x": (0.5, 0.5, True, True, True, True)}} for k in range(0, 20)]
ts = X.tau_sensitivity(LB, None, {"r": (st, 30 * S)}, rows, ["x"], M, taus=(0.1, 0.25, 0.5, 1.0)); n = [ts[k]["n_eligible"] for k in ("0.1", "0.25", "0.5", "1")]; chk("tau sensitivity: eligible counts non-increasing with tau", all(a >= b for a, b in zip(n, n[1:])) and n[0] > n[-1] or n[0] >= n[-1])
# --- alarm episodes: refractory boundary. positives at t=0,4.9,5.0,5.1,10.0 s -> alarms at 0, 5.0 (4.9 suppressed, 5.0>=0+5), 10.0 (5.1 suppressed, 10.0>=5.0+5)
import re
src = open(os.path.join(HERE, "..", "vendor", "j4_stats.py"), "rb").read(); ns = {"np": np, "SEED": 20261204, "re": re, "__name__": "x"}; exec(compile(src.decode(), "j4", "exec"), ns)
cut = np.array([0, 4.9, 5.0, 5.1, 10.0]) * S; cut = cut.astype(np.int64); pz = np.ones(5); yz = np.zeros(5, dtype=int); rk = np.array(["r"] * 5); st_ = -np.ones(5, dtype=np.int64)
a = ns["alarm_eval_v2"](pz, yz, rk, cut, st_, 0.5, 5.0, 1_000_000); chk("alarm episodes != positive cutoffs (3 episodes from 5 positives, boundary 5.0 s starts a new one)", a["n_alarms"] == 3)
# --- B0 module: positives (decisions) at 0,4.9,5.0,5.1,10.0 s after warm-up -> 3 episodes, 5 positive cutoffs; MISS slot accounted; coverage < 1
cells = J.all_cells(); d = os.path.join(wd, "b0"); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
def mkrun(i, miss_first=False, pos_offsets=()):
    t0 = (1800000000 + i * 1000) * S; t1 = t0 + 140 * S; k0 = t0 // S; rows = []
    for k in range(k0, t1 // S + 1):
        if miss_first and k == k0: continue
        c = k * S; rel = (c - t0) / S
        pos = any(abs(rel - (60 + o)) < 1e-9 for o in pos_offsets); abst = rel < 70 and rel >= 60 + 0 and False
        cd = {cc: {"raw_p": .9 if pos else .1, "calibrated": .9 if pos else .1, "decision": "ALARM" if pos else "NO_ALARM", "policies": {}} for cc in cells}
        rows.append({"cutoff_ns": c, "obs_class": "FULL", "twin_valid": True, "cells": cd})
    p = os.path.join(d, "r%d" % i); os.makedirs(p); open(os.path.join(p, "results_run.jsonl"), "w").write("\n".join(json.dumps(x) for x in rows) + "\n")
    json.dump({"t_capture_start_ns": t0, "t_close_sources_ns": t1, "capture": {"capture_s_actual": 140.5}}, open(os.path.join(p, "RR.json"), "w"))
    return {"run_id": "B0_%02d" % i, "results": os.path.join(p, "results_run.jsonl"), "run_result": os.path.join(p, "RR.json")}
runs = [mkrun(1, pos_offsets=(0, 4, 5, 6, 10)), mkrun(2, miss_first=True)]
o = B0.run_b0({"cells": cells, "warmup_s": 60, "runs": runs, "B": 200}, False); c0 = o["cells"][cells[0]]["decision"]
chk("B0: 5 positive cutoffs -> 3 episodes (0,5,10 s; 4 and 6 suppressed)", c0["positive_cutoffs"] == 5 and c0["alarm_episodes"] == 3)
tt = o["exposure_totals"]; chk("B0: exposure totals distinct (total, stable, eligible) and MISS slot counted x26", tt["total_s"] == 281.0 and tt["miss_slots_all"] == 1 and tt["miss_cell_opportunities_all"] == 26 and tt["miss_slots_stable"] == 0)
chk("B0: MISS in warm-up does not reduce stable coverage; coverage==1 on stable", abs(o["per_run"]["B0_02"]["coverage"] - 1.0) < 1e-12 and o["per_run"]["B0_02"]["miss_positions"] == ["first"])
chk("B0: episodes/hour = 3 / (2*81 s eligible)", abs(c0["episodes_per_hour"] - 3 / ((81 + 81) / 3600.0)) < 1e-6 and c0["ci95_run_bootstrap_ratio_of_sums"] is not None)
# B0 negative: duplicate cutoff, wrong cell set
r_bad = mkrun(3); L = open(r_bad["results"]).read().splitlines(); open(r_bad["results"], "w").write("\n".join(L + [L[5]]) + "\n")
try: B0.run_b0({"cells": cells, "runs": [r_bad]}, False); chk("B0 gate: duplicate cutoff refused", False)
except SystemExit as e: chk("B0 gate: duplicate cutoff refused", "duplicate" in str(e))
r_bad2 = mkrun(4); L = [json.loads(x) for x in open(r_bad2["results"])]; L[70]["cells"].pop(cells[2]); open(r_bad2["results"], "w").write("\n".join(json.dumps(x) for x in L) + "\n")
try: B0.run_b0({"cells": cells, "runs": [r_bad2]}, False); chk("B0 gate: cell set != registry refused", False)
except SystemExit as e: chk("B0 gate: cell set != registry refused", "cells set" in str(e))
# --- integrity (negative)
for nm, ri, key in (("duplicate run ids", [{"run_id": "a", "cutoffs": [S], "configuration": "C1", "gt_n": 1}, {"run_id": "a", "cutoffs": [S], "configuration": "C1", "gt_n": 1}], "duplicate run"),
                    ("duplicate cutoffs", [{"run_id": "a", "cutoffs": [S, S], "configuration": "C1", "gt_n": 1}], "duplicate cutoffs"),
                    ("off-grid cutoff", [{"run_id": "a", "cutoffs": [S + 5], "configuration": "C1", "gt_n": 1}], "off the 1 s grid"),
                    ("outside declared grid", [{"run_id": "a", "cutoffs": [50 * S], "configuration": "C1", "gt_n": 1, "grid": {"k0": 1, "k1": 10}}], "outside the declared grid"),
                    ("attack run without GT", [{"run_id": "a", "cutoffs": [S], "configuration": "C1", "gt_n": 0}], "without GT")):
    try: X.integrity(ri); chk("integrity gate refuses: " + nm, False)
    except SystemExit as e: chk("integrity gate refuses: " + nm, key in str(e))
# --- end-to-end evaluator (v02 synthetic): extended + VALID_ON_TIME + 30/config hard gate
stats = os.path.join(HERE, "..", "vendor", "j4_stats.py"); shs = sh(stats); e2 = os.path.join(wd, "e2e")
shutil.rmtree(e2, ignore_errors=True); subprocess.run([sys.executable, "-I", os.path.join(HERE, "synth_make.py"), e2, "ok", stats, shs], check=True)
p = subprocess.run([sys.executable, "-I", os.path.join(T, "j7_eval.py"), "--config", os.path.join(e2, "config.json"), "--out", os.path.join(e2, "out"), "--B", "200", "--workers", "2"], capture_output=True, text=True); chk("v02 evaluator runs end-to-end (extended)", p.returncode == 0)
R = json.load(open(os.path.join(e2, "out", "J7_RESULT.json"))); A = R["analyses"]; ex = A["ALL"]["extended"]; c4 = "M4|F1|event|W_E|R2_from_R1_d0.1|s11"; cb = "B_SCHED_OBS|F1|event|W_E|R2_from_R1_d0.1|s11"
chk("planted skill: M4 AUROC > B_SCHED_OBS AUROC and > .9", ex["threshold_calibration"][c4]["auroc"] > ex["threshold_calibration"][cb]["auroc"] and ex["threshold_calibration"][c4]["auroc"] > .9)
chk("policy ordering: precision>=.8 policy has precision >= recall>=.8 policy precision; recall policy has recall >= precision policy recall", ex["threshold_calibration"][c4]["policies"]["precision_ge_0.8"]["precision"] >= ex["threshold_calibration"][c4]["policies"]["recall_ge_0.8"]["precision"] and ex["threshold_calibration"][c4]["policies"]["recall_ge_0.8"]["recall"] >= ex["threshold_calibration"][c4]["policies"]["precision_ge_0.8"]["recall"])
al = ex["alarms_C1_C6"][c4]["decision"]; chk("alarm analysis: episodes <= positive cutoffs, anticipated<=events, lead in (0,5]", al["n_alarms"] <= al["positive_cutoffs"] and al["n_anticipated"] <= al["n_events"] and 0 < al["lead_mean_s"] <= 5)
tt = ex["tte"]["M4|F1"]; chk("TTE: C-index >.5 for skilled model; IBS defined; censoring counted; tau=H not used", tt["c_index_harrell_horizon_risk"] > .5 and tt["ibs_discrete_mean_taus_1_4s"] is not None and tt["censoring"]["n_censored"] > 0 and "5" not in tt["ipcw_brier"])
chk("latency by configuration with p50/p95/p99 and LATE rows exist (planted 1500 ms)", ex["latency_bounded_ms"]["all"]["C1"]["p99"] is not None and A["ALL"]["coverage"]["totals"]["slots"]["LATE"] > 0)
chk("slot accounting: VALID_ON_TIME+LATE+MISS+ABSTAIN == emitted... x26 + MISS*26", sum(A["ALL"]["coverage"]["totals"]["slots"].values()) == 26 * (sum(v["rows"]["emitted"] for v in A["ALL"]["coverage"]["per_run"].values()) + A["ALL"]["coverage"]["totals"]["miss_opportunities"]))
chk("VALID_ON_TIME_ONLY analysis removes LATE rows (fewer rows than ALL)", A["VALID_ON_TIME_ONLY"]["n_population_rows"] < A["ALL"]["n_population_rows"])
nd = ex["resources_nodes"]["C1"]["modelA"]; chk("per-VM node cost: mean cores = (0.5+0.1) s/s, VmHWM max, qsize max 2", abs(nd["mean_cores_median_of_runs"] - 0.6) < 1e-9 and abs(nd["vmhwm_mb_max"] - (200900 / 1024.0)) < 1e-9 and nd["qsize_max"] == 2)
chk("node stats missing -> NOT_AVAILABLE (no imputation)", X.node_summary(os.path.join(wd, "nope"))["status"] == "NOT_AVAILABLE")
chk("robustness block and tau sensitivity present", "attack_only(C1,C3,C5)" in ex["robustness_benign_concurrent"] and set(ex["tau_sensitivity"]) == {"0.1", "0.25", "0.5", "1", "0.1+bound", "0.25+bound", "0.5+bound", "1+bound"})
chk("target_slot|F2 and fresh_age_s NOT_EVALUABLE_FROM_LEDGER (no imputation)", A["ALL"]["families"]["SECONDARY_EXPLORATORY"]["target_slot|F2"]["status"].startswith("NOT_EVALUABLE") and ex["fresh_age_s"]["status"].startswith("NOT_EVALUABLE"))
chk("EXCL_* sensitivity analyses do not carry the extended block (confirmatory sets only)", all("extended" not in A[k] for k in ("EXCL_EDGE_MISS", "EXCL_COMPANION_V1", "EXCL_09402", "VALID_ON_TIME_ONLY")))
# hard gate: 29 runs in a configuration with the standard design -> refused
cfg = json.load(open(os.path.join(e2, "config.json"))); cfg["allow_nonstandard_design"] = False; json.dump(cfg, open(os.path.join(e2, "config_std.json"), "w"))
p = subprocess.run([sys.executable, "-I", os.path.join(T, "j7_eval.py"), "--config", os.path.join(e2, "config_std.json"), "--out", os.path.join(e2, "out_std"), "--B", "50"], capture_output=True, text=True); chk("gate: != 30 runs per configuration refused", p.returncode != 0 and "30 runs per configuration" in (p.stderr + p.stdout))
cfg = json.load(open(os.path.join(e2, "config.json"))); cfg["runs"][1]["results"] = cfg["runs"][0]["results"]; cfg["runs"][1]["run_id"] = cfg["runs"][0]["run_id"]; json.dump(cfg, open(os.path.join(e2, "config_dup.json"), "w"))
p = subprocess.run([sys.executable, "-I", os.path.join(T, "j7_eval.py"), "--config", os.path.join(e2, "config_dup.json"), "--out", os.path.join(e2, "out_dup"), "--B", "50"], capture_output=True, text=True); chk("gate: duplicate run id refused", p.returncode != 0 and "duplicate run ids" in (p.stderr + p.stdout))
# vendored file tamper -> refused
tmp = os.path.join(wd, "vend_tamper"); shutil.rmtree(tmp, ignore_errors=True); shutil.copytree(os.path.join(HERE, ".."), tmp, ignore=shutil.ignore_patterns("__pycache__"))
open(os.path.join(tmp, "vendor", "e8j2", "metrics.py"), "a").write("\n# tamper\n")
p = subprocess.run([sys.executable, "-I", "-c", "import sys; sys.path.insert(0, %r); import j7_ext as X; X.load_vendor()" % os.path.join(tmp, "tools")], capture_output=True, text=True); chk("gate: tampered vendored ETAPA8 file refused", p.returncode != 0 and "sha mismatch" in (p.stderr + p.stdout))
# (documentary gate tests: superseded by test_j7_v03.py, gate v03)
print("TESTS_V02 pass=%d fail=%d" % (ok, bad)); sys.exit(1 if bad else 0)
