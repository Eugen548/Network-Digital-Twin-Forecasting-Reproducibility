"""Synthetic fixture generator for J7 tests (NO real data). python3 -I synth_make.py OUTDIR [--break gate]"""
import json, os, sys, random
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import j7_eval as J
out = sys.argv[1]; brk = sys.argv[2] if len(sys.argv) > 2 else ""
rng = random.Random(7); os.makedirs(out); runs = []
cells = J.all_cells(); skill = {"B_SCHED_OBS": 0.3, "M1": 0.8, "M2": 0.8, "M3": 1.0, "M4": 1.6, "RF": 0.9, "XGB": 0.9, "GRU": 1.0, "LSTM": 1.0, "RF_DT_N": 1.1, "XGB_DT_N": 1.1, "GRU_DT_N": 1.2, "LSTM_DT_N": 1.2}
stages = list(J.LB.STAGES)
for ci, cfg in enumerate(["C1", "C2", "C3", "C4", "C5", "C6"]):
    for j in range(4):
        rid = "P1-S0%d-VALIDATION-%05d" % ((1, 1, 3, 3, 4, 4)[ci], 9000 + ci * 10 + j); k0 = 1800000000 + ci * 1000 + j * 100; k1 = k0 + 59
        evs = sorted(rng.sample(range(k0 + 15, k1 - 8), 4)); gt = [{"timestamp_ns": e * 10**9 + rng.randint(300, 700) * 10**6, "stage": stages[1 + (i % 4)], "target": rng.choice(["VM221", "VM222"])} for i, e in enumerate(evs)]
        miss = [k0] if (ci % 3 == 0 and j == 0) else []
        res = []
        for k in range(k0, k1 + 1):
            if k in miss: continue
            c = k * 10**9; valid = k >= k0 + 5
            lb = J.LB.label_row(c, [(g["timestamp_ns"], g["stage"], g["target"]) for g in gt], gt[-1]["timestamp_ns"])
            cd = {}
            for cell in cells:
                m = cell.split("|")[0]
                if not valid: cd[cell] = {"raw_p": None, "calibrated": None, "decision": "ABSTAIN", "reason": "NOT_ELIGIBLE", "policies": {}}
                else:
                    z = skill[m] * (1 if lb["y_event"] else -1) + rng.gauss(0, 1.0); p = 1 / (1 + 2.718281828 ** (-z)); cd[cell] = {"raw_p": p, "calibrated": min(0.999, max(0.001, p * 0.9 + 0.05)), "decision": "ALARM" if p > .5 else "NO_ALARM",
                          "policies": {"argmax_f1": {"threshold": .5, "decision": "ALARM" if p > .5 else "NO_ALARM"}, "precision_ge_0.8": {"threshold": .8, "decision": "ALARM" if p > .8 else "NO_ALARM"}, "recall_ge_0.8": {"threshold": .3, "decision": "ALARM" if p > .3 else "NO_ALARM"}}}
            if brk == "abstain_noncommon" and k == k0 + 20 and rid.endswith("9000"): cd[cells[0]] = {"raw_p": None, "calibrated": None, "decision": "ABSTAIN", "reason": "X", "policies": {}}
            if brk == "cells" and k == k0 + 21 and rid.endswith("9000"): cd.pop(cells[3])
            sec = {}; nsec = {}
            for m in ["B_SCHED_OBS", "RF", "XGB"]:
                for prof in J.PROFILES:
                    sec["%s|%s|stage_first" % (m, prof)] = {"proba": [rng.random() for _ in range(5)]}; sec["%s|%s|target_abs" % (m, prof)] = {"proba": [rng.random(), rng.random()]}
            for m in ["M1", "M2", "M3", "M4", "GRU", "LSTM"]:
                for prof in J.PROFILES:
                    nsec[J.cell_id(m, prof)] = {"event": 0.5, "stage": [rng.random() for _ in range(5)], "target": [rng.random(), rng.random()], "hazard_logits": [(-1.0 + skill[m] * 0.8 * (1 if lb["y_event"] else -1) + rng.gauss(0, .5)) for _ in range(5)]}
            lat_ns = (1500 if (k % 97 == 0 and valid) else rng.randint(40, 300)) * 10**6
            res.append({"run": "rx", "cutoff_ns": c, "obs_class": "FULL", "twin_valid": valid, "cells": cd, "commit_done_utc_ns": c + 1_000_000 + lat_ns, "stages": {"t_cutoff_start_utc_ns": c}, "secondary": sec if valid else {}, "neural_secondary": nsec if valid else {}})
        d = os.path.join(out, rid); os.makedirs(d)
        open(os.path.join(d, "results_run.jsonl"), "w").write("\n".join(json.dumps(x) for x in res) + "\n"); open(os.path.join(d, "gt.jsonl"), "w").write("\n".join(json.dumps(x) for x in gt) + "\n")
        rr = {"vm_clock": {l: {"hosts": {"VM200": {"cs": {"half_rtt_ns": 700000.0, "offset_ns": 1000000.0 + (j % 2) * 1000}}}} for l in ("before", "during", "after")}, "t_capture_start_ns": k0 * 10**9, "plan": {"warmup_s": 5}}
        json.dump(rr, open(os.path.join(d, "RUN_RESULT.json"), "w"))
        with open(os.path.join(d, "hw01_resource_samples.jsonl"), "w") as f:
            for q in range(30): f.write(json.dumps({"t_ns": q * 10**9, "cpu": [1000 * q, 0, 500 * q, 8000 * q, 10 * q, 0, 5 * q], "mem_kb": ["MemTotal:       1000000 kB", "MemAvailable:   %d kB" % (600000 - q * 100)], "self": {"rss_pages": 5000 + q}}) + "\n")
        sp = os.path.join(d, "stats_modelA.json"); json.dump({"samples": [{"t_utc_ns": q * 10**9, "proc_utime": 0.5 * q, "proc_stime": 0.1 * q, "status": {"VmHWM": "%d kB" % (200000 + q * 100)}, "qsize": q % 3} for q in range(10)]}, open(sp, "w"))
        runs.append({"node_stats": {"modelA": sp}, "run_result": os.path.join(d, "RUN_RESULT.json"), "resources": os.path.join(d, "hw01_resource_samples.jsonl"), "run_id": rid, "configuration": cfg, "gt_clock": {"source_domain": "hw01_ref", "dest_domain": "hw01_ref", "file_domain": "dest", "shift_ns": 0, "bound_ns": 1000000, "basis": "synthetic: GT generated directly in cutoff domain"}, "results": os.path.join(d, "results_run.jsonl"), "ledger": "", "gt": os.path.join(d, "gt.jsonl"), "grid": {"k0": k0, "k1": k1, "missing_k": miss}, "r2_status": "R2_EDGE_MISS" if miss else "R2_COMPLETE", "companion": "v1" if (ci == 1 and j == 0) else "v2"})
json.dump({"j4_stats": sys.argv[3] if len(sys.argv) > 3 else "", "pins": {"j4_stats_sha256": sys.argv[4] if len(sys.argv) > 4 else "", "registry_cells": cells}, "runs": runs, "allow_nonstandard_design": True, "mode": "SYNTHETIC_TEST"}, open(os.path.join(out, "config.json"), "w"))
