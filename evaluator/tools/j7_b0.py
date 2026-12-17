#!/usr/bin/env python3
"""J7 B0 module v02 (benign-only, false-alarm evaluation; separate from C1-C6; NO AUPRC; never pooled with attack-bearing runs).
usage: python3 -I j7_b0.py --config CFG.json --out FILE
CFG: {"cells": [26 ids], "warmup_s": 60, "runs": [{"run_id","results","run_result","r2_status"(optional)}], "B": 2000}
Per run: TOTAL exposure (capture duration), STABLE exposure (expected grid seconds after warm-up), PREDICTIVELY ELIGIBLE exposure (stable seconds with an emitted, twin-valid, non-ABSTAIN prediction set = 1 s each), GRID COVERAGE (eligible / stable expected); MISS slots are counted
and are NOT negative predictions. Alarms = distinct ALARM EPISODES (first positive then refractory H=5 s per run, same rule as alarm_eval_v2), NOT positive cutoffs (reported separately). Rate = episodes / eligible hours.
CI: ratio-of-sums run bootstrap (resample runs with replacement, B draws, seed 20261204), percentile 2.5/97.5; method written into the result. Policies: decision, argmax_f1, precision_ge_0.8, recall_ge_0.8 (persisted decisions; nothing refitted)."""
import argparse, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import j7_ext as X
import j7_bind as BND
import j7_eval as JE
H_NS = 5 * 10**9; S = 10**9


def run_b0(C, confirmatory=True, expected=None):
    expected = expected or BND.EXPECTED_ACCOUNTING
    cells = C["cells"]; ids0 = [r["run_id"] for r in C["runs"]]
    if len(set(ids0)) != len(ids0): raise SystemExit("GATE_FAIL duplicate B0 run ids")
    if confirmatory:
        if len(ids0) != 30: raise SystemExit("GATE_FAIL B0 must have exactly 30 distinct runs (got %d)" % len(ids0))
        if len(cells) != 26 or len(set(cells)) != 26: raise SystemExit("GATE_FAIL B0 must declare exactly 26 distinct cells")
        if sorted(cells) != sorted(JE.all_cells()): raise SystemExit("GATE_FAIL B0 cell identifiers != the exact set of 26 registry identifiers")
        ph = BND.find_placeholders(C)
        if ph: raise SystemExit("GATE_FAIL B0 configuration contains unfilled template values: %s" % ph[:4])
        if not C.get("captured_population"): raise SystemExit("GATE_FAIL captured_population mandatory in CONFIRMATORY mode")
        P = json.load(open(C["captured_population"])); P = P["runs"] if isinstance(P, dict) else P; pid = [p["run_id"] if isinstance(p, dict) else p for p in P]
        if len(set(pid)) != len(pid) or set(pid) != set(ids0): raise SystemExit("GATE_FAIL B0 runs != captured/accepted population")
        for r in C["runs"]:
            if r.get("r2_status") not in ("R2_COMPLETE", "R2_EDGE_MISS") or not r.get("run_result"): raise SystemExit("GATE_FAIL B0 run %s: r2_status/run_result mandatory" % r["run_id"])
    cells = C["cells"]; warm = C.get("warmup_s", 60); per = {c: {p: [] for p in X.POLICIES} for c in cells}; cov = {}; ids = []
    for r in C["runs"]:
        ids.append(r["run_id"]); RR = json.load(open(r["run_result"])); rows = [json.loads(l) for l in open(r["results"]) if l.strip()]
        cs = [int(x["cutoff_ns"]) for x in rows]
        if len(set(cs)) != len(cs): raise SystemExit("GATE_FAIL duplicate cutoffs in %s" % r["run_id"])
        t0 = RR["t_capture_start_ns"]; t1 = RR["t_close_sources_ns"]; k0 = -(-t0 // S); k1 = t1 // S; exp = set(range(k0, k1 + 1)); have = {c // S for c in cs}
        if any(c % S for c in cs) or not have <= exp: raise SystemExit("GATE_FAIL cutoffs off grid/outside expected grid in %s" % r["run_id"])
        stable_exp = [k for k in exp if k * S >= t0 + warm * S]; miss_all = sorted(exp - have); miss_stable = [k for k in miss_all if k * S >= t0 + warm * S]
        elig = 0; ab = 0; nrows = {}
        order = sorted(rows, key=lambda x: x["cutoff_ns"]); last = {c: {p: -10**30 for p in X.POLICIES} for c in cells}; ep = {c: {p: 0 for p in X.POLICIES} for c in cells}; pos = {c: {p: 0 for p in X.POLICIES} for c in cells}; unav = {c: {p: 0 for p in X.POLICIES} for c in cells}
        for x in order:
            c_ = int(x["cutoff_ns"])
            if set(x["cells"]) != set(cells): raise SystemExit("GATE_FAIL cells set != registry in %s" % r["run_id"])
            if c_ < t0 + warm * S: continue
            n_ab = sum(1 for v in x["cells"].values() if v["decision"] == "ABSTAIN")
            if n_ab and n_ab != len(cells): raise SystemExit("GATE_FAIL ABSTAIN not common in %s" % r["run_id"])
            if not x["twin_valid"] or n_ab: ab += 1; continue
            elig += 1
            for c in cells:
                T = X.compact(x["cells"][c])
                for p in X.POLICIES:
                    v = T[X.PIDX[p]]
                    if v is None: unav[c][p] += 1; continue          # policy absent: explicitly UNAVAILABLE, never replaced by the main decision
                    if v:
                        pos[c][p] += 1
                        if c_ >= last[c][p] + H_NS: ep[c][p] += 1; last[c][p] = c_
        cap_s = (RR.get("capture") or {}).get("capture_s_actual") or (t1 - t0) / 1e9
        cov[r["run_id"]] = {"total_exposure_s": float(cap_s), "stable_expected_s": len(stable_exp), "eligible_s": elig, "abstain_stable_s": ab, "miss_slots_all": len(miss_all), "miss_slots_stable": len(miss_stable), "miss_positions": ["first" if k == k0 else "last" if k == k1 else "interior" for k in miss_all],
                            "coverage": elig / len(stable_exp) if stable_exp else None, "r2_status": r.get("r2_status")}
        for c in cells:
            for p in X.POLICIES: per[c][p].append((ep[c][p], pos[c][p], elig, unav[c][p]))
    # F03: R2 classification must agree with the effective missing slots; X41 accounting
    for rid_, v in cov.items():
        st = v["r2_status"]; mp = v["miss_positions"]
        if confirmatory and (st == "R2_COMPLETE" and v["miss_slots_all"] != 0 or st == "R2_EDGE_MISS" and not (mp and all(p in ("first", "last") for p in mp)) or st not in ("R2_COMPLETE", "R2_EDGE_MISS")):
            raise SystemExit("GATE_FAIL B0 run %s: r2_status %r inconsistent with effective missing slots %s" % (rid_, st, mp))
    n_edge = sum(1 for v in cov.values() if v["r2_status"] == "R2_EDGE_MISS"); n_miss = sum(v["miss_slots_all"] for v in cov.values())
    recon_b0 = {"runs": len(cov), "edge_miss_runs": n_edge, "missing_slots": n_miss, "miss_cell_opportunities": n_miss * len(cells), "expected": {"runs": expected["b0_runs"], "edge_miss_runs": expected["b0_edge_miss_runs"], "missing_slots": expected["b0_missing_slots"], "miss_cell_opportunities": expected["b0_missing_slots"] * expected["cells_per_slot"]}}
    recon_b0["concordant"] = (len(cov), n_edge, n_miss) == (expected["b0_runs"], expected["b0_edge_miss_runs"], expected["b0_missing_slots"])
    if confirmatory and not recon_b0["concordant"]: raise SystemExit("GATE_FAIL B0 accounting != X41 documented (30 runs, 7 edge-miss, 8 slots/208 MISS): %s" % recon_b0)
    tot = {k: sum(v[k] for v in cov.values() if v[k] is not None) for k in ("total_exposure_s", "stable_expected_s", "eligible_s", "miss_slots_all", "miss_slots_stable")}
    rng = np.random.default_rng(20261204); B = C.get("B", 2000); n = len(ids); out = {}
    for c in cells:
        out[c] = {}
        for p in X.POLICIES:
            A = np.array(per[c][p], dtype=float)
            if A[:, 3].sum() > 0:
                out[c][p] = {"status": "POLICY_UNAVAILABLE" if A[:, 3].sum() >= A[:, 2].sum() else "POLICY_PARTIALLY_UNAVAILABLE_NOT_EVALUATED", "rows_unavailable": int(A[:, 3].sum()), "rows_eligible": int(A[:, 2].sum())}; continue
            A = A[:, :3]; e = A[:, 0].sum(); h = A[:, 2].sum() / 3600.0; bs = []
            for _ in range(B):
                s = A[rng.integers(0, n, n)]; hh = s[:, 2].sum() / 3600.0; bs.append(s[:, 0].sum() / hh if hh > 0 else np.nan)
            bs = np.array(bs); rr = np.where(A[:, 2] > 0, A[:, 0] / np.maximum(A[:, 2] / 3600.0, 1e-12), np.nan)
            out[c][p] = {"alarm_episodes": int(e), "positive_cutoffs": int(A[:, 1].sum()), "eligible_hours": h, "episodes_per_hour": float(e / h) if h > 0 else None, "ci95_run_bootstrap_ratio_of_sums": [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))] if np.isfinite(bs).any() else None,
                         "per_run_episodes_per_hour": {"min": float(np.nanmin(rr)), "median": float(np.nanmedian(rr)), "max": float(np.nanmax(rr))}, "runs_with_zero_episodes": int((A[:, 0] == 0).sum())}
    return {"schema": "j7_b0/3", "mode": "CONFIRMATORY" if confirmatory else "SYNTHETIC_TEST", "confirmatory_valid": bool(confirmatory), "n_runs": n, "x41_reconciliation": recon_b0, "exposure_totals": {"total_s": tot["total_exposure_s"], "stable_expected_s": tot["stable_expected_s"], "predictively_eligible_s": tot["eligible_s"], "coverage": tot["eligible_s"] / tot["stable_expected_s"] if tot["stable_expected_s"] else None,
            "miss_slots_all": tot["miss_slots_all"], "miss_cell_opportunities_all": tot["miss_slots_all"] * len(cells), "miss_slots_stable": tot["miss_slots_stable"]}, "per_run": cov, "cells": out,
            "definitions": "alarm = distinct episode (first positive, refractory 5 s per run and per cell/policy); positive_cutoffs reported separately; MISS opportunities are not negative predictions; no AUPRC; not pooled with C1-C6; CI = run bootstrap of ratio of sums, B=%d, seed 20261204, percentile" % B,
            "limits": "B0 collected after C1-C6; limited benign diversity (single profile P_S02 / hw03 S02 path); alarms are observational (no accuracy claim)"}


def j6_total(c16, o, confirmatory=True, expected=None):
    """F03: total J6 accounting = C1-C6 declared missing slots + B0 effective missing slots; documented 27 slots / 702 MISS opportunities."""
    e = expected or BND.EXPECTED_ACCOUNTING; c16_slots = sum(len((r.get("grid") or {}).get("missing_k", [])) for r in c16["runs"]); b0s = o["x41_reconciliation"]["missing_slots"]; k = e["cells_per_slot"]
    d = {"c16_missing_slots": c16_slots, "b0_missing_slots": b0s, "total_slots": c16_slots + b0s, "total_miss_cell_opportunities": (c16_slots + b0s) * k, "expected": {"slots": e["c16_missing_slots"] + e["b0_missing_slots"], "miss_cell_opportunities": (e["c16_missing_slots"] + e["b0_missing_slots"]) * k}}
    d["concordant"] = d["total_slots"] == d["expected"]["slots"] and d["total_miss_cell_opportunities"] == d["expected"]["miss_cell_opportunities"]
    if confirmatory and not d["concordant"]: raise SystemExit("GATE_FAIL J6 total accounting != documented 27 slots / 702 MISS opportunities: %s" % d)
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True); ap.add_argument("--docgate"); ap.add_argument("--c16-config", help="C1-C6 configuration that the same documentary gate is bound to")
    a = ap.parse_args(); C = json.load(open(a.config)); mode = C.get("mode", "CONFIRMATORY")
    if mode not in ("CONFIRMATORY", "SYNTHETIC_TEST"): raise SystemExit("GATE_FAIL unknown mode")
    conf = mode == "CONFIRMATORY"
    if conf:
        if "allow_nonstandard_design" in C: raise SystemExit("GATE_FAIL allow_nonstandard_design refused in CONFIRMATORY mode")
        if not (a.docgate and a.c16_config): raise SystemExit("GATE_FAIL CONFIRMATORY B0 requires --docgate and --c16-config")
    if a.docgate:
        import j7_bind as BND
        ok_, why, _ = BND.verify_docgate(a.docgate, a.c16_config or a.config, a.config, "CONFIRMATORY" if conf else "SYNTHETIC_TEST")
        if not ok_: raise SystemExit("GATE_FAIL documentary gate: " + why)
    o = run_b0(C, conf)
    if a.c16_config: o["j6_total_reconciliation"] = j6_total(json.load(open(a.c16_config)), o, conf)
    json.dump(o, open(a.out, "w"), indent=1, sort_keys=True); print("B0_DONE", o["n_runs"], "runs", len(o["cells"]), "cells", mode)
