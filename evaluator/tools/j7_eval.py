#!/usr/bin/env python3
"""J7 evaluator (candidate, pin B). Evaluates the LIVE R2 ledgers of the 180 attack-bearing J6 runs per the frozen J5 protocol.
Reuses ETAPA8 j4_stats.py UNCHANGED (loaded by exec exactly as ETAPA8 j4_eval.py does; sha pinned): kernels wauprc_*, wmacro, holm, run_weights_strat, paired, boot_event, boot_macro.
Tested ONLY on synthetic/development data before pin B. Never reads testing data. No fits, no training.
usage: python3 -I j7_eval.py --config CONFIG.json --out OUTDIR [--B 10000] [--workers 2]
CONFIG: {"j4_stats": path, "pins": {"j4_stats_sha256": ..., "registry_cells": [26 identifiers] }, "runs": [{"run_id", "configuration", "results", "ledger", "gt", "grid": {"k0": s, "k1": s, "missing_k": [s...]}, "r2_status", "companion": "v1|v2", "tags": [..]}]}
GT file: JSONL lines {"timestamp_ns": int (cutoff clock domain), "stage": str, "target": str}. The mapping of GT timestamps to the cutoff clock domain is performed BEFORE (existing gt_contract); tau (0.25 s) >> hw03 bound (~0.03 s) absorbs the clock uncertainty (documented assumption, checked in the J7 documentary gate)."""
import argparse, concurrent.futures as cf, hashlib, json, math, os, re, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import j7_labels as LB
import j7_ext as X
SEED = 20261204
MODELS9 = ["B_SCHED_OBS", "M1", "M2", "M3", "M4", "RF", "XGB", "GRU", "LSTM"]
DTN = ["RF_DT_N", "XGB_DT_N", "GRU_DT_N", "LSTM_DT_N"]
PROFILES = ["F1", "F2"]
PRIMARY = [("M2", "M1"), ("M3", "M1"), ("M4", "M1"), ("M4", "M2"), ("M4", "M3"), ("M4", "RF"), ("M4", "XGB"), ("M4", "GRU"), ("M4", "LSTM")]
DTEXT = [("RF_DT_N", "RF"), ("XGB_DT_N", "XGB"), ("GRU_DT_N", "GRU"), ("LSTM_DT_N", "LSTM")]
E_M4DT = [("M4", d) for d in DTN]
BSCHED = [("M1", "B_SCHED_OBS"), ("M4", "B_SCHED_OBS")]
CELLSUF = "event|W_E|R2_from_R1_d0.1|s11"
SHA = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
JL = lambda p: [json.loads(l) for l in open(p) if l.strip()]


def cell_id(m, prof):
    return "%s|%s|%s" % (m, prof, CELLSUF)


def all_cells():
    return [cell_id(m, p) for m in MODELS9 + DTN for p in PROFILES]


def load_stats(path, pin):
    src = open(path, "rb").read()
    if hashlib.sha256(src).hexdigest() != pin:
        raise SystemExit("GATE_FAIL j4_stats sha mismatch")
    ns = {"np": np, "SEED": SEED, "re": re, "__name__": "j4_stats_ns"}
    exec(compile(src.decode(), "j4_stats.py", "exec"), ns)      # same mechanism as ETAPA8 j4_eval.py (exec of the pinned file)
    return ns


# ------------------------------------------------------------------ loading and accounting
NEUTRAL = ("event", "stage", "target", "hazard_logits")
CONF = True; CUT_DOM = "hw01_ref"   # set by main(): CONFIRMATORY unless the config says SYNTHETIC_TEST


def load_run(r, expected_cells, taus=None):
    """returns rows (one per emitted cutoff, COMPACT cells) + GT starts (shifted into the cutoff clock domain by the declared gt_shift_ns) + E; fails the gate if any set does not hold exactly the 26 cells."""
    res = JL(r["results"]); gt = JL(r["gt"]) if r.get("gt") else []
    gtm = X.gt_mapping(r, CUT_DOM, tau_ns=250_000_000, confirmatory=CONF); sh = gtm["applied_shift_ns"]
    starts = sorted((int(g["timestamp_ns"]) + sh, g.get("stage"), g.get("target")) for g in gt)
    E = starts[-1][0] if starts else None
    clk = X.clock_offsets(json.load(open(r["run_result"]))) if r.get("run_result") else None
    exp = set(expected_cells); rows = []
    for x in sorted(res, key=lambda z: z["cutoff_ns"]):
        if set(x["cells"]) != exp:
            raise SystemExit("GATE_FAIL cells set != registry at run %s cutoff %s" % (r["run_id"], x["cutoff_ns"]))
        ab = sum(1 for v in x["cells"].values() if v["decision"] == "ABSTAIN")
        if ab and ab != len(exp):
            raise SystemExit("GATE_FAIL ABSTAIN not common at run %s cutoff %s (%d/26)" % (r["run_id"], x["cutoff_ns"], ab))
        lr, lb, st = X.row_latency(x, int(x["cutoff_ns"]), clk)
        rows.append({"c": int(x["cutoff_ns"]), "obs": x["obs_class"], "valid": bool(x["twin_valid"]) and not ab, "cells": {c: X.compact(v) for c, v in x["cells"].items()} if (bool(x["twin_valid"]) and not ab) else {},
                     "sec": {k: {"proba": v["proba"]} for k, v in (x.get("secondary") or {}).items()}, "nsec": {k: {q: v[q] for q in NEUTRAL if q in v} for k, v in (x.get("neural_secondary") or {}).items()},
                     "lat": (lr, lb, st), "cm": (int(x.get("commit_done_utc_ns", (x.get("stages") or {}).get("commit_done_utc_ns")) - clk["offset_ns"]) if (clk and x.get("commit_done_utc_ns", (x.get("stages") or {}).get("commit_done_utc_ns")) is not None) else None), "uc": (clk["bound_ns"] if clk else None)})
    return rows, starts, E, clk, gtm


def grid_accounting(r, rows):
    g = r.get("grid") or {}
    if not g:
        return {"expected": None, "emitted": len(rows), "miss": None}
    exp = list(range(g["k0"], g["k1"] + 1)); have = {x["c"] // 10**9 for x in rows}
    miss = sorted(set(exp) - have)
    return {"expected": len(exp), "emitted": len(rows), "miss": len(miss), "missing_k": miss, "declared_missing_k": sorted(g.get("missing_k", [])), "consistent": miss == sorted(g.get("missing_k", [])),
            "miss_positions": ["first" if k == g["k0"] else "last" if k == g["k1"] else "interior" for k in miss]}


def build_population(runs, expected_cells, restrict_on_time=False):
    """one common population for ALL 26 cells: emitted cutoffs, twin_valid, all 26 cells non-ABSTAIN, label-eligible (m_event). RV = all valid rows with labels (TTE/tau use it).
    Cell-slot accounting per run (x26): VALID_ON_TIME, LATE (bounded latency vs 1000 ms), NO_COMMIT_TIME, MISS (grid), ABSTAIN; label-state ROW counts: CENSORED, TIME_AMBIGUOUS."""
    R = []; RV = []; RUNGT = {}; cov = {"per_run": {}, "totals": {}, "gt_mapping": {}}; tot = {}; SLOT = {}; GRID = {}; CFG = {}
    for r in runs:
        rows, starts, E, clk, gtm = load_run(r, expected_cells); RUNGT[r["run_id"]] = (starts, E, gtm["bound_ns"]); cov["gt_mapping"][r["run_id"]] = gtm; CFG[r["run_id"]] = r["configuration"]
        if r.get("grid"): GRID[r["run_id"]] = (r["grid"]["k0"], r["grid"]["k1"])
        SLOT[r["run_id"]] = {}
        acc = grid_accounting(r, rows)
        n = {"emitted": len(rows), "abstain": 0, "censored": 0, "time_ambiguous": 0, "eligible_event": 0, "no_gt": 0, "valid_on_time": 0, "late": 0, "no_commit_time": 0}
        for x in rows:
            if not x["valid"]:
                n["abstain"] += 1; SLOT[r["run_id"]][x["c"] // 10**9] = "ABSTAIN"; continue
            n[{"VALID_ON_TIME": "valid_on_time", "LATE": "late", "NO_COMMIT_TIME": "no_commit_time"}[x["lat"][2]]] += 1
            if restrict_on_time and x["lat"][2] != "VALID_ON_TIME":
                continue
            if E is None:
                n["no_gt"] += 1; SLOT[r["run_id"]][x["c"] // 10**9] = "NO_GT"; continue
            lb = LB.label_row(x["c"], starts, E)
            n["censored"] += lb["state"] == "CENSORED"; n["time_ambiguous"] += lb["amb"]
            RV.append({"run": r["run_id"], "cfg": r["configuration"], "c": x["c"], "cells": x["cells"], "nsec": x["nsec"], "lab": lb})
            if not lb["m_event"]:
                SLOT[r["run_id"]][x["c"] // 10**9] = "AMBIG" if lb["amb"] else "CENSORED_OR_OTHER"; continue
            SLOT[r["run_id"]][x["c"] // 10**9] = "ELIG"
            n["eligible_event"] += 1
            R.append({"run": r["run_id"], "cfg": r["configuration"], "c": x["c"], "cells": x["cells"], "sec": x["sec"], "nsec": x["nsec"], "lab": lb, "cm": x["cm"], "uc": x["uc"]})
        miss = acc["miss"] or 0
        n["slots"] = {"VALID_ON_TIME": n["valid_on_time"] * 26, "LATE": n["late"] * 26, "NO_COMMIT_TIME": n["no_commit_time"] * 26, "MISS": miss * 26, "ABSTAIN": n["abstain"] * 26}
        for k, v in n["slots"].items(): tot[k] = tot.get(k, 0) + v
        cov["per_run"][r["run_id"]] = {"grid": acc, "rows": n, "configuration": r["configuration"], "r2_status": r.get("r2_status")}
    cov["totals"] = {"slots": tot, "runs": len(runs), "miss_opportunities": sum((v["grid"]["miss"] or 0) for v in cov["per_run"].values())}
    cov["totals"]["miss_cell_opportunities"] = cov["totals"]["miss_opportunities"] * 26
    return R, RV, RUNGT, cov, SLOT, GRID, CFG


# ------------------------------------------------------------------ statistics (j4_stats kernels, unchanged)
_S = None


def _w_event(t):
    return _S["boot_event"](t)


def event_vectors(S, R, B, workers):
    """bootstrap vectors for ALL 26 cells, computed ONCE per analysis on the common population (same row order, same resamples for every cell)."""
    rk = np.array([x["run"] for x in R]); cf_ = np.array([x["cfg"] for x in R]); y = np.array([x["lab"]["y_event"] for x in R]); tasks = []
    for prof in PROFILES:
        for m in MODELS9 + DTN:
            p = np.array([x["cells"][cell_id(m, prof)][0] for x in R], dtype=np.float64)
            tasks.append(((m, prof), y, p, rk, cf_, B))
    S["SEED"] = SEED; global _S; _S = S
    if workers > 1:
        import multiprocessing as mp
        with cf.ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex:
            outs = list(ex.map(_w_event, tasks))
    else:
        outs = [S["boot_event"](t) for t in tasks]
    return {k: (v, o) for k, v, o in outs}, rk, cf_


def event_family(S, V, rk, cf_, name, pairs, profiles):
    """paired STRAT_FIXED (and ORIG/UNSTRAT_FIXED as sensitivity) contrasts from the cached vectors; Holm within the family."""
    rows = []
    for prof in profiles:
        for a, b in pairs:
            (va, oa), (vb, ob) = V[(a, prof)], V[(b, prof)]
            res = {"a": a, "b": b, "profile": prof}
            for meth in ("STRAT_FIXED", "UNSTRAT_FIXED", "ORIG"):
                res[meth] = S["paired"](va[meth], vb[meth], oa[meth], ob[meth])
            res["auprc_a"] = oa["STRAT_FIXED"]; res["auprc_b"] = ob["STRAT_FIXED"]
            rows.append(res)
    for meth in ("STRAT_FIXED", "UNSTRAT_FIXED", "ORIG"):
        adj = S["holm"]([r_[meth]["p_two_sided"] for r_ in rows])
        for r_, a_ in zip(rows, adj):
            r_[meth]["p_holm"] = None if math.isnan(a_) else float(a_)
    return {"name": name, "n_pairs": len(rows), "n_rows": int(len(rk)), "n_runs": int(len(set(rk))), "design": S["design_of"](rk, cf_), "pairs": rows}


def macro_family(S, R, name, pairs, task, prof, B, workers):
    """stage_first / target_abs macro-F1 from the argmax of the persisted probabilities (neural_secondary 'stage'/'target', classical 'secondary' proba)."""
    ykey, mkey, labels = ("y_stage", "m_stage", [0, 1, 2, 3, 4]) if task == "stage_first" else ("y_target", "m_target", [0, 1])
    sub = [x for x in R if x["lab"][mkey]]
    if not sub:
        return {"name": name, "status": "NO_ROWS"}

    def pred(x, m):
        if m in ("B_SCHED_OBS", "RF", "XGB"):
            k = "%s|%s|%s" % (m, prof, task if task == "stage_first" else "target_abs"); d = x["sec"].get(k)
            return None if d is None else int(np.argmax(d["proba"]))
        d = x["nsec"].get(cell_id(m, prof)); key = "stage" if task == "stage_first" else "target"
        return None if d is None else int(np.argmax(d[key]))
    mods = sorted({m for pr in pairs for m in pr})
    ok = [x for x in sub if all(pred(x, m) is not None for m in mods)]
    if not ok:
        return {"name": name, "status": "NO_COMMON_ROWS"}
    rk = np.array([x["run"] for x in ok]); cf_ = np.array([x["cfg"] for x in ok]); y = np.array([x["lab"][ykey] for x in ok])
    S["SEED"] = SEED; V = {}
    for m in mods:
        pr_ = np.array([pred(x, m) for x in ok]); k, v, o = S["boot_macro"](((m,), y, pr_, labels, rk, cf_, B)); V[m] = (v, o)
    rows = []
    for a, b in pairs:
        (va, oa), (vb, ob) = V[a], V[b]; rows.append({"a": a, "b": b, "profile": prof, "task": task, "STRAT_FIXED": S["paired"](va["STRAT_FIXED"], vb["STRAT_FIXED"], oa["STRAT_FIXED"], ob["STRAT_FIXED"])})
    adj = S["holm"]([r_["STRAT_FIXED"]["p_two_sided"] for r_ in rows])
    for r_, a_ in zip(rows, adj):
        r_["STRAT_FIXED"]["p_holm"] = None if math.isnan(a_) else float(a_)
    return {"name": name, "n_rows": len(ok), "n_runs": int(len(set(rk))), "pairs": rows}


def run_all(S, runs, expected_cells, B, workers, extended=False, restrict_on_time=False, B_ci=2000):
    R, RV, RUNGT, cov, SLOT, GRID, CFG = build_population(runs, expected_cells, restrict_on_time)
    out = {"coverage": cov, "families": {}}
    if not R:
        out["status"] = "NO_ROWS"; return out
    V, rk, cf_ = event_vectors(S, R, B, workers)
    out["cells_auprc"] = {"%s|%s" % k: v[1]["STRAT_FIXED"] for k, v in V.items()}
    for nm, pr in (("PRIMARY_18", PRIMARY), ("DTEXT_8", DTEXT), ("EXPL_M4_vs_DTN_8", E_M4DT), ("EXPL_BSCHED_4", BSCHED)):
        out["families"][nm] = event_family(S, V, rk, cf_, nm, pr, PROFILES)
    sec = {}
    for prof in PROFILES:
        pr = [p for p in PRIMARY if all(m in MODELS9 for m in p) and p[0] != "B_SCHED_OBS"]
        for task in ("stage_first", "target_abs"):
            if task == "target_abs" and prof == "F2":
                sec["target_slot|F2"] = {"status": "NOT_EVALUABLE_FROM_LEDGER", "reason": "slot_map not persisted in ledger; reconstructible only by offline causal replay (X26), to be reported separately as NOT LIVE if done"}
                continue
            sec["%s|%s" % (task, prof)] = macro_family(S, R, "SEC_%s_%s" % (task, prof), pr, task, prof, B, workers)
    out["families"]["SECONDARY_EXPLORATORY"] = sec
    for fnm, F in out["families"].items():
        if isinstance(F, dict) and "pairs" in F: F["availability"] = {"rows_eligible_event": len(R), "runs": len({x["run"] for x in R}), "miss_cell_opportunities": cov["totals"]["miss_cell_opportunities"], "cell_slots": cov["totals"]["slots"]}
    out["n_population_rows"] = len(R)
    if extended:
        M = X.load_vendor(); cells = all_cells(); ex = {}
        ex["threshold_calibration"] = X.threshold_block(M, R, cells, B_ci)
        ex["alarms_C1_C6"] = X.alarm_block(S, R, RUNGT, cells)
        ex["tte"] = X.tte_block(M, RV, ["M1", "M2", "M3", "M4", "GRU", "LSTM"], PROFILES)
        ex["robustness_benign_concurrent"] = X.robustness_block(M, R, cells)
        ex["tau_sensitivity"] = X.tau_sensitivity(LB, None, RUNGT, [x for x in RV], cells, M)
        ex["events"] = X.events_block(R, SLOT, RUNGT, GRID, CFG, cells)
        ex["fresh_age_s"] = {"status": "NOT_EVALUABLE_FROM_LEDGER", "reason": "not persisted; offline causal replay would be reported separately as not live"}
        lat_all = {}; lat_st = {}; lat_raw = {}; lat_raw_st = {}; res = {}; nodes = {}
        for r in runs:
            rows, _, _, clk, _g = load_run(r, expected_cells); cfg = r["configuration"]
            lat_all.setdefault(cfg, []).extend(x["lat"][1] for x in rows if x["lat"][1] is not None); lat_raw.setdefault(cfg, []).extend(x["lat"][0] for x in rows if x["lat"][0] is not None)
            if r.get("run_result"):
                RR = json.load(open(r["run_result"])); t_w = RR["t_capture_start_ns"] + RR["plan"]["warmup_s"] * 10**9 if "plan" in RR and "warmup_s" in RR["plan"] else None
                lat_st.setdefault(cfg, []).extend(x["lat"][1] for x in rows if x["lat"][1] is not None and (t_w is None or x["c"] >= t_w)); lat_raw_st.setdefault(cfg, []).extend(x["lat"][0] for x in rows if x["lat"][0] is not None and (t_w is None or x["c"] >= t_w))
            if r.get("resources"):
                res.setdefault(cfg, []).append(X.resource_summary(r["resources"]))
            for nd, pth in sorted((r.get("node_stats") or {}).items()):
                nodes.setdefault(cfg, {}).setdefault(nd, []).append(X.node_summary(pth))
        ex["latency_bounded_ms"] = {"all": {k: X.pct(v) for k, v in sorted(lat_all.items())}, "steady_or_post_warmup": {k: X.pct(v) for k, v in sorted(lat_st.items())},
                                    "raw_all": {k: X.pct(v) for k, v in sorted(lat_raw.items())}, "raw_steady_or_post_warmup": {k: X.pct(v) for k, v in sorted(lat_raw_st.items())}, "definition": "scheduled grid cutoff -> durable commit (VM200 commit time minus pairwise offset) + pairwise clock bound; deadline 1000 ms"}
        ex["resources_hw01"] = {k: {"n_runs": len(v), "cpu_util_pct_mean_of_runs": float(np.mean([q["cpu_util_pct"]["mean"] for q in v if q.get("cpu_util_pct", {}).get("mean") is not None] or [float("nan")])), "cpu_util_pct_max": max([q["cpu_util_pct"]["max"] for q in v if q.get("cpu_util_pct", {}).get("max") is not None] or [None]) if any(q.get("cpu_util_pct", {}).get("max") is not None for q in v) else None,
                                   "mem_used_mb_max": max([q["mem_used_mb"]["max"] for q in v if q.get("mem_used_mb", {}).get("max") is not None] or [None]) if any(q.get("mem_used_mb", {}).get("max") is not None for q in v) else None} for k, v in sorted(res.items())}
        ex["resources_nodes"] = {cfg: {nd: {"n_runs": len(v), "mean_cores_median_of_runs": float(np.median([q["mean_cores"] for q in v if q.get("mean_cores") is not None] or [float("nan")])), "vmhwm_mb_max": max([q["vmhwm_mb_max"] for q in v if q.get("vmhwm_mb_max") is not None] or [None]) if any(q.get("vmhwm_mb_max") is not None for q in v) else None, "qsize_max": max([q["qsize_max"] for q in v if "qsize_max" in q] or [None]) if any("qsize_max" in q for q in v) else None} for nd, v in sorted(d.items())} for cfg, d in sorted(nodes.items())}
        nruns = len({x["run"] for x in R}); tot = cov["totals"]["slots"]
        ex["availability"] = {"population": {"rows_eligible_event": len(R), "runs": nruns, "cell_slots": tot, "miss_cell_opportunities": cov["totals"]["miss_cell_opportunities"]},
                              "threshold_calibration": {"rows": len(R), "runs": nruns, "policy_unavailable_cells": sorted({c for c, o in ex["threshold_calibration"].items() for p, q in o["policies"].items() if q.get("status") != "AVAILABLE"})},
                              "alarms": {"rows": len(R), "events_observable": ex["events"]["event_sets"]["observable"], "events_eligible": ex["events"]["event_sets"]["eligible"]},
                              "tte": {k: {"n_rows_used": v.get("n_rows_used"), "status": v.get("status", "OK")} for k, v in ex["tte"].items()},
                              "latency": {"rows_with_commit_time": sum(v["n"] for v in ex["latency_bounded_ms"]["all"].values()), "late_cell_slots": tot.get("LATE", 0), "no_commit_time_cell_slots": tot.get("NO_COMMIT_TIME", 0)},
                              "robustness": {"rows": len(R)}, "tau_sensitivity": {"rows_valid": len(RV)}}
        out["extended"] = ex
    return out


def c16_missing_total(runs):
    return sum((grid_accounting(r, [{"c": int(x["cutoff_ns"])} for x in JL(r["results"])]).get("miss") or 0) for r in runs)


def reconcile(runs, pop_path, want_per_cfg, label):
    """population reconciliation (C04): the evaluated runs must be exactly the admitted (C1-C6) / captured-accepted (B0) population: same distinct run ids and configurations."""
    P = json.load(open(pop_path)); P = P["runs"] if isinstance(P, dict) else P; want = {(p["run_id"], p["configuration"]) for p in P}; got = {(r["run_id"], r["configuration"]) for r in runs}
    if len(want) != len(P): raise SystemExit("GATE_FAIL %s population file has duplicate run ids" % label)
    if want != got: raise SystemExit("GATE_FAIL %s runs != admitted population: only_in_population=%s only_in_config=%s" % (label, sorted(want - got)[:4], sorted(got - want)[:4]))
    cf = {}
    for _, c in want: cf[c] = cf.get(c, 0) + 1
    if cf != want_per_cfg: raise SystemExit("GATE_FAIL %s population per configuration %s != %s" % (label, cf, want_per_cfg))
    return {"n": len(want), "per_configuration": cf, "population_file_sha256": __import__("j7_bind").sha_file(pop_path)}


def main():
    global CONF, CUT_DOM
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True); ap.add_argument("--B", type=int, default=10000); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--b0-config", help="B0 configuration (mandatory in CONFIRMATORY mode: bound by the documentary gate)"); ap.add_argument("--docgate", help="DOCGATE.json (mandatory in CONFIRMATORY mode)")
    a = ap.parse_args(); C = json.load(open(a.config)); os.makedirs(a.out, exist_ok=False)
    import j7_bind as BND
    t0 = time.time(); gates = []; mode = C.get("mode", "CONFIRMATORY")
    if mode not in ("CONFIRMATORY", "SYNTHETIC_TEST"): raise SystemExit("GATE_FAIL unknown mode %r" % mode)
    CONF = (mode == "CONFIRMATORY"); CUT_DOM = C.get("cutoff_domain", "hw01_ref"); dgsha = None
    if CONF:
        for k in ("allow_nonstandard_design", "gt_shift_ns", "gt_bound_ns"):
            if k in C or any(k in r for r in C["runs"]): raise SystemExit("GATE_FAIL option %r is for synthetic tests only and is refused in CONFIRMATORY mode" % k)
        if not (a.docgate and a.b0_config): raise SystemExit("GATE_FAIL CONFIRMATORY mode requires --docgate and --b0-config")
        okd, why, dgsha = BND.verify_docgate(a.docgate, a.config, a.b0_config, "CONFIRMATORY")
        if not okd: raise SystemExit("GATE_FAIL documentary gate: " + why)
        gates.append(("docgate_pass_bound_to_config_and_artifacts", True))
        if not (C.get("extended", True) and C.get("run_sensitivity", True)) or C.get("B_ci", 2000) < 2000: raise SystemExit("GATE_FAIL extended/sensitivity analyses and B_ci>=2000 are mandatory in CONFIRMATORY mode")
        if a.B != 10000: raise SystemExit("GATE_FAIL CONFIRMATORY mode requires B=10000 (J5 v06)")
    elif a.docgate:
        okd, why, dgsha = BND.verify_docgate(a.docgate, a.config, a.b0_config or a.config, "SYNTHETIC_TEST")
        if not okd: raise SystemExit("GATE_FAIL documentary gate (synthetic): " + why)
    S = load_stats(C["j4_stats"], C["pins"]["j4_stats_sha256"]); gates.append(("j4_stats_sha_pin", True))
    exp = sorted(C["pins"]["registry_cells"]); ok26 = (exp == sorted(all_cells())); gates.append(("registry_26_cells_equal_expected", ok26))
    if not ok26:
        json.dump({"gates": gates, "verdict": "GATE_FAIL"}, open(os.path.join(a.out, "J7_RESULT.json"), "w"), indent=1); raise SystemExit("GATE_FAIL registry")
    runs = C["runs"]; cfgs = {}; ids = [r["run_id"] for r in runs]
    if len(set(ids)) != len(ids): raise SystemExit("GATE_FAIL duplicate run ids")
    for r in runs: cfgs[r["configuration"]] = cfgs.get(r["configuration"], 0) + 1
    ok30 = all(v == 30 for v in cfgs.values()) and sorted(cfgs) == ["C1", "C2", "C3", "C4", "C5", "C6"]; gates.append(("runs_per_config_30", ok30 or (not CONF and C.get("allow_nonstandard_design", False))))
    if not gates[-1][1]: raise SystemExit("GATE_FAIL mandatory 30 runs per configuration (C1-C6): %s" % cfgs)
    recon = None
    if CONF:
        ph = BND.find_placeholders(C)
        if ph: raise SystemExit("GATE_FAIL configuration contains unfilled template values: %s" % ph[:4])
        if not C.get("admitted_population"): raise SystemExit("GATE_FAIL admitted_population mandatory in CONFIRMATORY mode")
        recon = reconcile(runs, C["admitted_population"], {c: 30 for c in ("C1", "C2", "C3", "C4", "C5", "C6")}, "C1-C6"); gates.append(("population_reconciled_with_admitted", True))
        for r in runs:
            g = r.get("grid")
            if not g or any(k not in g for k in ("k0", "k1", "missing_k")): raise SystemExit("GATE_FAIL declared grid (k0,k1,missing_k) mandatory for run %s" % r["run_id"])
            if not r.get("run_result"): raise SystemExit("GATE_FAIL run_result (clock evidence) mandatory for run %s" % r["run_id"])
    integ = []
    for r in runs:
        rows_ = JL(r["results"]); integ.append({"run_id": r["run_id"], "configuration": r["configuration"], "cutoffs": [int(x["cutoff_ns"]) for x in rows_], "grid": r.get("grid"), "gt_n": len(JL(r["gt"])) if r.get("gt") else 0})
        if CONF:
            acc = grid_accounting(r, [{"c": int(x["cutoff_ns"])} for x in rows_])
            if not acc["consistent"]: raise SystemExit("GATE_FAIL declared missing slots != computed for run %s: declared=%s computed=%s" % (r["run_id"], acc["declared_missing_k"], acc["missing_k"]))
            st = r.get("r2_status"); mm = acc["miss"]
            if (st == "R2_COMPLETE" and mm != 0) or (st == "R2_EDGE_MISS" and not (mm and all(p in ("first", "last") for p in acc["miss_positions"]))) or st not in ("R2_COMPLETE", "R2_EDGE_MISS"):
                raise SystemExit("GATE_FAIL r2_status %r inconsistent with computed missing slots (%s) for run %s" % (st, acc["miss_positions"], r["run_id"]))
    c16_miss = c16_missing_total(runs) if CONF else None
    if CONF and c16_miss != BND.EXPECTED_ACCOUNTING["c16_missing_slots"]: raise SystemExit("GATE_FAIL C1-C6 effective missing slots %s != documented %d (J6: 19 slots / 494 MISS opportunities)" % (c16_miss, BND.EXPECTED_ACCOUNTING["c16_missing_slots"]))
    integrity_rep = X.integrity(integ); gates.append(("run_ids_cutoffs_unique_on_grid_gt_present", True))
    sens = {"ALL": runs,
            "EXCL_EDGE_MISS": [r for r in runs if r.get("r2_status") != "R2_EDGE_MISS"],
            "EXCL_COMPANION_V1": [r for r in runs if r.get("companion") != "v1"],
            "EXCL_09402": [r for r in runs if "09402" not in r["run_id"]]}
    res = {"schema": "j7_eval_result/2", "version": "j7_eval_v04", "c16_missing_slots_effective": c16_miss, "mode": mode, "confirmatory_valid": CONF, "docgate_sha256": dgsha, "population_reconciliation": recon, "cutoff_domain": CUT_DOM, "B": a.B, "seed": SEED, "gates": gates, "config_counts": cfgs, "integrity": integrity_rep, "analyses": {}}
    for k, rs in sens.items():
        res["analyses"][k] = run_all(S, rs, exp, a.B, a.workers, extended=(k == "ALL" and C.get("extended", True)), B_ci=C.get("B_ci", 2000)) if (k == "ALL" or C.get("run_sensitivity", True)) else {"status": "SKIPPED"}
    if C.get("run_sensitivity", True):
        res["analyses"]["VALID_ON_TIME_ONLY"] = run_all(S, runs, exp, a.B, a.workers, restrict_on_time=True)
    res["gt_mapping_per_run"] = res["analyses"]["ALL"]["coverage"]["gt_mapping"]
    res["wall_s"] = round(time.time() - t0, 1); res["verdict"] = "J7_DONE"
    json.dump(res, open(os.path.join(a.out, "J7_RESULT.json"), "w"), indent=1, sort_keys=True, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("J7_VERDICT", res["verdict"], "mode", mode, "wall_s", res["wall_s"])


if __name__ == "__main__":
    main()
