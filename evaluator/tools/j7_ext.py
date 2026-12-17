#!/usr/bin/env python3
"""J7 v02 extended indicators (numpy). Reuses ETAPA8 code UNCHANGED: vendor/e8j2 (metrics, survival; sha-pinned) and j4_stats.py alarm_eval_v2/cluster_ids (caller passes the loaded namespace).
Everything here is DESCRIPTIVE/SENSITIVITY except what J5 v06 fixes as confirmatory (AUPRC families stay in j7_eval.py). No fits, no training, no new thresholds: decisions/thresholds/calibrated probabilities are those persisted in the live ledger.
No function reads the testing split. Each function states what it is NOT_EVALUABLE for instead of imputing."""
import hashlib, importlib, json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); VENDOR = os.path.join(HERE, "..", "vendor")
POLICIES = ("decision", "argmax_f1", "precision_ge_0.8", "recall_ge_0.8")
SEED = 20261204
H_NS = 5 * 10**9; DEADLINE_MS = 1000.0; TAUS_S = (0.1, 0.25, 0.5, 1.0)


def load_vendor():
    """verify sha of the vendored ETAPA8 files, then import e8j2 (metrics, survival)."""
    pins = json.load(open(os.path.join(VENDOR, "PINS.json")))
    for rel, h in pins.items():
        if rel == "note": continue
        if hashlib.sha256(open(os.path.join(VENDOR, rel), "rb").read()).hexdigest() != h:
            raise SystemExit("GATE_FAIL vendored file sha mismatch: " + rel)
    if VENDOR not in sys.path: sys.path.insert(0, VENDOR)
    return importlib.import_module("e8j2.metrics")


# ------------------------------------------------------------------ latency (X6.2 definition: scheduled cutoff -> durable commit, hw01 reference domain)
def clock_offsets(rr):
    """pairwise VM200 offset/bound from RUN_RESULT.vm_clock exactly as e9_i7_eval.py (mean of before/during/after; bound = max half_rtt + spread/2)."""
    pts = [rr["vm_clock"][l]["hosts"]["VM200"]["cs"] for l in ("before", "during", "after")]; o = [p["offset_ns"] for p in pts]
    return {"offset_ns": sum(o) / 3.0, "bound_ns": max(p["half_rtt_ns"] for p in pts) + (max(o) - min(o)) / 2.0}


def row_latency(raw, c, clk):
    """returns (lat_raw_ms, lat_bnd_ms, status) ; status VALID_ON_TIME iff bounded <= 1000 ms (LATE otherwise). Missing commit time -> (None,None,'NO_COMMIT_TIME')."""
    d = raw.get("commit_done_utc_ns", (raw.get("stages") or {}).get("commit_done_utc_ns"))
    if d is None or clk is None: return None, None, "NO_COMMIT_TIME"
    lr = (d - clk["offset_ns"] - c) / 1e6; lb = lr + clk["bound_ns"] / 1e6
    return lr, lb, ("VALID_ON_TIME" if lb <= DEADLINE_MS else "LATE")


def pct(v, qs=(50, 95, 99)):
    v = np.asarray([x for x in v if x is not None], dtype=float)
    return {("p%d" % q): (float(np.percentile(v, q)) if len(v) else None) for q in qs} | {"n": int(len(v)), "max": float(v.max()) if len(v) else None}


def resource_summary(path, ncpu=None):
    """from hw01_resource_samples.jsonl: CPU utilisation from /proc/stat deltas (cpu[3]=idle, cpu[4]=iowait), MemAvailable minimum, wrapper RSS. Descriptive."""
    S = [json.loads(l) for l in open(path) if l.strip()] if path and os.path.isfile(path) else []
    if len(S) < 2: return {"status": "NOT_AVAILABLE", "n_samples": len(S)}
    u = []; mem = []; rss = []
    for a, b in zip(S[:-1], S[1:]):
        ca, cb = a.get("cpu"), b.get("cpu")
        if ca and cb and len(ca) >= 5:
            tot = sum(cb[:8]) - sum(ca[:8]); idle = (cb[3] + cb[4]) - (ca[3] + ca[4])
            if tot > 0: u.append(100.0 * (1 - idle / tot))
    for s in S:
        mk = {}
        for x in s.get("mem_kb", []):
            k, _, v = x.partition(":"); mk[k.strip()] = int(v.split()[0])
        if "MemTotal" in mk and "MemAvailable" in mk: mem.append((mk["MemTotal"] - mk["MemAvailable"]) / 1024.0)
        sf = s.get("self") or {}
        if "rss_pages" in sf: rss.append(sf["rss_pages"] * 4096 / 1e6)
    return {"n_samples": len(S), "cpu_util_pct": {"mean": float(np.mean(u)) if u else None, "p95": float(np.percentile(u, 95)) if u else None, "max": float(max(u)) if u else None},
            "mem_used_mb": {"mean": float(np.mean(mem)) if mem else None, "max": float(max(mem)) if mem else None}, "wrapper_rss_mb_max": float(max(rss)) if rss else None,
            "note": "host-wide hw01 utilisation (all processes); per-VM/CPU cost of the models is not separately sampled in the live ledger"}


def node_summary(path):
    """per-VM node process cost from stats_<node>.json 'samples' (ETAPA9 node sampler): mean cores = (utime+stime delta)/wall delta, peak VmHWM (MB), max queue size. Descriptive."""
    if not path or not os.path.isfile(path): return {"status": "NOT_AVAILABLE"}
    S = json.load(open(path)).get("samples") or []
    if len(S) < 2: return {"status": "NOT_AVAILABLE", "n_samples": len(S)}
    a, b = S[0], S[-1]; w = (b["t_utc_ns"] - a["t_utc_ns"]) / 1e9; cpu = (b["proc_utime"] + b["proc_stime"]) - (a["proc_utime"] + a["proc_stime"])
    hw = [int(str(x["status"]["VmHWM"]).split()[0]) / 1024.0 for x in S if x.get("status") and "VmHWM" in x["status"]]
    return {"n_samples": len(S), "wall_s": w, "mean_cores": cpu / w if w > 0 else None, "vmhwm_mb_max": max(hw) if hw else None, "qsize_max": max(x.get("qsize", 0) for x in S)}


# ------------------------------------------------------------------ labels with tau sensitivity (uses j7_labels unchanged)
def tau_sensitivity(LB, E_, rungt, rows, cells, M, taus=TAUS_S):
    """rows: valid rows [{run,c,cells}]; relabel with each tau (frozen tau=0.25 s; 0.1/0.5/1.0 s as in ETAPA7.5). Reports eligible counts and event AUPRC point (raw_p) for every cell.
    rungt[run] = (starts, E) or (starts, E, gt_bound_ns). F01 (ERRATUM 002 p.8): when the per-run GT mapping uncertainty is available, the analysis ALSO runs with tau_eff(run) = tau + bound(run) (keys '<tau>+bound'); fixed-tau results and the statistical families are unchanged."""
    out = {}
    def one(tag, t, per_run_bound):
        y = []; keep = []
        for i, x in enumerate(rows):
            rg = rungt[x["run"]]; starts, E = rg[0], rg[1]
            if E is None: continue
            tau_ns = int(t * 1e9) + (int(rg[2]) if per_run_bound else 0)
            lb = LB.label_row(x["c"], starts, E, tau=tau_ns)
            if lb["m_event"]: y.append(lb["y_event"]); keep.append(i)
        y = np.array(y); d = {"tau_s": t, "tau_plus_per_run_gt_bound": bool(per_run_bound), "n_eligible": int(len(y)), "prevalence": float(y.mean()) if len(y) else None, "n_ambiguous_removed_vs_all_valid": int(len(rows) - len(y))}
        if per_run_bound: d["bound_ns_min_max"] = [min(int(v[2]) for v in rungt.values()), max(int(v[2]) for v in rungt.values())]
        if len(y) and 0 < y.sum() < len(y):
            d["auprc_point"] = {c: float(M.wauprc(y, np.array([rows[i]["cells"][c][0] for i in keep], dtype=float))) for c in cells}
        out[tag] = d
    for t in taus: one("%g" % t, t, False)
    if rungt and all(len(v) >= 3 for v in rungt.values()):
        for t in taus: one("%g+bound" % t, t, True)
    return out


# ------------------------------------------------------------------ threshold metrics, calibration, alarms
PIDX = {"decision": 2, "argmax_f1": 3, "precision_ge_0.8": 4, "recall_ge_0.8": 5}


def compact(cell):
    """compact per-cell tuple (memory): (raw_p, calibrated, decision_ALARM, argmax_f1_ALARM, precision_ge_0.8_ALARM, recall_ge_0.8_ALARM); policy absent or without ALARM/NO_ALARM decision -> None (UNAVAILABLE, J7-C06)."""
    d = cell["decision"] == "ALARM"; P = cell.get("policies") or {}
    f = lambda k: (P[k].get("decision") == "ALARM") if (k in P and P[k].get("decision") in ("ALARM", "NO_ALARM")) else None   # None = policy UNAVAILABLE for this row (never replaced by the main decision)
    return (cell.get("raw_p"), cell.get("calibrated"), d, f("argmax_f1"), f("precision_ge_0.8"), f("recall_ge_0.8"))


def pol_alarm(T, pol):
    return T[PIDX[pol]]   # True / False / None (unavailable)


def prf(tp, fp, fn):
    """precision (undefined if no predicted positives), recall (undefined if no true positives), F1 = 2TP/(2TP+FP+FN): mathematically 0 when TP=0 and FP+FN>0 (even though P and/or R are undefined or 0); undefined (NaN) only if 2TP+FP+FN=0."""
    p = tp / (tp + fp) if tp + fp else float("nan"); r = tp / (tp + fn) if tp + fn else float("nan"); d = 2 * tp + fp + fn; f = 2 * tp / d if d else float("nan")
    return p, r, f


def boot_prf(runs_idx, cfg_of_run, tpfpfn, B=2000, seed=SEED):
    """run-level bootstrap within configuration strata (unit = run) of precision/recall/F1 pooled over runs; percentile CI; method documented in the report."""
    rng = np.random.default_rng(seed); cfgs = sorted(set(cfg_of_run)); by = {c: [i for i, k in enumerate(cfg_of_run) if k == c] for c in cfgs}; A = np.asarray(tpfpfn, dtype=float); out = []
    for _ in range(B):
        sel = np.concatenate([rng.choice(by[c], size=len(by[c]), replace=True) for c in cfgs]); t = A[sel].sum(0); out.append(prf(*t))
    O = np.array(out, dtype=float); return {k: [float(np.nanpercentile(O[:, j], 2.5)), float(np.nanpercentile(O[:, j], 97.5))] for j, k in enumerate(("precision", "recall", "f1"))}


def threshold_block(M, R, cells, B_ci=2000):
    """R rows: m_event rows with run, cfg, cells, lab. For every cell x policy: precision/recall/F1 (+run-bootstrap CI), AUROC, AUPRC point, Brier & ECE for raw and calibrated (binary). Descriptive."""
    runs = sorted({x["run"] for x in R}); ri = {r: i for i, r in enumerate(runs)}; cfg = {x["run"]: x["cfg"] for x in R}; cfg_of = [cfg[r] for r in runs]
    y = np.array([x["lab"]["y_event"] for x in R]); rid = np.array([ri[x["run"]] for x in R]); out = {}
    for c in cells:
        raw = np.array([x["cells"][c][0] for x in R], dtype=float); cal = np.array([x["cells"][c][1] if x["cells"][c][1] is not None else np.nan for x in R], dtype=float)
        o = {"auroc": float(M.wauroc(y, raw)), "auprc_point": float(M.wauprc(y, raw)), "brier_raw": float(((raw - y) ** 2).mean()), "ece_raw": float(M.ece_top(y, np.stack([1 - raw, raw], 1))), "policies": {}}
        if not np.isnan(cal).any():
            o["brier_calibrated"] = float(((cal - y) ** 2).mean()); o["ece_calibrated"] = float(M.ece_top(y, np.stack([1 - cal, cal], 1)))
        else: o["calibration_calibrated"] = "NOT_EVALUABLE (calibrated probability absent in some rows)"
        for pol in POLICIES:
            av = [pol_alarm(x["cells"][c], pol) for x in R]; ok_ = np.array([v is not None for v in av])
            if not ok_.any():
                o["policies"][pol] = {"status": "POLICY_UNAVAILABLE", "n_rows_unavailable": int(len(av)), "n_rows_evaluated": 0}; continue
            a = np.array([bool(v) for v in av]); yy = y; sel = ok_
            tp = (a & (yy == 1) & sel).astype(int); fp = (a & (yy == 0) & sel).astype(int); fn = (~a & (yy == 1) & sel).astype(int)
            per = np.zeros((len(runs), 3)); np.add.at(per[:, 0], rid, tp); np.add.at(per[:, 1], rid, fp); np.add.at(per[:, 2], rid, fn)
            p, r, f = prf(*per.sum(0)); o["policies"][pol] = {"status": "AVAILABLE" if ok_.all() else "PARTIAL_POLICY_UNAVAILABLE_ROWS_EXCLUDED", "n_rows_evaluated": int(ok_.sum()), "n_rows_unavailable": int((~ok_).sum()), "precision": p, "recall": r, "f1": f,
                                                          "tp": int(tp.sum()), "fp": int(fp.sum()), "fn": int(fn.sum()), "ci95_run_bootstrap": boot_prf(None, cfg_of, per, B_ci) if (pol == "decision" and B_ci) else None}
        out[c] = o
    return out


def alarm_block(S, R, RUNGT, cells):
    """event-centric alarms via j4_stats.alarm_eval_v2 UNCHANGED (events = distinct clustered GT starts reachable within H of an eligible row; alarm = first positive after refractory H per run;
    CONFIRMED iff its row label is 1). start = first GT start after the cutoff (else -1). Reported: alarms (episodes, NOT positive cutoffs), confirmed/unconfirmed, events, anticipated proportion, lead mean/median (s)."""
    rk = np.array([x["run"] for x in R]); cut = np.array([x["c"] for x in R], dtype=np.int64); y = np.array([x["lab"]["y_event"] for x in R])
    start = np.array([next((s[0] for s in RUNGT[x["run"]][0] if s[0] > x["c"]), -1) for x in R], dtype=np.int64); out = {}
    for c in cells:
        out[c] = {}
        for pol in POLICIES:
            av = [pol_alarm(x["cells"][c], pol) for x in R]
            if any(v is None for v in av): out[c][pol] = {"status": "POLICY_UNAVAILABLE" if all(v is None for v in av) else "POLICY_PARTIALLY_UNAVAILABLE_NOT_EVALUATED", "n_rows_unavailable": int(sum(v is None for v in av))}; continue
            p = np.array([1.0 if v else 0.0 for v in av]); r = S["alarm_eval_v2"](p, y, rk, cut, start, 0.5, 5.0, 1_000_000)
            r["positive_cutoffs"] = int(p.sum()); r["definition"] = "HISTORICAL cutoff-based (ETAPA8 alarm_eval_v2; event denominator = events reachable from ELIGIBLE rows only; see events_block for observable-domain denominators and operational lead time)"; out[c][pol] = r
    return out


def tte_block(M, RV, models, profiles, cap=20000):
    """discrete-time TTE (K=5 bins of 1 s) from persisted hazard_logits for models that have them (M1-M4, GRU, LSTM): Harrell C (horizon risk), IPCW Brier (taus 1.25/2.5/5 s, reference = evaluated rows), NLL.
    Rows: valid, non-ambiguous (m_tte) INCLUDING censored rows; rows with non-positive time (cutoff at/after the last GT start) are excluded and counted. Deterministic stride subsample to <=cap rows for the O(n^2) C-index (declared)."""
    out = {}
    for m in models:
        for prof in profiles:
            key = "%s|%s|event|W_E|R2_from_R1_d0.1|s11" % (m, prof); rows = [x for x in RV if x["lab"]["m_tte"] and x["lab"]["y_tte"] > 0 and (x["nsec"].get(key) or {}).get("hazard_logits") is not None]
            ex = sum(1 for x in RV if x["lab"]["m_tte"] and x["lab"]["y_tte"] <= 0)
            if len(rows) < 50: out["%s|%s" % (m, prof)] = {"status": "NOT_EVALUABLE", "n": len(rows)}; continue
            idx = np.linspace(0, len(rows) - 1, min(cap, len(rows))).astype(int) if len(rows) > cap else np.arange(len(rows))
            L = np.array([rows[i]["nsec"][key]["hazard_logits"] for i in idx], dtype=float); t = np.array([rows[i]["lab"]["y_tte"] for i in idx]); e = np.array([rows[i]["lab"]["e_tte"] for i in idx])
            if L.shape[1] != 5 or e.sum() == 0: out["%s|%s" % (m, prof)] = {"status": "NOT_EVALUABLE", "reason": "K!=5 or no events", "n": len(idx)}; continue
            rep = M.survival_report(L, t, e, 1.0, taus=[1.0, 2.0, 3.0, 4.0]); sc = [v["score"] for v in rep["ipcw_brier"].values()]
            rep["ibs_discrete_mean_taus_1_4s"] = float(np.mean(sc)) if all(x == x for x in sc) else None
            rep["ibs_note"] = "IPCW Brier at bin edges 1,2,3,4 s (< H=5 s: rows censored at the horizon are survivors there; tau=H is not evaluable because every censoring time is <= H, so G(H)=0); IBS = mean of the four scores (discrete); reference for G = evaluated rows"
            rep["n_rows_eligible"] = len(rows); rep["n_rows_used"] = int(len(idx)); rep["n_nonpositive_time_excluded"] = int(ex); out["%s|%s" % (m, prof)] = rep
    return out


def robustness_block(M, R, cells):
    """benign-concurrent robustness (descriptive, no tests): event AUPRC point per cell for attack-only {C1,C3,C5} vs attack+S02 benign {C2,C4,C6} and per stratum pair (C1/C2, C3/C4, C5/C6)."""
    def au(sel, c):
        y = np.array([x["lab"]["y_event"] for x in sel]); 
        if len(y) == 0 or y.sum() in (0, len(y)): return None
        return float(M.wauprc(y, np.array([x["cells"][c][0] for x in sel], dtype=float)))
    groups = {"attack_only(C1,C3,C5)": ("C1", "C3", "C5"), "attack_plus_benign(C2,C4,C6)": ("C2", "C4", "C6"), "C1": ("C1",), "C2": ("C2",), "C3": ("C3",), "C4": ("C4",), "C5": ("C5",), "C6": ("C6",)}
    out = {g: {"n_rows": sum(1 for x in R if x["cfg"] in cs), "auprc_point": {c: au([x for x in R if x["cfg"] in cs], c) for c in cells}} for g, cs in groups.items()}
    out["note"] = "descriptive: benign concurrency is confounded with run/stratum identity; no inferential claim (not a J5 confirmatory family)"
    return out


# ------------------------------------------------------------------ integrity checks
def integrity(runs_info):
    """runs_info: list of dict(run_id, cutoffs[list int ns], grid(k0,k1) or None, gt_n, configuration). Raises SystemExit on hard failures."""
    ids = [r["run_id"] for r in runs_info]
    if len(set(ids)) != len(ids): raise SystemExit("GATE_FAIL duplicate run ids")
    rep = {"n_runs": len(ids), "off_grid_cutoffs": 0, "outside_declared_grid": 0}
    for r in runs_info:
        cs = r["cutoffs"]
        if len(set(cs)) != len(cs): raise SystemExit("GATE_FAIL duplicate cutoffs in run %s" % r["run_id"])
        rep["off_grid_cutoffs"] += sum(1 for c in cs if c % 10**9 != 0)
        if r.get("grid"): rep["outside_declared_grid"] += sum(1 for c in cs if not (r["grid"]["k0"] <= c // 10**9 <= r["grid"]["k1"]))
        if r["configuration"] != "B0" and r["gt_n"] == 0: raise SystemExit("GATE_FAIL attack-bearing run without GT: %s" % r["run_id"])
    if rep["off_grid_cutoffs"] or rep["outside_declared_grid"]: raise SystemExit("GATE_FAIL cutoffs off the 1 s grid or outside the declared grid: %s" % rep)
    return rep


# ------------------------------------------------------------------ J7-C05 ground-truth temporal mapping (explicit, per run; no implicit zero shift; no double conversion)
def gt_mapping(r, cutoff_domain, tau_ns=250_000_000, confirmatory=True):
    """r['gt_clock'] = {source_domain, dest_domain, file_domain ('source'|'dest'), shift_ns, bound_ns, basis}. Rules: dest_domain == cutoff domain; the shift is applied ONLY when the file is still in the source domain;
    a file already in the destination domain must carry shift 0 (double conversion refused); a zero shift needs an explicit basis (never implicit); bound_ns (GT + conversion uncertainty) is mandatory and must be < tau (tau does NOT replace the verification: it only has to be able to absorb the bound).
    returns the mapping record applied (shift to add to raw GT timestamps, bound)."""
    g = r.get("gt_clock")
    if not g:
        if confirmatory: raise SystemExit("GATE_FAIL run %s: gt_clock (source/destination domain, shift, uncertainty) is mandatory in confirmatory mode" % r["run_id"])
        return {"run_id": r["run_id"], "source_domain": None, "dest_domain": cutoff_domain, "applied_shift_ns": int(r.get("gt_shift_ns", 0)), "bound_ns": int(r.get("gt_bound_ns", 0)), "basis": "SYNTHETIC_TEST default"}
    for k in ("source_domain", "dest_domain", "file_domain", "shift_ns", "bound_ns", "basis"):
        if g.get(k) in (None, ""): raise SystemExit("GATE_FAIL run %s: gt_clock.%s missing" % (r["run_id"], k))
    if g["dest_domain"] != cutoff_domain: raise SystemExit("GATE_FAIL run %s: GT destination domain %r != cutoff domain %r" % (r["run_id"], g["dest_domain"], cutoff_domain))
    if g["file_domain"] not in ("source", "dest"): raise SystemExit("GATE_FAIL run %s: gt_clock.file_domain must be source|dest" % r["run_id"])
    sh = int(g["shift_ns"]); bd = int(g["bound_ns"])
    if g["file_domain"] == "dest" and sh != 0: raise SystemExit("GATE_FAIL run %s: GT file already in destination domain but shift != 0 (double conversion refused)" % r["run_id"])
    if g["file_domain"] == "source" and g["source_domain"] == g["dest_domain"] and sh != 0: raise SystemExit("GATE_FAIL run %s: same source/destination domain with non-zero shift" % r["run_id"])
    if bd < 0 or bd >= tau_ns: raise SystemExit("GATE_FAIL run %s: GT mapping uncertainty %d ns not in [0, tau=%d ns): tau cannot absorb it" % (r["run_id"], bd, tau_ns))
    return {"run_id": r["run_id"], "source_domain": g["source_domain"], "dest_domain": g["dest_domain"], "file_domain": g["file_domain"], "applied_shift_ns": 0 if g["file_domain"] == "dest" else sh, "bound_ns": bd, "basis": g["basis"]}


# ------------------------------------------------------------------ J7-C01/C02 event table: observable domain, eligibility, historical and OPERATIONAL (commit-based) anticipation
def cluster_starts(starts, tol_ns=1_000_000):
    out = []
    for s in sorted(x[0] if isinstance(x, (tuple, list)) else x for x in starts):
        if not out or s - out[-1] > tol_ns: out.append(s)
    return out


def events_block(R, SLOT, RUNGT, GRID, CFG, cells, H=H_NS):
    """Per GT event (clustered starts), window = grid slots k with start-H <= k s < start, restricted to the declared grid [k0,k1].
    OBSERVABLE = >=1 slot of the window inside the declared grid; ELIGIBLE = >=1 slot with an eligible row (twin_valid, non-ABSTAIN, label-eligible); non-eligible observable events are reported with the reason (all MISS / ABSTAIN / TIME_AMBIGUOUS / MIXED).
    HISTORICAL anticipation (cutoff-based, comparable with ETAPA8): >=1 positive-decision eligible row in the window; lead = start - cutoff (largest). OPERATIONAL anticipation (R2 live): lead_op = start - commit_time(reference domain) with uncertainty u = clock bound + GT mapping bound;
    row class DEMONSTRATED (lead_op-u>0), INDETERMINATE (|lead_op|<=u or commit time unavailable), AFTER_EVENT (lead_op+u<0). Event class = DEMONSTRATED if any row demonstrated, else INDETERMINATE if any indeterminate, else AFTER_EVENT if any positive row, else NOT_PREDICTED.
    A positive label is never taken as successful anticipation by itself. Proportions: conditional = X/eligible events; global = X/observable events (denominator NOT restricted to eligible rows)."""
    by = {}
    for x in R: by.setdefault(x["run"], {})[x["c"] // 10**9] = x
    EV = []; reasons = {}; sets = {"gt_events_total": 0, "observable": 0, "outside_declared_grid": 0, "eligible": 0, "not_eligible": 0}; per_cfg = {}
    for run, (starts, E, gtb) in sorted(RUNGT.items()):
        if run not in GRID: continue
        k0, k1 = GRID[run]; cf = CFG[run]; pc = per_cfg.setdefault(cf, {"gt_events_total": 0, "observable": 0, "eligible": 0})
        for s in cluster_starts(starts):
            sets["gt_events_total"] += 1; pc["gt_events_total"] += 1
            lo = max(-(-(s - H) // 10**9), k0); hi = min((s - 1) // 10**9, k1)
            if lo > hi: sets["outside_declared_grid"] += 1; continue
            sets["observable"] += 1; pc["observable"] += 1; ks = range(lo, hi + 1); rows = [by.get(run, {}).get(k) for k in ks]; el = [x for x in rows if x is not None]
            if not el:
                st = [SLOT.get(run, {}).get(k, "MISS") for k in ks]; u = set(st); rs = "ALL_SLOTS_" + next(iter(u)) if len(u) == 1 else "MIXED_NO_ELIGIBLE_SLOT"
                sets["not_eligible"] += 1; reasons[rs] = reasons.get(rs, 0) + 1; EV.append({"run": run, "cfg": cf, "start": s, "eligible": False, "rows": []}); continue
            sets["eligible"] += 1; pc["eligible"] += 1; EV.append({"run": run, "cfg": cf, "start": s, "eligible": True, "rows": el, "gtb": gtb})
    out = {}
    rows_by_run = {}
    for x in R: rows_by_run.setdefault(x["run"], []).append(x)
    for v in rows_by_run.values(): v.sort(key=lambda z: z["c"])
    def classify(e, pos):
        cl = []; best = None
        for x in pos:
            if x.get("cm") is None: cl.append("INDETERMINATE"); continue
            lop = e["start"] - x["cm"]; u = (x.get("uc") or 0) + e["gtb"]
            ct = "DEMONSTRATED" if lop - u > 0 else ("AFTER_EVENT" if lop + u < 0 else "INDETERMINATE"); cl.append(ct)
            if ct == "DEMONSTRATED" and (best is None or lop > best[0]): best = (lop, lop - u)
        return ("DEMONSTRATED" if "DEMONSTRATED" in cl else ("INDETERMINATE" if "INDETERMINATE" in cl else "AFTER_EVENT")), best
    def summarize(per_event, n_el, ob):
        cnt = {"DEMONSTRATED": 0, "INDETERMINATE": 0, "AFTER_EVENT": 0, "NOT_PREDICTED": 0}; lead_h = []; lead_op = []; lead_cons = []; hist = 0
        for e, pos in per_event:
            if not pos: cnt["NOT_PREDICTED"] += 1; continue
            hist += 1; lead_h.append((e["start"] - min(x["c"] for x in pos)) / 1e9); cls, best = classify(e, pos); cnt[cls] += 1
            if cls == "DEMONSTRATED": lead_op.append(best[0] / 1e9); lead_cons.append(best[1] / 1e9)
        d = cnt["DEMONSTRATED"]
        return {"historical": {"anticipated": hist, "conditional_on_eligible": hist / n_el if n_el else None, "global_over_observable": hist / ob if ob else None, "lead_mean_s": float(np.mean(lead_h)) if lead_h else None, "lead_median_s": float(np.median(lead_h)) if lead_h else None},
                "operational": {"counts": cnt, "demonstrated_conditional_on_eligible": d / n_el if n_el else None, "demonstrated_global_over_observable": d / ob if ob else None,
                                "upper_bound_global_if_indeterminate_counted": (d + cnt["INDETERMINATE"]) / ob if ob else None, "lead_op_point_median_s": float(np.median(lead_op)) if lead_op else None, "lead_op_conservative_median_s": float(np.median(lead_cons)) if lead_cons else None,
                                "lead_op_point_mean_s": float(np.mean(lead_op)) if lead_op else None}}
    for c in cells:
        out[c] = {}
        for pol in POLICIES:
            unav = any(pol_alarm(x["cells"][c], pol) is None for x in R)
            n_el = sum(1 for e in EV if e["eligible"]); ob = sets["observable"]
            if unav: out[c][pol] = {"status": "POLICY_UNAVAILABLE_OR_PARTIAL", "n_events_eligible": n_el}; continue
            # F02: alarm EPISODES = first positive row of a run, then refractory H per run (same rule as alarm_eval_v2, over the same eligible rows)
            epi = set()
            for run, rr in rows_by_run.items():
                last = -10**30
                for x in rr:
                    if pol_alarm(x["cells"][c], pol) and x["c"] >= last + H: epi.add((run, x["c"])); last = x["c"]
            pe_pred = []; pe_epi = []
            for e in EV:
                if not e["eligible"]: continue
                pos = [x for x in e["rows"] if pol_alarm(x["cells"][c], pol)]; pe_pred.append((e, pos)); pe_epi.append((e, [x for x in pos if (x["run"], x["c"]) in epi]))
            r1 = summarize(pe_pred, n_el, ob); r2 = summarize(pe_epi, n_el, ob)
            out[c][pol] = {"n_events_observable": ob, "n_events_eligible": n_el, "n_events_not_eligible": ob - n_el, "historical": r1["historical"], "operational": r1["operational"],
                           "episode_based": {"n_alarm_episodes": sum(1 for k in epi), "historical": r2["historical"], "operational": r2["operational"],
                                             "definition": "events anticipated by an EFFECTIVE alarm episode (first positive row after the 5 s refractory); positives suppressed by the refractory do not count"}}
    return {"event_sets": sets, "not_eligible_reasons": reasons, "by_configuration": per_cfg, "cells": out,
            "definitions": "observable/eligible/anticipated are distinct sets; keys historical/operational = PREDICTION-AVAILABLE level (any positive eligible row in the window, all positive cutoffs); key episode_based = EFFECTIVE ALARM EPISODE level (refractory H applied); historical lead is cutoff-based (comparable to ETAPA8); operational lead is commit-based with conserved uncertainty; positive labels are not automatic anticipation"}
