#!/usr/bin/env python3
"""ETAPA8 J2 / S2: grouped stratified 3-fold CV for the classical baselines on TRAINING only (order MR-P1-ETAPA8-IMPL-002 par.5,6,7,8,9,10).
Fail-closed loader (J1, unchanged). One process per worker, 1 thread per process (thread policy). No validation/testing access, no refit.
Phases: search (RF<=24, XGB<=30 candidates on W_E/R0 per profile x task) -> hp_selection.json -> base (everything else, selected HPs reused).
Outputs (all inside --out, a NEW directory): cv_results.jsonl (one record per fit, failures kept), hp_selection.json, summary_by_model.json,
t0_semantics.json, label_inventory.json, run_config.json, access logs per worker."""
import argparse, concurrent.futures as cf, hashlib, json, multiprocessing as mp, os, platform, sys, time, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

CELLS_PRIMARY = [("W_E", "R0"), ("W_E", "R1_d0.1"), ("W_A", "R0")]
SEARCH_CELL = ("W_E", "R0")
_G = {}


def sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ----------------------------------------------------------------------------- worker side
def init_worker(cfg):
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass
    sys.path.insert(0, os.path.join(cfg["j1src"], "src"))
    from e8loader.loader import Release
    _G["cfg"] = cfg
    _G["rel"] = Release(cfg["copy"], os.path.join(cfg["copy"], "ALLOWLIST.sha256"), cfg["allowlist_sha"], cfg["params_sha"],
                        os.path.join(cfg["out"], "access_w%d.jsonl" % os.getpid()))
    _G["win"], _G["cell"], _G["wctx"] = {}, {}, {}
    _G["reg"] = json.load(open(cfg["folds"]))


def get_win(wid):
    from e8loader.loader import Window
    if wid not in _G["win"]:
        _G["win"][wid] = Window(_G["rel"], "training", wid)
    return _G["win"][wid]


def get_cell(wid, regime, profile, task):
    from e8j2 import data
    k = (wid, regime, profile, task)
    if k not in _G["cell"]:
        _G["cell"][k] = data.load_cell(get_win(wid), task, regime, profile)
    return _G["cell"][k]


def get_wctx(wid, regime):
    from e8j2 import data
    k = (wid, regime)
    if k not in _G["wctx"]:
        _G["wctx"][k] = data.window_context(get_win(wid), regime)
    return _G["wctx"][k]


class JobCtx:
    """Fold-local context for the timing baselines and the EWMA rule."""

    def __init__(self, D, wid, regime, win):
        from e8j2 import sched
        self.sched = sched
        self.D, self.win = D, win
        self.w = get_wctx(wid, regime)
        self.thr = None
        self.profile_cols = [win.ft.fcols[i] for i in win.ft.profiles[D.profile]]
        ex0 = win.ex[0]
        self.oracle_field = next((k for k in ("replay_start_ns", "t0_ns", "run_start_ns", "sensor_start_ns") if k in ex0), None)
        self.oracle_ref_all = (np.array([e[self.oracle_field] for e in win.ex], dtype=np.int64) if self.oracle_field else self.w["first_row_cutoff_ns"])
        self.oracle_reference = self.oracle_field or "first_row_cutoff_of_run (PROXY: explicit replay start not exposed in examples)"

    def _since(self):
        flags = self.w["syn_max"] >= self.thr
        return self.sched.since_last_burst(self.win.cutoff_ns, self.w["starts"], flags)

    def obs_features(self, D, ix, fit_thr):
        rows = D.rowset_idx[ix]
        if fit_thr:
            self.thr = float(np.quantile(self.w["syn_max"][rows][np.isfinite(self.w["syn_max"][rows])], self.sched.BURST_Q))
            self._sb = self._since()
        ref = self.w["first_full_cutoff_ns"][rows]
        el = (self.win.cutoff_ns[rows] - ref) / 1e9
        return el, self._sb[rows]

    def oracle_elapsed(self, D, ix):
        rows = D.rowset_idx[ix]
        return (self.win.cutoff_ns[rows] - self.oracle_ref_all[rows]) / 1e9


def eval_record(D, task, va, P, train_counts):
    from e8j2 import metrics as M
    from e8j2.tasks import VOCAB
    y = D.y[va]
    labels = list(range(len(VOCAB[task])))
    pred = P.argmax(1)
    rec = {}
    if task == "event":
        rec["pooled"] = M.binary_metrics(y, P[:, 1])
    else:
        rec["pooled"] = M.scalar_class_metrics(y, pred, labels)
        rec["pooled"]["logloss"] = M.logloss(y, P)
        rec["pooled"]["brier"] = M.brier_multi(y, P)
        rec["pooled"]["ece_top"] = M.ece_top(y, P)
    rec["class_report"] = {str(VOCAB[task][k]): v for k, v in M.class_report(y, pred, labels, {k: train_counts.get(VOCAB[task][k], 0) for k in labels}).items()}
    eid = np.array(["%s|%d" % (r, v) for r, v in zip(D.run_key[va], y)]) if task == "stage_first" else None
    lv = M.by_level(y, pred, D.run_key[va], D.configuration[va], labels, eid)
    rec["levels"] = {k: lv[k] for k in ("run_aggregated", "per_configuration", "per_event") if k in lv}
    return rec


def run_job(job):
    t0 = time.time()
    out = {k: job[k] for k in ("exp_id", "phase", "window", "regime", "profile", "task", "model", "cand_id", "fold")}
    out["cand"] = job.get("cand")
    out["started_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0))
    out["pid"] = os.getpid()
    try:
        from e8j2 import baselines as B, folds as F, tasks as T
        win = get_win(job["window"])
        if job["task"] == "tte":
            return run_tte_job(job, out, win, t0)
        D = get_cell(job["window"], job["regime"], job["profile"], job["task"])
        tr, va = F.fold_row_masks(_G["reg"], D.run_key, job["fold"])
        tr, va = np.flatnonzero(tr), np.flatnonzero(va)
        ctx = JobCtx(D, job["window"], job["regime"], win)
        ctxd = {"obs_features": ctx.obs_features, "oracle_elapsed": ctx.oracle_elapsed, "profile_cols": ctx.profile_cols}
        m = job["model"]
        seed = B.seed_for(job["window"], job["regime"], job["profile"], job["task"], m, job["cand_id"], job["fold"])
        out["seed"] = seed
        if m == "majority_global":
            mod = B.Majority()
        elif m == "majority_per_configuration":
            mod = B.MajorityConfig()
        elif m == "seq_lr_last_bin":
            mod = B.LRSeq("last")
        elif m == "seq_lr_flattened":
            mod = B.LRSeq("flat")
        elif m == "simple_summary_lr":
            mod = B.LRSeq("summ")
        elif m == "ewma_syn_failed_rule":
            mod = B.EwmaRule(None)
        elif m == "B_SCHED_OBS":
            mod = B.SchedObsModel()
        elif m == "B_SCHED_ORACLE":
            mod = B.SchedOracleModel()
        elif m == "RF":
            mod = B.RF(job["cand"], seed)
        elif m == "XGB":
            mod = B.XGB(job["cand"], seed)
        else:
            raise ValueError("unknown model " + m)
        mod.fit(D, tr, ctxd)
        P = mod.predict_proba(D, va, ctxd)
        if not (np.isfinite(P).all() and np.allclose(P.sum(1), 1.0, atol=1e-6)):
            raise ValueError("non-finite or non-normalised probabilities")
        out.update({"status": "OK", "privileged": bool(mod.privileged), "n_train": int(len(tr)), "n_val": int(len(va)),
                    "n_runs_train": int(len(set(D.run_key[tr].tolist()))), "n_runs_val": int(len(set(D.run_key[va].tolist()))),
                    "dropped_twin_invalid_rows": int(D.n_dropped_twin_invalid)})
        tc = T.counts_by_class(job["task"], D.y[tr])
        out["train_class_counts"] = tc
        if m == "B_SCHED_ORACLE":
            out["oracle_reference"] = ctx.oracle_reference
        if m == "B_SCHED_OBS":
            out["obs_reference"] = "first FULL cutoff of the run (causal); burst threshold = train q95 of raw tcp_syn row max = %.6g" % ctx.thr
        out.update(eval_record(D, job["task"], va, P, tc))
    except Exception as ex:   # failed runs stay in the registry
        out.update({"status": "FAILED", "error": "%s: %s" % (type(ex).__name__, ex), "traceback_sha256": hashlib.sha256(traceback.format_exc().encode()).hexdigest()})
    out["wall_s"] = round(time.time() - t0, 4)
    out["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return out


def run_tte_job(job, out, win, t0):
    """Secondary task: Kaplan-Meier hazards fitted on the train part (same censoring rule as the loss); evaluated with the own NumPy survival metrics."""
    from e8j2 import folds as F, metrics as M, survival as S
    rs = win.rows("tte", job["regime"], True)
    em = win.eval_meta(rs)
    t, e = em.tte_s.astype(np.float64), em.e_tte.astype(np.int64)
    if not set(np.unique(e).tolist()) <= {0, 1} or not np.isfinite(t).all() or (t < 0).any():
        raise ValueError("tte labels outside the expected domain: e=%s t[min,max]=%s" % (sorted(set(e.tolist())), (float(t.min()), float(t.max()))))
    b, K = 1.0, int(win.T)          # W_E: K=5 ; W_A: K=10 (horizon = history length in this release; b = 1 s)
    tr, va = F.fold_row_masks(_G["reg"], em.run_key, job["fold"])
    kb, mb = S.event_bin(t, b, K), S.survived_bins(t, b, K)
    h = np.zeros(K)
    for k in range(1, K + 1):
        ev = ((e[tr] == 1) & (kb[tr] == k)).sum()
        risk = ((e[tr] == 1) & (kb[tr] >= k)).sum() + ((e[tr] == 0) & (mb[tr] >= k)).sum()
        h[k - 1] = (ev + 0.5) / (risk + 1.0)           # light smoothing, hazard in (0,1)
    lg = np.tile(np.log(h / (1 - h)), (int(va.sum()), 1))
    ref = (t[tr], e[tr])                                 # censoring reference population = the TRAIN part of the fold
    out.update({"status": "OK", "n_train": int(tr.sum()), "n_val": int(va.sum()), "privileged": False, "tte_K": K, "tte_b": b,
                "tte_event_rate_train": float(e[tr].mean()), "survival": M.survival_report(lg, t[va], e[va], b, ref=ref)})
    out["wall_s"] = round(time.time() - t0, 4)
    out["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return out


# ----------------------------------------------------------------------------- main side
def build_jobs(phase, cfg, selection):
    from e8j2 import baselines as B
    from e8j2.tasks import TASKS_BY_PROFILE
    jobs = []
    k = cfg["k"]

    def add(cell, profile, task, model, cand, phase_name):
        for f in range(k):
            cid = cand["cand_id"] if cand else "-"
            jobs.append({"exp_id": "|".join([phase_name, cell[0], cell[1], profile, task, model, cid, "f%d" % f]), "phase": phase_name,
                         "window": cell[0], "regime": cell[1], "profile": profile, "task": task, "model": model, "cand_id": cid, "cand": cand, "fold": f})
    simple = ["majority_global", "majority_per_configuration", "seq_lr_last_bin", "seq_lr_flattened", "simple_summary_lr", "B_SCHED_OBS", "B_SCHED_ORACLE"]
    if phase == "search":
        for prof, tasks in TASKS_BY_PROFILE.items():
            for task in tasks:
                for c in B.candidates("rf", cap=cfg["max_rf"]):
                    add(SEARCH_CELL, prof, task, "RF", c, "search")
                for c in B.candidates("xgb", cap=cfg["max_xgb"]):
                    add(SEARCH_CELL, prof, task, "XGB", c, "search")
    else:
        for cell in CELLS_PRIMARY:
            for prof, tasks in TASKS_BY_PROFILE.items():
                for task in tasks:
                    ms = list(simple) + (["ewma_syn_failed_rule"] if task == "event" else [])
                    for m in ms:
                        add(cell, prof, task, m, None, "base")
                    if cell != SEARCH_CELL:
                        for m in ("RF", "XGB"):
                            sel = selection["selected"]["%s|%s|%s" % (prof, task, m)]
                            add(cell, prof, task, m, sel["cand"], "base")
        for cell in (("W_E", "R0"), ("W_A", "R0")):       # secondary survival baseline (profile-free; reported once under F1)
            add(cell, "F1", "tte", "KM_discrete_hazard", None, "base")
    return jobs


def select_hp(results, cfg):
    from e8j2 import baselines as B
    from e8j2.tasks import SELECTION_METRIC, HIGHER_IS_BETTER
    grp = {}
    for r in results:
        if r["phase"] != "search":
            continue
        grp.setdefault((r["profile"], r["task"], r["model"], r["cand_id"]), []).append(r)
    cands = {}
    for (prof, task, model, cid), rs in grp.items():
        ok = [r for r in rs if r["status"] == "OK"]
        met = SELECTION_METRIC[task]
        vals = [r["pooled"][met] for r in ok]
        cands.setdefault("%s|%s|%s" % (prof, task, model), []).append({
            "cand_id": cid, "cand": rs[0]["cand"], "n_folds_ok": len(ok), "n_folds": len(rs), "metric": met,
            "fold_values": vals, "mean": float(np.mean(vals)) if len(ok) == len(rs) and all(v == v for v in vals) else float("nan"),
            "complexity": B.complexity("rf" if model == "RF" else "xgb", rs[0]["cand"])})
    sel = {}
    for key, lst in cands.items():
        task = key.split("|")[1]
        hib = HIGHER_IS_BETTER[SELECTION_METRIC[task]]
        valid = [c for c in lst if c["mean"] == c["mean"]]
        if not valid:
            sel[key] = None
            continue
        best = max(valid, key=lambda c: ((c["mean"] if hib else -c["mean"]) + 0.0, -c["complexity"], ))
        # ties within 1e-12 -> smaller model
        tied = [c for c in valid if abs(c["mean"] - best["mean"]) <= 1e-12]
        best = sorted(tied, key=lambda c: (c["complexity"], c["cand_id"]))[0]
        sel[key] = {"cand_id": best["cand_id"], "cand": best["cand"], "mean": best["mean"], "metric": best["metric"], "n_candidates": len(lst), "fold_values": best["fold_values"]}
    return {"selected": sel, "candidates": cands,
            "rule": "per-task criterion (event AUPRC, stage macro-F1 over supported classes, target macro-F1, tte NLL), mean over the 3 folds of the pooled inner-validation score; ties -> smaller model",
            "caveat": "CV on training only; FROZEN params were fit on all 180 training runs; scores are for hyperparameter selection, not a generalization estimate; no refit"}


def label_inventory(cfg):
    """Counts of labels over the eligible rows of each task (training only) and the tte domain; STOP conditions are raised by to_index/run_tte_job."""
    from e8loader.loader import Release, Window, TASKS
    from e8j2.tasks import VOCAB
    rel = Release(cfg["copy"], os.path.join(cfg["copy"], "ALLOWLIST.sha256"), cfg["allowlist_sha"], cfg["params_sha"], os.path.join(cfg["out"], "access_main.jsonl"))
    inv, t0 = {}, {}
    for wid in ("W_E", "W_A"):
        w = Window(rel, "training", wid)
        inv[wid] = {"N": w.N, "n_runs": len(set(w.run_key.tolist())), "example_keys": sorted(w.ex[0].keys())}
        for task in TASKS:
            for regime in (["R0", "R1_d0.1"] if task != "target_slot" else ["R0", "R1_d0.1"]):
                rs = w.rows(task, regime, True)
                em = w.eval_meta(rs)
                d = {"n_eligible_with_twin": int(len(rs.idx)), "dropped_twin_invalid": rs.n_dropped_twin_invalid}
                if task == "tte":
                    d["tte_s_min_max"] = [float(em.tte_s.min()), float(em.tte_s.max())] if len(rs.idx) else None
                    d["e_tte_values"] = {str(k): int((em.e_tte == k).sum()) for k in sorted(set(em.e_tte.tolist()))}
                elif task != "stage_multi":
                    vals, cnt = np.unique(em.y, return_counts=True)
                    d["label_counts"] = {str(int(v)): int(c) for v, c in zip(vals, cnt)}
                    if task in VOCAB:
                        d["outside_vocab"] = sorted(set(int(v) for v in vals) - set(VOCAB[task]))
                inv[wid]["%s|%s" % (task, regime)] = d
        # T0 semantics: try the provenance file through the guard (meta purpose); absence is recorded, not an error
        for rel_p in ("splits/training/windows/%s/control/twin_provenance.jsonl" % wid, "splits/training/windows/%s/control/twin_provenance.json" % wid):
            try:
                b = rel.guard.read_bytes(rel_p, "meta")
                first = b.decode("utf-8").split("\n")[0][:600]
                t0[wid] = {"file": rel_p, "readable": True, "first_record_keys": sorted(json.loads(first).keys()) if first.startswith("{") else None}
                break
            except Exception as ex:
                t0[wid] = {"file": rel_p, "readable": False, "reason": type(ex).__name__}
    return inv, t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--j1src", required=True)
    ap.add_argument("--copy", required=True)
    ap.add_argument("--allowlist_sha", required=True)
    ap.add_argument("--params_sha", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max_rf", type=int, default=24)
    ap.add_argument("--max_xgb", type=int, default=30)
    ap.add_argument("--inventory_only", action="store_true")
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit("out exists")
    os.makedirs(a.out)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    reg = json.load(open(a.folds))
    cfg = {"j1src": a.j1src, "copy": a.copy, "allowlist_sha": a.allowlist_sha, "params_sha": a.params_sha, "folds": a.folds, "out": a.out,
           "k": reg["k"], "max_rf": a.max_rf, "max_xgb": a.max_xgb}
    sys.path.insert(0, os.path.join(a.j1src, "src"))
    inv, t0 = label_inventory(cfg)
    json.dump(inv, open(os.path.join(a.out, "label_inventory.json"), "w"), indent=1, sort_keys=True)
    json.dump(t0, open(os.path.join(a.out, "t0_semantics.json"), "w"), indent=1, sort_keys=True)
    if a.inventory_only:
        print("INVENTORY_ONLY done")
        return
    run_cfg = {"host": platform.node(), "workers": a.workers, "python": sys.version.split()[0], "numpy": np.__version__, "folds_sha256": sha_file(a.folds),
               "max_rf": a.max_rf, "max_xgb": a.max_xgb, "thread_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}}
    json.dump(run_cfg, open(os.path.join(a.out, "run_config.json"), "w"), indent=1, sort_keys=True)
    results, fails = [], 0
    ctxmp = mp.get_context("spawn")
    resf = open(os.path.join(a.out, "cv_results.jsonl"), "w")
    selection = None
    t_all = time.time()
    for phase in ("search", "base"):
        if phase == "base":
            selection = select_hp(results, cfg)
            json.dump(selection, open(os.path.join(a.out, "hp_selection.json"), "w"), indent=1, sort_keys=True)
            miss = [k for k, v in selection["selected"].items() if v is None]
            if miss:
                print("STOP: no valid candidate for", miss)
                fails += 1000
                break
        jobs = build_jobs(phase, cfg, selection)
        print("phase %s: %d jobs" % (phase, len(jobs)), flush=True)
        with cf.ProcessPoolExecutor(max_workers=a.workers, mp_context=ctxmp, initializer=init_worker, initargs=(cfg,)) as ex:
            for i, r in enumerate(ex.map(run_job_dispatch, jobs, chunksize=4)):
                results.append(r)
                resf.write(json.dumps(r, sort_keys=True) + "\n")
                resf.flush()
                fails += r["status"] != "OK"
                if (i + 1) % 100 == 0:
                    print("  %d/%d done, failed so far %d, %.0fs" % (i + 1, len(jobs), fails, time.time() - t_all), flush=True)
    resf.close()
    summ = summarize(results)
    json.dump(summ, open(os.path.join(a.out, "summary_by_model.json"), "w"), indent=1, sort_keys=True)
    print("DONE jobs=%d failed=%d wall=%.0fs" % (len(results), fails, time.time() - t_all))
    sys.exit(1 if fails else 0)


def run_job_dispatch(job):
    if job["model"] == "KM_discrete_hazard":
        job = dict(job, task="tte")
    return run_job(job)


def summarize(results):
    """Mean over folds of the pooled inner-validation metrics for the selected/base models (candidates of the search are in hp_selection.json)."""
    from e8j2.tasks import SELECTION_METRIC
    g = {}
    for r in results:
        if r["status"] != "OK":
            continue
        if r["phase"] == "search":
            continue
        key = "%s|%s|%s|%s|%s" % (r["window"], r["regime"], r["profile"], r["task"], r["model"])
        g.setdefault(key, []).append(r)
    out = {}
    for k, rs in g.items():
        if "survival" in rs[0]:
            out[k] = {"n_folds": len(rs), "nll_mean_over_folds": float(np.mean([r["survival"]["nll_mean"] for r in rs])),
                      "c_index_mean": float(np.nanmean([r["survival"]["c_index_harrell_horizon_risk"] for r in rs]))}
            continue
        keys = set().union(*[set(r["pooled"]) for r in rs])
        out[k] = {"n_folds": len(rs), "privileged": rs[0].get("privileged"),
                  "pooled_mean_over_folds": {m: (float(np.nanmean([r["pooled"].get(m, np.nan) for r in rs])) if any(isinstance(r["pooled"].get(m), float) for r in rs) else None)
                                              for m in sorted(keys) if m not in ("n",)}}
    return out


if __name__ == "__main__":
    main()
