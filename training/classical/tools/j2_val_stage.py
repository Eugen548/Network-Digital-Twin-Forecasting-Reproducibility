#!/usr/bin/env python3
"""ETAPA8 J2 / S3c: VALIDATION STAGE for the classical baselines (order par.5-10, 17, 21, 22).
Fits on the 180 TRAINING runs only (selected HPs from CV, 5 seeds 11,23,37,53,71 for RF/XGB), evaluates on VALIDATION (development evaluation:
candidate verification, calibration, thresholds - NOT a generalization estimate), no refit on train+validation, no testing access.
Phases: fits -> calibration/thresholds (validation) -> evaluation harness (run-level bootstrap B=10000, Holm) -> reproducibility subset.
Outputs inside --out (NEW dir): val_results.jsonl, training_registry.jsonl (par.21), predictions/*.npz, models/ (seed-11 RF/XGB), calibration.json,
harness.json, reproducibility.json, val_summary.json, run_config.json, access logs per worker."""
import argparse, concurrent.futures as cf, hashlib, json, multiprocessing as mp, os, platform, sys, time, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
sys.path.insert(0, SRC)
sys.path.insert(0, HERE)
SEEDS = [11, 23, 37, 53, 71]
CELLS = [("W_E", "R0"), ("W_E", "R1_d0.1"), ("W_A", "R0")]
SIMPLE = ["majority_global", "majority_per_configuration", "seq_lr_last_bin", "seq_lr_flattened", "simple_summary_lr", "B_SCHED_OBS", "B_SCHED_ORACLE"]
BOOT_B, BOOT_SEED = 10000, 20261204
_G = {}


def H(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def init_worker(cfg):
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass
    from e8loader_tv.loader import Release
    import j2_cv_baselines as CV
    _G["cfg"], _G["CV"] = cfg, CV
    _G["rel"] = Release(cfg["copy"], os.path.join(cfg["copy"], "ALLOWLIST.sha256"), cfg["allowlist_sha"], cfg["params_sha"],
                        os.path.join(cfg["out"], "access_w%d.jsonl" % os.getpid()), allowed_splits=("training", "validation"))
    _G["swin"], _G["cell"] = {}, {}
    CV._G["win"], CV._G["cell"], CV._G["wctx"] = _G["swin"], {}, {}
    CV.get_win = lambda wid: get_swin(wid)        # the CV helpers (JobCtx/get_wctx) must see the STACKED window, never load the J1 loader
    _G["reg"] = json.load(open(cfg["folds"]))
    _G["train_runs"] = set(_G["reg"]["folds"][0]["train_runs"]) | set(_G["reg"]["folds"][0]["inner_validation_runs"])


def get_swin(wid):
    if wid not in _G["swin"]:
        from e8loader_tv.loader import Window
        from e8j2.stacked import StackedWindow, load_t0
        wt, wv = Window(_G["rel"], "training", wid), Window(_G["rel"], "validation", wid)
        sw = StackedWindow(wt, wv)
        sw.t0_ns = load_t0(sw, _G["rel"])
        if set(wt.run_key.tolist()) != _G["train_runs"]:
            raise RuntimeError("training window runs differ from the CV registry runs")
        _G["swin"][wid] = sw
    return _G["swin"][wid]


def get_cell(wid, regime, profile, task):
    from e8j2 import data
    k = (wid, regime, profile, task)
    if k not in _G["cell"]:
        sw = get_swin(wid)
        D = data.load_cell(sw, task, regime, profile)
        D.split = sw.split_arr[D.rowset_idx]
        _G["cell"][k] = D
    return _G["cell"][k]


def build_model(job, B, seed):
    m = job["model"]
    if m == "majority_global": return B.Majority()
    if m == "majority_per_configuration": return B.MajorityConfig()
    if m == "seq_lr_last_bin": return B.LRSeq("last")
    if m == "seq_lr_flattened": return B.LRSeq("flat")
    if m == "simple_summary_lr": return B.LRSeq("summ")
    if m == "ewma_syn_failed_rule": return B.EwmaRule(None)
    if m == "B_SCHED_OBS": return B.SchedObsModel()
    if m == "B_SCHED_ORACLE": return B.SchedOracleModel()
    if m == "RF": return B.RF(job["cand"], seed)
    if m == "XGB": return B.XGB(job["cand"], seed)
    raise ValueError("unknown model " + m)


def run_job(job):
    t0 = time.time()
    out = {k: job[k] for k in ("exp_id", "window", "regime", "profile", "task", "model", "cand_id", "seed")}
    out["cand"] = job.get("cand")
    out["started_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0))
    out["pid"] = os.getpid()
    cfg = _G["cfg"]
    try:
        from e8j2 import baselines as B, tasks as T
        CV = _G["CV"]
        sw = get_swin(job["window"])
        if job["task"] == "tte":
            return run_tte(job, out, sw, t0)
        D = get_cell(job["window"], job["regime"], job["profile"], job["task"])
        tr, va = np.flatnonzero(D.split == "training"), np.flatnonzero(D.split == "validation")
        ctx = CV.JobCtx(D, job["window"], job["regime"], sw)
        if hasattr(sw, "t0_ns") and (sw.t0_ns[D.rowset_idx] >= 0).all():
            ctx.oracle_ref_all = sw.t0_ns
            ctx.oracle_reference = "replay_start_ns (control/twin_provenance.jsonl, R0): explicit T0"
        ctxd = {"obs_features": ctx.obs_features, "oracle_elapsed": ctx.oracle_elapsed, "profile_cols": ctx.profile_cols}
        mod = build_model(job, B, job["seed"])
        mod.fit(D, tr, ctxd)
        P = mod.predict_proba(D, va, ctxd)
        if not (np.isfinite(P).all() and np.allclose(P.sum(1), 1.0, atol=1e-6)):
            raise ValueError("non-finite or non-normalised probabilities")
        P = np.ascontiguousarray(P, dtype=np.float64)
        fn = H(job["exp_id"].encode())[:20]
        np.savez_compressed(os.path.join(cfg["out"], "predictions", fn + ".npz"), P=P, idx=D.rowset_idx[va], y=D.y[va], run_key=D.run_key[va], configuration=D.configuration[va])
        tc = T.counts_by_class(job["task"], D.y[tr])
        out.update({"status": "OK", "privileged": bool(mod.privileged), "pred_file": fn + ".npz", "pred_sha256": H(P.tobytes()),
                    "n_train": int(len(tr)), "n_val": int(len(va)), "n_runs_train": int(len(set(D.run_key[tr].tolist()))), "n_runs_val": int(len(set(D.run_key[va].tolist()))),
                    "train_class_counts": tc, "val_class_counts": T.counts_by_class(job["task"], D.y[va]), "dropped_twin_invalid_rows": int(D.n_dropped_twin_invalid)})
        if job["model"] == "B_SCHED_ORACLE":
            out["oracle_reference"] = ctx.oracle_reference
        if job["model"] == "B_SCHED_OBS":
            out["obs_reference"] = "first FULL cutoff of the run (causal); burst threshold = train q95 = %.6g" % ctx.thr
        out.update(CV.eval_record(D, job["task"], va, P, tc))
        if job["model"] in ("RF", "XGB") and job["seed"] == SEEDS[0] and cfg["save_models"]:
            mp_ = os.path.join(cfg["out"], "models", fn + (".joblib" if job["model"] == "RF" else ".json"))
            if job["model"] == "RF":
                import joblib
                joblib.dump(mod.m, mp_, compress=3)
            else:
                mod.m.save_model(mp_)
            out["model_file"], out["model_sha256"], out["model_bytes"] = os.path.basename(mp_), sha_file(mp_), os.path.getsize(mp_)
    except Exception as ex:
        out.update({"status": "FAILED", "error": "%s: %s" % (type(ex).__name__, ex), "traceback_sha256": H(traceback.format_exc().encode())})
    out["wall_s"] = round(time.time() - t0, 4)
    out["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return out


def run_tte(job, out, sw, t0):
    from e8j2 import metrics as M, survival as S
    rs = sw.rows("tte", job["regime"], True)
    em = sw.eval_meta(rs)
    t, e = em.tte_s.astype(np.float64), em.e_tte.astype(np.int64)
    sp = sw.split_arr[rs.idx]
    tr, va = sp == "training", sp == "validation"
    b, K = 1.0, int(sw.T)
    kb, mb = S.event_bin(t, b, K), S.survived_bins(t, b, K)
    h = np.zeros(K)
    for k in range(1, K + 1):
        ev = ((e[tr] == 1) & (kb[tr] == k)).sum()
        risk = ((e[tr] == 1) & (kb[tr] >= k)).sum() + ((e[tr] == 0) & (mb[tr] >= k)).sum()
        h[k - 1] = (ev + 0.5) / (risk + 1.0)
    lg = np.tile(np.log(h / (1 - h)), (int(va.sum()), 1))
    out.update({"status": "OK", "n_train": int(tr.sum()), "n_val": int(va.sum()), "privileged": False, "tte_K": K, "tte_b": b, "tte_event_rate_train": float(e[tr].mean()),
                "survival": M.survival_report(lg, t[va], e[va], b, ref=(t[tr], e[tr]))})
    out["wall_s"] = round(time.time() - t0, 4)
    out["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return out


def build_jobs(selection):
    from e8j2 import baselines as B
    from e8j2.tasks import TASKS_BY_PROFILE
    jobs = []

    def add(cell, prof, task, model, cand, seed):
        cid = cand["cand_id"] if cand else "-"
        jobs.append({"exp_id": "|".join(["val", cell[0], cell[1], prof, task, model, cid, "s%d" % seed]), "window": cell[0], "regime": cell[1], "profile": prof, "task": task,
                     "model": model, "cand_id": cid, "cand": cand, "seed": seed})
    for cell in CELLS:
        for prof, tasks in TASKS_BY_PROFILE.items():
            for task in tasks:
                for m in SIMPLE + (["ewma_syn_failed_rule"] if task == "event" else []):
                    add(cell, prof, task, m, None, B.seed_for(cell[0], cell[1], prof, task, m, "-", "val"))
                for m in ("RF", "XGB"):
                    sel = selection["selected"]["%s|%s|%s" % (prof, task, m)]
                    for s in SEEDS:
                        add(cell, prof, task, m, sel["cand"], s)
    for cell in (("W_E", "R0"), ("W_A", "R0")):
        add(cell, "F1", "tte", "KM_discrete_hazard", None, 0)
    return jobs


# ----------------------------------------------------------------------------- calibration / thresholds (validation) + harness
def load_pred(cfg, r):
    z = np.load(os.path.join(cfg["out"], "predictions", r["pred_file"]))
    return z["P"], z["y"], z["run_key"], z["configuration"]


def seed_mean(cfg, recs):
    Ps = [load_pred(cfg, r)[0] for r in recs]
    return np.mean(Ps, axis=0)


def platt_fit(p1, y, iters=100):
    x = np.log(np.clip(p1, 1e-6, 1 - 1e-6) / (1 - np.clip(p1, 1e-6, 1 - 1e-6)))
    a, b = 1.0, 0.0
    for _ in range(iters):
        z = 1 / (1 + np.exp(-(a * x + b)))
        g = np.array([((z - y) * x).sum(), (z - y).sum()]) + 1e-6 * np.array([a - 1, b])
        w = z * (1 - z)
        Hs = np.array([[(w * x * x).sum(), (w * x).sum()], [(w * x).sum(), w.sum()]]) + 1e-6 * np.eye(2)
        step = np.linalg.solve(Hs, g)
        a, b = a - step[0], b - step[1]
        if np.abs(step).max() < 1e-9:
            break
    return float(a), float(b)


def best_f1_threshold(p1, y):
    best = (-1.0, 0.5)
    for thr in np.unique(np.round(p1, 6)):
        pr = (p1 >= thr).astype(int)
        tp = ((pr == 1) & (y == 1)).sum(); fp = ((pr == 1) & (y == 0)).sum(); fn = ((pr == 0) & (y == 1)).sum()
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        if f1 > best[0] + 1e-12:
            best = (float(f1), float(thr))
    return best


def temp_fit(P, y):
    L = np.log(np.clip(P, 1e-9, 1.0))
    best = (1e18, 1.0)
    for T in np.exp(np.linspace(np.log(0.25), np.log(4.0), 61)):
        Z = L / T
        Z = Z - Z.max(1, keepdims=True)
        Q = np.exp(Z); Q /= Q.sum(1, keepdims=True)
        nll = -np.log(np.clip(Q[np.arange(len(y)), y], 1e-12, 1)).mean()
        if nll < best[0]:
            best = (float(nll), float(T))
    return best[1]


def temp_apply(P, T):
    Z = np.log(np.clip(P, 1e-9, 1.0)) / T
    Z = Z - Z.max(1, keepdims=True)
    Q = np.exp(Z)
    return Q / Q.sum(1, keepdims=True)


def calibration_stage(cfg, results):
    from e8j2 import metrics as M
    groups = {}
    for r in results:
        if r.get("status") == "OK" and r["task"] != "tte" and r["model"] in ("RF", "XGB", "seq_lr_flattened", "simple_summary_lr", "B_SCHED_OBS", "ewma_syn_failed_rule"):
            groups.setdefault((r["window"], r["regime"], r["profile"], r["task"], r["model"]), []).append(r)
    out = {}
    for key, recs in sorted(groups.items()):
        P = seed_mean(cfg, recs)
        _, y, _, _ = load_pred(cfg, recs[0])
        k = "|".join(key)
        if key[3] == "event":
            a, b = platt_fit(P[:, 1], y)
            p2 = 1 / (1 + np.exp(-(a * np.log(np.clip(P[:, 1], 1e-6, 1 - 1e-6) / (1 - np.clip(P[:, 1], 1e-6, 1 - 1e-6))) + b)))
            f1u, thu = best_f1_threshold(P[:, 1], y)
            f1c, thc = best_f1_threshold(p2, y)
            out[k] = {"kind": "platt_event", "platt_a": a, "platt_b": b, "ece_before": M.ece_top(y, P), "ece_after": M.ece_top(y, np.stack([1 - p2, p2], 1)),
                      "brier_before": float(((P[:, 1] - y) ** 2).mean()), "brier_after": float(((p2 - y) ** 2).mean()),
                      "threshold_argmaxF1_uncalibrated": thu, "f1_at_threshold_uncalibrated": f1u, "threshold_argmaxF1_calibrated": thc, "f1_at_threshold_calibrated": f1c, "n_val": int(len(y))}
        else:
            T = temp_fit(P, y)
            Q = temp_apply(P, T)
            out[k] = {"kind": "temperature_multiclass", "temperature": T, "nll_before": M.logloss(y, P), "nll_after": M.logloss(y, Q), "ece_before": M.ece_top(y, P), "ece_after": M.ece_top(y, Q), "n_val": int(len(y))}
    return {"scope": "fitted on VALIDATION predictions (seed-mean for RF/XGB); development evaluation only: calibrated/thresholded scores on the same validation data are optimistic and are NOT a generalization estimate", "items": out}


def wmacro(y, pred, w, labels):
    f = []
    for c in labels:
        s = (w * (y == c)).sum()
        if s <= 0:
            continue
        tp = (w * ((y == c) & (pred == c))).sum()
        pp = (w * (pred == c)).sum()
        pr = tp / pp if pp > 0 else 0.0
        rc = tp / s
        f.append(2 * pr * rc / (pr + rc) if pr + rc > 0 else 0.0)
    return float(np.mean(f)) if f else float("nan")


def harness_group(args):
    cfg, key, models = args
    BOOT_B = cfg["boot_B"]
    from e8j2 import metrics as M
    from e8j2.tasks import VOCAB
    wid, regime, prof, task = key
    P, y, rk = {}, None, None
    for m, recs in models.items():
        P[m] = seed_mean(cfg, recs)
        _, y, rk, _ = load_pred(cfg, recs[0])
    labels = list(range(len(VOCAB[task])))
    stat = {}
    for m in P:
        if task == "event":
            stat[m] = (lambda p: (lambda w: M.wauprc(y, p[:, 1], w)))(P[m])
        else:
            stat[m] = (lambda pr: (lambda w: wmacro(y, pr, w, labels)))(P[m].argmax(1))
    one = np.ones(len(y))
    vec = {m: np.empty(BOOT_B) for m in P}
    for b0, W in M.run_weights(rk, BOOT_B, BOOT_SEED):
        for i in range(W.shape[0]):
            for m in P:
                vec[m][b0 + i] = stat[m](W[i])
    res = {"n_rows": int(len(y)), "n_runs": int(len(set(rk.tolist()))), "B": BOOT_B, "seed": BOOT_SEED, "metric": "AUPRC(event)" if task == "event" else "macro-F1 over supported classes (run-level bootstrap, weighted)",
           "models": {}, "comparisons": []}
    for m in P:
        v = vec[m][~np.isnan(vec[m])]
        res["models"][m] = {"observed": stat[m](one), "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [None, None], "B_valid": int(len(v)),
                            "privileged": m == "B_SCHED_ORACLE"}

    def cmp(a, b, family):
        d = vec[a] - vec[b]
        dd = d[~np.isnan(d)]
        obs = stat[a](one) - stat[b](one)
        if not len(dd):
            return {"a": a, "b": b, "family": family, "diff": float(obs), "ci95": [None, None], "p_two_sided": float("nan")}
        p = 2 * min((np.sum(dd <= 0) + 1) / (len(dd) + 1), (np.sum(dd >= 0) + 1) / (len(dd) + 1))
        return {"a": a, "b": b, "family": family, "diff": float(obs), "ci95": [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))], "p_two_sided": float(min(1.0, p))}
    fam = []
    for a in ("RF", "XGB"):
        for b in ("B_SCHED_OBS", "seq_lr_flattened", "majority_global"):
            if a in P and b in P:
                fam.append(cmp(a, b, "primary"))
    if "RF" in P and "XGB" in P:
        fam.append(cmp("RF", "XGB", "primary"))
    adj = M.holm([c["p_two_sided"] for c in fam])
    for c, ap_ in zip(fam, adj):
        c["p_holm"] = float(ap_)
    res["comparisons"] = fam
    for a in ("RF", "XGB"):
        if a in P and "B_SCHED_ORACLE" in P:
            c = cmp(a, "B_SCHED_ORACLE", "diagnostic_privileged_not_in_holm_family")
            res["comparisons"].append(c)
    return "|".join(key), res


def sha_pred_map(results):
    return {r["exp_id"]: r["pred_sha256"] for r in results if r.get("status") == "OK" and "pred_sha256" in r}


def main():
    global BOOT_B
    ap = argparse.ArgumentParser()
    ap.add_argument("--copy", required=True)
    ap.add_argument("--allowlist_sha", required=True)
    ap.add_argument("--params_sha", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--hp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--no_save_models", action="store_true")
    ap.add_argument("--boot_B", type=int, default=BOOT_B)
    a = ap.parse_args()
    BOOT_B = a.boot_B
    os.makedirs(a.out, exist_ok=False)
    for d in ("predictions", "models"):
        os.makedirs(os.path.join(a.out, d))
    cfg = {"copy": a.copy, "allowlist_sha": a.allowlist_sha, "params_sha": a.params_sha, "folds": a.folds, "out": os.path.abspath(a.out), "save_models": not a.no_save_models, "boot_B": a.boot_B}
    sel = json.load(open(a.hp))
    jobs = build_jobs(sel)
    import sklearn, xgboost, joblib
    rc = {"host": platform.node(), "python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__, "xgboost": xgboost.__version__,
          "workers": a.workers, "n_jobs": len(jobs), "folds_sha256": sha_file(a.folds), "hp_selection_sha256": sha_file(a.hp), "allowlist_sha256": a.allowlist_sha, "params_sha256": a.params_sha,
          "code_sha256": {f: sha_file(os.path.join(HERE, f)) for f in ("j2_val_stage.py", "j2_cv_baselines.py")}, "seeds": SEEDS, "boot_B": BOOT_B, "boot_seed": BOOT_SEED,
          "thread_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}, "refit_on_train_plus_validation": False, "testing_access": False}
    json.dump(rc, open(os.path.join(a.out, "run_config.json"), "w"), indent=1, sort_keys=True)
    ctx = mp.get_context("spawn")
    t0 = time.time()
    with cf.ProcessPoolExecutor(a.workers, mp_context=ctx, initializer=init_worker, initargs=(cfg,)) as ex:
        results = list(ex.map(run_job, jobs, chunksize=1))
    print("fits done: %d jobs, %d OK, %d FAILED, %.1fs" % (len(results), sum(r["status"] == "OK" for r in results), sum(r["status"] != "OK" for r in results), time.time() - t0), flush=True)
    with open(os.path.join(a.out, "val_results.jsonl"), "w") as f:
        for r in results:
            f.write(json.dumps(r, sort_keys=True, default=str) + "\n")
    # registry (par.21): one record per training, failures kept
    with open(os.path.join(a.out, "training_registry.jsonl"), "w") as f:
        for r in results:
            f.write(json.dumps({"exp_id": r["exp_id"], "status": r["status"], "model": r["model"], "seed": r["seed"], "hyperparameters": r.get("cand"), "cell": [r["window"], r["regime"], r["profile"], r["task"]],
                                "n_train_rows": r.get("n_train"), "n_train_runs": r.get("n_runs_train"), "n_val_rows": r.get("n_val"), "train_class_counts": r.get("train_class_counts"),
                                "data_allowlist_sha256": a.allowlist_sha, "frozen_params_sha256": a.params_sha, "cv_fold_registry_sha256": rc["folds_sha256"], "hp_selection_sha256": rc["hp_selection_sha256"],
                                "code_sha256": rc["code_sha256"], "pred_sha256": r.get("pred_sha256"), "model_file": r.get("model_file"), "model_sha256": r.get("model_sha256"), "wall_s": r.get("wall_s"),
                                "started_utc": r.get("started_utc"), "finished_utc": r.get("finished_utc"), "host": rc["host"], "neural": False, "fit_data": "training split only (180 runs)", "evaluated_on": "validation (development)",
                                "error": r.get("error")}, sort_keys=True, default=str) + "\n")
    if any(r["status"] != "OK" for r in results):
        print("FAILED jobs present; calibration/harness continue on OK jobs only", flush=True)
    # calibration / thresholds on validation
    cal = calibration_stage(cfg, results)
    json.dump(cal, open(os.path.join(a.out, "calibration.json"), "w"), indent=1, sort_keys=True, default=str)
    # harness
    groups = {}
    for r in results:
        if r["status"] == "OK" and r["task"] != "tte":
            groups.setdefault((r["window"], r["regime"], r["profile"], r["task"]), {}).setdefault(r["model"], []).append(r)
    t1 = time.time()
    with cf.ProcessPoolExecutor(max(1, min(a.workers, len(groups))), mp_context=ctx) as ex2:
        hres = dict(ex2.map(harness_group, [(cfg, k, m) for k, m in sorted(groups.items())], chunksize=1))
    json.dump({"design": "run-level multinomial bootstrap B=%d seed=%d on VALIDATION predictions (RF/XGB: seed-mean probabilities); paired differences share resamples; Holm within each (cell,profile,task) primary family; B_SCHED_ORACLE is privileged and diagnostic only" % (BOOT_B, BOOT_SEED),
               "groups": hres}, open(os.path.join(a.out, "harness.json"), "w"), indent=1, sort_keys=True, default=str)
    print("harness done: %d groups, %.1fs" % (len(hres), time.time() - t1), flush=True)
    # reproducibility subset (par.22): same jobs again in a fresh pool; predictions must be bitwise identical
    sub = [j for j in jobs if j["window"] == "W_E" and j["regime"] == "R0" and j["profile"] == "F1" and j["task"] != "tte" and (j["model"] not in ("RF", "XGB") or j["seed"] in (11, 23))]
    for j in sub:
        j["exp_id"] = j["exp_id"].replace("val|", "repro|", 1)
    t2 = time.time()
    with cf.ProcessPoolExecutor(max(1, min(a.workers, len(sub))), mp_context=ctx, initializer=init_worker, initargs=(dict(cfg, save_models=False),)) as ex3:
        rr = list(ex3.map(run_job, sub, chunksize=1))
    first = sha_pred_map(results)
    cmp_ = [{"exp_id": j["exp_id"], "match": first.get(j["exp_id"].replace("repro|", "val|", 1)) == r.get("pred_sha256") and r.get("status") == "OK"} for j, r in zip(sub, rr)]
    json.dump({"subset": "W_E/R0/F1, all tasks, all non-RF/XGB models + RF/XGB seeds 11 and 23", "n": len(cmp_), "n_identical": sum(c["match"] for c in cmp_), "all_identical": all(c["match"] for c in cmp_),
               "items": cmp_, "elapsed_s": round(time.time() - t2, 1)}, open(os.path.join(a.out, "reproducibility.json"), "w"), indent=1)
    print("reproducibility: %d/%d identical" % (sum(c["match"] for c in cmp_), len(cmp_)), flush=True)
    # summary of development evaluation
    summ = {}
    for r in results:
        if r["status"] != "OK" or r["task"] == "tte":
            continue
        k = "|".join([r["window"], r["regime"], r["profile"], r["task"], r["model"]])
        met = "auprc" if r["task"] == "event" else "macro_f1_supported"
        summ.setdefault(k, []).append(r["pooled"][met])
    json.dump({"metric_event": "AUPRC", "metric_other": "macro-F1 supported (pooled)", "scope": "development evaluation on validation; mean/sd over seeds for RF/XGB",
               "cells": {k: {"mean": float(np.mean(v)), "sd": float(np.std(v)), "n": len(v)} for k, v in sorted(summ.items())}}, open(os.path.join(a.out, "val_summary.json"), "w"), indent=1)
    mb = sum(r.get("model_bytes", 0) for r in results)
    print("models saved: %d files %.1f MB" % (sum(1 for r in results if r.get("model_file")), mb / 1e6))
    print("VAL_STAGE_DONE failed=%d" % sum(r["status"] != "OK" for r in results))


if __name__ == "__main__":
    main()
