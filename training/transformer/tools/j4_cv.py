#!/usr/bin/env python3
"""ETAPA8 J4 / S6c: grouped stratified 3-fold CV (J2 fold registry, unchanged) for the new neural spaces M2 TF_static, M3 TF_HIST_SUM, M4 TF_DT (F1/F2), protocol v01_3. TRAINING split only
(J1 fail-closed loader). One process per worker, 1 thread. Phases: search (W_E/R0) -> hp_selection.json -> base (W_E/R1_d0.1, W_A/R0 with the selected HP) -> reproducibility reruns.
Selection (fixed in protocol v01_3, identical to J3): composite = mean over the 3 folds of mean(event AUPRC, stage macro-F1 supported, target macro-F1 supported); tie -> fewer parameters, then lower candidate id.
Control families M3_ctrl/M4_ctrl reuse the HP of their twin family and are NOT searched. Failures stay in the registry."""
import argparse, concurrent.futures as cf, hashlib, json, multiprocessing as mp, os, resource, sys, time, traceback
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
_G = {}
FAMS = ("M2", "M3", "M4")


def H(b):
    return hashlib.sha256(b).hexdigest()


def init_worker(cfg):
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass
    import warnings; warnings.filterwarnings("ignore")
    sys.path[:0] = [os.path.join(HERE, "..", "src"), cfg["vendor"], cfg["j1src"]]
    from e8loader.loader import Release
    _G["cfg"] = cfg
    _G["rel"] = Release(cfg["copy"], os.path.join(cfg["copy"], "ALLOWLIST.sha256"), cfg["allowlist_sha"], cfg["params_sha"], os.path.join(cfg["out"], "access_w%d.jsonl" % os.getpid()))
    _G["win"], _G["mt"], _G["ex"], _G["hist"] = {}, {}, {}, {}
    _G["reg"] = json.load(open(cfg["folds"]))
    _G["sc"] = json.load(open(cfg["static_json"]))


def win(wid):
    from e8loader.loader import Window
    if wid not in _G["win"]:
        _G["win"][wid] = Window(_G["rel"], "training", wid)
    return _G["win"][wid]


def get_mt(wid, regime, profile):
    from e8j2 import data
    from e8nn import mtdata as D
    k = (wid, regime, profile)
    if k not in _G["mt"]:
        w = win(wid)
        tasks = list(D.HEAD_TASKS[profile]) + ["tte"]
        cells = {t: data.load_cell(w, t, regime, profile) for t in tasks}
        _G["mt"][k] = D.build(cells, int(w.T), profile)
    return _G["mt"][k]


def get_ex(wid, regime, profile):
    from e8j4 import extras
    k = (wid, regime, profile)
    if k not in _G["ex"]:
        if wid not in _G["hist"]:
            d = _G["cfg"]["hist_dir"]
            _G["hist"][wid] = (np.load(os.path.join(d, wid, "hist_sum_raw.npy")), extras.load_hist_params(os.path.join(d, wid, "hist_sum_params_train.json")))
        raw, par = _G["hist"][wid]
        e = extras.build_extras(win(wid), get_mt(wid, regime, profile), regime, profile, raw, par)
        _G["ex"][k] = {x: e[x] for x in ("hist", "twin_nodes", "twin_global")}
    return _G["ex"][k]


def eval_nn(mt, pred, va):
    from e8j2 import metrics as M
    out = {}
    e = va & mt.mask["event"]
    out["event"] = {"n": int(e.sum()), **{k: v for k, v in M.binary_metrics(mt.y["event"][e], pred["event"][e[va]]).items() if k in ("auprc", "auroc", "brier", "ece", "macro_f1_supported", "balanced_accuracy", "prevalence")}}
    for name, key, nc in (("stage_first", "stage", 5), (mt.tasks[2], "target", 2)):
        g = va & mt.mask[name]
        sc = M.scalar_class_metrics(mt.y[name][g], pred[key][g[va]].argmax(1), list(range(nc)))
        out[name] = {**sc, "logloss": M.logloss(mt.y[name][g], pred[key][g[va]]), "brier": M.brier_multi(mt.y[name][g], pred[key][g[va]]), "ece_top": M.ece_top(mt.y[name][g], pred[key][g[va]])}
    return out


def run_job(job):
    t0 = time.time(); c0 = time.process_time()
    out = {k: job[k] for k in ("exp_id", "stage", "family", "profile", "window", "regime", "cand_id", "fold", "seed")}
    out["hp"] = job.get("hp"); out["started_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)); out["pid"] = os.getpid()
    cfg = _G["cfg"]; reg = _G["reg"]
    try:
        from e8j2 import folds as F, metrics as M
        from e8j4 import train4 as TR, extras
        from e8nn import mtdata as D
        mt = get_mt(job["window"], job["regime"], job["profile"]); ex = get_ex(job["window"], job["regime"], job["profile"])
        static = extras.static_from_json(_G["sc"], job["profile"])[0]
        tr, va = F.fold_row_masks(reg, mt.run_key, job["fold"])
        fm, em = D.inner_split(mt.run_key[tr], 0.15, 7)
        fit_mask = np.zeros(len(tr), bool); es_mask = np.zeros(len(tr), bool)
        fit_mask[np.flatnonzero(tr)[fm]] = True; es_mask[np.flatnonzero(tr)[em]] = True
        assert not (fit_mask & va).any() and not (es_mask & va).any()
        r = TR.fit(job["family"], job["hp"], mt, ex, fit_mask, es_mask, job["seed"], job["profile"], static)
        pred = TR.predict(r["model"], r["heads"], mt.x[va], {k: v[va] for k, v in ex.items()})
        ev = eval_nn(mt, pred, va)
        tt = va & mt.mask["tte"]
        sv = M.survival_report(pred["hazard_logits"][tt[va]], mt.tte_t[tt], mt.tte_e[tt], 1.0, ref=(mt.tte_t[fit_mask & mt.mask["tte"]], mt.tte_e[fit_mask & mt.mask["tte"]]))
        comp = float(np.mean([ev["event"]["auprc"], ev["stage_first"]["macro_f1_supported"], ev[mt.tasks[2]]["macro_f1_supported"]]))
        fn = H(job["exp_id"].encode())[:20]
        P = np.concatenate([pred["event"][:, None], pred["stage"], pred["target"], pred["hazard_logits"]], 1)
        np.savez_compressed(os.path.join(cfg["out"], "predictions", fn + ".npz"), P=P, row_idx=mt.row_idx[va], run_key=mt.run_key[va].astype(str), fold=job["fold"])
        out.update({"status": "OK", "n_params": r["n_params"], "epochs_run": r["epochs_run"], "best_epoch": r["best_epoch"], "best_es_loss": r["best_es_loss"], "state_sha": TR.state_sha(r["model"]),
                    "pred_file": fn + ".npz", "pred_sha256": H(np.ascontiguousarray(P).tobytes()), "n_fit": int(fit_mask.sum()), "n_es": int(es_mask.sum()), "n_eval": int(va.sum()),
                    "eval": ev, "survival": {"nll_mean": sv["nll_mean"], "c_index": sv["c_index_harrell_horizon_risk"], "ipcw_brier": {k: v["score"] for k, v in sv["ipcw_brier"].items()}, "n": sv["n"]},
                    "composite": comp, "criterion": comp, "history_tail": r["history"][-3:]})
    except Exception as ex_:
        out.update({"status": "FAILED", "error": "%s: %s" % (type(ex_).__name__, ex_), "traceback_sha256": H(traceback.format_exc().encode()), "traceback_tail": traceback.format_exc()[-600:]})
    out["wall_s"] = round(time.time() - t0, 3); out["cpu_s"] = round(time.process_time() - c0, 3); out["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    out["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return out


def clean_hp(c):
    return {k: v for k, v in c.items() if not k.startswith("n_params") and not k.startswith("tier")}


def select(results, cand):
    """cand: {"F1/M2": [hp...]}. Per (family, profile): best candidate (higher composite); tie -> fewer params, then candidate id."""
    info = {}
    for key, cs in cand.items():
        pr, f = key.split("/")
        for c in cs:
            info[(f, pr, c["cand_id"])] = {"hp": clean_hp(c), "complexity": c["n_params_%s_W_E" % pr]}
    grp = {}
    for r in results:
        if r["stage"] == "cv_search_nn4":
            grp.setdefault((r["family"], r["profile"], r["cand_id"]), []).append(r)
    by = {}
    for (f, pr, cid), rs in grp.items():
        ok = [r for r in rs if r["status"] == "OK"]; vals = [r["criterion"] for r in ok]
        mean = float(np.mean(vals)) if len(ok) == len(rs) and all(v == v for v in vals) else float("nan")
        by.setdefault((f, pr), []).append({"cand_id": cid, "n_folds_ok": len(ok), "n_folds": len(rs), "fold_values": vals, "mean": mean, "complexity": info[(f, pr, cid)]["complexity"], "hp": info[(f, pr, cid)]["hp"]})
    sel = {}
    for (f, pr), lst in sorted(by.items()):
        valid = [c for c in lst if c["mean"] == c["mean"]]
        if not valid:
            sel["%s|%s" % (f, pr)] = {"status": "NO_VALID_CANDIDATE", "candidates": lst}; continue
        best = sorted(valid, key=lambda c: (-c["mean"], c["complexity"], c["cand_id"]))[0]
        sel["%s|%s" % (f, pr)] = {"status": "OK", "selected": best["cand_id"], "hp": best["hp"], "mean_criterion": best["mean"], "criterion": "composite (higher better)", "candidates": sorted(lst, key=lambda c: c["cand_id"])}
    return sel


def main():
    ap = argparse.ArgumentParser()
    for k in ("copy", "allowlist_sha", "params_sha", "folds", "protocol", "matrix", "out", "j1src", "vendor", "hist_dir", "static_json"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--workers", type=int, default=48)
    a = ap.parse_args()
    sys.path[:0] = [os.path.join(HERE, "..", "src"), a.vendor]
    os.makedirs(os.path.join(a.out, "predictions"), exist_ok=False)
    cfg = {k: getattr(a, k) for k in ("copy", "allowlist_sha", "params_sha", "folds", "out", "j1src", "vendor", "hist_dir", "static_json")}
    proto = json.load(open(a.protocol)); matrix = json.load(open(a.matrix))
    cand = proto["j4_capacity"]["candidates"]
    hp_of = {}
    for key, cs in cand.items():
        pr, f = key.split("/")
        for c in cs:
            hp_of[(f, pr, c["cand_id"])] = clean_hp(c)
    rows = matrix["rows"]
    search = [dict(r, hp=hp_of[(r["family"], r["profile"], r["cand_id"])]) for r in rows if r["stage"] == "cv_search_nn4"]
    base = [r for r in rows if r["stage"] == "cv_base_nn4"]
    ctx = mp.get_context("spawn"); results = []; t0 = time.time()
    with cf.ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx, initializer=init_worker, initargs=(cfg,)) as ex:
        results += list(ex.map(run_job, search, chunksize=1))
        print("SEARCH done n=%d ok=%d failed=%d wall=%.1fs" % (len(search), sum(r["status"] == "OK" for r in results), sum(r["status"] != "OK" for r in results), time.time() - t0), flush=True)
        sel = select(results, cand)
        json.dump(sel, open(os.path.join(a.out, "hp_selection.json"), "w"), indent=1, sort_keys=True)
        bj = []
        for r in base:
            s_ = sel.get("%s|%s" % (r["family"], r["profile"]))
            if not s_ or s_["status"] != "OK":
                bj.append(dict(r, hp=None, _nosel=True)); continue
            bj.append(dict(r, cand_id=s_["selected"], hp=s_["hp"], exp_id=r["exp_id"].replace("SELECTED", s_["selected"])))
        runnable = [j for j in bj if not j.get("_nosel")]
        results += [dict(exp_id=j["exp_id"], stage=j["stage"], family=j["family"], profile=j["profile"], window=j["window"], regime=j["regime"], cand_id="-", fold=j["fold"], seed=j["seed"], status="FAILED", error="no valid selection") for j in bj if j.get("_nosel")]
        results += list(ex.map(run_job, runnable, chunksize=1))
        rep_jobs = [dict(r, exp_id=r["exp_id"] + "|REPRO") for r in search if r["fold"] == 0 and r["cand_id"].endswith("_00")]
        rep = list(ex.map(run_job, rep_jobs, chunksize=1))
    orig = {r["exp_id"]: r for r in results}
    rp = [{"exp_id": x["exp_id"][:-6], "identical_pred": x.get("pred_sha256") == orig[x["exp_id"][:-6]].get("pred_sha256"), "identical_state": x.get("state_sha") == orig[x["exp_id"][:-6]].get("state_sha"), "status": x["status"]} for x in rep]
    json.dump({"n": len(rp), "n_identical_pred": sum(x["identical_pred"] for x in rp), "n_identical_state": sum(bool(x["identical_state"]) for x in rp if x["status"] == "OK"), "rows": rp}, open(os.path.join(a.out, "reproducibility.json"), "w"), indent=1)
    with open(os.path.join(a.out, "cv_results.jsonl"), "w") as f:
        for r in results:
            f.write(json.dumps(r, sort_keys=True, default=str) + "\n")
    n_planned = len(search) + len(base); n_ok = sum(r["status"] == "OK" for r in results)
    summ = {"planned": n_planned, "executed": len(results), "ok": n_ok, "failed": len(results) - n_ok, "wall_s": round(time.time() - t0, 1), "workers": a.workers, "repro_identical": "%d/%d" % (sum(x["identical_pred"] for x in rp), len(rp))}
    json.dump(summ, open(os.path.join(a.out, "cv_summary.json"), "w"), indent=1)
    print("CV_DONE", json.dumps(summ))


if __name__ == "__main__":
    main()
