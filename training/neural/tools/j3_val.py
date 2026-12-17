#!/usr/bin/env python3
"""ETAPA8 J3 / S5c: VALIDATION STAGE for the neural families (GRU, LSTM, TF_noDT) and the classical discrete-hazard TTE (RF/XGB), plus learning curves, ablations,
R1 transfer sensitivities, calibration/thresholds, alarms/lead time, run-level bootstrap with the pre-declared Holm family (IMPL-003 par.5-8, 21, 22).
Loader: e8loader_tv (training+validation ceiling; testing always refused). Fits use TRAINING rows only; validation rows are used for early stopping / checkpoint selection
(documented, optimistic) and for development evaluation. No refit on train+validation. Outputs are development evidence, NOT a generalization estimate."""
import argparse, concurrent.futures as cf, hashlib, json, multiprocessing as mp, os, platform, resource, sys, time, traceback
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [11, 23, 37, 53, 71]
R1_TRANSFER = ["R1_d0.001", "R1_d0.5", "R1_d1.0", "R1_d2.0"]
NN = ("GRU", "LSTM", "TF_noDT")
TTE = ("RF_discrete_hazard", "XGB_discrete_hazard")
BOOT_SEED = 20261204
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
    import warnings; warnings.filterwarnings("ignore")
    sys.path[:0] = [os.path.join(HERE, "..", "src"), os.path.join(cfg["s3c"], "src"), os.path.join(cfg["s3c"], "tools"), HERE]
    from e8loader_tv.loader import Release
    _G["cfg"] = cfg
    _G["rel"] = Release(cfg["copy"], os.path.join(cfg["copy"], "ALLOWLIST.sha256"), cfg["allowlist_sha"], cfg["params_sha"], os.path.join(cfg["out"], "access_w%d.jsonl" % os.getpid()), allowed_splits=("training", "validation"))
    _G["swin"], _G["mt"], _G["cell"] = {}, {}, {}
    _G["lc"] = json.load(open(cfg["lc"]))["subsets"]
    _G["train_runs"] = set(json.load(open(cfg["folds"]))["folds"][0]["train_runs"]) | set(json.load(open(cfg["folds"]))["folds"][0]["inner_validation_runs"])


def get_swin(wid):
    if wid not in _G["swin"]:
        from e8loader_tv.loader import Window
        from e8j2.stacked import StackedWindow
        wt, wv = Window(_G["rel"], "training", wid), Window(_G["rel"], "validation", wid)
        if set(wt.run_key.tolist()) != _G["train_runs"]:
            raise RuntimeError("training window runs differ from the CV registry runs")
        _G["swin"][wid] = StackedWindow(wt, wv)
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


def get_mt(wid, regime, profile):
    from e8nn import mtdata as D
    k = (wid, regime, profile)
    if k not in _G["mt"]:
        sw = get_swin(wid)
        base = "F1" if profile.startswith("F1") else "F2"
        cells = {t: get_cell(wid, regime, profile, t) for t in list(D.HEAD_TASKS[base]) + ["tte"]}
        m = D.build(cells, int(sw.T), base)
        m.split = sw.split_arr[m.row_idx]
        m.cutoff_ns = sw.cutoff_ns[m.row_idx]
        _G["mt"][k] = m
    return _G["mt"][k]


def lc_runs(frac):
    k = ("%g" % frac)
    return set(_G["lc"][k]["runs"])


def surv_rec(sv):
    return {"nll_mean": sv["nll_mean"], "c_index": sv["c_index_harrell_horizon_risk"], "ipcw_brier": {k: v["score"] for k, v in sv["ipcw_brier"].items()}, "n": sv["n"]}


def save_pred(cfg, name, **arrs):
    np.savez_compressed(os.path.join(cfg["out"], "predictions", name + ".npz"), **arrs)


def nn_eval_all(mt, pred, va, tr_fit):
    """Neural evaluation on validation rows: heads + survival (reference population = the rows the model was fitted on)."""
    import j3_cv
    from e8j2 import metrics as M
    ev = j3_cv.eval_nn(mt, pred, va)
    tt = va & mt.mask["tte"]
    ref = tr_fit & mt.mask["tte"]
    sv = M.survival_report(pred["hazard_logits"][tt[va]], mt.tte_t[tt], mt.tte_e[tt], 1.0, ref=(mt.tte_t[ref], mt.tte_e[ref]))
    return ev, surv_rec(sv)


def pack_nn(mt, pred, va):
    P = np.concatenate([pred["event"][:, None], pred["stage"], pred["target"], pred["hazard_logits"]], 1)
    return dict(P=P, row_idx=mt.row_idx[va], run_key=mt.run_key[va].astype(str), configuration=mt.configuration[va].astype(str), cutoff_ns=mt.cutoff_ns[va],
                y_event=mt.y["event"][va], m_event=mt.mask["event"][va], y_stage=mt.y["stage_first"][va], m_stage=mt.mask["stage_first"][va], y_target=mt.y[mt.tasks[2]][va], m_target=mt.mask[mt.tasks[2]][va],
                tte_t=mt.tte_t[va], tte_e=mt.tte_e[va], m_tte=mt.mask["tte"][va])


def run_job(job):
    t0 = time.time(); c0 = time.process_time()
    out = {k: job.get(k) for k in ("exp_id", "stage", "family", "profile", "window", "regime", "cand_id", "seed", "fraction", "ablation", "repro")}
    out["hp"] = job.get("hp"); out["started_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)); out["pid"] = os.getpid()
    cfg = _G["cfg"]
    try:
        fam = job["family"]
        if fam in NN:
            _run_nn(job, out, cfg)
        elif fam in TTE:
            _run_tte(job, out, cfg)
        else:
            _run_cls(job, out, cfg)
    except Exception as ex:
        out.update({"status": "FAILED", "error": "%s: %s" % (type(ex).__name__, ex), "traceback_sha256": H(traceback.format_exc().encode()), "traceback_tail": traceback.format_exc()[-600:]})
    for kk in [k for k in _G["mt"] if k[1] in R1_TRANSFER or "minus" in k[2]]:      # bound worker RAM: transfer/ablation cells are not kept
        del _G["mt"][kk]
    for kk in [k for k in _G["cell"] if k[1] in R1_TRANSFER or "minus" in k[2]]:
        del _G["cell"][kk]
    out["wall_s"] = round(time.time() - t0, 3); out["cpu_s"] = round(time.process_time() - c0, 3); out["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    out["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return out


def fit_masks(mt, frac):
    trm, vam = mt.split == "training", mt.split == "validation"
    if frac is not None and frac < 1.0:
        keep = lc_runs(frac)
        trm = trm & np.array([r in keep for r in mt.run_key])
    return trm, vam


def _run_nn(job, out, cfg):
    from e8nn import train as TR
    import torch
    mt = get_mt(job["window"], job["regime"], job["profile"])
    trm, vam = fit_masks(mt, job.get("fraction"))
    assert not (trm & vam).any()
    r = TR.fit(job["family"], job["hp"], mt, trm, vam, job["seed"])
    t1 = time.time(); pred = TR.predict(r["model"], r["heads"], mt.x[vam]); inf_s = time.time() - t1
    ev, sv = nn_eval_all(mt, pred, vam, trm)
    fn = H(job["exp_id"].encode())[:20]
    pk = pack_nn(mt, pred, vam)
    save_pred(cfg, fn, **pk)
    out.update({"status": "OK", "n_params": r["n_params"], "epochs_run": r["epochs_run"], "best_epoch": r["best_epoch"], "best_es_loss": r["best_es_loss"], "state_sha": TR.state_sha(r["model"]),
                "pred_file": fn + ".npz", "pred_sha256": H(np.ascontiguousarray(pk["P"]).tobytes()), "n_fit_rows": int(trm.sum()), "n_fit_runs": int(len(set(mt.run_key[trm].tolist()))), "n_val_rows": int(vam.sum()),
                "n_val_runs": int(len(set(mt.run_key[vam].tolist()))), "eval": ev, "survival": sv, "infer_ms_per_1k_rows": round(1000.0 * inf_s / max(1, int(vam.sum())) * 1000, 3),
                "history_tail": r["history"][-3:], "es_on": "validation (documented optimistic)"})
    if job["stage"] == "val_final_nn" and not job.get("repro"):
        mp_ = os.path.join(cfg["out"], "models", fn + ".pt")
        torch.save({"state_dict": r["model"].state_dict(), "hp": job["hp"], "family": job["family"], "profile": job["profile"], "window": job["window"], "regime": job["regime"], "seed": job["seed"],
                    "T": int(mt.x.shape[1]), "F": int(mt.x.shape[2]), "K": int(mt.K), "calibrator": None}, mp_)
        out["model_file"], out["model_sha256"], out["model_bytes"] = os.path.basename(mp_), sha_file(mp_), os.path.getsize(mp_)
        if job["regime"] == "R0":      # R1 sensitivities by TRANSFER (no refit)
            tr_out = {}
            for rg in R1_TRANSFER:
                m2 = get_mt(job["window"], rg, job["profile"])
                va2 = m2.split == "validation"
                p2 = TR.predict(r["model"], r["heads"], m2.x[va2])
                ev2, sv2 = nn_eval_all(m2, p2, va2, (m2.split == "training"))
                f2 = H((job["exp_id"] + "|" + rg).encode())[:20]
                pk2 = pack_nn(m2, p2, va2); save_pred(cfg, f2, **pk2)
                tr_out[rg] = {"eval": ev2, "survival": sv2, "pred_file": f2 + ".npz", "pred_sha256": H(np.ascontiguousarray(pk2["P"]).tobytes()), "n_val_rows": int(va2.sum())}
            out["transfer"] = tr_out


def _run_tte(job, out, cfg):
    from e8j2 import metrics as M
    from e8tte import tte_classical as TT
    cell = get_cell(job["window"], job["regime"], job["profile"], "tte")
    trm, vam = cell.split == "training", cell.split == "validation"
    if job.get("fraction") is not None and job["fraction"] < 1.0:
        keep = lc_runs(job["fraction"]); trm = trm & np.array([r in keep for r in cell.run_key])
    X = cell.X_flat
    K = int(get_swin(job["window"]).T)
    cls = TT.HazardRF if job["family"].startswith("RF") else TT.HazardXGB
    m = cls(job["hp"], job["seed"]).fit(X[trm], cell.t[trm], cell.e[trm], 1.0, K)
    t1 = time.time(); h = m.hazards(X[vam]); inf_s = time.time() - t1
    sv = M.survival_report(TT.to_logits(h), cell.t[vam], cell.e[vam], 1.0, ref=(cell.t[trm], cell.e[trm]))
    fn = H(job["exp_id"].encode())[:20]
    save_pred(cfg, fn, P=h, row_idx=cell.rowset_idx[vam], run_key=cell.run_key[vam].astype(str), configuration=cell.configuration[vam].astype(str), tte_t=cell.t[vam], tte_e=cell.e[vam])
    out.update({"status": "OK", "n_person_period": m.n_pp, "pos_rate": m.pos_rate, "pred_file": fn + ".npz", "pred_sha256": H(np.ascontiguousarray(h).tobytes()), "n_fit_rows": int(trm.sum()), "n_val_rows": int(vam.sum()),
                "survival": surv_rec(sv), "infer_ms_per_1k_rows": round(1000.0 * inf_s / max(1, int(vam.sum())) * 1000, 3)})
    if job["stage"] == "val_final_tte" and not job.get("repro") and job["seed"] == SEEDS[0]:      # seed-11 model files only (size); all seeds keep predictions + hashes
        import pickle
        mp_ = os.path.join(cfg["out"], "models", fn + ".pkl")
        pickle.dump({"model": m, "hp": job["hp"], "seed": job["seed"], "family": job["family"], "profile": job["profile"]}, open(mp_, "wb"))
        out["model_file"], out["model_sha256"], out["model_bytes"] = os.path.basename(mp_), sha_file(mp_), os.path.getsize(mp_)
    if job["stage"] == "val_final_tte" and not job.get("repro") and job["regime"] == "R0":
        if True:
            tr_out = {}
            for rg in R1_TRANSFER:
                c2 = get_cell(job["window"], rg, job["profile"], "tte"); v2 = c2.split == "validation"
                h2 = m.hazards(c2.X_flat[v2])
                s2 = M.survival_report(TT.to_logits(h2), c2.t[v2], c2.e[v2], 1.0, ref=(cell.t[trm], cell.e[trm]))
                tr_out[rg] = {"survival": surv_rec(s2), "n_val_rows": int(v2.sum()), "pred_sha256": H(np.ascontiguousarray(h2).tobytes())}
            out["transfer"] = tr_out


def _run_cls(job, out, cfg):
    """RF / XGB per-task classical models (learning curves, ablations): J2 selected HP of the same model, profile F1."""
    import j2_cv_baselines as CV
    from e8j2 import baselines as B, tasks as T
    fam = job["family"]
    res = {}
    for task in ("event", "stage_first", "target_abs"):
        D = get_cell(job["window"], job["regime"], job["profile"], task)
        tr, va = np.flatnonzero(D.split == "training"), np.flatnonzero(D.split == "validation")
        if job.get("fraction") is not None and job["fraction"] < 1.0:
            keep = lc_runs(job["fraction"]); tr = tr[np.array([r in keep for r in D.run_key[tr]])]
        cand = job["hp"][task]
        mod = (B.RF if fam == "RF" else B.XGB)(cand, job["seed"]).fit(D, tr, {})
        P = np.ascontiguousarray(mod.predict_proba(D, va, {}), dtype=np.float64)
        tc = T.counts_by_class(task, D.y[tr])
        fn = H((job["exp_id"] + "|" + task).encode())[:20]
        save_pred(cfg, fn, P=P, idx=D.rowset_idx[va], y=D.y[va], run_key=D.run_key[va].astype(str), configuration=D.configuration[va].astype(str))
        res[task] = {"pred_file": fn + ".npz", "pred_sha256": H(P.tobytes()), "n_fit_rows": int(len(tr)), "n_val_rows": int(len(va)), "cand_id": cand.get("cand_id"), **CV.eval_record(D, task, va, P, tc)}
    out.update({"status": "OK", "tasks": res})


# ------------------------------------------------------------------------------------------------------------- job list
def build_jobs(matrix, nn_hp, j2_hp, repro_n=True):
    jobs = []
    for r in matrix["rows"]:
        st = r["stage"]
        if st not in ("val_final_nn", "val_final_tte", "learning_curve", "ablation"):
            continue
        fam, prof = r["family"], r["profile"]
        key = "%s|%s" % (fam, "F2" if prof == "F2" else "F1")
        j = {"exp_id": r["exp_id"], "stage": st, "family": fam, "profile": prof, "window": r["window"], "regime": r["regime"], "seed": r["seed"], "cand_id": None,
             "fraction": r.get("fraction"), "ablation": r.get("ablation")}
        if fam in NN or fam in TTE:
            s = nn_hp[key]
            if s.get("status") != "OK":
                raise RuntimeError("no valid CV selection for " + key)
            j["hp"], j["cand_id"] = s["hp"], s["selected"]
        else:
            j["hp"] = {t: j2_hp["selected"]["F1|%s|%s" % (t, fam)]["cand"] for t in ("event", "stage_first", "target_abs")}
            j["cand_id"] = "J2_selected"
        jobs.append(j)
    if repro_n:      # reproducibility: seed 11, W_E/R0 final fits of every neural family (F1,F2) + both TTE (F1) rerun in a fresh pool
        sub = [j for j in jobs if j["stage"] in ("val_final_nn", "val_final_tte") and j["window"] == "W_E" and j["regime"] == "R0" and j["seed"] == SEEDS[0] and (j["stage"] == "val_final_nn" or j["profile"] == "F1")]
        for j in sub:
            jobs.append(dict(j, exp_id=j["exp_id"] + "|repro", repro=True))
    return jobs


# ------------------------------------------------------------------------------------------------------------- post-processing
def load_npz(cfg, f):
    return np.load(os.path.join(cfg["out"], "predictions", f), allow_pickle=False)


def seed_mean_nn(cfg, recs):
    zs = [load_npz(cfg, r["pred_file"]) for r in sorted(recs, key=lambda r: r["seed"])]
    base = zs[0]
    for z in zs[1:]:
        assert np.array_equal(z["row_idx"], base["row_idx"])
    return {k: base[k] for k in base.files if k != "P"}, np.mean([z["P"] for z in zs], axis=0)


def thresholds(p, y):
    from j2_val_stage import best_f1_threshold
    f1, th = best_f1_threshold(p, y)
    out = {"argmax_f1": {"threshold": th, "f1": f1}}
    order = np.unique(np.round(p, 6))
    P1 = y.sum()
    rec_thr = prec_thr = None
    for thr in order[::-1]:
        pr = p >= thr; tp = (pr & (y == 1)).sum()
        if tp / max(1, P1) >= 0.8:
            rec_thr = float(thr); break
    for thr in order:
        pr = p >= thr; tp = (pr & (y == 1)).sum()
        if pr.sum() > 0 and tp / pr.sum() >= 0.8:
            prec_thr = float(thr); break
    out["recall_ge_0.8"] = {"threshold": rec_thr}
    out["precision_ge_0.8"] = {"threshold": prec_thr}
    return out


def alarm_eval(p, y, rk, cut, start, thr, Hs):
    """alarm at cutoff c if p>=thr; cooldown H after an alarm per run; confirmed if the row label says a GT stage start falls in (c,c+H]; lead = start-c where the start is
    reconstructed from the tte rows (cutoff + tte_s). Events = distinct (run,start) among validation rows with a defined start within H."""
    n_al = n_conf = 0; leads = {}; events = set(); conf_def = 0
    for r in np.unique(rk):
        ix = np.flatnonzero(rk == r); ix = ix[np.argsort(cut[ix], kind="stable")]
        last = -1e30
        for i in ix:
            if start[i] >= 0 and (start[i] - cut[i]) / 1e9 <= Hs:
                events.add((r, int(start[i])))
            if p[i] >= thr and cut[i] >= last + Hs * 1e9:
                last = cut[i]; n_al += 1
                if y[i] == 1:
                    n_conf += 1
                    if start[i] >= 0:
                        conf_def += 1
                        k = (r, int(start[i])); l = (start[i] - cut[i]) / 1e9
                        if k not in leads or l > leads[k]:
                            leads[k] = l          # earliest confirmed alarm = largest lead
    ant = [k for k in leads if k in events]
    L = np.array([leads[k] for k in ant]) if ant else np.array([])
    nruns = len(np.unique(rk))
    return {"threshold": thr, "n_alarms": int(n_al), "n_confirmed": int(n_conf), "n_unconfirmed": int(n_al - n_conf), "unconfirmed_per_run": float((n_al - n_conf) / max(1, nruns)),
            "n_events": len(events), "n_anticipated": len(ant), "coverage": float(len(ant) / len(events)) if events else float("nan"), "lead_mean_s": float(L.mean()) if len(L) else float("nan"),
            "lead_median_s": float(np.median(L)) if len(L) else float("nan"), "confirmed_alarms_with_defined_start": int(conf_def), "n_runs": int(nruns), "horizon_s": Hs,
            "note": "unconfirmed alarms are NOT an operational false-alarm rate (no benign-only runs)"}


def starts_from(meta):
    """start_ns per validation row from tte info (tte rows with e==1): cutoff + tte_s."""
    st = np.full(len(meta["row_idx"]), -1, dtype=np.int64)
    ok = meta["m_tte"].astype(bool) & (meta["tte_e"] == 1)
    st[ok] = meta["cutoff_ns"][ok] + np.round(meta["tte_t"][ok] * 1e9).astype(np.int64)
    return st


def boot_vec(args):
    """Bootstrap vectors for one (profile, model): returns metric vector over B run-level resamples (event AUPRC) - same resamples for every model (same run_key order)."""
    from e8j2 import metrics as M
    key, y, p, rk, B = args
    out = np.empty(B)
    for b0, W in M.run_weights(rk, B, BOOT_SEED):
        for i in range(W.shape[0]):
            out[b0 + i] = M.wauprc(y, p, W[i])
    return key, out, float(M.wauprc(y, p, np.ones(len(y))))


def boot_multi(args):
    """macro-F1 supported (stage/target heads) bootstrap vector for one model."""
    from j2_val_stage import wmacro
    key, y, pred, labels, rk, B = args
    from e8j2 import metrics as M
    out = np.empty(B)
    for b0, W in M.run_weights(rk, B, BOOT_SEED):
        for i in range(W.shape[0]):
            out[b0 + i] = wmacro(y, pred, W[i], labels)
    return key, out, float(wmacro(y, pred, np.ones(len(y)), labels))


def ci(v):
    v = v[~np.isnan(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [None, None]


def paired(va, vb, oa, ob):
    d = va - vb; dd = d[~np.isnan(d)]
    if not len(dd):
        return {"diff": oa - ob, "ci95": [None, None], "p_two_sided": float("nan"), "B_valid": 0}
    p = 2 * min((np.sum(dd <= 0) + 1) / (len(dd) + 1), (np.sum(dd >= 0) + 1) / (len(dd) + 1))
    return {"diff": float(oa - ob), "ci95": ci(d), "p_two_sided": float(min(1.0, p)), "B_valid": int(len(dd)), "std_effect": float((oa - ob) / (dd.std() + 1e-12))}


def j2_pred(j2dir, recs, window, regime, profile, task, model):
    rs = [r for r in recs if r.get("status") == "OK" and r["window"] == window and r["regime"] == regime and r["profile"] == profile and r["task"] == task and r["model"] == model]
    if not rs:
        return None
    Ps = [np.load(os.path.join(j2dir, "predictions", r["pred_file"])) for r in sorted(rs, key=lambda r: r["seed"])]
    z0 = Ps[0]
    return {"idx": z0["idx"], "y": z0["y"], "run_key": z0["run_key"], "P": np.mean([z["P"] for z in Ps], axis=0), "n_seeds": len(rs)}


def postprocess(cfg, results, protocol, j2dir, B, workers, ctx):
    from e8j2 import metrics as M
    post = {}
    ok = [r for r in results if r.get("status") == "OK" and not r.get("repro")]
    grp = {}
    for r in ok:
        if r["stage"] in ("val_final_nn", "val_final_tte"):
            grp.setdefault((r["family"], r["profile"], r["window"], r["regime"]), []).append(r)
    # ---- 1. seed table (all seeds reported, mean/sd)
    seedtab = {}
    for k, rs in sorted(grp.items()):
        e = {"n_seeds": len(rs), "seeds": sorted(r["seed"] for r in rs)}
        if k[0] in NN:
            mt = {"event_auprc": lambda r: r["eval"]["event"]["auprc"], "stage_macro_f1_supported": lambda r: r["eval"]["stage_first"]["macro_f1_supported"],
                  "target_macro_f1_supported": lambda r: [v for kk, v in r["eval"].items() if kk.startswith("target")][0]["macro_f1_supported"]}
        else:
            mt = {}
        mt["tte_nll"] = lambda r: r["survival"]["nll_mean"]; mt["tte_c_index"] = lambda r: r["survival"]["c_index"]
        for name, f in mt.items():
            v = np.array([f(r) for r in sorted(rs, key=lambda r: r["seed"])], dtype=float)
            e[name] = {"per_seed": v.tolist(), "mean": float(np.nanmean(v)), "sd": float(np.nanstd(v))}
        seedtab["|".join(k)] = e
    post["seed_table"] = seedtab
    # ---- 2. neural seed-mean predictions, calibration, thresholds, alarms
    cal, alarms = {}, {}
    nnm = {}
    for k, rs in sorted(grp.items()):
        if k[0] not in NN:
            continue
        meta, P = seed_mean_nn(cfg, rs)
        nnm[k] = (meta, P)
    from j2_val_stage import platt_fit, temp_fit, temp_apply
    for k, (meta, P) in nnm.items():
        kk = "|".join(k)
        me = meta["m_event"].astype(bool); y = meta["y_event"][me]; p = P[me, 0]
        a, b = platt_fit(p, y)
        lg = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))); p2 = 1 / (1 + np.exp(-(a * lg + b)))
        ent = {"platt_a": a, "platt_b": b, "ece_before": M.ece_top(y, np.stack([1 - p, p], 1)), "ece_after": M.ece_top(y, np.stack([1 - p2, p2], 1)), "brier_before": float(((p - y) ** 2).mean()), "brier_after": float(((p2 - y) ** 2).mean()), "n_val_event_rows": int(len(y))}
        for nm, sl, mk, yk in (("stage", slice(1, 6), "m_stage", "y_stage"), ("target", slice(6, 8), "m_target", "y_target")):
            m_ = meta[mk].astype(bool); yy = meta[yk][m_]; PP = P[m_][:, sl]
            T_ = temp_fit(PP, yy); Q = temp_apply(PP, T_)
            ent[nm] = {"temperature": T_, "nll_before": M.logloss(yy, PP), "nll_after": M.logloss(yy, Q), "ece_before": M.ece_top(yy, PP), "ece_after": M.ece_top(yy, Q), "n": int(len(yy))}
        cal[kk] = ent
        th = thresholds(p, y)
        st = starts_from(meta)[me]; rk = meta["run_key"][me]; cu = meta["cutoff_ns"][me]
        Hs = float(int(k[2] == "W_A") * 5 + 5)
        al = {nm: alarm_eval(p, y, rk, cu, st, v["threshold"], Hs) if v["threshold"] is not None else {"undefined": "threshold not attainable"} for nm, v in th.items()}
        alarms[kk] = {"thresholds_on_validation": th, "operating_points": al}
    post["calibration"] = {"scope": "fitted on VALIDATION seed-mean predictions; development evaluation; optimistic", "items": cal}
    post["alarms_lead_time"] = {"scope": "operating points chosen on validation (same rows): optimistic development evaluation; start times reconstructed from tte rows (cutoff + tte_s)", "items": alarms}
    # ---- 3. Holm family (24 pairs) + CIs: neural event AUPRC vs J2 comparators, W_E/R0
    j2recs = [json.loads(l) for l in open(os.path.join(j2dir, "val_results.jsonl"))]
    pairs = protocol["metrics_j3"]["holm_primary_family"]["pairs"]
    need = {}
    jobsb = []
    for pr in pairs:
        prof = pr["profile"]
        for m in (pr["a"], pr["b"]):
            need[(prof, m)] = None
    refrk = {}
    for (prof, m) in sorted(need):
        if m in NN:
            meta, P = nnm[(m, prof, "W_E", "R0")]
            me = meta["m_event"].astype(bool)
            need[(prof, m)] = {"idx": meta["row_idx"][me], "y": meta["y_event"][me], "run_key": meta["run_key"][me], "p": P[me, 0]}
        else:
            d = j2_pred(j2dir, j2recs, "W_E", "R0", prof, "event", m)
            if d is None:
                raise RuntimeError("J2 comparator predictions missing: %s %s" % (prof, m))
            need[(prof, m)] = {"idx": d["idx"], "y": d["y"], "run_key": d["run_key"], "p": d["P"][:, 1]}
    status = "OK"
    for prof in ("F1", "F2"):
        ref = [need[(prof, m)] for (pp, m) in need if pp == prof][0]
        for (pp, m) in need:
            if pp != prof:
                continue
            d = need[(pp, m)]
            if not (np.array_equal(d["idx"], ref["idx"]) and np.array_equal(d["y"], ref["y"])):
                status = "ROW_ALIGNMENT_MISMATCH:%s|%s" % (pp, m)
    post["holm_alignment"] = status
    if status != "OK":
        post["holm"] = {"status": status}
    else:
        tasks = [((pp, m), need[(pp, m)]["y"], need[(pp, m)]["p"], need[(pp, m)]["run_key"], B) for (pp, m) in need]
        with cf.ProcessPoolExecutor(min(workers, len(tasks)), mp_context=ctx) as ex:
            bv = {k: (v, o) for k, v, o in ex.map(boot_vec, tasks, chunksize=1)}
        res = []
        for pr in pairs:
            ka, kb = (pr["profile"], pr["a"]), (pr["profile"], pr["b"])
            c = paired(bv[ka][0], bv[kb][0], bv[ka][1], bv[kb][1]); c.update({"a": pr["a"], "b": pr["b"], "profile": pr["profile"], "cell": pr["cell"], "metric": pr["metric"], "task": pr["task"]})
            res.append(c)
        adj = M.holm([c["p_two_sided"] for c in res])
        for c, a_ in zip(res, adj):
            c["p_holm"] = float(a_)
        post["holm"] = {"status": "OK", "family_n": len(res), "B": B, "seed": BOOT_SEED, "unit": "run (multinomial, same resamples for all models; NOT stratified by configuration: stratification is a stated deviation of the J2 harness reused here)",
                        "comparisons": res, "models": {"%s|%s" % k: {"observed_auprc": v[1], "ci95": ci(v[0])} for k, v in sorted(bv.items())},
                        "scope": "development evaluation on validation; seed-mean probabilities; exploratory inference (30 validation runs)"}
    # ---- 4. macro-F1 CIs of neural heads (W_E/R0), exploratory
    tasks = []
    for (f, prof, w, rg), (meta, P) in nnm.items():
        if (w, rg) != ("W_E", "R0"):
            continue
        for nm, sl, mk, yk, nc in (("stage_first", slice(1, 6), "m_stage", "y_stage", 5), ("target", slice(6, 8), "m_target", "y_target", 2)):
            m_ = meta[mk].astype(bool)
            tasks.append(((f, prof, nm), meta[yk][m_], P[m_][:, sl].argmax(1), list(range(nc)), meta["run_key"][m_], B))
    with cf.ProcessPoolExecutor(min(workers, max(1, len(tasks))), mp_context=ctx) as ex:
        mv = list(ex.map(boot_multi, tasks, chunksize=1))
    post["macro_f1_ci"] = {"|".join(k): {"observed": o, "ci95": ci(v)} for k, v, o in mv}
    # ---- 5. benign-concurrency stratification (event AUPRC, seed-mean), W_E/R0
    import re
    strat = {}
    for (f, prof, w, rg), (meta, P) in nnm.items():
        me = meta["m_event"].astype(bool); y = meta["y_event"][me]; p = P[me, 0]
        cf_ = np.array([int(re.search(r"C(\d)", c).group(1)) if re.search(r"C(\d)", c) else -1 for c in meta["configuration"][me]])
        e_ = {}
        for nm, msk in (("benign_concurrency_C2_C4_C6", np.isin(cf_, [2, 4, 6])), ("no_benign_concurrency_C1_C3_C5", np.isin(cf_, [1, 3, 5]))):
            e_[nm] = {"n": int(msk.sum()), "auprc": float(M.wauprc(y[msk], p[msk], np.ones(int(msk.sum())))) if msk.sum() and len(set(y[msk].tolist())) > 1 else None}
        e_["unparsed_configuration_rows"] = int((cf_ < 0).sum())
        strat["|".join((f, prof, w, rg))] = e_
    post["benign_concurrency_stratification"] = strat
    post["slices_http_service_only"] = {"status": "NOT_COMPUTED", "reason": "HTTP_ONLY_HISTORY / SERVICE_ONLY_HISTORY have no operational definition in protocol v01_2; computing them would require choosing one after seeing results", "open_item": True}
    # ---- 6. ablations and learning curves (event AUPRC / macro-F1 per task, mean/sd over seeds)
    ab, lc = {}, {}
    for r in ok:
        if r["stage"] not in ("ablation", "learning_curve"):
            continue
        if r["family"] in NN:
            vals = {"event_auprc": r["eval"]["event"]["auprc"], "stage_macro_f1": r["eval"]["stage_first"]["macro_f1_supported"], "target_macro_f1": [v for kk, v in r["eval"].items() if kk.startswith("target")][0]["macro_f1_supported"], "tte_nll": r["survival"]["nll_mean"]}
        else:
            t = r["tasks"]; vals = {"event_auprc": t["event"]["pooled"]["auprc"], "stage_macro_f1": t["stage_first"]["pooled"]["macro_f1_supported"], "target_macro_f1": t["target_abs"]["pooled"]["macro_f1_supported"]}
        key = "|".join(str(x) for x in ((r["ablation"],) if r["stage"] == "ablation" else (r["fraction"],))) 
        (ab if r["stage"] == "ablation" else lc).setdefault("%s|%s" % (r["family"], key), []).append({"seed": r["seed"], **vals})
    def agg(d):
        o = {}
        for k, L in d.items():
            o[k] = {"n_seeds": len(L), "per_seed": sorted(L, key=lambda x: x["seed"])}
            for m in L[0]:
                if m == "seed":
                    continue
                v = np.array([x[m] for x in L], dtype=float); o[k][m] = {"mean": float(np.nanmean(v)), "sd": float(np.nanstd(v))}
        return o
    post["ablations"] = {"scope": "W_E/R0, models trained on profile F1 minus the proxy columns (telemetry-only removal; architecture-wide removal is J4); reference = final F1 fits", "items": agg(ab)}
    # reference F1 values + fraction 1.0 from final fits / J2 records
    ref = {}
    for (f, prof, w, rg), rs in grp.items():
        if (prof, w, rg) == ("F1", "W_E", "R0") and f in NN:
            ref[f] = {"event_auprc": seedtab["|".join((f, prof, w, rg))]["event_auprc"], "stage_macro_f1": seedtab["|".join((f, prof, w, rg))]["stage_macro_f1_supported"], "target_macro_f1": seedtab["|".join((f, prof, w, rg))]["target_macro_f1_supported"]}
    for m in ("RF", "XGB"):
        rr = [r for r in j2recs if r.get("status") == "OK" and r["window"] == "W_E" and r["regime"] == "R0" and r["profile"] == "F1" and r["model"] == m]
        if rr:
            e = {}
            for t, nm in (("event", "event_auprc"), ("stage_first", "stage_macro_f1"), ("target_abs", "target_macro_f1")):
                v = np.array([r["pooled"]["auprc" if t == "event" else "macro_f1_supported"] for r in rr if r["task"] == t], dtype=float)
                e[nm] = {"per_seed": v.tolist(), "mean": float(v.mean()), "sd": float(v.std())}
            ref[m] = e
    post["reference_F1_W_E_R0_final_fits"] = ref
    post["learning_curves"] = {"scope": "W_E/R0/F1; fractions 0.25/0.5/0.75 new fits, 1.0 = final fits (RF from J2 records); nested per-configuration subsets; frozen transform params were fitted on all 180 training runs", "items": agg(lc)}
    # ---- 7. transfer sensitivities (R1)
    tr = {}
    for (f, prof, w, rg), rs in grp.items():
        if rg != "R0":
            continue
        for rg2 in R1_TRANSFER:
            L = []
            for r in rs:
                t = r.get("transfer", {}).get(rg2)
                if t is None:
                    continue
                L.append(t["eval"]["event"]["auprc"] if f in NN else t["survival"]["nll_mean"])
            if L:
                tr["|".join((f, prof, w, rg2))] = {"metric": "event_auprc" if f in NN else "tte_nll", "n_seeds": len(L), "mean": float(np.nanmean(L)), "sd": float(np.nanstd(L)), "per_seed": L, "note": "transfer of the R0 model; no refit; none chosen"}
    post["r1_transfer_sensitivities"] = tr
    return post


def main():
    ap = argparse.ArgumentParser()
    for k in ("copy", "allowlist_sha", "params_sha", "folds", "protocol", "matrix", "lc", "nn_hp", "j2_hp", "j2_val", "out", "s3c"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--workers", type=int, default=48); ap.add_argument("--boot_B", type=int, default=10000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=False)
    for d in ("predictions", "models"):
        os.makedirs(os.path.join(a.out, d))
    sys.path[:0] = [os.path.join(HERE, "..", "src"), os.path.join(a.s3c, "src"), os.path.join(a.s3c, "tools"), HERE]
    cfg = {"copy": a.copy, "allowlist_sha": a.allowlist_sha, "params_sha": a.params_sha, "folds": a.folds, "lc": a.lc, "s3c": a.s3c, "out": os.path.abspath(a.out)}
    matrix, protocol = json.load(open(a.matrix)), json.load(open(a.protocol))
    nn_hp, j2_hp = json.load(open(a.nn_hp)), json.load(open(a.j2_hp))
    jobs = build_jobs(matrix, nn_hp, j2_hp)
    import sklearn, xgboost, torch
    rc = {"host": platform.node(), "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__, "sklearn": sklearn.__version__, "xgboost": xgboost.__version__, "workers": a.workers, "n_jobs": len(jobs),
          "n_matrix_jobs": len([j for j in jobs if not j.get("repro")]), "n_repro_jobs": len([j for j in jobs if j.get("repro")]), "folds_sha256": sha_file(a.folds), "nn_hp_sha256": sha_file(a.nn_hp), "j2_hp_sha256": sha_file(a.j2_hp), "matrix_sha256": sha_file(a.matrix),
          "protocol_sha256": sha_file(a.protocol), "lc_sha256": sha_file(a.lc), "j2_val_results_sha256": sha_file(os.path.join(a.j2_val, "val_results.jsonl")), "allowlist_sha256": a.allowlist_sha, "params_sha256": a.params_sha,
          "code_sha256": {f: sha_file(os.path.join(HERE, f)) for f in ("j3_val.py", "j3_cv.py")}, "seeds": SEEDS, "boot_B": a.boot_B, "boot_seed": BOOT_SEED, "refit_on_train_plus_validation": False, "testing_access": False,
          "thread_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}}
    json.dump(rc, open(os.path.join(a.out, "run_config.json"), "w"), indent=1, sort_keys=True)
    ctx = mp.get_context("spawn"); t0 = time.time()
    jobs.sort(key=lambda j: (0 if j["family"] in NN else 1, -(j["window"] == "W_A")))   # long neural jobs first
    with cf.ProcessPoolExecutor(a.workers, mp_context=ctx, initializer=init_worker, initargs=(cfg,)) as ex:
        results = list(ex.map(run_job, jobs, chunksize=1))
    nok = sum(r["status"] == "OK" for r in results)
    print("FITS done: %d jobs, %d OK, %d FAILED, %.1fs" % (len(results), nok, len(results) - nok, time.time() - t0), flush=True)
    with open(os.path.join(a.out, "val_results.jsonl"), "w") as f:
        for r in results:
            f.write(json.dumps(r, sort_keys=True, default=str) + "\n")
    with open(os.path.join(a.out, "training_registry.jsonl"), "w") as f:
        for r in results:
            f.write(json.dumps({"exp_id": r["exp_id"], "status": r["status"], "stage": r["stage"], "family": r["family"], "seed": r["seed"], "hyperparameters": r.get("hp"), "cand_id": r.get("cand_id"),
                                "cell": [r["window"], r["regime"], r["profile"]], "fraction": r.get("fraction"), "ablation": r.get("ablation"), "n_fit_rows": r.get("n_fit_rows"), "n_fit_runs": r.get("n_fit_runs"), "n_val_rows": r.get("n_val_rows"),
                                "epochs_run": r.get("epochs_run"), "best_epoch": r.get("best_epoch"), "n_params": r.get("n_params"), "state_sha": r.get("state_sha"), "pred_sha256": r.get("pred_sha256"), "model_file": r.get("model_file"),
                                "model_sha256": r.get("model_sha256"), "wall_s": r.get("wall_s"), "cpu_s": r.get("cpu_s"), "peak_rss_mb": r.get("peak_rss_mb"), "infer_ms_per_1k_rows": r.get("infer_ms_per_1k_rows"),
                                "started_utc": r.get("started_utc"), "finished_utc": r.get("finished_utc"), "host": rc["host"], "data_allowlist_sha256": a.allowlist_sha, "frozen_params_sha256": a.params_sha, "cv_fold_registry_sha256": rc["folds_sha256"],
                                "nn_hp_selection_sha256": rc["nn_hp_sha256"], "code_sha256": rc["code_sha256"], "fit_data": "training split only", "early_stopping": "validation (documented optimistic)" if r["family"] in NN else None,
                                "repro": bool(r.get("repro")), "error": r.get("error")}, sort_keys=True, default=str) + "\n")
    # reproducibility: repro re-runs vs first runs
    first = {r["exp_id"]: r for r in results if not r.get("repro") and r["status"] == "OK"}
    rep = []
    for r in results:
        if r.get("repro"):
            o = first.get(r["exp_id"][:-len("|repro")])
            rep.append({"exp_id": r["exp_id"], "ok": r["status"] == "OK", "pred_identical": bool(o and r["status"] == "OK" and o["pred_sha256"] == r["pred_sha256"]),
                        "state_identical": bool(o and (o.get("state_sha") == r.get("state_sha")))})
    json.dump({"scope": "seed 11, W_E/R0 final fits of all neural families (F1,F2) and both classical TTE (F1), fresh pool, same VM", "n": len(rep), "n_pred_identical": sum(x["pred_identical"] for x in rep), "n_state_identical": sum(x["state_identical"] for x in rep), "items": rep},
              open(os.path.join(a.out, "reproducibility.json"), "w"), indent=1)
    print("REPRO %d/%d identical predictions" % (sum(x["pred_identical"] for x in rep), len(rep)), flush=True)
    try:
        post = postprocess(cfg, results, protocol, a.j2_val, a.boot_B, a.workers, ctx)
    except Exception:
        post = {"status": "POSTPROCESS_FAILED", "traceback": traceback.format_exc()}
        print(post["traceback"], flush=True)
    for k in ("seed_table", "calibration", "alarms_lead_time", "holm", "macro_f1_ci", "benign_concurrency_stratification", "slices_http_service_only", "ablations", "learning_curves", "r1_transfer_sensitivities", "reference_F1_W_E_R0_final_fits", "holm_alignment"):
        if k in post:
            json.dump(post[k], open(os.path.join(a.out, "post_%s.json" % k), "w"), indent=1, sort_keys=True, default=str)
    json.dump({"fits": {"planned": rc["n_matrix_jobs"], "executed": len([r for r in results if not r.get("repro")]), "ok": len([r for r in results if not r.get("repro") and r["status"] == "OK"]),
                        "failed": len([r for r in results if not r.get("repro") and r["status"] != "OK"])}, "postprocess": "FAILED" if post.get("status") == "POSTPROCESS_FAILED" else "OK", "elapsed_s": round(time.time() - t0, 1)},
              open(os.path.join(a.out, "val_summary.json"), "w"), indent=1)
    print("VAL_STAGE_DONE failed=%d postprocess=%s" % (len([r for r in results if r["status"] != "OK"]), "FAILED" if post.get("status") == "POSTPROCESS_FAILED" else "OK"), flush=True)


if __name__ == "__main__":
    main()
