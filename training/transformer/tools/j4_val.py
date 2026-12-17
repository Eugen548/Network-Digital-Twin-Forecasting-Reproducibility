#!/usr/bin/env python3
"""ETAPA8 J4 / S6d1 (VM210): VALIDATION FITS of the J4 neural spaces (IMPL-004 par.6): final fits M2/M3/M4 (+M3_ctrl/M4_ctrl) x F1/F2 x 3 cells x 5 seeds, architecture-wide ablations, component refit ablations,
learning curves, reproducibility, R1 transfer (no refit), inference perturbations, isolated latency. Loader: e8loader_tv (training+validation ceiling; testing refused). Fits use TRAINING rows only; validation rows give
early stopping / checkpoint selection (documented, optimistic) and development evaluation. No refit on train+validation. Evaluation statistics (Holm, bootstrap, thresholds, lead time) are S6d2, from the conserved predictions."""
import argparse, concurrent.futures as cf, fnmatch, hashlib, json, multiprocessing as mp, os, platform, resource, sys, time, traceback
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [11, 23, 37, 53, 71]
R1_TRANSFER = ["R1_d0.001", "R1_d0.5", "R1_d1.0", "R1_d2.0"]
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
    sys.path[:0] = [os.path.join(HERE, "..", "src"), cfg["vendor"], cfg["j1src"], HERE]
    from e8loader_tv.loader import Release
    _G["cfg"] = cfg
    _G["rel"] = Release(cfg["copy"], os.path.join(cfg["copy"], "ALLOWLIST.sha256"), cfg["allowlist_sha"], cfg["params_sha"], os.path.join(cfg["out"], "access_w%d.jsonl" % os.getpid()), allowed_splits=("training", "validation"))
    _G["swin"], _G["mt"], _G["ex"], _G["hist"] = {}, {}, {}, {}
    _G["lc"] = json.load(open(cfg["lc"]))["subsets"]
    _G["sc"] = json.load(open(cfg["static_json"]))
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


def get_mt(wid, regime, profile):
    from e8j2 import data
    from e8nn import mtdata as D
    k = (wid, regime, profile)
    if k not in _G["mt"]:
        sw = get_swin(wid)
        base = "F1" if profile.startswith("F1") else "F2"
        cells = {}
        for t in list(D.HEAD_TASKS[base]) + ["tte"]:
            c = data.load_cell(sw, t, regime, profile)
            c.split = sw.split_arr[c.rowset_idx]
            cells[t] = c
        m = D.build(cells, int(sw.T), base)
        m.split = sw.split_arr[m.row_idx]
        m.cutoff_ns = sw.cutoff_ns[m.row_idx]
        _G["mt"][k] = m
    return _G["mt"][k]


def get_hist(wid):
    from e8j4 import extras
    if wid not in _G["hist"]:
        d, dv = _G["cfg"]["hist_dir"], _G["cfg"]["hist_dir_val"]
        tr = np.load(os.path.join(d, wid, "hist_sum_raw.npy")); va = np.load(os.path.join(dv, wid, "hist_sum_raw.npy"))
        sw = get_swin(wid)
        if tr.shape[0] + va.shape[0] != sw.N or tr.shape[1:] != (len(sw.regimes), 11) or va.shape[1:] != tr.shape[1:]:
            raise RuntimeError("HIST_SUM shapes %s %s do not match the stacked window N=%d" % (tr.shape, va.shape, sw.N))
        _G["hist"][wid] = (np.concatenate([tr, va], 0), extras.load_hist_params(os.path.join(d, wid, "hist_sum_params_train.json")))
    return _G["hist"][wid]


def get_ex(wid, regime, profile, twin_profile=None, twin_drop=(), hist_drop=()):
    from e8j4 import extras
    k = (wid, regime, profile, twin_profile, tuple(twin_drop), tuple(hist_drop))
    if k not in _G["ex"]:
        raw, par = get_hist(wid)
        e = extras.build_extras(get_swin(wid), get_mt(wid, regime, profile), regime, twin_profile or profile, raw, par, twin_drop=twin_drop, hist_drop=hist_drop)
        if e["report"].get("hist_nan_rows", 0):
            raise ValueError("HIST_SUM NaN in %d union rows (%s %s %s)" % (e["report"]["hist_nan_rows"], wid, regime, profile))
        _G["ex"][k] = {x: e[x] for x in ("hist", "twin_nodes", "twin_global")}
    return _G["ex"][k]


def surv_rec(sv):
    return {"nll_mean": sv["nll_mean"], "c_index": sv["c_index_harrell_horizon_risk"], "ipcw_brier": {k: v["score"] for k, v in sv["ipcw_brier"].items()}, "n": sv["n"]}


def save_pred(cfg, name, **arrs):
    np.savez_compressed(os.path.join(cfg["out"], "predictions", name + ".npz"), **arrs)


def pack_nn(mt, pred, va):
    P = np.concatenate([pred["event"][:, None], pred["stage"], pred["target"], pred["hazard_logits"]], 1)
    return dict(P=P, row_idx=mt.row_idx[va], run_key=mt.run_key[va].astype(str), configuration=mt.configuration[va].astype(str), cutoff_ns=mt.cutoff_ns[va],
                y_event=mt.y["event"][va], m_event=mt.mask["event"][va], y_stage=mt.y["stage_first"][va], m_stage=mt.mask["stage_first"][va], y_target=mt.y[mt.tasks[2]][va], m_target=mt.mask[mt.tasks[2]][va],
                tte_t=mt.tte_t[va], tte_e=mt.tte_e[va], m_tte=mt.mask["tte"][va])


def eval_all(mt, pred, va, trm):
    import j4_cv
    from e8j2 import metrics as M
    ev = j4_cv.eval_nn(mt, pred, va)
    tt = va & mt.mask["tte"]; ref = trm & mt.mask["tte"]
    sv = M.survival_report(pred["hazard_logits"][tt[va]], mt.tte_t[tt], mt.tte_e[tt], 1.0, ref=(mt.tte_t[ref], mt.tte_e[ref]))
    return ev, surv_rec(sv)


def record(cfg, tag, mt, pred, va, trm):
    ev, sv = eval_all(mt, pred, va, trm)
    fn = H(tag.encode())[:20]
    pk = pack_nn(mt, pred, va); save_pred(cfg, fn, **pk)
    return {"eval": ev, "survival": sv, "pred_file": fn + ".npz", "pred_sha256": H(np.ascontiguousarray(pk["P"]).tobytes()), "n_val_rows": int(va.sum())}


def lc_runs(frac):
    return set(_G["lc"]["%g" % frac]["runs"])


def abl_spec(name):
    from e8j2.ablation import ABLATIONS
    from e8j4 import extras
    a = ABLATIONS[name.replace("F1_minus_", "")]; aw = a["arch_wide"]
    hd, unmatched = [], []
    for pat in aw["hist_sum_drop"]:
        m = [c for c in extras.HIST_COLS if fnmatch.fnmatch(c, pat)]
        (hd.extend(m) if m else unmatched.append(pat))
    hd = sorted(set(hd))
    f2 = (aw["twin_view"] == "DTN_F2_slot_view")
    return {"telemetry_profile": a["profile"], "twin_profile": "F2" if f2 else "F1", "model_profile": "F2" if f2 else "F1", "twin_drop": list(aw["twin_drop"]), "hist_drop": hd, "hist_patterns_unmatched": unmatched,
            "drop_service_sets": not aw["static_service_sets"], "drop_rel_ports": not aw["static_rel_ports"], "static_profile": "F2" if not aw["static_identity"] else "F1", "note": aw.get("note", "")}


def run_job(job):
    t0 = time.time(); c0 = time.process_time()
    out = {k: job.get(k) for k in ("exp_id", "stage", "family", "profile", "window", "regime", "cand_id", "seed", "fraction", "ablation", "variant", "repro")}
    out["hp"] = job.get("hp"); out["started_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)); out["pid"] = os.getpid()
    cfg = _G["cfg"]
    try:
        _run(job, out, cfg)
    except Exception as ex:
        out.update({"status": "FAILED", "error": "%s: %s" % (type(ex).__name__, ex), "traceback_sha256": H(traceback.format_exc().encode()), "traceback_tail": traceback.format_exc()[-800:]})
    for kk in [k for k in _G["mt"] if k[1] in R1_TRANSFER or "minus" in k[2]]:
        del _G["mt"][kk]
    for kk in [k for k in _G["ex"] if k[1] in R1_TRANSFER or "minus" in k[2]]:
        del _G["ex"][kk]
    out["wall_s"] = round(time.time() - t0, 3); out["cpu_s"] = round(time.process_time() - c0, 3); out["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    out["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return out


def _run(job, out, cfg):
    import torch
    from e8j4 import extras, train4 as TR
    fam, prof, st = job["family"], job["profile"], job["stage"]
    build_kw = {}; ex_kw = {}; model_prof = prof; static_prof = prof; sets_drop = rel_drop = False
    if st == "ablation_arch_wide":
        sp = abl_spec(prof)
        model_prof, static_prof, sets_drop, rel_drop = sp["model_profile"], sp["static_profile"], sp["drop_service_sets"], sp["drop_rel_ports"]
        ex_kw = {"twin_profile": sp["twin_profile"], "twin_drop": sp["twin_drop"], "hist_drop": sp["hist_drop"]}
        build_kw = {"twin_drop_n": len(sp["twin_drop"]), "d_hist": 11 - len(sp["hist_drop"])}
        out["ablation_spec"] = sp
    elif st == "ablation_component_refit":
        build_kw = {"drop": {"no_static": ("static",), "no_nodes": ("nodes",), "no_glob": ("glob",)}[job["variant"]]}
    mt = get_mt(job["window"], job["regime"], prof)
    ex = get_ex(job["window"], job["regime"], prof, **ex_kw)
    static = extras.static_from_json(_G["sc"], static_prof, sets_drop, rel_drop)[0]
    trm, vam = mt.split == "training", mt.split == "validation"
    if job.get("fraction") is not None and job["fraction"] < 1.0:
        keep = lc_runs(job["fraction"]); trm = trm & np.array([r in keep for r in mt.run_key])
    assert not (trm & vam).any()
    r = TR.fit(fam, job["hp"], mt, ex, trm, vam, job["seed"], model_prof, static, build_kw=build_kw)
    t1 = time.time(); pred = TR.predict(r["model"], r["heads"], mt.x[vam], {k: v[vam] for k, v in ex.items()}); inf_s = time.time() - t1
    rec = record(cfg, job["exp_id"], mt, pred, vam, trm)
    fn = rec["pred_file"][:-4]
    mp_ = os.path.join(cfg["out"], "models", fn + ".pt")
    torch.save({"state_dict": r["model"].state_dict(), "hp": job["hp"], "family": fam, "profile": prof, "model_profile": model_prof, "static_profile": static_prof, "static_drop": [sets_drop, rel_drop], "build_kw": {k: list(v) if isinstance(v, tuple) else v for k, v in build_kw.items()},
                "window": job["window"], "regime": job["regime"], "seed": job["seed"], "T": int(mt.x.shape[1]), "F": int(mt.x.shape[2]), "K": int(mt.K), "stage": st, "fraction": job.get("fraction"), "calibrator": None}, mp_)
    out.update({"status": "OK", **rec, "n_params": r["n_params"], "epochs_run": r["epochs_run"], "best_epoch": r["best_epoch"], "best_es_loss": r["best_es_loss"], "state_sha": TR.state_sha(r["model"]),
                "n_fit_rows": int(trm.sum()), "n_fit_runs": int(len(set(mt.run_key[trm].tolist()))), "n_val_runs": int(len(set(mt.run_key[vam].tolist()))), "infer_ms_per_1k_rows": round(1000.0 * inf_s / max(1, int(vam.sum())) * 1000, 3),
                "model_file": os.path.basename(mp_), "model_sha256": sha_file(mp_), "model_bytes": os.path.getsize(mp_), "history_tail": r["history"][-3:], "es_on": "validation (documented optimistic)"})
    if st == "val_final_nn4" and not job.get("repro"):
        if job["regime"] == "R0":      # R1 sensitivities by TRANSFER (no refit)
            tr_out = {}
            for rg in R1_TRANSFER:
                m2 = get_mt(job["window"], rg, prof); e2 = get_ex(job["window"], rg, prof)
                va2 = m2.split == "validation"
                p2 = TR.predict(r["model"], r["heads"], m2.x[va2], {k: v[va2] for k, v in e2.items()})
                tr_out[rg] = record(cfg, job["exp_id"] + "|" + rg, m2, p2, va2, m2.split == "training")
            out["transfer"] = tr_out
        if job["window"] == "W_E" and job["regime"] == "R0" and fam in ("M2", "M3", "M4"):      # inference perturbations on the trained model
            m = r["model"]; pert = {}
            def run_p(name, fn_flag, undo, exo=None):
                fn_flag()
                try:
                    p = TR.predict(m, r["heads"], mt.x[vam], {k: v[vam] for k, v in (exo or ex).items()})
                finally:
                    undo()
                pert[name] = record(cfg, job["exp_id"] + "|PERT|" + name, mt, p, vam, trm)
            if fam == "M2":
                run_p("static_zero", lambda: setattr(m, "static_zero", True), lambda: setattr(m, "static_zero", False))
            elif fam == "M3":
                run_p("hist_zero", lambda: setattr(m, "ctrl", True), lambda: setattr(m, "ctrl", False))
            else:
                run_p("nodes_global_zero", lambda: setattr(m, "ctrl", True), lambda: setattr(m, "ctrl", False))
                med = float(np.median(ex["twin_global"][trm][:, 0])); ex2 = dict(ex); g2 = ex["twin_global"].copy(); g2[:, 0] = med; ex2["twin_global"] = g2
                run_p("freshness_fixed", lambda: None, lambda: None, ex2)
                pert["freshness_fixed"]["fixed_value_median_fit_rows"] = med
            out["perturbations"] = pert


def build_jobs(matrix, sel):
    jobs = []
    for r in matrix["rows"]:
        st = r["stage"]
        if st in ("cv_search_nn4", "cv_base_nn4"):
            continue
        fam = r["family"]; pk = fam.replace("_ctrl", "")
        key = "%s|%s" % (pk, "F2" if r["profile"] == "F2" else "F1")
        s = sel[key]
        if s.get("status") != "OK":
            raise RuntimeError("no valid CV selection for " + key)
        j = dict(r, hp=s["hp"], cand_id=s["selected"], exp_id=r["exp_id"].replace("SELECTED", s["selected"]))
        if st == "repro":
            j["repro"] = True
            j["stage_ref"] = "val_final_nn4"
        jobs.append(j)
    ids = [j["exp_id"] for j in jobs]; assert len(ids) == len(set(ids))
    return jobs


def latency(cfg, j3_hp, seed11_models, out_dir):
    """isolated single-thread latency, warm-up + repetitions, batch 1/32/256; trained M2/M3/M4 (seed 11, W_E/R0, F1 and F2) and M1 (J3-selected HP, F1/F2; weights random: latency is weight-independent)."""
    import torch
    from e8j4 import extras, train4 as TR
    torch.set_num_threads(1)
    res = []
    for prof in ("F1", "F2"):
        mt = get_mt("W_E", "R0", prof); ex = get_ex("W_E", "R0", prof); vam = np.flatnonzero(mt.split == "validation")[:512]
        static = extras.static_from_json(_G["sc"], prof)[0]
        for fam in ("M1", "M2", "M3", "M4"):
            if fam == "M1":
                if not j3_hp or ("TF_noDT|%s" % prof) not in j3_hp:
                    continue
                hp = j3_hp["TF_noDT|%s" % prof]["hp"]; model, heads = TR.build_model("M1", hp, mt.x.shape[2], mt.x.shape[1], mt.K, prof, None); src = "random_init_J3_selected_HP"
            else:
                f = seed11_models.get((fam, prof))
                if f is None:
                    continue
                ck = torch.load(f, map_location="cpu", weights_only=False)
                model, heads = TR.build_model(fam, ck["hp"], ck["F"], ck["T"], ck["K"], prof, static); model.load_state_dict(ck["state_dict"]); src = "trained_seed11"
            model.eval()
            for bs, reps in ((1, 2000), (32, 400), (256, 100)):
                ix = vam[:bs]
                xb = torch.from_numpy(mt.x[ix]); kw = {k: torch.from_numpy(v[ix]) for k, v in ex.items() if fam in ("M3", "M4") or k == "__none__"}
                if fam == "M4":
                    kw = {k: torch.from_numpy(ex[k][ix]) for k in ("twin_nodes", "twin_global")}
                elif fam == "M3":
                    kw = {"hist": torch.from_numpy(ex["hist"][ix])}
                else:
                    kw = {}
                ts = []
                with torch.no_grad():
                    for i in range(reps + 100):
                        t = time.perf_counter(); model(xb, **kw); d = time.perf_counter() - t
                        if i >= 100:
                            ts.append(d)
                a = np.array(ts) * 1e6
                res.append({"family": fam, "profile": prof, "batch": bs, "weights": src, "warmup": 100, "reps": reps, "us_p50": float(np.percentile(a, 50)), "us_p95": float(np.percentile(a, 95)), "us_mean": float(a.mean()), "n_params": int(sum(p.numel() for p in model.parameters()))})
    json.dump({"threads": 1, "host": platform.node(), "protocol": "single process, torch.no_grad, eval mode, 100 warm-up calls discarded, perf_counter per call, no other jobs running", "rows": res}, open(os.path.join(out_dir, "latency.json"), "w"), indent=1)
    return res


def preflight(cfg, wids=("W_E", "W_A")):
    out = {}
    for wid in wids:
        sw = get_swin(wid); raw, _ = get_hist(wid)
        ok = (sw.primary == 1) & sw.twin_valid.astype(bool) & (sw.split_arr == "validation")
        okt = (sw.primary == 1) & sw.twin_valid.astype(bool) & (sw.split_arr == "training")
        nanv = {rg: int(np.isnan(raw[ok, i]).any(1).sum()) for i, rg in enumerate(sw.regimes)}; nant = {rg: int(np.isnan(raw[okt, i]).any(1).sum()) for i, rg in enumerate(sw.regimes)}
        out[wid] = {"N": int(sw.N), "val_primary_twin_valid_rows": int(ok.sum()), "hist_nan_rows_validation_by_regime": nanv, "hist_nan_rows_training_by_regime": nant}
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("copy", "allowlist_sha", "params_sha", "folds", "matrix", "lc", "hp_sel", "j3_hp", "out", "j1src", "vendor", "hist_dir", "hist_dir_val", "static_json"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--workers", type=int, default=48)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=False)
    for d in ("predictions", "models"):
        os.makedirs(os.path.join(a.out, d))
    sys.path[:0] = [os.path.join(HERE, "..", "src"), a.vendor, a.j1src, HERE]
    cfg = {k: getattr(a, k) for k in ("copy", "allowlist_sha", "params_sha", "folds", "lc", "j1src", "vendor", "hist_dir", "hist_dir_val", "static_json")}
    cfg["out"] = os.path.abspath(a.out)
    matrix = json.load(open(a.matrix)); sel = json.load(open(a.hp_sel))
    jobs = build_jobs(matrix, sel)
    import torch
    rc = {"host": platform.node(), "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__, "workers": a.workers, "n_jobs": len(jobs), "n_matrix_jobs": len([j for j in jobs if not j.get("repro")]), "n_repro_jobs": len([j for j in jobs if j.get("repro")]),
          "by_stage": {s: len([j for j in jobs if j["stage"] == s]) for s in sorted({j["stage"] for j in jobs})}, "folds_sha256": sha_file(a.folds), "hp_sel_sha256": sha_file(a.hp_sel), "matrix_sha256": sha_file(a.matrix), "lc_sha256": sha_file(a.lc),
          "allowlist_sha256": a.allowlist_sha, "params_sha256": a.params_sha, "code_sha256": {f: sha_file(os.path.join(HERE, f)) for f in ("j4_val.py", "j4_cv.py")}, "seeds": SEEDS, "refit_on_train_plus_validation": False, "testing_access": False,
          "thread_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}}
    json.dump(rc, open(os.path.join(a.out, "run_config.json"), "w"), indent=1, sort_keys=True)
    init_worker(cfg)
    pf = preflight(cfg); json.dump(pf, open(os.path.join(a.out, "preflight_hist_nan.json"), "w"), indent=1); print("PREFLIGHT", json.dumps(pf)[:600], flush=True)
    _G.clear()
    ctx = mp.get_context("spawn"); t0 = time.time()
    jobs.sort(key=lambda j: (0 if j["family"].startswith("M4") else 1, -(j["window"] == "W_A")))
    with cf.ProcessPoolExecutor(a.workers, mp_context=ctx, initializer=init_worker, initargs=(cfg,)) as ex:
        results = list(ex.map(run_job, jobs, chunksize=1))
    nok = sum(r["status"] == "OK" for r in results)
    print("FITS done: %d jobs, %d OK, %d FAILED, %.1fs" % (len(results), nok, len(results) - nok, time.time() - t0), flush=True)
    with open(os.path.join(a.out, "val_results.jsonl"), "w") as f:
        for r in results:
            f.write(json.dumps(r, sort_keys=True, default=str) + "\n")
    with open(os.path.join(a.out, "training_registry.jsonl"), "w") as f:
        for r in results:
            f.write(json.dumps({"exp_id": r["exp_id"], "status": r["status"], "stage": r["stage"], "family": r["family"], "seed": r["seed"], "hyperparameters": r.get("hp"), "cand_id": r.get("cand_id"), "cell": [r["window"], r["regime"], r["profile"]],
                                "fraction": r.get("fraction"), "ablation": r.get("ablation"), "variant": r.get("variant"), "n_fit_rows": r.get("n_fit_rows"), "n_fit_runs": r.get("n_fit_runs"), "n_val_rows": r.get("n_val_rows"), "epochs_run": r.get("epochs_run"),
                                "best_epoch": r.get("best_epoch"), "n_params": r.get("n_params"), "state_sha": r.get("state_sha"), "pred_sha256": r.get("pred_sha256"), "model_file": r.get("model_file"), "model_sha256": r.get("model_sha256"), "wall_s": r.get("wall_s"),
                                "cpu_s": r.get("cpu_s"), "peak_rss_mb": r.get("peak_rss_mb"), "infer_ms_per_1k_rows": r.get("infer_ms_per_1k_rows"), "started_utc": r.get("started_utc"), "finished_utc": r.get("finished_utc"), "host": rc["host"],
                                "data_allowlist_sha256": a.allowlist_sha, "frozen_params_sha256": a.params_sha, "cv_fold_registry_sha256": rc["folds_sha256"], "hp_selection_sha256": rc["hp_sel_sha256"], "matrix_sha256": rc["matrix_sha256"], "code_sha256": rc["code_sha256"],
                                "fit_data": "training split only", "early_stopping": "validation (documented optimistic)", "repro": bool(r.get("repro")), "error": r.get("error")}, sort_keys=True, default=str) + "\n")
    first = {(r["family"], r["profile"], r["window"], r["regime"], r["seed"]): r for r in results if r["stage"] == "val_final_nn4" and r["status"] == "OK"}
    rep = []
    for r in results:
        if r.get("repro"):
            o = first.get((r["family"], r["profile"], r["window"], r["regime"], r["seed"]))
            rep.append({"exp_id": r["exp_id"], "ok": r["status"] == "OK", "pred_identical": bool(o and r["status"] == "OK" and o["pred_sha256"] == r["pred_sha256"]), "state_identical": bool(o and o.get("state_sha") == r.get("state_sha"))})
    json.dump({"scope": "seed 11, W_E/R0 final fits of M2/M3/M4 x F1/F2, fresh pool, same VM", "n": len(rep), "n_pred_identical": sum(x["pred_identical"] for x in rep), "n_state_identical": sum(x["state_identical"] for x in rep), "items": rep}, open(os.path.join(a.out, "reproducibility.json"), "w"), indent=1)
    print("REPRO %d/%d identical predictions" % (sum(x["pred_identical"] for x in rep), len(rep)), flush=True)
    # isolated latency (no other job running)
    try:
        init_worker(cfg)
        m11 = {}
        for r in results:
            if r["stage"] == "val_final_nn4" and r["status"] == "OK" and not r.get("repro") and r["window"] == "W_E" and r["regime"] == "R0" and r["seed"] == 11 and r["family"] in ("M2", "M3", "M4"):
                m11[(r["family"], r["profile"])] = os.path.join(a.out, "models", r["model_file"])
        j3 = json.load(open(a.j3_hp)) if os.path.exists(a.j3_hp) else {}
        lat = latency(cfg, j3, m11, a.out); print("LATENCY rows", len(lat), flush=True)
    except Exception:
        print("LATENCY_FAILED", traceback.format_exc()[-600:], flush=True)
    json.dump({"fits": {"planned": rc["n_matrix_jobs"], "executed": len([r for r in results if not r.get("repro")]), "ok": len([r for r in results if not r.get("repro") and r["status"] == "OK"]), "failed": len([r for r in results if not r.get("repro") and r["status"] != "OK"])},
               "elapsed_s": round(time.time() - t0, 1)}, open(os.path.join(a.out, "val_summary.json"), "w"), indent=1)
    print("VAL_FITS_DONE failed=%d" % len([r for r in results if r["status"] != "OK"]), flush=True)


if __name__ == "__main__":
    main()
