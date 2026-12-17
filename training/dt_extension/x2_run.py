#!/usr/bin/env python3
"""DT-EXT X2 driver (ON VM210; train+validation development copy; testing refused by e8loader_tv).
Phases: G0 pre-checks -> P1 CV (420 jobs, TRAINING rows only, 3 grouped folds) -> selection receipt (hashed BEFORE any validation fit) -> P2 final fits (80 + 8 repro, fit on TRAIN rows,
early stopping/eval on VALIDATION as the originals) -> P3 calibration (Platt + thresholds on VALIDATION predictions of the exact predictor). Single process pool, STOP file = controlled stop, no restart.
Information contract: DT-tabular = X_flat + flatten(DT-N) + twin_global ; neural = g=flatten(DT-N)+twin_global concatenated to every timestep (same GRUNet class). Original models are never touched."""
import argparse, concurrent.futures as cf, copy, hashlib, json, multiprocessing as mp, os, resource, sys, time, traceback
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [11, 23, 37, 53, 71]; DEPLOY = 11
BASE_NAME = {"RF_DT_N": "RF", "XGB_DT_N": "XGB", "GRU_DT_N": "GRU", "LSTM_DT_N": "LSTM"}
NEURAL = ("GRU_DT_N", "LSTM_DT_N"); WIN = "W_E"
FIN_DT = {"F1": 51, "F2": 37}; FIN_BASE = {"F1": 25, "F2": 13}; DT_TAB = {"F1": 151, "F2": 89}
EXPECT_POP = {"n_train": 4884, "n_val": 820, "runs_train": 180, "runs_val": 30}      # X1c outcome-free populations (event cells, all 4 regime x profile)
_G = {}
H = lambda b: hashlib.sha256(b).hexdigest()
def utc(): return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def rss_mb(): return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)

# ----------------------------------------------------------------------------- worker side
def init_worker(cfg):
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[k] = "1"
    try:
        from threadpoolctl import threadpool_limits; threadpool_limits(1)
    except Exception: pass
    import warnings; warnings.filterwarnings("ignore")
    pkg = cfg["pkg"]; sys.path[:0] = [os.path.join(pkg, "src"), os.path.join(pkg, "vendor"), os.path.join(pkg, "vendor", "etapa8_j1_v01", "src")]
    from e8loader_tv.loader import Release
    _G["cfg"] = cfg; _G["reg"] = json.load(open(cfg["folds"]))
    _G["rel"] = Release(cfg["copy"], os.path.join(cfg["copy"], "ALLOWLIST.sha256"), cfg["allowlist_sha"], cfg["params_sha"], os.path.join(cfg["out"], "access_w%d.jsonl" % os.getpid()), allowed_splits=("training", "validation"))
    _G["sw"] = None; _G["cell"] = {}; _G["nn"] = {}

def get_sw():
    if _G.get("sw") is None:
        from e8loader_tv.loader import Window
        from e8j2.stacked import StackedWindow
        wt, wv = Window(_G["rel"], "training", WIN), Window(_G["rel"], "validation", WIN)
        f0 = _G["reg"]["folds"][0]
        if set(wt.run_key.tolist()) != (set(f0["train_runs"]) | set(f0["inner_validation_runs"])): raise RuntimeError("training runs differ from CV registry")
        _G["sw"] = StackedWindow(wt, wv)
    return _G["sw"]

def get_cell(regime, prof):
    from e8j2 import data
    k = (regime, prof)
    if k not in _G["cell"]:
        sw = get_sw(); D = data.load_cell(sw, "event", regime, prof); D.split = sw.split_arr[D.rowset_idx]
        rs = sw.rows("event", regime, need_twin=True); mb = sw.model_batch(rs, prof, True)
        if not np.array_equal(np.asarray(rs.idx), np.asarray(D.rowset_idx)): raise RuntimeError("rowset mismatch")
        tn = np.asarray(mb.twin_nodes, np.float32); tg = np.asarray(mb.twin_global, np.float32)
        Xdt = np.concatenate([D.X_flat, tn.reshape(len(tn), -1), tg], 1).astype(np.float32)
        if Xdt.shape[1] != DT_TAB[prof] or not np.isfinite(Xdt).all(): raise RuntimeError("DT-tabular dim/finite check failed %s" % (Xdt.shape,))
        D2 = copy.copy(D); D2.X_flat = Xdt
        _G["cell"][k] = (D, D2)
    return _G["cell"][k]

def get_nn(regime, prof):
    from e8j2 import data
    from e8nn import mtdata as MD
    from e8j4 import extras
    k = (regime, prof)
    if k not in _G["nn"]:
        sw = get_sw(); cells = {}
        for t in list(MD.HEAD_TASKS[prof]) + ["tte"]:
            c = data.load_cell(sw, t, regime, prof); c.split = sw.split_arr[c.rowset_idx]; cells[t] = c
        mt = MD.build(cells, int(sw.T), prof); mt.split = sw.split_arr[mt.row_idx]; mt.cutoff_ns = sw.cutoff_ns[mt.row_idx]
        ex = extras.build_extras(sw, mt, regime, prof, None, None)
        g = np.concatenate([ex["twin_nodes"].reshape(len(mt.x), -1), ex["twin_global"]], 1).astype(np.float32)
        if not np.isfinite(g).all(): raise RuntimeError("non-finite DT-N")
        mt2 = copy.copy(mt); mt2.x = np.concatenate([mt.x, np.repeat(g[:, None, :], mt.x.shape[1], 1)], 2).astype(np.float32)
        if mt.x.shape[2] != FIN_BASE[prof] or mt2.x.shape[2] != FIN_DT[prof]: raise RuntimeError("fin check failed %d %d" % (mt.x.shape[2], mt2.x.shape[2]))
        _G["nn"][k] = mt2
    return _G["nn"][k]

def eval_nn(mt, pred, va):
    from e8j2 import metrics as M
    out = {}; e = va & mt.mask["event"]
    out["event"] = {"n": int(e.sum()), **{k: v for k, v in M.binary_metrics(mt.y["event"][e], pred["event"][e[va]]).items() if k in ("auprc", "auroc", "brier", "ece", "macro_f1_supported", "balanced_accuracy", "prevalence")}}
    for name, key, nc in (("stage_first", "stage", 5), (mt.tasks[2], "target", 2)):
        g = va & mt.mask[name]
        sc = M.scalar_class_metrics(mt.y[name][g], pred[key][g[va]].argmax(1), list(range(nc)))
        out[name] = {**sc, "logloss": M.logloss(mt.y[name][g], pred[key][g[va]])}
    return out

def fold_masks(run_key, split, fold):
    from e8j2 import folds as F
    trk = split == "training"; idx = np.flatnonzero(trk)
    tr_s, va_s = F.fold_row_masks(_G["reg"], run_key[trk], fold)
    tr = np.zeros(len(run_key), bool); va = np.zeros(len(run_key), bool); tr[idx[tr_s]] = True; va[idx[va_s]] = True
    if (tr & va).any() or not (trk | ~(tr | va)).all(): raise RuntimeError("fold masks leak outside training")
    return tr, va

def make_cls(fam, cand, seed):
    from e8j2 import baselines as B
    return B.RF(cand, seed) if fam == "RF_DT_N" else B.XGB(cand, seed)

def run_job(job):
    t0 = time.time(); c0 = time.process_time()
    out = {k: job.get(k) for k in ("id", "stage", "family", "profile", "window", "regime", "fold", "seed", "kind")}
    out["cand_id"] = (job["cand"] or {}).get("cand_id") if isinstance(job.get("cand"), dict) else None; out["cand"] = job.get("cand")
    out["started_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)); out["pid"] = os.getpid(); cfg = _G["cfg"]
    try:
        from e8j2 import metrics as M, baselines as B
        fam, prof, regime = job["family"], job["profile"], job["regime"]
        if job["stage"] == "cv":
            if fam in NEURAL:
                from e8nn import train as TR, mtdata as MD
                mt = get_nn(regime, prof)
                tr, va = fold_masks(mt.run_key, mt.split, job["fold"])
                fm, em = MD.inner_split(mt.run_key[tr], 0.15, 7)
                fit_mask = np.zeros(len(tr), bool); es_mask = np.zeros(len(tr), bool); fit_mask[np.flatnonzero(tr)[fm]] = True; es_mask[np.flatnonzero(tr)[em]] = True
                assert not (fit_mask & va).any() and not (es_mask & va).any() and (mt.split[fit_mask | es_mask | va] == "training").all()
                r = TR.fit(BASE_NAME[fam], job["cand"], mt, fit_mask, es_mask, job["seed"])
                pred = TR.predict(r["model"], r["heads"], mt.x[va]); ev = eval_nn(mt, pred, va)
                comp = float(np.mean([ev["event"]["auprc"], ev["stage_first"]["macro_f1_supported"], ev[mt.tasks[2]]["macro_f1_supported"]]))
                out.update({"status": "OK", "n_params": r["n_params"], "epochs_run": r["epochs_run"], "best_epoch": r["best_epoch"], "best_es_loss": r["best_es_loss"], "state_sha": TR.state_sha(r["model"]),
                            "n_fit": int(fit_mask.sum()), "n_es": int(es_mask.sum()), "n_eval": int(va.sum()), "eval": ev, "composite": comp, "criterion": comp})
            else:
                D, D2 = get_cell(regime, prof)
                tr_m, va_m = fold_masks(D.run_key, D.split, job["fold"]); tr, va = np.flatnonzero(tr_m), np.flatnonzero(va_m)
                seed = B.seed_for(job["window"], regime, prof, "event", BASE_NAME[fam], job["cand"]["cand_id"], job["fold"])
                out["seed"] = seed
                mod = make_cls(fam, job["cand"], seed); mod.fit(D2, tr, {}); P = mod.predict_proba(D2, va, {})
                if not (np.isfinite(P).all() and np.allclose(P.sum(1), 1.0, atol=1e-6)): raise ValueError("non-finite or non-normalised probabilities")
                bm = M.binary_metrics(D.y[va], P[:, 1])
                out.update({"status": "OK", "n_fit": int(len(tr)), "n_eval": int(len(va)), "n_features": int(D2.X_flat.shape[1]), "pooled": {k: bm[k] for k in ("auprc", "auroc", "brier", "ece") if k in bm}, "criterion": bm["auprc"]})
        else:       # final_fit / repro
            seed = job["seed"]; fn = H(job["id"].encode())[:20]; cfgo = cfg["out"]
            if fam in NEURAL:
                from e8nn import train as TR
                import torch
                mt = get_nn(regime, prof); trm, vam = mt.split == "training", mt.split == "validation"
                r = TR.fit(BASE_NAME[fam], job["cand"], mt, trm, vam, seed)
                t1 = time.time(); pred = TR.predict(r["model"], r["heads"], mt.x[vam]); inf_s = time.time() - t1
                ev = eval_nn(mt, pred, vam)
                P = np.concatenate([pred["event"][:, None], pred["stage"], pred["target"], pred["hazard_logits"]], 1)
                np.savez_compressed(os.path.join(cfgo, "predictions", fn + ".npz"), P=P, row_idx=mt.row_idx[vam], run_key=mt.run_key[vam].astype(str), configuration=mt.configuration[vam].astype(str),
                                    y_event=mt.y["event"][vam], m_event=mt.mask["event"][vam], cutoff_ns=mt.cutoff_ns[vam])
                out.update({"status": "OK", "n_params": r["n_params"], "epochs_run": r["epochs_run"], "best_epoch": r["best_epoch"], "best_es_loss": r["best_es_loss"], "state_sha": TR.state_sha(r["model"]),
                            "pred_file": fn + ".npz", "pred_sha256": H(np.ascontiguousarray(P).tobytes()), "n_fit_rows": int(trm.sum()), "n_val_rows": int(vam.sum()), "eval": ev, "fit_wall_s": r["wall_s"],
                            "infer_ms_per_1k_rows": round(1e6 * inf_s / max(1, int(vam.sum())), 3), "es_on": "validation (documented optimistic, as originals)", "history_tail": r["history"][-3:], "fin": int(mt.x.shape[2])})
                if seed == DEPLOY and job["kind"] == "final":
                    mp_ = os.path.join(cfgo, "models", fn + ".pt")
                    torch.save({"state_dict": r["model"].state_dict(), "hp": dict(job["cand"]), "family": fam, "profile": prof, "window": WIN, "regime": regime, "seed": seed,
                                "T": int(mt.x.shape[1]), "F": int(mt.x.shape[2]), "K": int(mt.K), "information": "DT-N+twin_global broadcast per timestep"}, mp_)
                    out["model_file"], out["model_sha256"], out["model_bytes"] = os.path.basename(mp_), sha_file(mp_), os.path.getsize(mp_)
            else:
                D, D2 = get_cell(regime, prof); tr, va = np.flatnonzero(D.split == "training"), np.flatnonzero(D.split == "validation")
                mod = make_cls(fam, job["cand"], seed)
                tf = time.time(); mod.fit(D2, tr, {}); fit_s = time.time() - tf
                t1 = time.time(); P = np.ascontiguousarray(mod.predict_proba(D2, va, {}), dtype=np.float64); inf_s = time.time() - t1
                if not (np.isfinite(P).all() and np.allclose(P.sum(1), 1.0, atol=1e-6)): raise ValueError("non-finite or non-normalised probabilities")
                np.savez_compressed(os.path.join(cfgo, "predictions", fn + ".npz"), P=P, idx=D.rowset_idx[va], y=D.y[va], run_key=D.run_key[va], configuration=D.configuration[va])
                bm = M.binary_metrics(D.y[va], P[:, 1])
                out.update({"status": "OK", "pred_file": fn + ".npz", "pred_sha256": H(P.tobytes()), "n_train": int(len(tr)), "n_val": int(len(va)), "n_features": int(D2.X_flat.shape[1]),
                            "val_event": {k: bm[k] for k in ("auprc", "auroc", "brier", "ece") if k in bm}, "fit_wall_s": round(fit_s, 3), "infer_ms_per_1k_rows": round(1e6 * inf_s / max(1, len(va)), 3)})
                if seed == DEPLOY and job["kind"] == "final":
                    if fam == "RF_DT_N":
                        import joblib; mp_ = os.path.join(cfgo, "models", fn + ".joblib"); joblib.dump(mod.m, mp_, compress=3)
                    else:
                        mp_ = os.path.join(cfgo, "models", fn + ".json"); mod.m.save_model(mp_)
                    out["model_file"], out["model_sha256"], out["model_bytes"] = os.path.basename(mp_), sha_file(mp_), os.path.getsize(mp_)
    except Exception as ex:
        out.update({"status": "FAILED", "error": "%s: %s" % (type(ex).__name__, ex), "traceback_sha256": H(traceback.format_exc().encode()), "traceback_tail": traceback.format_exc()[-700:]})
    out["wall_s"] = round(time.time() - t0, 3); out["cpu_s"] = round(time.process_time() - c0, 3); out["peak_rss_mb"] = rss_mb(); out["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return out

# ----------------------------------------------------------------------------- driver side
def platt_fit(p1, y, iters=100):            # unchanged from ETAPA8 j2_val_stage
    x = np.log(np.clip(p1, 1e-6, 1 - 1e-6) / (1 - np.clip(p1, 1e-6, 1 - 1e-6))); a, b = 1.0, 0.0
    for _ in range(iters):
        z = 1 / (1 + np.exp(-(a * x + b))); g = np.array([((z - y) * x).sum(), (z - y).sum()]) + 1e-6 * np.array([a - 1, b]); w = z * (1 - z)
        Hs = np.array([[(w * x * x).sum(), (w * x).sum()], [(w * x).sum(), w.sum()]]) + 1e-6 * np.eye(2); step = np.linalg.solve(Hs, g); a, b = a - step[0], b - step[1]
        if np.abs(step).max() < 1e-9: break
    return float(a), float(b)

def best_f1_threshold(p1, y):               # unchanged from ETAPA8 j2_val_stage
    best = (-1.0, 0.5)
    for thr in np.unique(np.round(p1, 6)):
        pr = (p1 >= thr).astype(int); tp = ((pr == 1) & (y == 1)).sum(); fp = ((pr == 1) & (y == 0)).sum(); fn = ((pr == 0) & (y == 1)).sum(); f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        if f1 > best[0] + 1e-12: best = (float(f1), float(thr))
    return best

def target_threshold(p1, y, kind, level=0.8):
    """secondary rule: 'precision' -> lowest threshold with precision>=level (max recall); 'recall' -> highest threshold with recall>=level (max precision). None if unattainable."""
    best = None
    for thr in np.unique(np.round(p1, 6)):
        pr = (p1 >= thr).astype(int); tp = ((pr == 1) & (y == 1)).sum(); fp = ((pr == 1) & (y == 0)).sum(); fn = ((pr == 0) & (y == 1)).sum()
        prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
        if kind == "precision" and prec >= level and (best is None or thr < best[0]): best = (float(thr), float(prec), float(rec))
        if kind == "recall" and rec >= level and (best is None or thr > best[0]): best = (float(thr), float(prec), float(rec))
    return best

def calib_one(out_dir, r):
    from e8j2 import metrics as M
    z = np.load(os.path.join(out_dir, "predictions", r["pred_file"]))
    if "m_event" in z.files: m = z["m_event"].astype(bool); p = z["P"][m, 0]; y = z["y_event"][m].astype(int)
    else: p = z["P"][:, 1]; y = z["y"].astype(int)
    a, b = platt_fit(p, y); lg = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))); p2 = 1 / (1 + np.exp(-(a * lg + b)))
    f1u, thu = best_f1_threshold(p, y); f1c, thc = best_f1_threshold(p2, y)
    return {"id": r["id"], "family": r["family"], "profile": r["profile"], "regime": r["regime"], "seed": r["seed"], "deployment_predictor": bool(r["seed"] == DEPLOY and r["regime"] == "R0"), "pred_sha256": r["pred_sha256"], "n_val_event_rows": int(len(y)),
            "platt_a": a, "platt_b": b, "ece_before": M.ece_top(y, np.stack([1 - p, p], 1)), "ece_after": M.ece_top(y, np.stack([1 - p2, p2], 1)), "brier_before": float(((p - y) ** 2).mean()), "brier_after": float(((p2 - y) ** 2).mean()),
            "threshold_argmaxF1_uncalibrated": thu, "f1_at_threshold_uncalibrated": f1u, "threshold_argmaxF1_calibrated": thc, "f1_at_threshold_calibrated": f1c,
            "threshold_precision_ge_0.8_calibrated": target_threshold(p2, y, "precision"), "threshold_recall_ge_0.8_calibrated": target_threshold(p2, y, "recall"),
            "scope": "fitted on VALIDATION predictions of this exact predictor; development only, optimistic on the same data"}

def jwrite(p, obj):
    tmp = p + ".tmp"; json.dump(obj, open(tmp, "w"), indent=1, sort_keys=True, default=str); os.replace(tmp, p)

def select(results, plan_cands, kind_of):
    from e8j2 import baselines as B
    grp = {}
    for r in results:
        if r["stage"] == "cv": grp.setdefault((r["family"], r["profile"], r["cand_id"]), []).append(r)
    by = {}
    for (fam, prof, cid), rs in grp.items():
        ok = [r for r in rs if r["status"] == "OK"]; vals = [r["criterion"] for r in ok]
        mean = float(np.mean(vals)) if len(ok) == len(rs) and all(v == v for v in vals) else float("nan")
        cand = rs[0]["cand"]
        cx = (ok[0]["n_params"] if ok else 10 ** 12) if fam in NEURAL else B.complexity("rf" if fam == "RF_DT_N" else "xgb", cand)
        by.setdefault((fam, prof), []).append({"cand_id": cid, "cand": cand, "n_folds_ok": len(ok), "n_folds": len(rs), "fold_values": vals, "mean": mean, "complexity": cx})
    sel = {}
    for (fam, prof), lst in sorted(by.items()):
        valid = [c for c in lst if c["mean"] == c["mean"]]
        if not valid: sel["%s|%s" % (fam, prof)] = {"status": "NO_VALID_CANDIDATE", "candidates": lst}; continue
        best = sorted(valid, key=lambda c: (-c["mean"], c["complexity"], c["cand_id"]))[0]
        sel["%s|%s" % (fam, prof)] = {"status": "OK", "selected": best["cand_id"], "cand": best["cand"], "mean_criterion": best["mean"],
            "criterion": "composite (event AUPRC, stage macro-F1, target macro-F1; higher better)" if fam in NEURAL else "mean fold event AUPRC (higher better)",
            "tie_rule": "mean desc, then complexity (n_params / B.complexity) asc, then cand_id", "candidates": sorted(lst, key=lambda c: c["cand_id"])}
    return sel

def g0(a, plan, contract):
    """Candidate re-derivation vs the plan and vs the ORIGINAL hp_selection files (J2 RF/XGB, J3 GRU/LSTM); populations; hashes."""
    from e8j2 import baselines as B
    from e8nn import train as TR
    R = {"utc": utc()}
    R["contract_sha_ok"] = sha_file(a.contract) == a.contract_sha; R["plan_sha_ok"] = sha_file(a.plan) == a.plan_sha
    mine = {"RF_DT_N": B.candidates("rf", cap=24), "XGB_DT_N": B.candidates("xgb", cap=30), "GRU_DT_N": TR.candidates("GRU"), "LSTM_DT_N": TR.candidates("LSTM")}
    plan_c = {}
    for x in plan["matrix"]:
        if x["stage"] == "cv": plan_c.setdefault(x["family"], {})[x["cand"]["cand_id"]] = x["cand"]
    R["plan_cands_equal_rederived"] = all({c["cand_id"]: c for c in mine[f]} == plan_c[f] for f in mine)
    R["n_cands"] = {f: len(mine[f]) for f in mine}
    j2 = json.load(open(a.hp_j2)); j3 = json.load(open(a.hp_j3)); orig = {"RF_DT_N": {}, "XGB_DT_N": {}, "GRU_DT_N": {}, "LSTM_DT_N": {}}
    for k, lst in j2["candidates"].items():
        pf, task, model = k.split("|")
        if task == "event" and model in ("RF", "XGB"):
            for c in lst: orig[model + "_DT_N"].setdefault(pf, {})[c["cand_id"]] = c["cand"]
    for k, v in j3.items():
        fam, pf = k.split("|")
        if fam in ("GRU", "LSTM") and "candidates" in v:
            for c in v["candidates"]: orig[fam + "_DT_N"].setdefault(pf, {})[c["cand_id"]] = {kk: c["hp"][kk] for kk in ("dropout", "h", "layers", "lr")}
    eq = {}
    for f in mine:
        for pf in ("F1", "F2"):
            o = orig[f].get(pf)
            if f in NEURAL: m = {c["cand_id"]: {kk: c[kk] for kk in ("dropout", "h", "layers", "lr")} for c in mine[f]}
            else: m = {c["cand_id"]: c for c in mine[f]}
            eq["%s|%s" % (f, pf)] = (o is not None and o == m)
    R["candidates_equal_original_hp_selection"] = eq
    R["ok"] = bool(R["contract_sha_ok"] and R["plan_sha_ok"] and R["plan_cands_equal_rederived"] and all(eq.values()))
    return R

def main():
    ap = argparse.ArgumentParser()
    for k in ("copy", "allowlist_sha", "params_sha", "folds", "out", "pkg", "contract", "contract_sha", "plan", "plan_sha", "hp_j2", "hp_j3"): ap.add_argument("--" + k, required=True)
    ap.add_argument("--workers", type=int, default=40); ap.add_argument("--max_cpu_h", type=float, default=6.0); ap.add_argument("--max_wall_h", type=float, default=4.0)
    a = ap.parse_args(); out = a.out; T0 = time.time(); STOP = os.path.join(os.path.dirname(out.rstrip("/")), "STOP")
    for d in ("predictions", "models", "cv"): os.makedirs(os.path.join(out, d), exist_ok=False)
    pkg = a.pkg; sys.path[:0] = [os.path.join(pkg, "src"), os.path.join(pkg, "vendor"), os.path.join(pkg, "vendor", "etapa8_j1_v01", "src")]
    os.environ.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    plan = json.load(open(a.plan)); contract = json.load(open(a.contract))
    S = {"phase": "G0", "started_utc": utc(), "n_total": len(plan["matrix"]), "n_done": 0, "n_ok": 0, "n_failed": 0, "cpu_s_total": 0.0, "stop_requested": False, "plan_sha": a.plan_sha, "contract_sha": a.contract_sha}
    def status(**kw):
        S.update(kw); S["updated_utc"] = utc(); S["elapsed_s"] = round(time.time() - T0, 1); jwrite(os.path.join(out, "status.json"), S)
    status()
    G0 = g0(a, plan, contract); jwrite(os.path.join(out, "G0.json"), G0)
    cfg = {"copy": a.copy, "allowlist_sha": a.allowlist_sha, "params_sha": a.params_sha, "folds": a.folds, "out": out, "pkg": pkg}
    if not G0["ok"]:
        status(phase="STOPPED_G0", blocker="G0 failed: see G0.json"); print("G0_FAIL", json.dumps(G0)); open(os.path.join(os.path.dirname(out.rstrip("/")), "DONE"), "w").write("STOPPED_G0\n"); return 3
    # populations in the driver (same loader path as workers)
    init_worker(cfg); pop = {}
    for regime in ("R0", "R1_d0.1"):
        for prof in ("F1", "F2"):
            D, D2 = get_cell(regime, prof); tr, va = D.split == "training", D.split == "validation"
            pop["%s|%s" % (regime, prof)] = {"n_train": int(tr.sum()), "n_val": int(va.sum()), "runs_train": len(set(D.run_key[tr].tolist())), "runs_val": len(set(D.run_key[va].tolist())), "dt_tab_dim": int(D2.X_flat.shape[1])}
    G0["populations"] = pop; G0["populations_ok"] = all({k: v[k] for k in EXPECT_POP} == EXPECT_POP for v in pop.values()); jwrite(os.path.join(out, "G0.json"), G0)
    if not G0["populations_ok"]:
        status(phase="STOPPED_G0", blocker="population mismatch"); print("G0_POP_FAIL"); open(os.path.join(os.path.dirname(out.rstrip("/")), "DONE"), "w").write("STOPPED_G0\n"); return 3
    _G.clear()
    ctx = mp.get_context("spawn"); res_cv, res_fit, stopped = [], [], None
    att = open(os.path.join(out, "attempts.jsonl"), "a")
    def record(r, bucket):
        att.write(json.dumps(r, sort_keys=True, default=str) + "\n"); att.flush(); bucket.append(r)
        S["n_done"] += 1; S["n_ok" if r["status"] == "OK" else "n_failed"] += 1; S["cpu_s_total"] = round(S["cpu_s_total"] + r.get("cpu_s", 0.0), 1)
    def run_phase(jobs, bucket, phase):
        nonlocal stopped
        status(phase=phase, phase_total=len(jobs), phase_done=0)
        with cf.ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx, initializer=init_worker, initargs=(cfg,)) as ex:
            futs = [ex.submit(run_job, j) for j in jobs]; pend = set(futs); done_n = 0
            while pend:
                dn, pend = cf.wait(pend, timeout=5, return_when=cf.FIRST_COMPLETED)
                for f in dn:
                    try: r = f.result()
                    except Exception as e: r = {"id": "WORKER_CRASH", "stage": phase, "status": "FAILED", "error": repr(e)}
                    record(r, bucket); done_n += 1
                reason = None
                if os.path.exists(STOP): reason = "STOP_FILE"
                elif S["cpu_s_total"] > a.max_cpu_h * 3600: reason = "CPU_BUDGET_EXCEEDED"
                elif time.time() - T0 > a.max_wall_h * 3600: reason = "WALL_BUDGET_EXCEEDED"
                if reason and stopped is None:
                    stopped = reason
                    for f in list(pend):
                        if f.cancel(): pend.discard(f)
                status(phase=phase, phase_done=done_n, stop_requested=bool(stopped), stop_reason=stopped)
        return stopped
    cv_jobs = []
    for x in plan["matrix"]:
        if x["stage"] == "cv": cv_jobs.append(dict(x, kind="cv"))
    order = lambda j: (0 if j["family"] == "RF_DT_N" and j["profile"] == "F2" else 1 if j["family"] in NEURAL else 2 if j["family"] == "RF_DT_N" else 3, j["id"])
    cv_jobs.sort(key=order)
    run_phase(cv_jobs, res_cv, "P1_CV")
    with open(os.path.join(out, "cv", "cv_results.jsonl"), "w") as f:
        for r in res_cv: f.write(json.dumps(r, sort_keys=True, default=str) + "\n")
    sel = select(res_cv, None, None); selp = os.path.join(out, "cv", "hp_selection_dt.json"); jwrite(selp, sel)
    rec = {"utc": utc(), "hp_selection_sha256": sha_file(selp), "cv_results_sha256": sha_file(os.path.join(out, "cv", "cv_results.jsonl")), "n_cv_planned": len(cv_jobs), "n_cv_executed": len(res_cv),
           "n_cv_ok": sum(r["status"] == "OK" for r in res_cv), "validation_fits_started": False, "statement": "selection fixed from TRAINING-only CV; no validation fit has run at this point", "stopped": stopped,
           "selected": {k: (v.get("selected") if v["status"] == "OK" else v["status"]) for k, v in sel.items()}}
    jwrite(os.path.join(out, "cv", "SELECTION_RECEIPT.json"), rec); rsha = sha_file(os.path.join(out, "cv", "SELECTION_RECEIPT.json")); status(selection_receipt_sha=rsha, selection_utc=rec["utc"])
    if stopped:
        status(phase="STOPPED_" + stopped); open(os.path.join(os.path.dirname(out.rstrip("/")), "DONE"), "w").write("STOPPED_" + stopped + "\n"); return 4
    fits = []
    for x in plan["matrix"]:
        if x["stage"] != "final_fit": continue
        s_ = sel.get("%s|%s" % (x["family"], x["profile"]))
        if not s_ or s_["status"] != "OK":
            record({"id": x["id"], "stage": "final_fit", "family": x["family"], "profile": x["profile"], "regime": x["regime"], "seed": x["seed"], "status": "FAILED", "error": "no valid CV selection (BLOCKER)"}, res_fit); continue
        fits.append(dict(x, kind="final", cand=s_["cand"], cand_id=s_["selected"]))
    reps = []
    for f in fits:
        if f["seed"] == DEPLOY and f["regime"] == "R0": reps.append(dict(f, kind="repro", id=f["id"] + "|REPRO"))
    fits.sort(key=lambda j: (0 if j["family"] == "RF_DT_N" else 1 if j["family"] in NEURAL else 2, j["id"]))
    status(val_first_start_utc=utc())
    run_phase(fits + reps, res_fit, "P2_FIT")
    ok = {r["id"]: r for r in res_fit if r["status"] == "OK"}
    rp = [{"id": r["id"][:-6], "status": r["status"], "identical_pred": r.get("pred_sha256") == ok.get(r["id"][:-6], {}).get("pred_sha256"), "identical_state": (r.get("state_sha") == ok.get(r["id"][:-6], {}).get("state_sha")) if "state_sha" in r else None} for r in res_fit if r["id"].endswith("|REPRO")]
    jwrite(os.path.join(out, "reproducibility.json"), {"n": len(rp), "n_identical_pred": sum(x["identical_pred"] for x in rp), "rows": rp})
    finals = [r for r in res_fit if r.get("kind") == "final" and r["status"] == "OK"]
    status(phase="P3_CAL"); cal = []
    for r in finals:
        try: cal.append(calib_one(out, r))
        except Exception as e: cal.append({"id": r["id"], "status": "FAILED", "error": repr(e)})
    jwrite(os.path.join(out, "calibration.json"), {"n": len(cal), "items": cal, "rule": "Platt + argmax-F1 (primary), precision>=0.8 / recall>=0.8 (secondary), validation of the exact predictor; no train+val refit"})
    acc = []
    for fn in sorted(os.listdir(out)):
        if fn.startswith("access_") and fn.endswith(".jsonl"):
            for l in open(os.path.join(out, fn)):
                if "testing" in l.lower() and "refus" not in l.lower() and "denied" not in l.lower(): acc.append(fn)
    fam_stats = {}
    for r in res_cv + res_fit:
        s = fam_stats.setdefault(r.get("family"), {"n": 0, "ok": 0, "wall_s": 0.0, "cpu_s": 0.0, "peak_rss_mb": 0.0}); s["n"] += 1; s["ok"] += r["status"] == "OK"; s["wall_s"] += r.get("wall_s", 0); s["cpu_s"] += r.get("cpu_s", 0); s["peak_rss_mb"] = max(s["peak_rss_mb"], r.get("peak_rss_mb", 0))
    summ = {"cv_planned": len(cv_jobs), "cv_ok": sum(r["status"] == "OK" for r in res_cv), "fit_planned": 80, "fit_ok": len(finals), "fit_failed": 80 - len(finals), "repro_n": len(rp), "repro_identical_pred": sum(x["identical_pred"] for x in rp), "calibrations": len(cal), "calibrations_ok": sum("platt_a" in c for c in cal), "wall_s": round(time.time() - T0, 1), "cpu_s_total": S["cpu_s_total"],
            "workers": a.workers, "family_stats": fam_stats, "testing_nonrefused_access_lines": len(acc), "selection_receipt_sha": rsha, "g0_ok": G0["ok"], "val_first_start_utc": S.get("val_first_start_utc"), "stopped": stopped}
    jwrite(os.path.join(out, "summary.json"), summ)
    fin_state = "DONE" if not stopped else "STOPPED_" + stopped
    status(phase=fin_state); open(os.path.join(os.path.dirname(out.rstrip("/")), "DONE"), "w").write(fin_state + "\n"); print("X2_DONE", json.dumps({k: summ[k] for k in ("cv_ok", "fit_ok", "calibrations_ok", "wall_s")}))
    return 0

if __name__ == "__main__":
    sys.exit(main())
