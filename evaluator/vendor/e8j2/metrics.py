"""Evaluation metrics (numpy only, no sklearn dependency). ASCII.
Rules (order par.9): undefined metrics are NaN (never 0); pooled / run-aggregated / per-configuration / per-event levels are distinct;
absent classes keep the canonical vocabulary and are labelled (unsupported in evaluation / unlearned in training / ineligible)."""
import numpy as np
from .survival import survival_curve


def _nan():
    return float("nan")


# ------------------------------------------------------------------ classification
def confusion(y, p, labels):
    idx = {l: i for i, l in enumerate(labels)}
    C = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for a, b in zip(y, p):
        C[idx[a], idx[b]] += 1
    return C


def class_report(y, p, labels, train_counts=None):
    """Per-class precision/recall/f1/support over the CANONICAL label list. Status per class:
    SUPPORTED_AND_LEARNED | SUPPORTED_UNLEARNED (support>0, training count==0) | UNSUPPORTED (support==0)."""
    y = np.asarray(y)
    p = np.asarray(p)
    C = confusion(y, p, labels) if len(y) else np.zeros((len(labels),) * 2, dtype=np.int64)
    rep = {}
    for i, l in enumerate(labels):
        sup = int(C[i].sum())
        tp = int(C[i, i])
        pred = int(C[:, i].sum())
        rec = tp / sup if sup > 0 else _nan()
        prec = tp / pred if pred > 0 else _nan()
        f1 = 2 * prec * rec / (prec + rec) if (prec == prec and rec == rec and (prec + rec) > 0) else (_nan() if sup == 0 else 0.0 if pred > 0 or sup > 0 else _nan())
        if sup == 0:
            st = "UNSUPPORTED"
        elif train_counts is not None and train_counts.get(l, 0) == 0:
            st = "SUPPORTED_UNLEARNED"
        else:
            st = "SUPPORTED_AND_LEARNED"
        rep[l] = {"support": sup, "predicted": pred, "precision": prec, "recall": rec, "f1": f1, "status": st}
    return rep


def scalar_class_metrics(y, p, labels):
    y = np.asarray(y)
    p = np.asarray(p)
    n = len(y)
    if n == 0:
        return {"n": 0, "accuracy": _nan(), "balanced_accuracy": _nan(), "macro_f1_supported": _nan()}
    rep = class_report(y, p, labels)
    sup = [r for r in rep.values() if r["support"] > 0]
    rec = [r["recall"] for r in sup]
    f1 = [r["f1"] for r in sup]
    return {"n": int(n), "accuracy": float((y == p).mean()), "balanced_accuracy": float(np.mean(rec)) if rec else _nan(),
            "macro_f1_supported": float(np.mean(f1)) if f1 else _nan(), "n_supported_classes": len(sup)}


# ------------------------------------------------------------------ probabilistic
def logloss(y_idx, proba, eps=1e-12):
    proba = np.clip(np.asarray(proba, dtype=np.float64), eps, 1.0)
    return float(-np.log(proba[np.arange(len(y_idx)), y_idx]).mean()) if len(y_idx) else _nan()


def brier_multi(y_idx, proba):
    proba = np.asarray(proba, dtype=np.float64)
    if not len(y_idx):
        return _nan()
    oh = np.zeros_like(proba)
    oh[np.arange(len(y_idx)), y_idx] = 1.0
    return float(((proba - oh) ** 2).sum(1).mean())


def ece_top(y_idx, proba, bins=10):
    proba = np.asarray(proba, dtype=np.float64)
    n = len(y_idx)
    if not n:
        return _nan()
    conf = proba.max(1)
    pred = proba.argmax(1)
    ok = (pred == np.asarray(y_idx)).astype(np.float64)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b) if a > 0 else (conf >= a) & (conf <= b)
        if m.any():
            ece += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return float(ece)


def wauroc(y, s, w=None):
    """Weighted AUROC (rank based, ties 0.5). NaN if a class has no weight."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=np.float64)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=np.float64)
    wp, wn = w[y].sum(), w[~y].sum()
    if wp <= 0 or wn <= 0:
        return _nan()
    o = np.argsort(s, kind="mergesort")
    ss, ys, ws = s[o], y[o], w[o]
    # group ties
    ub = np.flatnonzero(np.concatenate([[True], ss[1:] != ss[:-1]]))
    ue = np.concatenate([ub[1:], [len(ss)]])
    cum_neg = 0.0
    auc = 0.0
    for a, b in zip(ub, ue):
        pos = ws[a:b][ys[a:b]].sum()
        neg = ws[a:b][~ys[a:b]].sum()
        auc += pos * (cum_neg + 0.5 * neg)
        cum_neg += neg
    return float(auc / (wp * wn))


def wauprc(y, s, w=None):
    """Weighted average precision (step interpolation), NaN without positives or negatives."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=np.float64)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=np.float64)
    if w[y].sum() <= 0 or w[~y].sum() <= 0:
        return _nan()
    o = np.argsort(-s, kind="mergesort")
    ss, ys, ws = s[o], y[o], w[o]
    tp = np.cumsum(ws * ys)
    fp = np.cumsum(ws * (~ys))
    last = np.concatenate([ss[1:] != ss[:-1], [True]])
    tp, fp = tp[last], fp[last]
    prec = tp / (tp + fp)
    rec = tp / tp[-1]
    rprev = np.concatenate([[0.0], rec[:-1]])
    return float(((rec - rprev) * prec).sum())


def binary_metrics(y, p1, thr=0.5):
    y = np.asarray(y).astype(int)
    p1 = np.asarray(p1, dtype=np.float64)
    if not len(y):
        return {"n": 0}
    pred = (p1 >= thr).astype(int)
    out = scalar_class_metrics(y, pred, [0, 1])
    out.update({"auroc": wauroc(y, p1), "auprc": wauprc(y, p1), "brier": float(((p1 - y) ** 2).mean()),
                "ece": ece_top(y, np.stack([1 - p1, p1], 1)), "prevalence": float(y.mean()), "threshold": thr})
    return out


# ------------------------------------------------------------------ levels
def by_level(y, pred, run_key, configuration, labels, event_id=None):
    """pooled / run-aggregated (mean of per-run metric over runs where defined) / per-configuration (pooled inside) / per-event."""
    y, pred = np.asarray(y), np.asarray(pred)
    rk = np.asarray(run_key)
    cf = np.asarray(configuration)
    out = {"pooled": scalar_class_metrics(y, pred, labels)}
    per_run = {}
    for r in sorted(set(rk.tolist())):
        m = rk == r
        per_run[r] = scalar_class_metrics(y[m], pred[m], labels)
    out["run_aggregated"] = {}
    for k in ("accuracy", "balanced_accuracy", "macro_f1_supported"):
        v = np.array([d[k] for d in per_run.values()], dtype=np.float64)
        v = v[~np.isnan(v)]
        out["run_aggregated"][k] = {"mean": float(v.mean()) if len(v) else _nan(), "n_runs_defined": int(len(v)), "n_runs": len(per_run)}
    out["per_configuration"] = {c: scalar_class_metrics(y[cf == c], pred[cf == c], labels) for c in sorted(set(cf.tolist()))}
    if event_id is not None:
        ev = np.asarray(event_id)
        accs = [float((y[ev == e] == pred[ev == e]).mean()) for e in sorted(set(ev.tolist()))]
        out["per_event"] = {"n_events": len(accs), "mean_accuracy": float(np.mean(accs)) if accs else _nan()}
    return out


# ------------------------------------------------------------------ survival metrics (numpy, own implementation)
def km_censoring(t, e):
    """Kaplan-Meier estimate of the CENSORING survival G(u)=P(C>u): censoring is the 'event', events are the 'censored'.
    Returns (times, G) right-continuous step function values after each distinct censoring time."""
    t = np.asarray(t, dtype=np.float64)
    c = (np.asarray(e) == 0)
    ut = np.unique(t[c])
    G = []
    g = 1.0
    for u in ut:
        at_risk = (t >= u).sum()
        d = ((t == u) & c).sum()
        g *= 1.0 - d / at_risk
        G.append(g)
    return ut, np.array(G)


def G_at(ut, G, x, left=False):
    """Evaluate the censoring KM step function at x (left limit if left=True)."""
    x = np.asarray(x, dtype=np.float64)
    side = "left" if left else "right"
    i = np.searchsorted(ut, x, side=side) - 1
    out = np.ones(x.shape)
    ok = i >= 0
    out[ok] = G[i[ok]]
    return out


def ipcw_brier(S_tau, t, e, tau, ref=None):
    """Graf IPCW Brier at horizon tau. S_tau[n]: predicted P(T>tau). ref=(t_ref,e_ref) reference population for G (default: the evaluated rows
    themselves -> must be stated in the report). Rows with t<=tau & e==0 (censored before tau) contribute 0 weight (standard).
    Returns (score, info)."""
    t = np.asarray(t, dtype=np.float64)
    e = np.asarray(e)
    S = np.asarray(S_tau, dtype=np.float64)
    rt, re = (t, e) if ref is None else ref
    ut, G = km_censoring(rt, re)
    ev = (t <= tau) & (e == 1)
    surv = t > tau
    Gt = G_at(ut, G, t, left=True)
    Gtau = G_at(ut, G, np.array([tau]))[0]
    w_ev = np.where(ev, 1.0 / np.maximum(Gt, 1e-12), 0.0)
    w_sv = np.where(surv, 1.0 / max(Gtau, 1e-12), 0.0)
    num = (w_ev * S ** 2 + w_sv * (1.0 - S) ** 2).sum()
    n = len(t)
    return float(num / n) if n else _nan(), {"G_tau": float(Gtau), "n_event_by_tau": int(ev.sum()), "n_survivors": int(surv.sum()),
                                              "n_censored_before_tau": int(((t <= tau) & (e == 0)).sum()), "reference": "self" if ref is None else "external"}


def harrell_c(risk, t, e):
    """Harrell C on continuous times. Comparable pair (i,j): e_i==1 and t_i<t_j. Concordant if risk_i>risk_j; ties in risk count 0.5."""
    risk = np.asarray(risk, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    e = np.asarray(e)
    n = len(t)
    num = 0.0
    den = 0.0
    ev = np.flatnonzero(e == 1)
    for i in ev:
        m = t > t[i]
        c = int(m.sum())
        if c == 0:
            continue
        den += c
        num += (risk[i] > risk[m]).sum() + 0.5 * (risk[i] == risk[m]).sum()
    return float(num / den) if den > 0 else _nan()


def survival_report(logits, t, e, b, taus=None, ref=None):
    """Own NumPy survival evaluation for discrete-time hazards. logits [n,K]."""
    from .survival import nll_numpy
    logits = np.asarray(logits, dtype=np.float64)
    n, K = logits.shape
    S = survival_curve(logits)                      # S[:,k-1] = S(k)
    H = K * b
    taus = taus or [H * 0.25, H * 0.5, H]
    rep = {"n": int(n), "K": K, "b": b, "horizon": H, "nll_mean": float(nll_numpy(logits, t, e, b).mean()) if n else _nan(),
           "censoring": {"n_event": int((np.asarray(e) == 1).sum()), "n_censored": int((np.asarray(e) == 0).sum())}}
    risk = 1.0 - S[:, -1]
    rep["c_index_harrell_horizon_risk"] = harrell_c(risk, t, e) if n else _nan()
    rep["ipcw_brier"] = {}
    for tau in taus:
        k = int(np.clip(np.floor(tau / b + 1e-12), 1, K))
        sc, info = ipcw_brier(S[:, k - 1], t, e, tau, ref)
        rep["ipcw_brier"]["%g" % tau] = {"score": sc, **info}
    # predicted time of event: first bin with F>=0.5; undefined beyond horizon (not imputed)
    F = 1.0 - S
    reach = F >= 0.5
    has = reach.any(1)
    pk = np.where(has, reach.argmax(1) + 1, 0)
    ev = (np.asarray(e) == 1) & (np.asarray(t) <= H)
    ok = ev & has
    rep["time_to_event"] = {"n_events_in_horizon": int(ev.sum()), "n_pred_beyond_horizon_among_events": int((ev & ~has).sum()),
                            "mae_bins_pred_defined": float(np.abs(pk[ok] * b - (np.ceil(np.asarray(t)[ok] / b - 1e-12) * b)).mean()) if ok.any() else _nan(),
                            "note": "MAE only over observed events with a defined prediction; denominators reported; no imputation"}
    return rep


# ------------------------------------------------------------------ run-level bootstrap and Holm
def run_weights(run_key, B, seed, chunk=500):
    """Yield (b0, W[chunk,n_rows]) row-weight matrices: multinomial counts over RUNS, expanded to rows."""
    rk = np.asarray(run_key)
    runs, inv = np.unique(rk, return_inverse=True)
    R = len(runs)
    rng = np.random.default_rng(seed)
    for b0 in range(0, B, chunk):
        cb = min(chunk, B - b0)
        cnt = rng.multinomial(R, np.full(R, 1.0 / R), size=cb)      # [cb,R]
        yield b0, cnt[:, inv].astype(np.float64)


def bootstrap_stat(stat_fn, run_key, B=10000, seed=20261204):
    """stat_fn(row_weights)->float (NaN allowed). Returns the vector of B bootstrap values."""
    out = np.empty(B)
    for b0, W in run_weights(run_key, B, seed):
        for i in range(W.shape[0]):
            out[b0 + i] = stat_fn(W[i])
    return out


def bootstrap_paired(stat_a, stat_b, run_key, B=10000, seed=20261204):
    """Same run resamples for both systems. Returns dict with observed difference, percentile CI and a two-sided bootstrap p."""
    n = len(run_key)
    one = np.ones(n)
    obs = stat_a(one) - stat_b(one)
    d = np.empty(B)
    for b0, W in run_weights(run_key, B, seed):
        for i in range(W.shape[0]):
            d[b0 + i] = stat_a(W[i]) - stat_b(W[i])
    ok = ~np.isnan(d)
    dd = d[ok]
    if len(dd) == 0:
        return {"diff": float(obs), "ci95": [_nan(), _nan()], "p_two_sided": _nan(), "B_valid": 0}
    p = 2 * min((np.sum(dd <= 0) + 1) / (len(dd) + 1), (np.sum(dd >= 0) + 1) / (len(dd) + 1))
    return {"diff": float(obs), "ci95": [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))], "p_two_sided": float(min(1.0, p)),
            "B_valid": int(len(dd)), "B": B}


def holm(pvals):
    """Holm step-down adjusted p-values (NaN stays NaN and is excluded from m)."""
    p = np.asarray(pvals, dtype=np.float64)
    adj = np.full(len(p), np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    o = ok[np.argsort(p[ok])]
    m = len(o)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj
