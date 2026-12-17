import re
# kernels copied verbatim from S6a (j4_s6a_vm.py) and J2 j2_val_stage.py; SEED/METHODS defined by the caller
def wauprc_orig(y, s, w):
    """J2 metrics.wauprc verbatim (NaN when a zero-weight row heads the ranking: 0/0)."""
    y = np.asarray(y).astype(bool); s = np.asarray(s, dtype=np.float64); w = np.asarray(w, dtype=np.float64)
    if w[y].sum() <= 0 or w[~y].sum() <= 0:
        return float("nan")
    o = np.argsort(-s, kind="mergesort"); ss, ys, ws = s[o], y[o], w[o]
    tp = np.cumsum(ws * ys); fp = np.cumsum(ws * (~ys))
    last = np.concatenate([ss[1:] != ss[:-1], [True]])
    tp, fp = tp[last], fp[last]
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = tp / (tp + fp)
    rec = tp / tp[-1]; rprev = np.concatenate([[0.0], rec[:-1]])
    return float(((rec - rprev) * prec).sum())


def wauprc_fixed(y, s, w):
    """Same estimator on rows with positive weight only (a zero-weight row is not part of the resample)."""
    m = np.asarray(w) > 0
    return wauprc_orig(np.asarray(y)[m], np.asarray(s)[m], np.asarray(w)[m])


def wmacro(y, pred, w, labels):
    f = []
    for c in labels:
        s = (w * (y == c)).sum()
        if s <= 0:
            continue
        tp = (w * ((y == c) & (pred == c))).sum(); pp = (w * (pred == c)).sum()
        pr = tp / pp if pp > 0 else 0.0; rc = tp / s
        f.append(2 * pr * rc / (pr + rc) if pr + rc > 0 else 0.0)
    return float(np.mean(f)) if f else float("nan")


def holm(p):
    p = np.asarray(p, dtype=np.float64); adj = np.full(len(p), np.nan)
    ok = np.flatnonzero(~np.isnan(p)); o = ok[np.argsort(p[ok])]; m = len(o); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def cstrat(c):
    m = re.search(r"C(\d)", str(c))
    return int(m.group(1)) if m else -1


# ------------------------------------------------------------------ weights
def run_weights_unstrat(rk, B, seed, chunk=500):
    """identical to e8j2.metrics.run_weights (conservation)."""
    runs, inv = np.unique(np.asarray(rk), return_inverse=True); R = len(runs); rng = np.random.default_rng(seed)
    for b0 in range(0, B, chunk):
        cb = min(chunk, B - b0)
        cnt = rng.multinomial(R, np.full(R, 1.0 / R), size=cb)
        yield b0, cnt[:, inv].astype(np.float64)


def run_weights_strat(rk, cf_, B, seed, chunk=500):
    """multinomial counts over runs INSIDE each configuration stratum (n_s draws among the n_s runs of the stratum), strata in sorted order."""
    rk = np.asarray(rk); runs, inv = np.unique(rk, return_inverse=True); R = len(runs)
    st_of_run = np.empty(R, dtype=np.int64)
    for i, r in enumerate(runs):
        s = {cstrat(c) for c in np.asarray(cf_)[rk == r]}
        assert len(s) == 1 and -1 not in s, "run with ambiguous/unparsed configuration: %s %s" % (r, s)
        st_of_run[i] = s.pop()
    strata = sorted(set(st_of_run.tolist())); pos = {s: np.flatnonzero(st_of_run == s) for s in strata}
    rng = np.random.default_rng(seed)
    for b0 in range(0, B, chunk):
        cb = min(chunk, B - b0); cnt = np.zeros((cb, R))
        for s in strata:
            n = len(pos[s]); cnt[:, pos[s]] = rng.multinomial(n, np.full(n, 1.0 / n), size=cb)
        yield b0, cnt[:, inv].astype(np.float64)


def design_of(rk, cf_):
    rk = np.asarray(rk); runs = np.unique(rk); d = {}
    for r in runs:
        d.setdefault(cstrat(np.asarray(cf_)[rk == r][0]), []).append(str(r))
    return {"C%d" % k: len(v) for k, v in sorted(d.items())}


def paired(va, vb, oa, ob):
    d = va - vb; dd = d[~np.isnan(d)]
    if not len(dd):
        return {"diff": float(oa - ob), "ci95": [None, None], "p_two_sided": float("nan"), "B_valid": 0}
    p = 2 * min((np.sum(dd <= 0) + 1) / (len(dd) + 1), (np.sum(dd >= 0) + 1) / (len(dd) + 1))
    return {"diff": float(oa - ob), "ci95": [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))], "p_two_sided": float(min(1.0, p)), "B_valid": int(len(dd)),
            "std_effect": float((oa - ob) / (dd.std() + 1e-12))}


def ci(v):
    v = v[~np.isnan(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [None, None]



def boot_event(args):
    """one (key, y, p, rk, cf): vectors for ORIG / UNSTRAT_FIXED / STRAT_FIXED. same seed => same resamples for every model of the same row order."""
    key, y, p, rk, cf_, B = args
    vo, vu, vs = np.empty(B), np.empty(B), np.empty(B)
    for b0, W in run_weights_unstrat(rk, B, SEED):
        for i in range(W.shape[0]):
            vo[b0 + i] = wauprc_orig(y, p, W[i]); vu[b0 + i] = wauprc_fixed(y, p, W[i])
    for b0, W in run_weights_strat(rk, cf_, B, SEED):
        for i in range(W.shape[0]):
            vs[b0 + i] = wauprc_fixed(y, p, W[i])
    one = np.ones(len(y))
    return key, {"ORIG": vo, "UNSTRAT_FIXED": vu, "STRAT_FIXED": vs}, {"ORIG": wauprc_orig(y, p, one), "UNSTRAT_FIXED": wauprc_fixed(y, p, one), "STRAT_FIXED": wauprc_fixed(y, p, one)}


def boot_macro(args):
    key, y, pred, labels, rk, cf_, B = args
    vu, vs = np.empty(B), np.empty(B)
    for b0, W in run_weights_unstrat(rk, B, SEED):
        for i in range(W.shape[0]):
            vu[b0 + i] = wmacro(y, pred, W[i], labels)
    for b0, W in run_weights_strat(rk, cf_, B, SEED):
        for i in range(W.shape[0]):
            vs[b0 + i] = wmacro(y, pred, W[i], labels)
    o = wmacro(y, pred, np.ones(len(y)), labels)
    return key, {"ORIG": vu, "UNSTRAT_FIXED": vu, "STRAT_FIXED": vs}, {"ORIG": o, "UNSTRAT_FIXED": o, "STRAT_FIXED": o}



def cluster_ids(rk, start, tol_ns):
    """event identity per row: starts of the same run closer than tol_ns are the same event. returns id array (-1 where start undefined)."""
    ids = np.full(len(start), -1, dtype=np.int64); nxt = 0
    for r in np.unique(rk):
        ix = np.flatnonzero((rk == r) & (start >= 0))
        if not len(ix):
            continue
        o = ix[np.argsort(start[ix], kind="stable")]; cur = start[o[0]]; ids[o[0]] = nxt
        for i in o[1:]:
            if start[i] - cur > tol_ns:
                nxt += 1
            cur = start[i]; ids[i] = nxt
        nxt += 1
    return ids


def alarm_eval_v2(p, y, rk, cut, start, thr, Hs, tol_ns=0):
    """event-centric: events = distinct clustered start identities reachable (0 < start-cut <= H) from any eligible row; alarm = first row above thr after refractory H (per run);
    an alarm is CONFIRMED iff its own row label is 1 and its start is defined; matched event = identity of that start; lead = start-cut; first valid alarm per event keeps the largest lead."""
    eid = cluster_ids(rk, start, tol_ns); H = Hs * 1e9
    reach = (start >= 0) & ((start - cut) > 0) & ((start - cut) <= H)
    events = set(eid[reach].tolist()); n_al = n_conf = 0; leads = {}
    for r in np.unique(rk):
        ix = np.flatnonzero(rk == r); ix = ix[np.argsort(cut[ix], kind="stable")]; last = -1e30
        for i in ix:
            if p[i] >= thr and cut[i] >= last + H:
                last = cut[i]; n_al += 1
                if y[i] == 1 and start[i] >= 0 and reach[i]:
                    n_conf += 1; l = (start[i] - cut[i]) / 1e9; k = int(eid[i])
                    if k not in leads or l > leads[k]:
                        leads[k] = l
    ant = [k for k in leads if k in events]; L = np.array([leads[k] for k in ant])
    return {"n_alarms": int(n_al), "n_confirmed": int(n_conf), "n_unconfirmed": int(n_al - n_conf), "n_events": len(events), "n_anticipated": len(ant),
            "coverage": float(len(ant) / len(events)) if events else float("nan"), "lead_mean_s": float(L.mean()) if len(L) else float("nan"), "lead_median_s": float(np.median(L)) if len(L) else float("nan")}



def alarm_eval_j3(p, y, rk, cut, start, thr, Hs):
    """verbatim copy of J3 alarm_eval (exact-int event identity) for comparison."""
    n_al = n_conf = 0; leads = {}; events = set(); conf_def = 0
    for r in np.unique(rk):
        ix = np.flatnonzero(rk == r); ix = ix[np.argsort(cut[ix], kind="stable")]; last = -1e30
        for i in ix:
            if start[i] >= 0 and (start[i] - cut[i]) / 1e9 <= Hs:
                events.add((r, int(start[i])))
            if p[i] >= thr and cut[i] >= last + Hs * 1e9:
                last = cut[i]; n_al += 1
                if y[i] == 1:
                    n_conf += 1
                    if start[i] >= 0:
                        conf_def += 1; k = (r, int(start[i])); l = (start[i] - cut[i]) / 1e9
                        if k not in leads or l > leads[k]:
                            leads[k] = l
    ant = [k for k in leads if k in events]; L = np.array([leads[k] for k in ant])
    return {"n_alarms": int(n_al), "n_confirmed": int(n_conf), "n_unconfirmed": int(n_al - n_conf), "n_events": len(events), "n_anticipated": len(ant),
            "coverage": float(len(ant) / len(events)) if events else float("nan"), "lead_mean_s": float(L.mean()) if len(L) else float("nan"), "lead_median_s": float(np.median(L)) if len(L) else float("nan")}


def fixtures():
    res = {}; S = 10 ** 9
    def run(name, cond, detail):
        res[name] = {"pass": bool(cond), "detail": detail}
    rk = np.array(["r"] * 6)
    # F1 two close events 2 s apart (starts at 10s and 12s), cutoffs 6,7,8 -> both reachable with H=5
    cut = np.array([6, 7, 8, 9, 11, 30]) * S; start = np.array([10, 10, 12, 12, 12, -1]) * S; y = np.array([1, 1, 1, 1, 1, 0]); p = np.array([.9, .9, .9, .9, .9, .1])
    r = alarm_eval_v2(p, y, rk, cut, start, .5, 5.0, 0)
    run("F1_close_events", r["n_events"] == 2 and r["n_alarms"] == 2, r)       # alarm at 6 (event 10), refractory to 11, alarm at 11 (event 12)
    # F2 duplicated window (same cutoff twice) counts one alarm
    cut = np.array([6, 6, 20]) * S; start = np.array([10, 10, -1]) * S; y = np.array([1, 1, 0]); p = np.array([.9, .9, .1]); rk3 = np.array(["r"] * 3)
    r = alarm_eval_v2(p, y, rk3, cut, start, .5, 5.0, 0)
    run("F2_duplicate_windows", r["n_alarms"] == 1 and r["n_events"] == 1 and r["n_anticipated"] == 1 and abs(r["lead_mean_s"] - 4.0) < 1e-9, r)
    # F3 1 ns jitter splits an event under exact identity, merged by clustering
    cut = np.array([6, 7]) * S; start = np.array([10 * S, 10 * S + 1]); y = np.array([1, 1]); p = np.array([.1, .1]); rk2 = np.array(["r", "r"])
    ex = alarm_eval_j3(p, y, rk2, cut, start, .5, 5.0); cl = alarm_eval_v2(p, y, rk2, cut, start, .5, 5.0, 10 ** 6)
    run("F3_ns_jitter_identity", ex["n_events"] == 2 and cl["n_events"] == 1, {"exact": ex["n_events"], "clustered_1ms": cl["n_events"]})
    # F4 refractory: second alarm inside H suppressed; unconfirmed alarm counted separately
    cut = np.array([0, 1, 2, 50]) * S; start = np.array([3 * S, 3 * S, 3 * S, -1]); y = np.array([1, 1, 1, 0]); p = np.array([.9, .9, .9, .9]); rk4 = np.array(["r"] * 4)
    r = alarm_eval_v2(p, y, rk4, cut, start, .5, 5.0, 0)
    run("F4_refractory_unconfirmed", r["n_alarms"] == 2 and r["n_confirmed"] == 1 and r["n_unconfirmed"] == 1, r)
    # F5 first valid alarm keeps the largest lead for an event
    cut = np.array([5, 8]) * S; start = np.array([10 * S, 10 * S]); y = np.array([1, 1]); p = np.array([.9, .9]); rk2 = np.array(["r", "r"])
    r = alarm_eval_v2(p, y, rk2, cut, start, .5, 5.0, 0)
    run("F5_first_alarm_largest_lead", r["n_anticipated"] == 1 and abs(r["lead_mean_s"] - 5.0) < 1e-9 and r["n_alarms"] == 1, r)
    # F6 events of two runs with the same start stay distinct
    cut = np.array([5, 5]) * S; start = np.array([10 * S, 10 * S]); y = np.array([1, 1]); p = np.array([.9, .9]); rk2 = np.array(["a", "b"])
    r = alarm_eval_v2(p, y, rk2, cut, start, .5, 5.0, 0)
    run("F6_same_start_different_runs", r["n_events"] == 2 and r["n_anticipated"] == 2, r)
    return res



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


