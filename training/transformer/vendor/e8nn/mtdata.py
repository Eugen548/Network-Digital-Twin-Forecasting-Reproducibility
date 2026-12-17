"""Multi-task data for the neural J3 models (IMPL-003 par.5). ASCII.
One network per (window, regime, profile, family) is trained on the UNION of the J2 per-task common row sets; each head is masked to the rows of ITS task's J2 RowSet
(rows(task, regime, need_twin=True)), so every task is trained and evaluated on exactly the same rows as the J2 baselines. Inputs: ONLY the loader's frozen-z
sequential model batch of the profile (no static, DT-N, DT-Z, twin global, HIST_SUM, vprod, GT, configuration, capture origin, run_key, absolute time)."""
import numpy as np

HEAD_TASKS = {"F1": ("event", "stage_first", "target_abs"), "F2": ("event", "stage_first", "target_slot")}
FORBIDDEN_INPUTS = ("static", "DT-N", "DT-Z", "twin_global", "HIST_SUM", "vprod", "GT", "configuration", "capture_origin", "run_key", "absolute_time")


class MT:
    pass


def build(cells, K, profile):
    """cells: dict task -> CellData-like (rowset_idx, x_seq [n,T,F], y (or t,e for tte), run_key, configuration). Returns MT over the union of rows (sorted by window row index)."""
    tasks = list(HEAD_TASKS[profile]) + ["tte"]
    for t in tasks:
        if t not in cells:
            raise ValueError("missing cell for task %s" % t)
    union = np.unique(np.concatenate([cells[t].rowset_idx for t in tasks]))
    pos = {int(r): i for i, r in enumerate(union)}
    n = len(union)
    c0 = cells[tasks[0]]
    T, F = c0.x_seq.shape[1], c0.x_seq.shape[2]
    m = MT()
    m.profile, m.K, m.tasks = profile, K, tasks
    m.row_idx = union
    m.x = np.zeros((n, T, F), dtype=np.float32)
    m.run_key = np.empty(n, dtype=object)
    m.configuration = np.empty(n, dtype=object)
    m.mask = {t: np.zeros(n, dtype=bool) for t in tasks}
    m.y = {t: np.full(n, -1, dtype=np.int64) for t in tasks if t != "tte"}
    m.tte_t, m.tte_e = np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.int64)
    seen = np.zeros(n, dtype=bool)
    for t in tasks:
        c = cells[t]
        ix = np.array([pos[int(r)] for r in c.rowset_idx], dtype=np.int64)
        new = ~seen[ix]
        m.x[ix[new]] = c.x_seq[new]
        if seen[ix].any() and not np.array_equal(m.x[ix[~new]], c.x_seq[~new]):
            raise ValueError("inconsistent inputs for the same row across tasks (profile %s)" % profile)
        m.run_key[ix], m.configuration[ix] = c.run_key, c.configuration
        seen[ix] = True
        m.mask[t][ix] = True
        if t == "tte":
            m.tte_t[ix], m.tte_e[ix] = c.t, c.e
        else:
            m.y[t][ix] = c.y
    m.task_pos = {t: np.flatnonzero(m.mask[t]) for t in tasks}
    return m


def inner_split(run_keys, frac, seed):
    """Deterministic grouped split of rows into (fit, early_stop) by run: used inside CV folds only (early stopping needs held-out rows that are not the fold's evaluation rows)."""
    import hashlib
    runs = sorted(set(run_keys.tolist()))
    h = {r: int(hashlib.sha256(("%d|%s" % (seed, r)).encode()).hexdigest()[:8], 16) for r in runs}
    order = sorted(runs, key=lambda r: h[r])
    k = max(1, int(round(len(order) * frac)))
    es = set(order[:k])
    es_mask = np.array([r in es for r in run_keys])
    return ~es_mask, es_mask
