"""Per-cell datasets for classical baselines: ONLY the loader's FROZEN-z model inputs go to learned models; privileged metadata is kept separate. ASCII.
Common-row policy: every model of a (task, window, regime) is evaluated on RowSet(task, regime, need_twin=True), i.e. the rows where a Twin
model could also be evaluated; dropped counts are reported (par.8: common rows)."""
import numpy as np
from .tasks import to_index, VOCAB


class CellData:
    pass


def load_cell(win, task, regime, profile):
    """win: e8loader Window (training). Returns CellData."""
    rs = win.rows(task, regime, need_twin=True)
    mb = win.model_batch(rs, profile)
    em = win.eval_meta(rs)
    d = CellData()
    d.window, d.regime, d.profile, d.task = win.wid, regime, profile, task
    d.rowset_idx = rs.idx
    d.n_dropped_twin_invalid = rs.n_dropped_twin_invalid
    d.x_seq = mb.x_seq.astype(np.float32)                       # [n,T,Fp] FROZEN z
    d.X_flat = d.x_seq.reshape(len(d.x_seq), -1)
    if task == "tte":
        d.y = None
        d.t, d.e = em.tte_s.astype(np.float64), em.e_tte.astype(np.int64)
    else:
        d.y = to_index(task, em.y)
    d.run_key, d.configuration, d.cutoff_ns = em.run_key, em.configuration, em.cutoff_ns
    d.T, d.Fp = d.x_seq.shape[1], d.x_seq.shape[2]
    return d


def window_context(win, regime):
    """Per-row causal timing context over ALL rows of the window (not only eligible rows). Returns dict of arrays [N]:
    first_full_cutoff_ns (run reference, OBS), first_row_cutoff_ns (run reference, ORACLE proxy), syn_max (raw per-row max over bins of tcp_syn)."""
    N = win.N
    rk = win.run_key
    full = (win.obs_class == 2) & (win.bin_mask == 1).all(axis=1)
    first_full = np.full(N, -1, dtype=np.int64)
    first_row = np.zeros(N, dtype=np.int64)
    starts = np.concatenate([[0], np.flatnonzero(rk[1:] != rk[:-1]) + 1, [N]])
    for a, b in zip(starts[:-1], starts[1:]):
        first_row[a:b] = win.cutoff_ns[a]
        fi = np.flatnonzero(full[a:b])
        if len(fi):
            first_full[a:b] = win.cutoff_ns[a + fi[0]]
    ri = win.regimes.index(regime)
    names = list(win.ft.fcols)
    col = names.index("tcp_syn") if names else 6
    syn = np.nanmax(np.where(full[:, None], win.X[:, ri, :, col], np.nan), axis=1)
    syn = np.where(np.isnan(syn), -np.inf, syn)
    return {"first_full_cutoff_ns": first_full, "first_row_cutoff_ns": first_row, "syn_max": syn.astype(np.float64), "full": full, "starts": starts}
