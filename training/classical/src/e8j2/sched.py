"""B_SCHED baselines (order par.7). Lookup tables fitted on the training part of a fold only. ASCII.
OBS      : non-privileged. Inputs = elapsed time since the run reference (first FULL cutoff, causal) and time since the last observed
           telemetry burst (raw tcp_syn row-max above a TRAIN-quantile threshold, earlier-or-equal rows only). No configuration/plan/GT.
ORACLE   : privileged diagnostic. Inputs = configuration + elapsed since the ORACLE reference. Reference = explicit replay start
           if the release exposes it, otherwise the first row cutoff of the run (proxy, flagged). Never an operational model."""
import numpy as np

BURST_Q = 0.95


def since_last_burst(cutoff_ns, run_starts, flags):
    """Seconds since the last row (same run, row index <= i) whose burst flag is set; -1 if none yet. Rows contiguous per run, cutoffs increasing."""
    out = np.full(len(cutoff_ns), -1.0)
    for a, b in zip(run_starts[:-1], run_starts[1:]):
        last = None
        for i in range(a, b):
            if flags[i]:
                last = cutoff_ns[i]
            if last is not None:
                out[i] = (cutoff_ns[i] - last) / 1e9
    return out


def _edges(v, q):
    e = np.unique(np.quantile(v, np.linspace(0, 1, q + 1)[1:-1]))
    return e


class SchedTable:
    """Smoothed frequency table over (cell key). Falls back to the global training prior for unseen cells."""

    def __init__(self, n_classes, alpha=1.0, m=2.0):
        self.K, self.alpha, self.m = n_classes, alpha, m

    def fit(self, keys, y):
        self.prior = (np.bincount(y, minlength=self.K) + 1.0) / (len(y) + self.K)
        self.tab = {}
        for k, yy in zip(keys, y):
            self.tab.setdefault(k, np.zeros(self.K))[yy] += 1
        return self

    def proba(self, keys):
        out = np.empty((len(keys), self.K))
        for i, k in enumerate(keys):
            c = self.tab.get(k)
            if c is None:
                out[i] = self.prior
            else:
                out[i] = (c + self.alpha * self.m * self.prior) / (c.sum() + self.alpha * self.m)
        return out


class SchedOBS:
    def __init__(self, n_classes, q_elapsed=10, q_burst=4):
        self.K, self.qe, self.qb = n_classes, q_elapsed, q_burst

    def _keys(self, el, sb):
        ke = np.searchsorted(self.e_el, el, side="right")
        kb = np.where(sb < 0, -1, np.searchsorted(self.e_sb, sb, side="right"))
        return list(zip(ke.tolist(), kb.tolist()))

    def fit(self, elapsed_s, since_burst_s, y):
        self.e_el = _edges(elapsed_s, self.qe)
        pos = since_burst_s[since_burst_s >= 0]
        self.e_sb = _edges(pos, self.qb) if len(pos) else np.array([])
        self.t = SchedTable(self.K).fit(self._keys(elapsed_s, since_burst_s), y)
        return self

    def predict_proba(self, elapsed_s, since_burst_s):
        return self.t.proba(self._keys(elapsed_s, since_burst_s))


class SchedOracle:
    def __init__(self, n_classes, q_elapsed=20):
        self.K, self.qe = n_classes, q_elapsed

    def _keys(self, cfg, el):
        ke = np.searchsorted(self.e_el, el, side="right")
        return list(zip([str(c) for c in cfg], ke.tolist()))

    def fit(self, cfg, elapsed_s, y):
        self.e_el = _edges(elapsed_s, self.qe)
        self.t = SchedTable(self.K).fit(self._keys(cfg, elapsed_s), y)
        return self

    def predict_proba(self, cfg, elapsed_s):
        return self.t.proba(self._keys(cfg, elapsed_s))
