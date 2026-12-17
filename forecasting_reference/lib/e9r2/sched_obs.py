"""B_SCHED_OBS runtime: deterministic state/rule reference (no checkpoint). Reconstructs the E8 SchedOBS lookup from the persisted state JSON; no fit.
Inputs (causal, per run): elapsed since the first FULL cutoff; seconds since the last burst row (raw tcp_syn row-max over the 5 bins >= burst_threshold, FULL rows only)."""
import json, bisect
SYN_COL = 6      # F1_COLUMNS index of tcp_syn

class SchedObsRuntime:
    def __init__(self, state_path_or_dict):
        s = json.load(open(state_path_or_dict)) if isinstance(state_path_or_dict, str) else state_path_or_dict
        if not (s["model"] == "B_SCHED_OBS" and s["class"] == "SchedObsModel"):
            raise ValueError("not a B_SCHED_OBS state")
        self.K, self.alpha, self.m = s["K"], s["alpha"], s["m"]
        self.prior = list(s["prior"]); self.thr = float(s["burst_threshold"])
        self.e_el, self.e_sb = list(s["e_el"]), list(s["e_sb"])
        self.tab = {(int(a), int(b)): list(c) for a, b, c in s["tab"]}
        self.first_full = None; self.last_burst = None

    @staticmethod
    def _right(edges, v):
        return bisect.bisect_right(edges, v)

    def update(self, cutoff_ns, feats, is_full):
        """call once per cutoff in order. Returns class probabilities (list K) for a FULL row, else None (not a principal row)."""
        if not is_full:
            return None
        syn_max = max(r[SYN_COL] for r in feats)
        if self.first_full is None:
            self.first_full = cutoff_ns
        if syn_max >= self.thr:
            self.last_burst = cutoff_ns
        el = (cutoff_ns - self.first_full) / 1e9
        sb = -1.0 if self.last_burst is None else (cutoff_ns - self.last_burst) / 1e9
        ke = self._right(self.e_el, el)
        kb = -1 if sb < 0 else self._right(self.e_sb, sb)
        c = self.tab.get((ke, kb))
        if c is None:
            return list(self.prior)
        tot = sum(c) + self.alpha * self.m
        return [(c[i] + self.alpha * self.m * self.prior[i]) / tot for i in range(self.K)]
