"""Stacked (training + validation) window for the J2 validation stage. ASCII.
Concatenates two loader Windows of the SAME window id along the row axis; every loader method (rows, model_batch, eval_meta) keeps working
unchanged; `split_arr` says which rows are training/validation. Fitting uses training rows only; validation rows are evaluated, never fitted."""
import json
import numpy as np
from e8loader_tv.loader import Window, _req


class StackedWindow(Window):
    def __init__(self, wt, wv):
        _req(wt.wid == wv.wid and wt.split == "training" and wv.split == "validation", "stack needs (training, validation) of one window")
        _req(wt.regimes == wv.regimes and wt.xs["features_F1"] == wv.xs["features_F1"], "schema differs between splits")
        self.rel, self.split, self.wid, self.T, self.ft, self.b = wt.rel, "stacked", wt.wid, wt.T, wt.ft, None
        self.xs, self.regimes = wt.xs, wt.regimes
        cat = lambda a, b: np.concatenate([a, b], 0)
        for nm in ("X", "DTA", "DTS", "TG", "primary", "obs_class", "bin_mask", "twin_valid", "slot_map", "run_key", "configuration", "cutoff_ns"):
            setattr(self, nm, cat(getattr(wt, nm), getattr(wv, nm)))
        self.ex = list(wt.ex) + [dict(e, row=e["row"] + wt.N) for e in wv.ex]
        self.N = wt.N + wv.N
        self.split_arr = np.array(["training"] * wt.N + ["validation"] * wv.N)
        _req(not (set(wt.run_key.tolist()) & set(wv.run_key.tolist())), "runs shared between training and validation")
        self._wt, self._wv, self._y = wt, wv, {}
        self.twin_invalid_nonnan = {}

    def y(self, task):
        if task not in self._y:
            a, b = self._wt.y(task), self._wv.y(task)
            self._y[task] = {k: np.concatenate([a[k], b[k]], 0) for k in a}
        return self._y[task]


def load_t0(win, rel):
    """T0 = replay_start_ns per row from control/twin_provenance.jsonl (regime R0; rows with twin_valid only), -1 elsewhere. Read through the guard (purpose meta)."""
    out = np.full(win.N, -1, dtype=np.int64)
    off = 0
    for part in (win._wt, win._wv):
        try:
            txt = rel.guard.read_bytes(part.b + "control/twin_provenance.jsonl", "meta").decode("utf-8")
        except Exception as ex:   # only when the file is not part of the copy (synthetic fixture); the job then reports the PROXY reference explicitly
            if "not_in_allowlist" in str(ex):
                return out
            raise
        for ln in txt.split("\n"):
            if ln:
                t = json.loads(ln)
                if t["regime"] == "R0":
                    out[off + t["row"]] = t["replay_start_ns"]
        off += part.N
    return out
