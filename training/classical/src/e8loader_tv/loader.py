"""ETAPA8 J1 data loader (numpy, vectorized, fail-closed). ASCII.

Public objects:
  Release(root, allowlist_path, allowlist_sha, params_sha, log_path, allowed_splits=("training",))
  Window(release, split, wid)         -> loads raw tensors through the guard, verifies shape/dtype/alignment
  Window.rows(task, regime, need_twin) -> RowSet
  Window.model_batch(rowset, profile, ...) -> ModelBatch   (ONLY model inputs: Z arrays)
  Window.eval_meta(rowset)               -> EvalMeta        (labels, masks, run_key, configuration; NEVER model input)
Nothing here relaxes the FROZEN rules: no refit, no log1p on DT-N/global, PARTIAL rows refused.
"""
import io
import json
import os
from dataclasses import dataclass

import numpy as np

from .guard import AccessGuard, AccessDenied
from .integrity import IntegrityError, parse_sha_manifest, sha_bytes
from .transform import FrozenTransform, FrozenViolation, Raw, Z

PARAMS_REL = "frozen/PAPER1_ETAPA75_FROZEN_TRANSFORM_PARAMS_v1.json"
REGIMES = ["R0", "R1_d0.001", "R1_d0.1", "R1_d0.5", "R1_d1.0", "R1_d2.0"]
WINDOWS = {"W_E": {"T": 5}, "W_A": {"T": 10}}
A_N, DTN_N, F_N = 2, 14, 25

# documented profile table (v02 par.4, V-COD): verified against the FROZEN params at load time
EXPECTED_PROFILES = {
    "F1": list(range(25)),
    "F2": [0, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
    "F1_minus_A_IP": list(range(23)),
    "F1_minus_A_PORT": list(range(18)) + [23, 24],
    "F1_minus_A_SIZE": [0] + list(range(6, 25)),
    "F1_minus_A_BENIGN_HTTP": [0, 1, 2, 3] + list(range(6, 19)) + [21, 23, 24],
}
EXPECTED_VIEWS = {"DTN_F1_asset_view": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13],
                  "DTN_F2_slot_view": [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13]}
F2_FORBIDDEN_NAMES = {"byte_count", "wire_len_mean", "wire_len_max", "payload_len_sum", "payload_pkt_frac",
                      "svc_22", "svc_80", "svc_443", "svc_other_low", "svc_other_high", "asset_pkts_A0", "asset_pkts_A1"}

# task -> (label file, mask file, eligibility file, per_regime)
TASKS = {
    "event": ("y_event", "m_event", "elig_primary_event", False),
    "stage_first": ("y_stage_first", "m_stage_first", "elig_primary_stage_first", False),
    "stage_multi": ("y_stage_multi", "m_stage_multi", "elig_primary_stage_multi", False),
    "target_abs": ("y_target_abs", "m_target_abs", "elig_primary_target_abs", False),
    "target_role": ("y_target_role", "m_target_role", "elig_primary_target_role", False),
    "target_slot": ("y_target_slot", "m_target_slot", "elig_primary_target_slot", True),
    "tte": ("y_tte_s", "m_tte", "elig_primary_tte", False),
}


class LoaderError(Exception):
    pass


def _req(cond, msg):
    if not cond:  # explicit raise: survives python -O
        raise LoaderError(msg)


class Release:
    """Training-only working copy + pinned allowlist. All reads go through the guard."""

    def __init__(self, root, allowlist_path, allowlist_sha, params_sha, log_path, allowed_splits=("training",)):
        with open(allowlist_path, "rb") as f:
            raw = f.read()
        if sha_bytes(raw) != allowlist_sha:
            raise IntegrityError("allowlist sha mismatch")
        al = parse_sha_manifest(raw.decode("ascii"), "ALLOWLIST")
        self.guard = AccessGuard(root, al, allowed_splits, log_path)
        self.params_sha = params_sha
        self._ft = {}

    def frozen(self, wid):
        if wid not in self._ft:
            b = self.guard.read_bytes(PARAMS_REL, "params")
            self._ft[wid] = FrozenTransform(b, self.params_sha, wid)
            ft = self._ft[wid]
            _req(ft.profiles == EXPECTED_PROFILES, "FROZEN profiles differ from documented table")
            _req(ft.views == EXPECTED_VIEWS, "FROZEN DT-N views differ from documented table")
            _req(ft.regimes == REGIMES, "FROZEN regimes differ")
            f2n = {ft.fcols[i] for i in ft.profiles["F2"]}
            _req(not (f2n & F2_FORBIDDEN_NAMES), "F2 contains forbidden proxy columns")
        return self._ft[wid]

    def npy(self, rel, purpose):
        b = self.guard.read_bytes(rel, purpose)
        return np.load(io.BytesIO(b), allow_pickle=False)

    def jsonf(self, rel, purpose):
        return json.loads(self.guard.read_bytes(rel, purpose).decode("utf-8"))


@dataclass(frozen=True)
class RowSet:
    split: str
    wid: str
    task: str
    regime: str
    ri: int
    idx: np.ndarray
    need_twin: bool
    n_dropped_twin_invalid: int


@dataclass(frozen=True)
class ModelBatch:
    """Only model inputs. No labels, no run_key, no configuration, no cutoff, no masks."""
    x_seq: np.ndarray            # [n,T,Fp] float32 (FROZEN z)
    twin_nodes: object           # [n,A,Dv] float32 or None
    twin_global: object          # [n,2] float32 or None
    profile: str
    regime: str
    twin_view: object


@dataclass(frozen=True)
class EvalMeta:
    y: np.ndarray
    mask: np.ndarray
    run_key: np.ndarray
    configuration: np.ndarray
    cutoff_ns: np.ndarray
    e_tte: object
    tte_s: object


class Window:
    def __init__(self, rel, split, wid):
        _req(wid in WINDOWS, "unknown window %s" % wid)
        rel.guard.check_split(split)  # refuses BEFORE any file is opened
        self.rel, self.split, self.wid = rel, split, wid
        self.T = WINDOWS[wid]["T"]
        self.ft = rel.frozen(wid)
        b = "splits/%s/windows/%s/" % (split, wid)
        self.b = b
        self.xs = rel.jsonf(b + "X/schema.json", "meta")
        self.ft.check_schema(self.xs)
        self.regimes = self.xs["regimes"]
        # examples first: defines N
        txt = rel.guard.read_bytes(b + "control/examples.jsonl", "meta").decode("utf-8")
        self.ex = [json.loads(x) for x in txt.split("\n") if x != ""]
        self.N = len(self.ex)
        _req(self.N > 0, "empty window")
        for i, e in enumerate(self.ex):
            _req(e.get("row") == i, "examples row index not aligned at %d" % i)
        R = len(REGIMES)
        self.X = rel.npy(b + "X/features.npy", "model_input")
        self.DTA = rel.npy(b + "X/twin_dtn_asset.npy", "model_input")
        self.DTS = rel.npy(b + "X/twin_dtn_slot.npy", "model_input")
        self.TG = rel.npy(b + "X/twin_global.npy", "model_input")
        self._shape("features", self.X, (self.N, R, self.T, F_N), np.float32)
        self._shape("twin_dtn_asset", self.DTA, (self.N, R, A_N, DTN_N), np.float32)
        self._shape("twin_dtn_slot", self.DTS, (self.N, R, A_N, DTN_N), np.float32)
        self._shape("twin_global", self.TG, (self.N, R, 2), np.float32)
        c = b + "control/"
        self.primary = rel.npy(c + "primary.npy", "meta")
        self.obs_class = rel.npy(c + "obs_class.npy", "meta")
        self.bin_mask = rel.npy(c + "bin_observed_mask.npy", "meta")
        self.twin_valid = rel.npy(c + "twin_valid.npy", "meta")
        self.slot_map = rel.npy(c + "twin_slot_map.npy", "meta")
        self._shape("primary", self.primary, (self.N,), np.int8)
        self._shape("obs_class", self.obs_class, (self.N,), np.int8)
        self._shape("bin_observed_mask", self.bin_mask, (self.N, self.T), np.int8)
        self._shape("twin_valid", self.twin_valid, (self.N,), np.int8)
        self._shape("twin_slot_map", self.slot_map, (self.N, R, A_N), np.int8)
        for nm, a in (("primary", self.primary), ("twin_valid", self.twin_valid)):
            _req(set(np.unique(a).tolist()) <= {0, 1}, "%s not binary" % nm)
        _req(set(np.unique(self.obs_class).tolist()) <= {1, 2}, "obs_class values")
        self.run_key = np.array([e["run_key"] for e in self.ex])
        self.configuration = np.array([e["configuration"] for e in self.ex])
        self.cutoff_ns = np.array([e["cutoff_ns"] for e in self.ex], dtype=np.int64)
        self._check_order()
        self._check_twin_valid()
        self._y = {}

    # ---- verification helpers ------------------------------------------------
    def _shape(self, name, a, shape, dtype):
        _req(a.dtype == np.dtype(dtype), "%s dtype %s != %s" % (name, a.dtype, np.dtype(dtype)))
        _req(a.shape == tuple(shape), "%s shape %s != %s" % (name, a.shape, tuple(shape)))

    def _check_order(self):
        """Runs contiguous, cutoffs strictly increasing inside a run (needed for grouping and any causal history use)."""
        rk = self.run_key
        change = np.flatnonzero(rk[1:] != rk[:-1]) + 1
        starts = np.concatenate([[0], change])
        seen = rk[starts]
        _req(len(set(seen.tolist())) == len(seen), "run_key blocks interleaved")
        d = np.diff(self.cutoff_ns)
        same = rk[1:] == rk[:-1]
        _req((d[same] > 0).all(), "cutoffs not strictly increasing within a run")

    def _check_twin_valid(self):
        """twin_valid==1 must imply finite twin tensors in every regime; twin_valid==0 must be NaN (v02 par.3.1)."""
        v = self.twin_valid.astype(bool)
        self.twin_invalid_nonnan = {}
        for nm, a in (("twin_dtn_asset", self.DTA), ("twin_dtn_slot", self.DTS), ("twin_global", self.TG)):
            fin = np.isfinite(a.reshape(self.N, -1)).all(axis=1)
            _req(bool(fin[v].all()), "%s has non-finite values on twin_valid rows" % nm)
            self.twin_invalid_nonnan[nm] = int(fin[~v].sum())  # informational (v02: NaN when twin_valid==0); not unsafe, rows are filtered
        _req(bool((self.slot_map[v] >= 0).all()), "slot_map invalid on twin_valid rows")

    def y(self, task):
        if task not in TASKS:
            raise LoaderError("unknown task %s" % task)
        if task in self._y:
            return self._y[task]
        yf, mf, ef, per_reg = TASKS[task]
        d = self.b + "Y/"
        R = len(REGIMES)
        y = self.rel.npy(d + yf + ".npy", "label")
        m = self.rel.npy(d + mf + ".npy", "label")
        e = self.rel.npy(d + ef + ".npy", "label")
        if task == "target_slot":
            for nm, a in (("y", y), ("m", m), ("e", e)):
                self._shape("target_slot." + nm, a, (self.N, R), np.int8)
            exp = (self.primary[:, None] == 1) & (m == 1)
        elif task == "stage_multi":
            self._shape("y_stage_multi", y, (self.N, 5), np.int8)
            self._shape("m_stage_multi", m, (self.N,), np.int8)
            self._shape("elig_stage_multi", e, (self.N,), np.int8)
            exp = (self.primary == 1) & (m == 1)
        elif task == "tte":
            self._shape("y_tte_s", y, (self.N,), np.float32)
            self._shape("m_tte", m, (self.N,), np.int8)
            self._shape("elig_tte", e, (self.N,), np.int8)
            exp = (self.primary == 1) & (m == 1)
        else:
            self._shape(yf, y, (self.N,), np.int8)
            self._shape(mf, m, (self.N,), np.int8)
            self._shape(ef, e, (self.N,), np.int8)
            exp = (self.primary == 1) & (m == 1)
        _req(set(np.unique(m).tolist()) <= {0, 1}, "%s not binary" % mf)
        _req(np.array_equal(e.astype(bool), exp), "eligibility %s != primary & mask (alignment failure)" % ef)
        if task not in ("tte", "stage_multi"):
            _req(bool((y[m == 0] == -1).all()), "masked labels of %s are not -1" % yf)
        out = {"y": y, "m": m, "e": e}
        if task == "tte":
            out["e_tte"] = self.rel.npy(d + "e_tte.npy", "label")
            self._shape("e_tte", out["e_tte"], (self.N,), np.int8)
        self._y[task] = out
        return out

    # ---- selection -----------------------------------------------------------
    def rows(self, task, regime, need_twin=False):
        _req(regime in self.regimes, "unknown regime %s" % regime)
        ri = self.regimes.index(regime)
        d = self.y(task)
        e = d["e"][:, ri] if TASKS[task][3] else d["e"]
        ok = e.astype(bool) & (self.primary == 1) & (self.obs_class == 2) & (self.bin_mask == 1).all(axis=1)
        dropped = 0
        if need_twin:
            dropped = int((ok & (self.twin_valid == 0)).sum())
            ok = ok & (self.twin_valid == 1)
        return RowSet(self.split, self.wid, task, regime, ri, np.flatnonzero(ok), need_twin, dropped)

    # ---- model inputs ----------------------------------------------------------
    def model_batch(self, rs, profile, with_twin=False, twin_drop=(), idx=None):
        _req(rs.split == self.split and rs.wid == self.wid, "RowSet belongs to another window")
        _req(profile in self.ft.profiles, "unknown profile %s" % profile)
        ix = rs.idx if idx is None else np.asarray(idx)
        if idx is not None:
            _req(bool(np.isin(ix, rs.idx).all()), "idx outside RowSet")
        if with_twin:
            _req(rs.need_twin, "RowSet built without twin_valid filter")
        raw = Raw(np.ascontiguousarray(self.X[ix, rs.ri]))
        z = self.ft.features(raw, rs.regime)
        zs = self.ft.select_profile(z, profile)
        tw = tg = view = None
        if with_twin:
            view = "DTN_F2_slot_view" if profile == "F2" else "DTN_F1_asset_view"
            src = self.DTS if view == "DTN_F2_slot_view" else self.DTA
            zt = self.ft.dtn(Raw(np.ascontiguousarray(src[ix, rs.ri])), view)
            tw = zt.a
            if twin_drop:
                names = [self.ft.dcols[i] for i in self.ft.views[view]]
                for nme in twin_drop:
                    _req(nme in names, "twin_drop column %s not in view" % nme)
                if view == "DTN_F2_slot_view":
                    _req("svc_static_count" not in twin_drop, "svc_static_count is not in the F2 view")
                keep = [k for k, nme in enumerate(names) if nme not in twin_drop]
                tw = tw[..., keep]
            tg = self.ft.global_(Raw(np.ascontiguousarray(self.TG[ix, rs.ri]))).a
        return ModelBatch(zs.a, tw, tg, profile, rs.regime, view)

    # ---- evaluation metadata (privileged: never passed to models) ------------
    def eval_meta(self, rs, idx=None):
        ix = rs.idx if idx is None else np.asarray(idx)
        d = self.y(rs.task)
        per = TASKS[rs.task][3]
        y = d["y"][ix, rs.ri] if per else d["y"][ix]
        m = d["m"][ix, rs.ri] if per else d["m"][ix]
        return EvalMeta(y, m, self.run_key[ix], self.configuration[ix], self.cutoff_ns[ix],
                        d["e_tte"][ix] if rs.task == "tte" else None,
                        d["y"][ix] if rs.task == "tte" else None)
