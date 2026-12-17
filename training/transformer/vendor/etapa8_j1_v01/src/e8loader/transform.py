"""FROZEN transform application (vectorized, numpy). ASCII. ETAPA8 J1.

Formulas (FROZEN D75-F04 + ADD-001 par.4):
  features : z = (log1p(max(0,x)) - log1p_mean) / log1p_std     (policy: R0 -> R0 params, every R1_* -> R1_d0.1 params)
  DT-N     : z = (x - mean) / std                               (no log1p; R1_d0.1 params for every regime incl. R0)
  global   : z = (x - mean) / std                               (no log1p; R1_d0.1 params for every regime incl. R0; ADD-001 par.4)
std == 0 -> 1.0 (as the FROZEN reference). No clipping. No refit: parameters are only READ.
Raw and transformed arrays are different types, so a transform cannot be applied twice.
"""
import json
import math

import numpy as np

from .integrity import IntegrityError


class FrozenViolation(Exception):
    pass


class Raw:
    __slots__ = ("a",)

    def __init__(self, a):
        self.a = a


class Z:
    """Output of a FROZEN transform. Cannot be fed to a transform again."""
    __slots__ = ("a", "tag")

    def __init__(self, a, tag):
        self.a = a
        self.tag = tag


def _f(v, what):
    x = float(v)  # JSON numeric values are strings
    if not math.isfinite(x):
        raise FrozenViolation("non-finite parameter %s" % what)
    return x


class FrozenTransform:
    def __init__(self, params_bytes, expected_sha, wid):
        from .integrity import sha_bytes
        if sha_bytes(params_bytes) != expected_sha:
            raise FrozenViolation("FROZEN params sha mismatch")
        P = json.loads(params_bytes.decode("utf-8"))
        if P.get("status") != "FROZEN" or P.get("transform_fit_allowed") is not False:
            raise FrozenViolation("params not FROZEN or fit allowed")
        if wid not in P.get("windows", {}):
            raise FrozenViolation("window %s absent in params" % wid)
        self.wid = wid
        w = P["windows"][wid]
        self.w = w
        for k in ("feature_columns_order", "feature_params", "regime_param_policy", "active_feature_profiles", "twin"):
            if k not in w:
                raise FrozenViolation("params key missing: %s" % k)
        t = w["twin"]
        for k in ("dtn_columns_order", "dtn_params", "active_views", "global_params", "global_columns_order"):
            if k not in t:
                raise FrozenViolation("params twin key missing: %s" % k)
        self.fcols = list(w["feature_columns_order"])
        self.regimes = list(w["regime_param_policy"])
        self._fmu, self._fsd = {}, {}
        for pol in set(w["regime_param_policy"].values()):
            prm = w["feature_params"][pol]
            mu = np.array([_f(prm[c]["log1p_mean"], pol + "/" + c) for c in self.fcols], dtype=np.float64)
            sd = np.array([_f(prm[c]["log1p_std"], pol + "/" + c) for c in self.fcols], dtype=np.float64)
            sd = np.where(sd == 0.0, 1.0, sd)
            if (sd < 0).any():
                raise FrozenViolation("negative std")
            self._fmu[pol], self._fsd[pol] = mu, sd
        self.dcols = list(t["dtn_columns_order"])
        dm = np.array([_f(t["dtn_params"][c]["mean"], "dtn/" + c) for c in self.dcols], dtype=np.float64)
        ds = np.array([_f(t["dtn_params"][c]["std"], "dtn/" + c) for c in self.dcols], dtype=np.float64)
        self._dmu, self._dsd = dm, np.where(ds == 0.0, 1.0, ds)
        self.gcols = list(t["global_columns_order"])
        if self.gcols != ["fresh_age_s", "peers_total_seen"]:
            raise FrozenViolation("unexpected global columns %s" % (self.gcols,))
        gm = np.array([_f(t["global_params"][c]["mean"], "glob/" + c) for c in self.gcols], dtype=np.float64)
        gs = np.array([_f(t["global_params"][c]["std"], "glob/" + c) for c in self.gcols], dtype=np.float64)
        self._gmu, self._gsd = gm, np.where(gs == 0.0, 1.0, gs)
        self.profiles = {k: list(v) for k, v in w["active_feature_profiles"].items()}
        self.views = {k: list(v) for k, v in t["active_views"].items()}

    # ---- schema verification -------------------------------------------------
    def check_schema(self, xschema):
        if xschema.get("features_F1") != self.fcols:
            raise FrozenViolation("F1 columns differ from FROZEN order")
        if xschema.get("twin_dtn_columns") != self.dcols:
            raise FrozenViolation("DT-N columns differ from FROZEN order")
        if xschema.get("regimes") != self.regimes:
            raise FrozenViolation("regimes differ from FROZEN order")

    def policy(self, regime):
        if regime not in self.regimes:
            raise FrozenViolation("unknown regime %s" % regime)
        return self.w["regime_param_policy"][regime]

    # ---- transforms ----------------------------------------------------------
    @staticmethod
    def _need_raw(r, what):
        if isinstance(r, Z):
            raise FrozenViolation("double normalization refused (%s already transformed)" % what)
        if not isinstance(r, Raw):
            raise FrozenViolation("%s must be wrapped in Raw" % what)
        a = r.a
        if not isinstance(a, np.ndarray) or a.dtype != np.float32:
            raise FrozenViolation("%s must be float32 ndarray" % what)
        if not np.isfinite(a).all():
            raise FrozenViolation("%s has non-finite values (PARTIAL/invalid rows are not model input)" % what)
        return a

    def features(self, raw, regime):
        """raw: Raw [n,T,25] -> Z [n,T,25] float32 (all 25 columns; profile selected later)."""
        a = self._need_raw(raw, "features")
        if a.ndim != 3 or a.shape[2] != len(self.fcols):
            raise FrozenViolation("features shape %s" % (a.shape,))
        pol = self.policy(regime)
        z = (np.log1p(np.maximum(0.0, a.astype(np.float64))) - self._fmu[pol]) / self._fsd[pol]
        return Z(z.astype(np.float32), "feat:%s:%s" % (self.wid, pol))

    def dtn(self, raw, view):
        """raw: Raw [n,A,14] -> Z [n,A,len(view)]; same parameters (R1_d0.1) for every regime."""
        a = self._need_raw(raw, "dtn")
        if view not in self.views:
            raise FrozenViolation("unknown DT-N view %s" % view)
        if a.ndim != 3 or a.shape[2] != len(self.dcols):
            raise FrozenViolation("dtn shape %s" % (a.shape,))
        z = (a.astype(np.float64) - self._dmu) / self._dsd
        return Z(z[..., self.views[view]].astype(np.float32), "dtn:%s:%s" % (self.wid, view))

    def global_(self, raw):
        """raw: Raw [n,2] -> Z [n,2]; R1_d0.1 params for every regime incl. R0 (ADD-001 par.4); z-score, no log1p."""
        a = self._need_raw(raw, "global")
        if a.ndim != 2 or a.shape[1] != 2:
            raise FrozenViolation("global shape %s" % (a.shape,))
        z = (a.astype(np.float64) - self._gmu) / self._gsd
        return Z(z.astype(np.float32), "glob:%s" % self.wid)

    def select_profile(self, z, profile):
        if not isinstance(z, Z) or not z.tag.startswith("feat:"):
            raise FrozenViolation("select_profile needs Z features")
        if profile not in self.profiles:
            raise FrozenViolation("unknown profile %s" % profile)
        return Z(z.a[..., self.profiles[profile]], z.tag + ":" + profile)
