# frozen.py - FROZEN transform applier (reference implementation shipped with the release).
# Applies frozen TRAINING-fitted parameters to any split without refit. Rejects any schema drift.
import json, math, hashlib

FROZEN_SCHEMA = "paper1-etapa75-frozen-transform-params-v1"


class FrozenViolation(Exception):
    pass


def load_frozen(path, expected_sha):
    b = open(path, "rb").read()
    if hashlib.sha256(b).hexdigest() != expected_sha:
        raise FrozenViolation("frozen parameters sha mismatch")
    p = json.loads(b)
    if p.get("schema") != FROZEN_SCHEMA or p.get("status") != "FROZEN" or p.get("transform_fit_allowed") is not False:
        raise FrozenViolation("parameters are not FROZEN")
    return p


class FrozenTransform:
    def __init__(self, params, window_id):
        self.p = params
        if window_id not in params["windows"]:
            raise FrozenViolation("unknown window %s" % window_id)
        self.w = params["windows"][window_id]

    def check_schema(self, x_schema):
        """the split's X schema must match the frozen column order, profiles and window exactly (no new/reordered columns)."""
        w = self.w
        if list(x_schema["features_F1"]) != w["feature_columns_order"]:
            raise FrozenViolation("feature columns / order differ from FROZEN")
        if list(x_schema["twin_dtn_columns"]) != w["twin"]["dtn_columns_order"]:
            raise FrozenViolation("twin columns / order differ from FROZEN")
        if list(x_schema["twin_global_columns"]) != w["twin"]["global_columns_order"]:
            raise FrozenViolation("twin global columns differ from FROZEN")
        for k in ("bin_s", "history_s", "stride_s", "horizon_s"):
            if x_schema["window"][k] != w["window"][k]:
                raise FrozenViolation("window parameter %s differs" % k)
        if list(x_schema["regimes"]) != list(w["regime_param_policy"]):
            raise FrozenViolation("regimes differ from FROZEN")

    def feature_indices(self, profile):
        if profile not in self.w["active_feature_profiles"]:
            raise FrozenViolation("unknown profile %s" % profile)
        return list(self.w["active_feature_profiles"][profile])

    def apply_features(self, bins, regime, profile):
        """bins: T lists of F1-ordered raw values (one FULL row, one regime) -> T lists of z(log1p(x)) for the profile."""
        src = self.w["regime_param_policy"][regime]
        prm = self.w["feature_params"][src]
        cols = self.w["feature_columns_order"]
        idx = self.feature_indices(profile)
        out = []
        for b in bins:
            if len(b) != len(cols):
                raise FrozenViolation("row width differs from FROZEN")
            r = []
            for i in idx:
                v = b[i]
                if v != v:
                    raise FrozenViolation("NaN in a primary input (PARTIAL rows are DIAGNOSTIC_ONLY)")
                q = prm[cols[i]]
                sd = float(q["log1p_std"]) or 1.0
                r.append((math.log1p(max(0.0, v)) - float(q["log1p_mean"])) / sd)
            out.append(r)
        return out

    def apply_twin(self, assets_rows, view):
        """assets_rows: per-asset DT-N vectors (asset or slot order) -> z-scored active columns of the view."""
        t = self.w["twin"]
        idx = t["active_views"][view]
        prm = t["dtn_params"]
        out = []
        for a in assets_rows:
            if len(a) != len(t["dtn_columns_order"]):
                raise FrozenViolation("twin width differs from FROZEN")
            r = []
            for i in idx:
                q = prm[t["dtn_columns_order"][i]]
                sd = float(q["std"]) or 1.0
                r.append((a[i] - float(q["mean"])) / sd)
            out.append(r)
        return out
