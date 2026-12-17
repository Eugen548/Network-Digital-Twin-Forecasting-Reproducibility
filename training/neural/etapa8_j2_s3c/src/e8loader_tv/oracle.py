"""Independent scalar oracle (stdlib only, ASCII). It re-implements the FROZEN formulas from the params JSON
without importing the loader or numpy, so a disagreement with the vectorized loader is a real finding.
It is NOT the FROZEN reference applicator (frozen_transform_reference.py); that one is probed separately.
"""
import json
import math


class OracleParams:
    def __init__(self, params_json_text, wid):
        P = json.loads(params_json_text)
        w = P["windows"][wid]
        self.fcols = w["feature_columns_order"]
        self.policy = w["regime_param_policy"]
        self.fp = w["feature_params"]
        t = w["twin"]
        self.dcols = t["dtn_columns_order"]
        self.dp = t["dtn_params"]
        self.gcols = t["global_columns_order"]
        self.gp = t["global_params"]
        self.profiles = w["active_feature_profiles"]
        self.views = t["active_views"]


def _sd(v):
    v = float(v)
    return 1.0 if v == 0.0 else v


def feat_row(op, bins, regime, profile):
    """bins: list[T] of list[25] floats. Returns list[T] of list[len(profile)]."""
    prm = op.fp[op.policy[regime]]
    cols = op.profiles[profile]
    out = []
    for b in bins:
        row = []
        for ci in cols:
            c = op.fcols[ci]
            x = float(b[ci])
            if math.isnan(x):
                raise ValueError("NaN input")
            row.append((math.log1p(max(0.0, x)) - float(prm[c]["log1p_mean"])) / _sd(prm[c]["log1p_std"]))
        out.append(row)
    return out


def dtn_row(op, assets, view):
    cols = op.views[view]
    out = []
    for a in assets:
        out.append([(float(a[ci]) - float(op.dp[op.dcols[ci]]["mean"])) / _sd(op.dp[op.dcols[ci]]["std"]) for ci in cols])
    return out


def glob_row(op, g):
    return [(float(g[i]) - float(op.gp[c]["mean"])) / _sd(op.gp[c]["std"]) for i, c in enumerate(op.gcols)]
