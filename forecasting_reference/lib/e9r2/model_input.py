"""Snapshot -> model input (FROZEN transform, authentic E8 loader code). No refit. R2 uses the R1_d0.1 parameter policy (D-E9-J2-01)."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "e8v"))
from e8loader.transform import FrozenTransform, Raw
from e8loader.integrity import sha_bytes
from e8j4 import extras

REGIME = "R1_d0.1"            # parameter policy source regime for R2 (transfer, no refit)
VIEW = {"F1": "DTN_F1_asset_view", "F2": "DTN_F2_slot_view"}


class InputBuilder:
    def __init__(self, params_path, params_sha, hist_params_path, static_ctx_path=None):
        b = open(params_path, "rb").read()
        self.ft = FrozenTransform(b, params_sha, "W_E")        # raises on sha mismatch / not FROZEN / fit allowed
        self.params_sha = params_sha
        self.hp = extras.load_hist_params(hist_params_path)    # raises if columns differ from contract
        self.hist_params_sha = sha_bytes(open(hist_params_path, "rb").read())
        self.static = json.load(open(static_ctx_path)) if static_ctx_path else None

    def build(self, snap, profile):
        """snap: R2Stream snapshot. Returns dict of float32 arrays or None (not eligible: not FULL / twin not valid -> caller ABSTAINs)."""
        if not snap["twin_valid"]:
            return None
        rows = np.asarray(snap["feats"], dtype=np.float32)[None]                # f32 storage rounding, as in the E75 build
        z = self.ft.select_profile(self.ft.features(Raw(rows), REGIME), profile)
        dtn, dtz, glob, slot, sdef, prov = snap["twin"]
        A = len(dtn)
        if profile == "F2":
            dn = np.asarray([dtn[a] for a in slot], dtype=np.float32)[None]    # causal slot order
        else:
            dn = np.asarray(dtn, dtype=np.float32)[None]
        zt = self.ft.dtn(Raw(np.ascontiguousarray(dn)), VIEW[profile])
        zg = self.ft.global_(Raw(np.asarray([glob], dtype=np.float32)))
        hraw = np.asarray([snap["hist"]], dtype=np.float32)
        zh = extras.hist_z(hraw, self.hp)
        return {"x": np.ascontiguousarray(z.a), "twin_nodes": np.ascontiguousarray(zt.a), "twin_global": np.ascontiguousarray(zg.a),
                "hist": np.ascontiguousarray(zh), "slot_defined": bool(sdef)}
