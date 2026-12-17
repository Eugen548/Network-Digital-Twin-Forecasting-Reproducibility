"""ExtCell: event cell for the four DT-N predictor families. Same decision path as e9r2.runtime.Cell (raw p vs raw argmax-F1 threshold; Platt reported only; ABSTAIN unless twin_valid),
different input assembly (information contract DT_EXT_CANDIDATE_CONTRACT_v01):
  tabular  = [X_flat | flatten(DT-N nodes) | twin_global]            (F1 125+26=151, F2 65+24=89)   -> RF / XGB
  sequence = [x_t | g] at every timestep, g = [flatten(DT-N) | twin_global]  (F1 25+26=51, F2 13+24=37) -> GRU / LSTM (same GRUNet class as the originals)
Loaders are the unmodified e9r2 ones: neural weights_only + strict state_dict, RF restricted unpickler in an isolated worker, XGB native JSON only. No fallback."""
import numpy as np
from e9r2 import runtime as RT, model_io as MI
from e9r2.classic import ClassicWorker

NEW_FAMS = {"RF_DT_N": "RF", "XGB_DT_N": "XGB", "GRU_DT_N": "GRU", "LSTM_DT_N": "LSTM"}


def assemble_tabular(inp):
    n = inp["x"].shape[0]
    return np.ascontiguousarray(np.concatenate([inp["x"].reshape(n, -1), inp["twin_nodes"].reshape(n, -1), inp["twin_global"].reshape(n, -1)], 1).astype(np.float32))


def assemble_sequence(inp):
    x = inp["x"]
    if x.ndim != 3:
        raise MI.LoadRefused("sequence input must be (n,T,F), got %s" % (x.shape,))
    n = x.shape[0]
    g = np.concatenate([inp["twin_nodes"].reshape(n, -1), inp["twin_global"].reshape(n, -1)], 1)
    return np.ascontiguousarray(np.concatenate([x, np.repeat(g[:, None, :], x.shape[1], 1)], 2).astype(np.float32))


class ExtCell(RT.Cell):
    def __init__(self, binding, cal_items, model_dir, ctx, builder, classic_allow=None, require_net_isolation=True, rule=RT.RULE, os_sandbox=False, decoy_dir=None):
        self.b = binding; self.fam = binding["family"]; self.prof = binding["profile"]; self.rule = rule
        if self.fam not in NEW_FAMS:
            raise MI.LoadRefused("not a DT-EXT family: %s" % self.fam)
        self.base = NEW_FAMS[self.fam]; self.exp_dim = int(binding["expected_input_dim"])
        ce = cal_items[binding["calibration_entry_key"]]
        self.pa, self.pb = ce["event"]["platt_a"], ce["event"]["platt_b"]
        self.thr = ce["thresholds"][rule]["threshold"]; self.ceq = ce["thresholds"][rule].get("calibrated_equivalent")
        self.builder = builder; self.ctx = ctx; self.worker = None; self.model = None; self.heads = None; self.meta = None
        p = self._find(model_dir, binding["model_sha"])
        if self.base in ("GRU", "LSTM"):
            self.model, self.heads, self.meta = MI.load_neural(p, binding["model_sha"], self.base, self.prof, ctx)
            if self.meta["F"] != self.exp_dim:
                raise MI.LoadRefused("checkpoint input dim %s != contract %s" % (self.meta["F"], self.exp_dim))
            self.kind = "neural"
        else:
            self.worker = ClassicWorker(require_net_isolation=require_net_isolation, os_sandbox=os_sandbox, decoy_dir=decoy_dir)
            try:
                self.worker.load(p, binding["model_sha"], self.base, (classic_allow or []) if self.base == "RF" else [], K=2)
            except BaseException:
                self.close(); raise
            self.kind = "classic"

    def build_input(self, snap):
        inp = self.builder.build(snap, self.prof)
        if self.kind == "neural":
            xx = assemble_sequence(inp)
            if xx.shape[2] != self.exp_dim: raise MI.LoadRefused("sequence dim %s != %s" % (xx.shape, self.exp_dim))
            return dict(inp, x=xx)
        xx = assemble_tabular(inp)
        if xx.shape[1] != self.exp_dim: raise MI.LoadRefused("tabular dim %s != %s" % (xx.shape, self.exp_dim))
        return dict(inp, x=xx)

    def predict(self, snap):
        body = snap["body"]
        if not snap["twin_valid"]:
            return {"raw_p": None, "calibrated": None, "decision": "ABSTAIN", "reason": "NOT_ELIGIBLE:%s" % body["obs_class"]}
        inp = self.build_input(snap)
        if self.kind == "neural":
            raw = MI.forward(self.model, self.heads, self.base, inp)["event"]
        else:
            raw = float(self.worker.predict(inp["x"])[0][1])
        if self.thr is None:
            return {"raw_p": raw, "calibrated": RT.platt(raw, self.pa, self.pb), "decision": "ABSTAIN", "reason": "THRESHOLD_UNDEFINED"}
        return {"raw_p": raw, "calibrated": RT.platt(raw, self.pa, self.pb), "decision": "ALARM" if raw >= self.thr else "NO_ALARM", "reason": None}
