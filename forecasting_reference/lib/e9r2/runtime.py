"""Offline runtime: snapshots -> model inputs -> event predictions (raw p, Platt-calibrated report, threshold decision on RAW p as in E8) -> ledger.
No fit, no recalibration, no thresholds invented: every number comes from the bound registry entry."""
import os, json, math, glob
import numpy as np
from .canon import chash
from . import model_io as MI
from .sched_obs import SchedObsRuntime
from .classic import ClassicWorker

RULE = "argmax_f1"      # CANDIDATE operating rule for synthetic tests only (decision pending MasterRecord)


def platt(p, a, b):
    q = min(max(p, 1e-6), 1 - 1e-6)
    return 1.0 / (1.0 + math.exp(-(a * math.log(q / (1 - q)) + b)))


class Cell:
    def __init__(self, binding, cal_items, model_dir, ctx, builder, classic_allow=None, require_net_isolation=True, rule=RULE, os_sandbox=False, decoy_dir=None):
        self.b = binding; self.fam = binding["family"]; self.prof = binding["profile"]; self.rule = rule
        ce = cal_items[binding["calibration_entry_key"]]
        self.pa, self.pb = ce["event"]["platt_a"], ce["event"]["platt_b"]
        self.thr = ce["thresholds"][rule]["threshold"]
        self.ceq = ce["thresholds"][rule].get("calibrated_equivalent")
        self.builder = builder; self.ctx = ctx; self.worker = None
        if self.fam == "B_SCHED_OBS":
            self.sched = SchedObsRuntime(self._find(model_dir, binding["state_ref"]["sha256"]))
            self.kind = "sched"
        elif binding["kind"] == "neural":
            p = self._find(model_dir, binding["model_sha"])
            self.model, self.heads, self.meta = MI.load_neural(p, binding["model_sha"], self.fam, self.prof, ctx)
            self.kind = "neural"
        else:
            p = self._find(model_dir, binding["model_sha"])
            self.worker = ClassicWorker(require_net_isolation=require_net_isolation, os_sandbox=os_sandbox, decoy_dir=decoy_dir)
            self.worker.load(p, binding["model_sha"], self.fam, classic_allow or [], K=2)
            self.kind = "classic"

    @staticmethod
    def _find(d, sha):
        import hashlib
        m = sorted(glob.glob(os.path.join(d, sha[:12] + "__*")))
        ok = [x for x in m if hashlib.sha256(open(x, "rb").read()).hexdigest() == sha]   # several staged names may carry the SAME content (shared state); identity is the full hash
        if not ok:
            raise MI.LoadRefused("staged file for sha %s not found" % sha[:12])
        return ok[0]

    def predict(self, snap):
        """returns dict(raw_p, calibrated, decision, reason). ABSTAIN unless the snapshot is eligible (FULL + valid twin)."""
        body = snap["body"]
        if self.kind == "sched":
            pr = self.sched.update(body["cutoff_ns"], snap["feats"], body["obs_class"] == "FULL")      # state must advance on every FULL cutoff
            if pr is None or not snap["twin_valid"]:
                return {"raw_p": None, "calibrated": None, "decision": "ABSTAIN", "reason": "NOT_ELIGIBLE:%s" % body["obs_class"]}
            raw = pr[1]
        else:
            if not snap["twin_valid"]:
                return {"raw_p": None, "calibrated": None, "decision": "ABSTAIN", "reason": "NOT_ELIGIBLE:%s" % body["obs_class"]}
            inp = self.builder.build(snap, self.prof)
            if self.kind == "neural":
                raw = MI.forward(self.model, self.heads, self.fam, inp)["event"]
            else:
                raw = float(self.worker.predict(inp["x"].reshape(1, -1))[0][1])
        if self.thr is None:
            return {"raw_p": raw, "calibrated": platt(raw, self.pa, self.pb), "decision": "ABSTAIN", "reason": "THRESHOLD_UNDEFINED"}
        return {"raw_p": raw, "calibrated": platt(raw, self.pa, self.pb), "decision": "ALARM" if raw >= self.thr else "NO_ALARM", "reason": None}

    def close(self):
        if self.worker: self.worker.close()


def prediction_record(cell, snap, out, wall_ns):
    key = chash([snap["body"]["snapshot_sha256"], cell.b["model_id"]])
    rec = {"schema_version": "e9r2.prediction/1", "prediction_key": key, "snapshot_sha256": snap["body"]["snapshot_sha256"], "model_id": cell.b["model_id"],
           "family": cell.fam, "profile": cell.prof, "task": "event", "decision": out["decision"], "commit_wall_ns": wall_ns, "cutoff_ns": snap["body"]["cutoff_ns"],
           "calibration_entry_key": cell.b["calibration_entry_key"], "threshold_entry_key": cell.b["threshold_entry_key"], "threshold": cell.thr}
    if out["raw_p"] is not None:
        rec["event_prob"] = out["raw_p"]; rec["calibrated_prob"] = out["calibrated"]
    if out["reason"]:
        rec["abstain_reason"] = out["reason"]
    return rec
