"""Classical and rule baselines (order par.6). All fit on the TRAIN part of a fold only (class weights, thresholds, tables included). ASCII.
Interface: model.fit(D, tr, ctx) ; model.predict_proba(D, va, ctx) -> [n_va, n_classes_canonical]. D = data.CellData, tr/va = row index arrays into D."""
import hashlib
import numpy as np
from .tasks import VOCAB
from . import sched as S

RF_GRID = {"n_estimators": [200, 500], "max_depth": [None, 8, 16], "min_samples_leaf": [1, 5, 20], "max_features": ["sqrt", 0.5],
           "class_weight": [None, "balanced_subsample"]}
XGB_GRID = {"max_depth": [3, 5], "eta": [0.05, 0.1], "min_child_weight": [1, 5], "subsample": [0.7, 1.0], "colsample_bytree": [0.7, 1.0],
            "reg_lambda": [1, 10]}
XGB_NROUND = 300           # fixed in the CV search; early stopping (cap 500) is reserved for the validation stage (J2+)
MAX_RF, MAX_XGB = 24, 30   # order par.10 budget


def candidates(kind, seed=20261204, cap=None):
    grid, cap0 = (RF_GRID, MAX_RF) if kind == "rf" else (XGB_GRID, MAX_XGB)
    cap = min(cap or cap0, cap0)
    keys = sorted(grid)
    allc = [dict(zip(keys, v)) for v in _prod([grid[k] for k in keys])]
    rng = np.random.RandomState(seed + (1 if kind == "rf" else 2))
    sel = rng.permutation(len(allc))[:cap]
    out = []
    for j, i in enumerate(sorted(sel)):
        c = dict(allc[i])
        c["cand_id"] = "%s%02d" % (kind, j)
        out.append(c)
    return out


def _prod(lists):
    res = [[]]
    for l in lists:
        res = [r + [x] for r in res for x in l]
    return res


def complexity(kind, c):
    if kind == "rf":
        return c["n_estimators"] * (c["max_depth"] or 32)
    return XGB_NROUND * c["max_depth"]


def seed_for(*parts, base=11):
    """Reproducible seed policy for classical models: sha256 of the experiment identity, folded into int31; base seed 11 = first neural seed."""
    h = hashlib.sha256(("|".join(str(p) for p in parts) + "|%d" % base).encode()).hexdigest()
    return int(h[:8], 16) % (2 ** 31 - 1)


def _full(proba_part, classes, n_canon):
    out = np.zeros((proba_part.shape[0], n_canon))
    out[:, list(classes)] = proba_part
    return out


class Majority:
    name = "majority_global"
    privileged = False

    def fit(self, D, tr, ctx):
        self.K = len(VOCAB[D.task])
        c = np.bincount(D.y[tr], minlength=self.K).astype(float)
        self.p = c / c.sum()
        return self

    def predict_proba(self, D, va, ctx):
        return np.tile(self.p, (len(va), 1))


class MajorityConfig:
    name = "majority_per_configuration"
    privileged = True            # uses the configuration id: DIAGNOSTIC_ONLY

    def fit(self, D, tr, ctx):
        self.K = len(VOCAB[D.task])
        self.glob = np.bincount(D.y[tr], minlength=self.K).astype(float)
        self.glob /= self.glob.sum()
        self.p = {}
        for c in sorted(set(D.configuration[tr].tolist())):
            m = D.configuration[tr] == c
            v = np.bincount(D.y[tr][m], minlength=self.K).astype(float)
            self.p[c] = v / v.sum()
        return self

    def predict_proba(self, D, va, ctx):
        return np.stack([self.p.get(c, self.glob) for c in D.configuration[va]])


class LRSeq:
    """Logistic regression on last bin / all flattened bins / simple summary (mean,max,last per column)."""
    privileged = False

    def __init__(self, mode):
        self.mode = mode
        self.name = {"last": "seq_lr_last_bin", "flat": "seq_lr_flattened", "summ": "simple_summary_lr"}[mode]

    def _x(self, D, ix):
        x = D.x_seq[ix]
        if self.mode == "last":
            return x[:, -1, :]
        if self.mode == "flat":
            return x.reshape(len(ix), -1)
        return np.concatenate([x.mean(1), x.max(1), x[:, -1, :]], axis=1)

    def fit(self, D, tr, ctx):
        from sklearn.linear_model import LogisticRegression
        self.K = len(VOCAB[D.task])
        y = D.y[tr]
        self.classes = np.unique(y)
        if len(self.classes) < 2:
            self.const = self.classes[0]
            return self
        self.const = None
        self.m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, solver="lbfgs")
        self.m.fit(self._x(D, tr), y)
        return self

    def predict_proba(self, D, va, ctx):
        if self.const is not None:
            return _full(np.ones((len(va), 1)), [self.const], self.K)
        return _full(self.m.predict_proba(self._x(D, va)), self.m.classes_, self.K)


class EwmaRule:
    """Event only. score = EWMA(alpha=0.5) over the T bins of z(tcp_syn)+z(failed_conn) (columns found by name; skipped if absent from the profile);
    Platt-calibrated on the train part -> probabilities. Threshold-free (AUPRC), calibration from train only."""
    name = "ewma_syn_failed_rule"
    privileged = False

    def __init__(self, colnames):
        self.cols = colnames

    def _s(self, D, ix, cols):
        x = D.x_seq[ix][:, :, cols].sum(2)
        w = 0.5 ** np.arange(x.shape[1] - 1, -1, -1)
        return (x * w).sum(1, keepdims=True) / w.sum()

    def fit(self, D, tr, ctx):
        from sklearn.linear_model import LogisticRegression
        self.K = 2
        names = ctx["profile_cols"]
        self.ci = [names.index(c) for c in ("tcp_syn", "failed_conn") if c in names]
        if not self.ci:
            raise ValueError("no rule columns in profile")
        self.m = LogisticRegression(C=1e3, max_iter=500).fit(self._s(D, tr, self.ci), D.y[tr])
        return self

    def predict_proba(self, D, va, ctx):
        return _full(self.m.predict_proba(self._s(D, va, self.ci)), self.m.classes_, 2)


class SchedObsModel:
    name = "B_SCHED_OBS"
    privileged = False

    def fit(self, D, tr, ctx):
        self.K = len(VOCAB[D.task])
        el, sb = ctx["obs_features"](D, tr, fit_thr=True)
        self.m = S.SchedOBS(self.K).fit(el, sb, D.y[tr])
        return self

    def predict_proba(self, D, va, ctx):
        el, sb = ctx["obs_features"](D, va, fit_thr=False)
        return self.m.predict_proba(el, sb)


class SchedOracleModel:
    name = "B_SCHED_ORACLE"
    privileged = True

    def fit(self, D, tr, ctx):
        self.K = len(VOCAB[D.task])
        el = ctx["oracle_elapsed"](D, tr)
        self.m = S.SchedOracle(self.K).fit(D.configuration[tr], el, D.y[tr])
        return self

    def predict_proba(self, D, va, ctx):
        return self.m.predict_proba(D.configuration[va], ctx["oracle_elapsed"](D, va))


class RF:
    privileged = False

    def __init__(self, cand, seed):
        self.c, self.seed = cand, seed
        self.name = "RF"

    def fit(self, D, tr, ctx):
        from sklearn.ensemble import RandomForestClassifier
        self.K = len(VOCAB[D.task])
        c = self.c
        self.m = RandomForestClassifier(n_estimators=c["n_estimators"], max_depth=c["max_depth"], min_samples_leaf=c["min_samples_leaf"],
                                        max_features=c["max_features"], class_weight=c["class_weight"], n_jobs=1, random_state=self.seed)
        self.m.fit(D.X_flat[tr], D.y[tr])
        return self

    def predict_proba(self, D, va, ctx):
        return _full(self.m.predict_proba(D.X_flat[va]), self.m.classes_, self.K)


class XGB:
    privileged = False

    def __init__(self, cand, seed):
        self.c, self.seed = cand, seed
        self.name = "XGB"

    def fit(self, D, tr, ctx):
        import xgboost as xgb
        self.K = len(VOCAB[D.task])
        c = self.c
        p = {"max_depth": c["max_depth"], "eta": c["eta"], "min_child_weight": c["min_child_weight"], "subsample": c["subsample"],
             "colsample_bytree": c["colsample_bytree"], "reg_lambda": c["reg_lambda"], "nthread": 1, "seed": self.seed, "tree_method": "hist", "verbosity": 0}
        if self.K == 2:
            p.update({"objective": "binary:logistic", "eval_metric": "logloss"})
        else:
            p.update({"objective": "multi:softprob", "num_class": self.K, "eval_metric": "mlogloss"})
        self.m = xgb.train(p, xgb.DMatrix(D.X_flat[tr], label=D.y[tr]), num_boost_round=XGB_NROUND)
        return self

    def predict_proba(self, D, va, ctx):
        import xgboost as xgb
        pr = self.m.predict(xgb.DMatrix(D.X_flat[va]))
        return np.stack([1 - pr, pr], 1) if self.K == 2 else pr
