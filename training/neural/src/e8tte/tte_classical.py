"""Classical discrete-time hazard models (RF / XGB) for the secondary TTE task (MR-P1-ETAPA8-IMPL-003 par.3.3). numpy/sklearn/xgboost. ASCII.
Person-period expansion: a row with event time t (e=1) becomes bins k=1..kb (label 1 only at k=kb); a censored row (e=0, time c) becomes the
COMPLETELY observed bins k=1..mb (all labels 0); rows with mb=0 and e=0 contribute nothing (same censoring rule as survival.nll_numpy).
Features of a person-period record = the row's frozen-z sequence features (flattened) + the bin index k (numeric; trees split on it).
h_k = predicted P(label=1 | features, k); S(k) = prod_{j<=k}(1-h_j). Logits [n,K] feed metrics.survival_report unchanged.
The Bernoulli log-likelihood of the expanded data equals the discrete-time survival loss exactly (verified in tests)."""
import numpy as np
from e8j2 import survival as S

H_EPS = 1e-6


def expand(X, t, e, b, K):
    """X [n,F]; returns (Xpp [m,F+1], ypp [m], row_index [m], k [m])."""
    t = np.asarray(t, dtype=np.float64)
    e = np.asarray(e, dtype=np.int64)
    kb, mb = S.event_bin(t, b, K), S.survived_bins(t, b, K)
    last = np.where(e == 1, kb, mb)               # number of person-period records per row
    ri = np.repeat(np.arange(len(t)), last)
    starts = np.cumsum(last) - last
    k = np.arange(len(ri)) - np.repeat(starts, last) + 1
    y = ((e[ri] == 1) & (k == kb[ri])).astype(np.int64)
    Xpp = np.concatenate([np.asarray(X, dtype=np.float32)[ri], k[:, None].astype(np.float32)], axis=1)
    return Xpp, y, ri, k


def grid(X, K):
    """Prediction grid: every row at every bin k=1..K -> ([n*K, F+1], n)."""
    X = np.asarray(X, dtype=np.float32)
    n = len(X)
    ri = np.repeat(np.arange(n), K)
    k = np.tile(np.arange(1, K + 1), n)
    return np.concatenate([X[ri], k[:, None].astype(np.float32)], axis=1)


def to_logits(h):
    h = np.clip(np.asarray(h, dtype=np.float64), H_EPS, 1 - H_EPS)
    return np.log(h / (1 - h))


class HazardRF:
    privileged = False
    name = "RF_discrete_hazard"

    def __init__(self, cand, seed):
        self.c, self.seed = cand, seed

    def fit(self, X, t, e, b, K):
        from sklearn.ensemble import RandomForestClassifier
        self.K, self.b = K, b
        Xp, y, _, _ = expand(X, t, e, b, K)
        self.n_pp, self.pos_rate = int(len(y)), float(y.mean()) if len(y) else float("nan")
        c = self.c
        self.m = RandomForestClassifier(n_estimators=c["n_estimators"], max_depth=c["max_depth"], min_samples_leaf=c["min_samples_leaf"],
                                        max_features=c["max_features"], class_weight=c["class_weight"], n_jobs=1, random_state=self.seed)
        if len(np.unique(y)) < 2:
            self.const = float(y.mean()) if len(y) else 0.5
            return self
        self.const = None
        self.m.fit(Xp, y)
        return self

    def hazards(self, X):
        n = len(X)
        if self.const is not None:
            return np.full((n, self.K), min(max(self.const, H_EPS), 1 - H_EPS))
        p = self.m.predict_proba(grid(X, self.K))[:, list(self.m.classes_).index(1)]
        return p.reshape(n, self.K)


class HazardXGB:
    privileged = False
    name = "XGB_discrete_hazard"

    def __init__(self, cand, seed, nround=300):
        self.c, self.seed, self.nround = cand, seed, nround

    def fit(self, X, t, e, b, K):
        import xgboost as xgb
        self.K, self.b = K, b
        Xp, y, _, _ = expand(X, t, e, b, K)
        self.n_pp, self.pos_rate = int(len(y)), float(y.mean()) if len(y) else float("nan")
        if len(np.unique(y)) < 2:
            self.const, self.bst = (float(y.mean()) if len(y) else 0.5), None
            return self
        self.const = None
        c = self.c
        p = {"max_depth": c["max_depth"], "eta": c["eta"], "min_child_weight": c["min_child_weight"], "subsample": c["subsample"], "colsample_bytree": c["colsample_bytree"],
             "reg_lambda": c["reg_lambda"], "nthread": 1, "seed": self.seed, "tree_method": "hist", "verbosity": 0, "objective": "binary:logistic", "eval_metric": "logloss"}
        self.bst = xgb.train(p, xgb.DMatrix(Xp, label=y), num_boost_round=self.nround)
        return self

    def hazards(self, X):
        import xgboost as xgb
        n = len(X)
        if self.const is not None:
            return np.full((n, self.K), min(max(self.const, H_EPS), 1 - H_EPS))
        return self.bst.predict(xgb.DMatrix(grid(X, self.K))).reshape(n, self.K)


def person_period_nll(h, t, e, b):
    """Mean per-ROW survival NLL computed through the Bernoulli person-period form (cross-check of survival.nll_numpy)."""
    h = np.clip(np.asarray(h, dtype=np.float64), H_EPS, 1 - H_EPS)
    n, K = h.shape
    Xd = np.zeros((n, 1))
    _, y, ri, k = expand(Xd, t, e, b, K)
    hh = h[ri, k - 1]
    ll = np.where(y == 1, np.log(hh), np.log(1 - hh))
    out = np.zeros(n)
    np.add.at(out, ri, -ll)
    return out
