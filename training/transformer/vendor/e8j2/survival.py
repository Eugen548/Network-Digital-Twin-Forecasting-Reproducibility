"""Discrete-time survival: exact definitions (MR-P1-ETAPA8-IMPL-002 par.8.2). numpy only.

Intervals: K bins of width b over the horizon H=K*b; bin k covers ((k-1)b, kb], k=1..K.
Discrete hazard h_k = P(event in bin k | no event before bin k) = sigmoid(logit_k).
Survival S(k) = prod_{j<=k} (1-h_j); S(0)=1.
Observed event at time t in (0,H]: bin k=ceil(t/b) (t on a boundary belongs to the earlier bin; t<=0 -> bin 1).
  loss = -log h_k - sum_{j<k} log(1-h_j).
Censored at time c (e=0): only COMPLETELY observed bins count as survived: m=floor(c/b) (clipped to K).
  loss = -sum_{j<=m} log(1-h_j). The partially observed bin carries no information (no event assumed, none excluded).
Survives the whole horizon (no event within H, fully observed): m=K, same formula.
Predictive time: first bin whose cumulative event probability F(k)=1-S(k) >= 0.5, else 'beyond horizon' (reported as undefined/censored,
never imputed); expected-bin-time is reported separately: E_trunc = sum_k k*b*h_k*S(k-1) (conditional on event within H after normalisation).
"""
import numpy as np


def event_bin(t, b, K):
    t = np.asarray(t, dtype=np.float64)
    k = np.ceil(t / b - 1e-12).astype(np.int64)
    return np.clip(k, 1, K)


def survived_bins(c, b, K):
    c = np.asarray(c, dtype=np.float64)
    m = np.floor(c / b + 1e-12).astype(np.int64)
    return np.clip(m, 0, K)


def log1m_sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    return -np.logaddexp(0.0, z)


def log_sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    return -np.logaddexp(0.0, -z)


def nll_numpy(logits, t, e, b):
    """Per-row negative log-likelihood. logits [n,K]; t time (event time if e==1 else censoring time); e in {0,1}."""
    logits = np.asarray(logits, dtype=np.float64)
    n, K = logits.shape
    out = np.zeros(n)
    kb = event_bin(t, b, K)
    mb = survived_bins(t, b, K)
    lh = log_sigmoid(logits)
    l1 = log1m_sigmoid(logits)
    for i in range(n):
        if e[i] == 1:
            k = kb[i]
            out[i] = -lh[i, k - 1] - l1[i, : k - 1].sum()
        else:
            out[i] = -l1[i, : mb[i]].sum()
    return out


def survival_curve(logits):
    h = 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=np.float64)))
    return np.cumprod(1.0 - h, axis=1)
