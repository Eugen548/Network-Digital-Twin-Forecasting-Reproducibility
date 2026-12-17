# c09_windows.py - component 9: history windows. Bin i (t=0 oldest .. T-1 newest) covers
# (c-(T-t)*b, c-(T-t-1)*b]. Unobserved bins are NaN (never zero). Observation class:
# FULL (all bins observed), PARTIAL (1..T-1), UNOBSERVED (0; example not emitted).
from .common import NS
from .c04_observability import bin_observed
from .c06_features import bin_features, F1_COLUMNS

NAN = float("nan")


def history(replay, iv, c, d, win, assets):
    b = int(win["bin_s"] * NS)
    T = int(win["history_s"] // win["bin_s"])
    rows, mask, hist_pk = [], [], []
    seen = set()
    for t in range(T):
        lo = c - (T - t) * b
        hi = lo + b
        if bin_observed(lo, hi, iv):
            pk = replay.usable(lo, hi, c, d)
            rows.append(bin_features(pk, seen, assets))
            mask.append(1)
            hist_pk.extend(pk)
        else:
            rows.append((NAN,) * len(F1_COLUMNS))
            mask.append(0)
    n = sum(mask)
    cls = "FULL" if n == T else ("PARTIAL" if n > 0 else "UNOBSERVED")
    return rows, mask, cls, hist_pk
