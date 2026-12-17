# c08_cutoffs.py - component 8: GT-independent cutoff generation.
# Cutoffs are epoch-aligned multiples of stride S inside the union of the profile's sensor active intervals:
#   C = { k*S : U0 < k*S <= U1 },  U0 = min sensor start, U1 = max sensor end.
# Inputs: sensor intervals only (lifecycle + packets). Never GT, never schedule metadata.
from .common import NS


def cutoff_grid(iv, stride_s):
    S = int(stride_s * NS)
    vals = [v for v in iv.values() if v is not None]
    if not vals:
        return []
    u0 = min(v["start_ns"] for v in vals)
    u1 = max(v["end_ns"] for v in vals)
    k0 = u0 // S + 1
    k1 = u1 // S
    return [k * S for k in range(k0, k1 + 1)]
