# c04_observability.py - component 4: sensor active intervals and per-bin observability.
# No GT, no orchestrator schedule. Inputs: sensor lifecycle evidence (process start on capture host)
# and the capture's own packets. Active interval A_k = [start_k, end_k]:
#   start_k = min(first_packet_k, lifecycle_start_k + guard) if lifecycle VERIFIED else first_packet_k
#   end_k   = last_packet_k (stop time not recorded -> conservative)
from .common import LIFECYCLE_GUARD_NS


def sensor_intervals(run, members, lifecycle):
    lc = (lifecycle or {}).get(run["run_id"], {}).get("sensors", {})
    out = {}
    for m in members:
        pk = run["captures"][m]["packets"]
        if not pk:
            out[m] = None
            continue
        first = min(p["ts"] for p in pk)
        last = max(p["ts"] for p in pk)
        ev = lc.get(m)
        if ev and ev.get("status") == "VERIFIED":
            st = min(first, int(ev["start_est_ns"]) + LIFECYCLE_GUARD_NS)
            basis = "LIFECYCLE_VERIFIED(process_start+guard)"
        else:
            st = first
            basis = "FIRST_PACKET(lifecycle %s)" % ((ev or {}).get("status", "ABSENT"))
        out[m] = {"start_ns": st, "end_ns": last, "basis": basis, "first_packet_ns": first}
    return out


def bin_observed(lo, hi, iv):
    """bin (lo, hi] fully observed iff every sensor of the profile is active over [lo, hi]."""
    for v in iv.values():
        if v is None or not (v["start_ns"] <= lo and hi <= v["end_ns"]):
            return False
    return True


def full_observation_span(iv):
    """[T_full_start, T_full_end] where ALL sensors of the profile are active (or None)."""
    if any(v is None for v in iv.values()):
        return None
    a = max(v["start_ns"] for v in iv.values())
    b = min(v["end_ns"] for v in iv.values())
    return (a, b) if a < b else None
