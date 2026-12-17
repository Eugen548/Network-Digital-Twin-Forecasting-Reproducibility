# c03_capture_integration.py - component 3: merge captures of an observation profile into one timeline.
# Capture identity is kept ONLY in a parallel provenance array (never a feature).
from .common import PRIMARY_ATTACK_MEMBERS, BENIGN_MEMBERS, EXT_MEMBERS

DUP_WINDOW_NS = 50_000_000


def profile_members(run):
    """observation profiles from capture members present in the run.
    O_PRIM: lifecycle-verifiable attack-path capture + benign overlay capture (if present).
    O_EXT : O_PRIM + S04 vprod tap (S04 only; sensor start not lifecycle-verified -> first-packet start)."""
    have = set(run["captures"])
    prim = [m for m in PRIMARY_ATTACK_MEMBERS + BENIGN_MEMBERS if m in have]
    out = {"O_PRIM": prim}
    ext = [m for m in EXT_MEMBERS if m in have]
    if ext:
        out["O_EXT"] = prim + ext
    unknown = sorted(have - set(PRIMARY_ATTACK_MEMBERS + BENIGN_MEMBERS + EXT_MEMBERS))
    if unknown:
        raise SystemExit("FAIL unknown capture member(s) %s in %s" % (unknown, run["run_id"]))
    return out


def integrate(run, members):
    """union of the members' packets sorted by (ts, member order, index); duplicate guard."""
    rows = []
    for mi, m in enumerate(members):
        for pi, p in enumerate(run["captures"][m]["packets"]):
            rows.append((p["ts"], mi, pi, p))
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    seen = {}
    merged, prov, dropped = [], [], 0
    for ts, mi, pi, p in rows:
        if p["src"] is not None:
            k = (p["src"], p["dst"], p["ipid"], p["proto"], p["sp"], p["dp"], p["seq"])
            prev = seen.get(k)
            if prev is not None and prev[1] != mi and ts - prev[0] <= DUP_WINDOW_NS:
                dropped += 1
                continue
            seen[k] = (ts, mi)
        merged.append(p)
        prov.append(members[mi])
    return merged, prov, dropped
