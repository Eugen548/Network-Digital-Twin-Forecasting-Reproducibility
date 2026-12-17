# c05_replay.py - component 5: R0/R1 availability replay.
# R0: packet usable at cutoff c iff ts <= c (idealised retrospective replay).
# R1(d): usable iff ts + d <= c (MODELED availability; no timestamp is written into data).
import bisect


class Replay:
    def __init__(self, merged):
        self.p = merged
        self.ts = [x["ts"] for x in merged]

    def usable(self, lo, hi, c, d):
        """packets with lo < ts <= hi AND ts + d <= c (d = 0 for R0)."""
        lim = min(hi, c - (d or 0))
        if lim <= lo:
            return []
        i = bisect.bisect_right(self.ts, lo)
        j = bisect.bisect_right(self.ts, lim)
        return self.p[i:j]


def measured_s01_availability(run):
    """S01 only: measured available_at - capture ts (cross-clock hw01 -> VM201). Diagnostic, never data."""
    st = run["streams"].get("receiver_stdout.jsonl")
    pk = run["captures"].get("s01_full.pcap")
    if not st or not pk:
        return None
    lags = []
    for a, p in zip(st["records"], pk["packets"]):
        if abs(a["event_time_ns"] - p["ts"]) <= 1000:
            lags.append(a["available_at_ns"] - p["ts"])
    return lags
