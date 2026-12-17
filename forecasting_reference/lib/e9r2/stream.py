"""R2 streaming adapter + windows + Twin (E9-J2.B). Offline, deterministic, no GT, no fit.
Reuses authentic E75 modules (vendored, byte-identical): c06 bin_features, c07 profiles, c11 Twin.
R2 availability: per-observation availability_time_ns (replaces fixed delay d of R1)."""
import bisect, heapq, math, hashlib
from .canon import chash, chain, cjson, sha
from .validate import validate_observation
from .e75v.c06_features import bin_features, F1_COLUMNS
from .e75v.c07_profiles import column_sets
from .e75v.c11_twin import Twin
from .e75v.c09_windows import NAN

NS = 10**9
WIN_E = {"id": "W_E", "bin_s": 1, "history_s": 5, "stride_s": 1, "horizon_s": 5}
HS_COLS = ("pkt_count", "tcp_syn", "tcp_synack", "tcp_rst", "tcp_fin", "tcp_psh", "new_flows", "failed_conn",
           "uniq_src", "uniq_dst", "uniq_dst_port")
ZERO_HASH = "0" * 64


class CausalityViolation(Exception):
    pass


class HistCum:
    """streaming cumulative HIST_SUM (authentic semantics of E8 hist_sum_v01: since T0, applied in availability order)."""
    def __init__(self):
        self.n = self.syn = self.synack = self.rst = self.fin = self.psh = self.nf = self.failed = 0
        self.srcs, self.dsts, self.dports, self.flows, self.pend = set(), set(), set(), set(), set()

    def apply(self, p):
        self.n += 1
        if p["src"] is not None:
            self.srcs.add(p["src"]); self.dsts.add(p["dst"])
        if p["proto"] in (6, 17) and p["sp"] is not None:
            k = (p["proto"], min((p["src"], p["sp"]), (p["dst"], p["dp"])), max((p["src"], p["sp"]), (p["dst"], p["dp"])))
            if k not in self.flows:
                self.flows.add(k); self.nf += 1
        fl = p["flags"]
        if fl is None:
            return
        if fl & 2 and not fl & 16:
            self.syn += 1
            self.dports.add((p["dst"], p["dp"]))
            self.pend.add((p["src"], p["sp"], p["dst"], p["dp"]))
        if fl & 18 == 18:
            self.synack += 1
        if fl & 4:
            self.rst += 1
            k = (p["dst"], p["dp"], p["src"], p["sp"])
            if k in self.pend:
                self.pend.discard(k); self.failed += 1
        if fl & 1:
            self.fin += 1
        if fl & 8:
            self.psh += 1

    def vec(self):
        return (float(self.n), float(self.syn), float(self.synack), float(self.rst), float(self.fin), float(self.psh), float(self.nf),
                float(self.failed), float(len(self.srcs)), float(len(self.dsts)), float(len(self.dports)))


class Replay2:
    """usable(lo,hi,c,d): lo < event <= hi AND availability <= c AND uncertainty_upper <= c (d ignored; per-observation availability)."""
    def __init__(self, store):
        self.s = store

    def usable(self, lo, hi, c, d=0):
        i = bisect.bisect_right(self.s.ts, lo)
        j = bisect.bisect_right(self.s.ts, hi)
        return [p for p in self.s.pk[i:j] if p["avail"] <= c and p["unc"] <= c]


class _Store:
    def __init__(self):
        self.pk, self.ts, self.keys = [], [], []

    def add(self, p):
        k = (p["ts"], p["oid"])
        i = bisect.bisect_right(self.keys, k)
        self.keys.insert(i, k); self.ts.insert(i, p["ts"]); self.pk.insert(i, p)


def _bin_observed_r2(lo, hi, ivs):
    """bin (lo,hi] observed iff every profile sensor has one known interval covering [lo,hi]."""
    for iv in ivs.values():
        if not any(a <= lo and hi <= b for a, b in iv):
            return False
    return True


def history_r2(replay, ivs, c, win, assets):
    """same algorithm as c09.history, multi-interval observability and per-observation availability."""
    b = int(win["bin_s"] * NS)
    T = int(win["history_s"] // win["bin_s"])
    rows, mask, hist_pk, seen = [], [], [], set()
    for t in range(T):
        lo = c - (T - t) * b
        hi = lo + b
        if _bin_observed_r2(lo, hi, ivs):
            pk = replay.usable(lo, hi, c)
            rows.append(bin_features(pk, seen, assets))
            mask.append(1); hist_pk.extend(pk)
        else:
            rows.append((NAN,) * len(F1_COLUMNS)); mask.append(0)
    n = sum(mask)
    return rows, mask, ("FULL" if n == T else ("PARTIAL" if n > 0 else "UNOBSERVED")), hist_pk


class R2Stream:
    def __init__(self, static_ctx, sensors, win=WIN_E, run_id="run"):
        self.run_id = run_id
        self.ctx = static_ctx
        self.assets = [a["ip"] for a in static_ctx["assets"]]
        self.sensors = tuple(sensors)
        self.win = win
        self.S = int(win["stride_s"] * NS)
        self.store = _Store()
        self.replay = Replay2(self.store)
        self.seen_ids = set()
        self.sens_rec = {s: [] for s in self.sensors}      # (event_time, avail, kind)
        self.last_cutoff = None
        self.counters = {"accepted": 0, "duplicate": 0, "invalid": 0, "late_rejected": 0, "unknown_sensor": 0}
        self.pending = []                                  # heap (avail, ts, oid, n) not yet applied to Twin/HIST
        self._n = 0
        self.twin = None
        self.t0 = None
        self.hist = None
        self.snapshots = []

    # ---------------- ingest ----------------
    def ingest(self, rec):
        """returns (status, detail). status in ACCEPTED, DUPLICATE, INVALID, LATE_REJECTED, UNKNOWN_SENSOR."""
        e = validate_observation(rec)
        if e:
            self.counters["invalid"] += 1
            return "INVALID", e
        if rec["obs_id"] in self.seen_ids:
            self.counters["duplicate"] += 1
            return "DUPLICATE", None
        if rec["sensor_id"] not in self.sens_rec:
            self.counters["unknown_sensor"] += 1
            return "UNKNOWN_SENSOR", None
        u_ = rec.get("uncertainty_upper_ns")
        av = max(rec["availability_time_ns"], u_ if u_ is not None else 0)   # effective availability = max(availability, uncertainty upper bound)
        if self.last_cutoff is not None and av <= self.last_cutoff:
            self.counters["late_rejected"] += 1       # snapshot at that cutoff already emitted (immutable); not applied anywhere
            self.seen_ids.add(rec["obs_id"])
            return "LATE_REJECTED", None
        self.seen_ids.add(rec["obs_id"])
        self.counters["accepted"] += 1
        if rec["kind"] in ("sensor_ready", "sensor_gap"):
            self.sens_rec[rec["sensor_id"]].append((rec["event_time_ns"], av, rec["kind"]))
            return "ACCEPTED", None
        p = {"ts": rec["event_time_ns"], "avail": av, "unc": av, "raw_avail": rec["availability_time_ns"],
             "src": rec.get("src"), "dst": rec.get("dst"), "proto": rec.get("proto"), "sp": rec.get("sport"), "dp": rec.get("dport"),
             "flags": rec.get("flags"), "iplen": rec.get("ip_len") or 0, "l4pay": rec.get("l4_payload_len") or 0, "oid": rec["obs_id"]}
        self.store.add(p)
        self._n += 1
        heapq.heappush(self.pending, (av, p["ts"], p["oid"], self._n, p))
        return "ACCEPTED", None

    # ---------------- sensor intervals (known at cutoff c: records with availability <= c) ----------------
    def _intervals(self, c):
        ivs = {}
        for s, recs in self.sens_rec.items():
            known = sorted((et, k) for et, av, k in recs if av <= c)
            iv, start = [], None
            for et, k in known:
                if k == "sensor_ready" and start is None:
                    start = et
                elif k == "sensor_gap" and start is not None:
                    iv.append((start, et)); start = None
            if start is not None:
                iv.append((start, max(c, start)))
            ivs[s] = iv
        return ivs

    # ---------------- cutoff processing ----------------
    def advance_to(self, now_ns):
        """emit snapshots for every grid cutoff k*S (epoch aligned) with U0 < k*S <= now_ns not yet emitted. Returns new snapshots."""
        out = []
        starts = [(et, av) for recs in self.sens_rec.values() for et, av, k in recs if k == "sensor_ready"]
        if not starts:
            return out
        u0 = min(et for et, av in starts)
        k = (u0 // self.S + 1) if self.last_cutoff is None else (self.last_cutoff // self.S + 1)
        while k * self.S <= now_ns:
            c = k * self.S
            snap = self._cutoff(c)
            if snap is not None:
                out.append(snap)
            self.last_cutoff = c
            k += 1
        return out

    def _cutoff(self, c):
        ivs = self._intervals(c)
        full_start = [iv[0][0] for iv in ivs.values() if iv]
        t0 = max(full_start) if len(full_start) == len(self.sensors) else None
        if t0 is not None and self.t0 is None and t0 <= c:
            self.t0 = t0
            self.twin = Twin(self.ctx, t0)
            self.hist = HistCum()
        # drain pending (availability <= c) into Twin/HIST in availability order; packets with ts < t0 are never applied
        applied = []
        if self.twin is not None and c >= self.t0:
            self.twin.advance(c)
        while self.twin is not None and self.pending and self.pending[0][0] <= c:
            _, ts, oid, _n, p = heapq.heappop(self.pending)
            if p["avail"] > c:
                raise CausalityViolation("applying observation with availability after cutoff")
            if self.twin is not None and ts >= self.t0:
                self.twin.apply(p, p["avail"])
                self.hist.apply(p)
                applied.append(p)
        rows, mask, cls, hp = history_r2(self.replay, ivs, c, self.win, self.assets)
        twin_state = None
        if self.twin is not None and c >= self.t0:
            twin_state = self.twin.snapshot(c)
        span = (self.t0 is not None)
        twin_valid = cls == "FULL" and span and twin_state is not None
        incl = [p for p in hp]
        body = {
            "schema_version": "e9r2.cutoff_snapshot/1", "opaque_run_id": self.run_id,
            "cutoff_ns": c, "t0_ns": self.t0 if self.t0 is not None else 0, "window": "W_E", "bin_s": 1, "history_s": 5, "stride_s": 1, "horizon_s": 5,
            "obs_class": cls, "bin_mask": list(mask), "n_obs_included": len(incl),
            "max_availability_ns": max([p["avail"] for p in incl], default=0), "max_event_ns": max([p["ts"] for p in incl], default=0),
            "max_uncertainty_upper_ns": max([p["unc"] for p in incl], default=0),
            "prov_chain_sha256": twin_state[5]["chain"] if twin_state is not None else ZERO_HASH}
        if not (body["max_availability_ns"] <= c and body["max_event_ns"] <= c and body["max_uncertainty_upper_ns"] <= c):
            raise CausalityViolation("snapshot contains observation after cutoff")      # explicit (must survive python -O)
        body["snapshot_sha256"] = chash(body)
        snap = {"body": body, "feats": rows, "twin": twin_state, "twin_valid": bool(twin_valid),
                "hist": self.hist.vec() if (self.hist is not None) else None,
                "slot": twin_state[3] if twin_state else None, "slot_defined": twin_state[4] if twin_state else None}
        self.snapshots.append(snap)
        return snap
