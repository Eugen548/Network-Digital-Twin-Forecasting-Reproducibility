# c11_twin.py - component 11: (B) static context + (C) causal Digital-Twin state replay.
# The twin is updated ONLY from observation packets of the profile's sensors whose availability time
# (ts for R0, ts+d for R1) is <= the query cutoff. GT, control zone, schedule metadata and experimental
# roles are never read here. Initial state at replay start T0 (= first instant all profile sensors are active)
# is the explicit static baseline with zero dynamic counters (ASSUMED_INITIAL_STATE; no history invented).
import math, hashlib, json

HALF_LIFE_S = 10.0
LAM = math.log(2.0) / HALF_LIFE_S
SESSION_IDLE_NS = 30 * 10**9
AGE_CAP_S = 60.0
SCAN_WIN_NS = 10 * 10**9
SCAN_PORTS = 3
SYN, FIN, RST, ACK = 0x02, 0x01, 0x04, 0x10

DTN_COLUMNS = ("svc_static_count", "peers_in_seen", "syn_in_rate", "ports_probed", "scan_flag", "failed_in_rate",
               "open_sessions", "established_ever", "bytes_in_rate_log1p", "bytes_out_rate_log1p",
               "outbound_init_rate", "outbound_init_ever", "last_in_age_s", "last_out_age_s")
DTZ_COLUMNS = ("peers_in_nonprod_seen", "syn_in_nonprod_rate", "bytes_in_nonprod_rate_log1p")
GLOBAL_COLUMNS = ("fresh_age_s", "peers_total_seen")


class PostCutoffObservation(Exception):
    pass


def load_static(path):
    b = open(path, "rb").read()
    ctx = json.loads(b)
    return ctx, hashlib.sha256(b).hexdigest()


def _in_cidr(ip, cidr):
    net, bits = cidr.split("/")
    a = [int(x) for x in ip.split(".")]
    n = [int(x) for x in net.split(".")]
    ai = (a[0] << 24) | (a[1] << 16) | (a[2] << 8) | a[3]
    ni = (n[0] << 24) | (n[1] << 16) | (n[2] << 8) | n[3]
    m = (0xFFFFFFFF << (32 - int(bits))) & 0xFFFFFFFF
    return (ai & m) == (ni & m)


class Ewma:
    __slots__ = ("v", "t")

    def __init__(self):
        self.v, self.t = 0.0, None

    def add(self, t, x):
        if self.t is not None:
            self.v *= math.exp(-LAM * (t - self.t) / 1e9)
        self.v += x
        self.t = t

    def at(self, t):
        if self.t is None:
            return 0.0
        return self.v * math.exp(-LAM * (t - self.t) / 1e9) * LAM   # per-second rate scale


class Twin:
    def __init__(self, ctx, t0):
        self.ctx = ctx
        self.assets = [a["ip"] for a in ctx["assets"]]
        self.svc = [set(a["services_tcp"]) for a in ctx["assets"]]
        self.prod = [z["cidr"] for z in ctx["zones"] if z["zone"] == "Z_PROD"]
        self.t0 = t0
        self.limit = t0
        self.version = 0
        self.chain = hashlib.sha256(b"paper1-etapa75-twin-v01|init").hexdigest()
        self.last_avail = None
        self.peer_ids = {}            # anonymised peers by first-seen order (relations kept in provenance)
        A = len(self.assets)
        self.peers_in = [set() for _ in range(A)]
        self.peers_in_np = [set() for _ in range(A)]
        self.syn_in = [Ewma() for _ in range(A)]
        self.syn_in_np = [Ewma() for _ in range(A)]
        self.failed = [Ewma() for _ in range(A)]
        self.bin_ = [Ewma() for _ in range(A)]
        self.bin_np = [Ewma() for _ in range(A)]
        self.bout = [Ewma() for _ in range(A)]
        self.oinit = [Ewma() for _ in range(A)]
        self.oinit_ever = [0] * A
        self.ports = [set() for _ in range(A)]
        self.scan_q = [[] for _ in range(A)]
        self.scan = [0] * A
        self.sess = [dict() for _ in range(A)]
        self.est_ever = [0] * A
        self.last_in = [None] * A
        self.last_out = [None] * A
        self.last_in_syn = [None] * A
        self.pend = {}

    def advance(self, c):
        if c < self.limit:
            raise ValueError("twin cannot move backwards")
        self.limit = c

    def apply(self, p, avail):
        if avail > self.limit:
            raise PostCutoffObservation("avail %d > cutoff %d" % (avail, self.limit))
        if p["src"] is None:
            return
        src, dst, fl = p["src"], p["dst"], p["flags"]
        hit = False
        for peer in (src, dst):
            if peer not in self.assets and peer not in self.peer_ids:
                self.peer_ids[peer] = len(self.peer_ids)
        for ai, ip in enumerate(self.assets):
            if dst == ip:
                hit = True
                nonprod = not any(_in_cidr(src, cz) for cz in self.prod)
                self.peers_in[ai].add(src)
                self.bin_[ai].add(avail, p["iplen"])
                self.last_in[ai] = avail
                if nonprod:
                    self.peers_in_np[ai].add(src)
                    self.bin_np[ai].add(avail, p["iplen"])
                if fl is not None and fl & SYN and not fl & ACK:
                    self.syn_in[ai].add(avail, 1.0)
                    if nonprod:
                        self.syn_in_np[ai].add(avail, 1.0)
                    self.ports[ai].add(p["dp"])
                    self.last_in_syn[ai] = avail
                    q = self.scan_q[ai]
                    q.append((avail, p["dp"]))
                    while q and q[0][0] < avail - SCAN_WIN_NS:
                        q.pop(0)
                    if len(set(x[1] for x in q)) >= SCAN_PORTS:
                        self.scan[ai] = 1
                    self.pend[(src, p["sp"], dst, p["dp"])] = ai
                if fl is not None and fl & (FIN | RST):
                    self.sess[ai].pop((src, p["sp"], p["dp"]), None)
                elif (src, p["sp"], p["dp"]) in self.sess[ai]:
                    self.sess[ai][(src, p["sp"], p["dp"])] = avail
            if src == ip:
                hit = True
                self.bout[ai].add(avail, p["iplen"])
                self.last_out[ai] = avail
                if fl is not None:
                    if fl & SYN and not fl & ACK:
                        self.oinit[ai].add(avail, 1.0)
                        self.oinit_ever[ai] = 1
                    if fl & SYN and fl & ACK and p["sp"] in self.svc[ai]:
                        self.sess[ai][(dst, p["dp"], p["sp"])] = avail
                        self.est_ever[ai] = 1
                    if fl & RST:
                        if self.pend.pop((dst, p["dp"], src, p["sp"]), None) is not None:
                            self.failed[ai].add(avail, 1.0)
                        self.sess[ai].pop((dst, p["dp"], p["sp"]), None)
                    elif fl & FIN:
                        self.sess[ai].pop((dst, p["dp"], p["sp"]), None)
                    elif (dst, p["dp"], p["sp"]) in self.sess[ai]:
                        self.sess[ai][(dst, p["dp"], p["sp"])] = avail
        if hit:
            self.version += 1
            d = "%d|%d|%s|%s|%s|%d" % (avail, p["ts"], self.assets.index(dst) if dst in self.assets else -1,
                                       self.assets.index(src) if src in self.assets else -1, fl, p["iplen"])
            self.chain = hashlib.sha256((self.chain + "|" + d).encode()).hexdigest()
            self.last_avail = avail

    def _open(self, ai, c):
        return sum(1 for v in self.sess[ai].values() if c - v <= SESSION_IDLE_NS)

    def snapshot(self, c):
        if c != self.limit:
            raise ValueError("snapshot only at the current cutoff")
        if self.last_avail is not None and self.last_avail > c:
            raise PostCutoffObservation("state contains post-cutoff observation")
        age = lambda t: AGE_CAP_S if t is None else min(AGE_CAP_S, (c - t) / 1e9)
        dtn, dtz = [], []
        for ai in range(len(self.assets)):
            dtn.append((float(len(self.svc[ai])), float(min(8, len(self.peers_in[ai]))), self.syn_in[ai].at(c),
                        float(min(16, len(self.ports[ai]))), float(self.scan[ai]), self.failed[ai].at(c),
                        float(min(16, self._open(ai, c))), float(self.est_ever[ai]),
                        math.log1p(self.bin_[ai].at(c)), math.log1p(self.bout[ai].at(c)),
                        self.oinit[ai].at(c), float(self.oinit_ever[ai]), age(self.last_in[ai]), age(self.last_out[ai])))
            dtz.append((float(min(8, len(self.peers_in_np[ai]))), self.syn_in_np[ai].at(c), math.log1p(self.bin_np[ai].at(c))))
        glob = (age(self.last_avail), float(min(8, len(self.peer_ids))))
        # causal slot order: assets by most recent inbound SYN (desc); undefined if none contacted yet
        contacted = [ai for ai in range(len(self.assets)) if self.last_in_syn[ai] is not None]
        if contacted:
            order = sorted(contacted, key=lambda ai: (-self.last_in_syn[ai], ai))
            order += [ai for ai in range(len(self.assets)) if ai not in order]
            slot = order
            slot_defined = True
        else:
            slot = list(range(len(self.assets)))
            slot_defined = False
        prov = {"version": self.version, "chain": self.chain, "last_applied_avail_ns": self.last_avail,
                "replay_start_ns": self.t0, "cutoff_ns": c, "peers_first_seen": len(self.peer_ids)}
        return dtn, dtz, glob, slot, slot_defined, prov


def replay_twin(ctx, merged, t0, cutoffs, d):
    """offline causal replay; yields per cutoff (cutoff, snapshot). Packets with ts < t0 are not applied
    (sensors not all active). Packets are applied in availability order (ts+d)."""
    tw = Twin(ctx, t0)
    i = 0
    n = len(merged)
    out = {}
    for c in sorted(cutoffs):
        if c < t0:
            continue
        tw.advance(c)
        while i < n and merged[i]["ts"] + d <= c:
            if merged[i]["ts"] >= t0:
                tw.apply(merged[i], merged[i]["ts"] + d)
            i += 1
        out[c] = tw.snapshot(c)
    return out
