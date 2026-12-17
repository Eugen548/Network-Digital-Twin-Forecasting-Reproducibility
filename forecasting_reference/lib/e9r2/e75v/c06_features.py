# c06_features.py - component 6: per-bin feature extraction from usable packet headers.
# Window-local state only (new_flows, failed_conn); no absolute time, no bin index, no run identity.
SYN, FIN, RST, PSH, ACK = 0x02, 0x01, 0x04, 0x08, 0x10

F1_COLUMNS = (
    "pkt_count", "byte_count", "wire_len_mean", "wire_len_max", "payload_len_sum", "payload_pkt_frac",
    "tcp_syn", "tcp_synack", "tcp_rst", "tcp_fin", "tcp_psh",
    "uniq_src", "uniq_dst", "uniq_dst_port", "new_flows", "failed_conn", "iat_mean_ms", "iat_min_ms",
    "svc_22", "svc_80", "svc_443", "svc_other_low", "svc_other_high",
    "asset_pkts_A0", "asset_pkts_A1",
)


def bin_features(pk, seen_flows, assets):
    """pk: usable packets of one bin (ts order). seen_flows: set of 5-tuples already seen earlier in
    the same example window (mutated). assets: static asset ips (A0, A1). Returns tuple aligned to F1_COLUMNS."""
    n = len(pk)
    if n == 0:
        return (0.0,) * len(F1_COLUMNS)
    bc = sum(p["iplen"] for p in pk)
    wmax = max(p["iplen"] for p in pk)
    pay = sum(p["l4pay"] for p in pk)
    payn = sum(1 for p in pk if p["l4pay"] > 0)
    syn = synack = rst = fin = psh = 0
    srcs, dsts, dports = set(), set(), set()
    newf = 0
    pend = {}
    failed = 0
    svc = [0, 0, 0, 0, 0]
    a_cnt = [0] * len(assets)
    for p in pk:
        fl = p["flags"]
        if p["src"] is not None:
            srcs.add(p["src"])
            dsts.add(p["dst"])
            for ai, a in enumerate(assets):
                if p["src"] == a or p["dst"] == a:
                    a_cnt[ai] += 1
        if p["proto"] in (6, 17) and p["sp"] is not None:
            ft = (p["proto"],) + tuple(sorted(((p["src"], p["sp"]), (p["dst"], p["dp"]))))
            if ft not in seen_flows:
                seen_flows.add(ft)
                newf += 1
            sport = min(p["sp"], p["dp"])
            if sport == 22:
                svc[0] += 1
            elif sport == 80:
                svc[1] += 1
            elif sport == 443:
                svc[2] += 1
            elif sport < 1024:
                svc[3] += 1
            else:
                svc[4] += 1
        if fl is not None:
            if fl & SYN and not fl & ACK:
                syn += 1
                dports.add((p["dst"], p["dp"]))
                pend[(p["src"], p["sp"], p["dst"], p["dp"])] = 1
            if fl & SYN and fl & ACK:
                synack += 1
            if fl & RST:
                rst += 1
                k = (p["dst"], p["dp"], p["src"], p["sp"])
                if pend.pop(k, None):
                    failed += 1
            if fl & FIN:
                fin += 1
            if fl & PSH:
                psh += 1
    if n >= 2:
        iats = [(pk[i + 1]["ts"] - pk[i]["ts"]) / 1e6 for i in range(n - 1)]
        iat_mean, iat_min = sum(iats) / len(iats), min(iats)
    else:
        iat_mean = iat_min = 0.0
    return (float(n), float(bc), bc / n, float(wmax), float(pay), payn / n,
            float(syn), float(synack), float(rst), float(fin), float(psh),
            float(len(srcs)), float(len(dsts)), float(len(dports)), float(newf), float(failed), iat_mean, iat_min,
            float(svc[0]), float(svc[1]), float(svc[2]), float(svc[3]), float(svc[4])) + tuple(float(x) for x in a_cnt)
