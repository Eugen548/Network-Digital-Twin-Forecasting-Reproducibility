# c07_profiles.py - component 7: F1/F2 profiles and ablation column sets (views over ONE feature store).
from .c06_features import F1_COLUMNS

F2_COLUMNS = ("pkt_count", "tcp_syn", "tcp_synack", "tcp_rst", "tcp_fin", "tcp_psh",
              "uniq_src", "uniq_dst", "uniq_dst_port", "new_flows", "failed_conn", "iat_mean_ms", "iat_min_ms")
F2_FORBIDDEN = ("byte_count", "wire_len_mean", "wire_len_max", "payload_len_sum", "payload_pkt_frac",
                "svc_22", "svc_80", "svc_443", "svc_other_low", "svc_other_high", "asset_pkts_A0", "asset_pkts_A1")
ABLATIONS = {
    "A_IP": ("asset_pkts_A0", "asset_pkts_A1"),
    "A_PORT": ("svc_22", "svc_80", "svc_443", "svc_other_low", "svc_other_high"),
    "A_SIZE": ("byte_count", "wire_len_mean", "wire_len_max", "payload_len_sum", "payload_pkt_frac"),
    # HTTP-family observable proxies (ports 80/443/18080 and payload-bearing share); defined from observable
    # header fields only. Never uses benign/attack provenance.
    "A_BENIGN_HTTP": ("svc_80", "svc_443", "svc_other_high", "payload_len_sum", "payload_pkt_frac"),
}
HTTP_FAMILY_PORTS = (80, 443, 18080)


def column_sets():
    idx = {c: i for i, c in enumerate(F1_COLUMNS)}
    out = {"F1": list(range(len(F1_COLUMNS))), "F2": [idx[c] for c in F2_COLUMNS]}
    for k, rem in ABLATIONS.items():
        out["F1_minus_" + k] = [i for c, i in idx.items() if c not in rem]
    assert not set(out["F2"]) & set(idx[c] for c in F2_FORBIDDEN)
    return out


def http_only_slice(history_packets):
    """evaluation slice flag from observable headers only: 1 if the usable history has >=1 packet and every
    TCP/UDP packet has a service-side port in HTTP_FAMILY_PORTS and there is no non-TCP/UDP packet."""
    if not history_packets:
        return 0
    for p in history_packets:
        if p["proto"] not in (6, 17) or p["sp"] is None:
            return 0
        if min(p["sp"], p["dp"]) not in HTTP_FAMILY_PORTS and max(p["sp"], p["dp"]) not in HTTP_FAMILY_PORTS:
            return 0
    return 1


def service_only_slice(history_packets, assets, services_union):
    """J3 revision of the benign/HTTP slice (D5), observable headers + static context only:
    1 if the usable history has >=1 packet, every packet is TCP between some endpoint and a static asset on a
    service-side port in the static service set, no SYN targets a non-service port, and no SYN is answered by RST."""
    if not history_packets:
        return 0
    pend = set()
    for p in history_packets:
        if p["proto"] != 6 or p["sp"] is None:
            return 0
        if p["src"] in assets and p["sp"] in services_union:
            pass
        elif p["dst"] in assets and p["dp"] in services_union:
            pass
        else:
            return 0
        fl = p["flags"] or 0
        if fl & 0x02 and not fl & 0x10:
            pend.add((p["src"], p["sp"], p["dst"], p["dp"]))
        if fl & 0x04 and (p["dst"], p["dp"], p["src"], p["sp"]) in pend:
            return 0
    return 1
