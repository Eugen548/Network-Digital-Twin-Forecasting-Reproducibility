"""D-E8 ablations A_IP / A_PORT / A_SIZE / A_BENIGN_HTTP, two variants (order par.14). ASCII.
telemetry_only : the FROZEN profile F1_minus_A_X on the telemetry tokens only.
architecture_wide : additionally close the reintroduction channels (DT-N columns / view, static identity, static service sets, relation ports, HIST_SUM terms).
Channel names refer to DT-N columns of the FROZEN dtn_columns_order and to ModelBatch(twin_drop=...) support in the J1 loader."""
DTN_COLS = ["svc_static_count", "peers_in_seen", "syn_in_rate", "ports_probed", "scan_flag", "failed_in_rate", "open_sessions", "established_ever",
            "bytes_in_rate_log1p", "bytes_out_rate_log1p", "outbound_init_rate", "outbound_init_ever", "last_in_age_s", "last_out_age_s"]

ABLATIONS = {
    "A_IP": {"profile": "F1_minus_A_IP", "removed_telemetry": ["asset_pkts_A0", "asset_pkts_A1"],
             "arch_wide": {"twin_view": "DTN_F2_slot_view", "twin_drop": [], "static_identity": False, "static_service_sets": True, "static_rel_ports": True,
                           "hist_sum_drop": ["asset_pkts_*"], "note": "slot view is asset-order free and already excludes svc_static_count"}},
    "A_PORT": {"profile": "F1_minus_A_PORT", "removed_telemetry": ["svc_22", "svc_80", "svc_443", "svc_other_low", "svc_other_high"],
               "arch_wide": {"twin_view": None, "twin_drop": ["svc_static_count", "ports_probed"], "static_identity": True, "static_service_sets": False, "static_rel_ports": False,
                             "hist_sum_drop": ["svc_*", "ports_*", "uniq_dst_port*"], "note": "uniq_dst_port stays in telemetry (not in the A_PORT removal list); reported as residual port information"}},
    "A_SIZE": {"profile": "F1_minus_A_SIZE", "removed_telemetry": ["byte_count", "wire_len_mean", "wire_len_max", "payload_len_sum", "payload_pkt_frac"],
               "arch_wide": {"twin_view": None, "twin_drop": ["bytes_in_rate_log1p", "bytes_out_rate_log1p"], "static_identity": True, "static_service_sets": True, "static_rel_ports": True,
                             "hist_sum_drop": ["byte_*", "wire_len_*", "payload_*"], "note": ""}},
    "A_BENIGN_HTTP": {"profile": "F1_minus_A_BENIGN_HTTP", "removed_telemetry": ["svc_80", "svc_443", "svc_other_high", "payload_len_sum", "payload_pkt_frac"],
                      "arch_wide": {"twin_view": None, "twin_drop": ["established_ever", "peers_in_seen", "last_in_age_s", "bytes_in_rate_log1p", "bytes_out_rate_log1p"],
                                    "static_identity": True, "static_service_sets": True, "static_rel_ports": True, "hist_sum_drop": ["svc_80*", "svc_443*", "payload_*"],
                                    "stratify_by_configuration": {"high_benign_concurrency": ["C1", "C3", "C5"], "low": ["C2", "C4", "C6"]},
                                    "note": "BEST EFFORT: benign-concurrency proxies remain through other columns; protocol rule = report as not cleanly removable and stratify"}},
}
CLAIM_RULE = "independence from a proxy is claimed only if the architecture-wide variant keeps the effect"


def reintroduction_check(name, profile_cols, dtn_view_cols):
    """Returns the list of reintroduction channels still open in the architecture-wide variant (empty = all closed by construction)."""
    a = ABLATIONS[name]
    aw = a["arch_wide"]
    view = aw["twin_view"]
    still = []
    cols = list(dtn_view_cols[view] if view else dtn_view_cols["DTN_F1_asset_view"])
    cols = [c for c in cols if c not in aw["twin_drop"]]
    removed = set(a["removed_telemetry"])
    if set(profile_cols) & removed:
        still.append("telemetry profile still contains %s" % sorted(set(profile_cols) & removed))
    reint = {"A_IP": ["svc_static_count"], "A_PORT": ["svc_static_count", "ports_probed"], "A_SIZE": ["bytes_in_rate_log1p", "bytes_out_rate_log1p"],
             "A_BENIGN_HTTP": ["established_ever", "peers_in_seen", "last_in_age_s"]}[name]
    for c in reint:
        if c in cols:
            still.append("DT-N column %s present" % c)
    if name == "A_IP" and aw["twin_view"] != "DTN_F2_slot_view":
        still.append("asset-ordered DT-N view")
    if name == "A_IP" and aw["static_identity"]:
        still.append("static identity embeddings")
    if name == "A_PORT" and (aw["static_service_sets"] or aw["static_rel_ports"]):
        still.append("static service sets / relation ports")
    return still
