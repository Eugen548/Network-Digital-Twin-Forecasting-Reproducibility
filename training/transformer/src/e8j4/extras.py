"""Row-aligned extra inputs for M2/M3/M4 (IMPL-004). ASCII, numpy only.
All extras are aligned with `mt.row_idx` (window row indices of the union of the per-task J2 RowSets). Every task RowSet is built with need_twin=True, so every
row carries a valid twin; HIST_SUM is NaN only before T0 and such rows must not be in the population (checked, never imputed)."""
import json
import numpy as np

HIST_COLS = ["pkt_count", "tcp_syn", "tcp_synack", "tcp_rst", "tcp_fin", "tcp_psh", "new_flows", "failed_conn", "uniq_src", "uniq_dst", "uniq_dst_port"]


def static_from_json(sc, profile, drop_service_sets=False, drop_rel_ports=False):
    """sc: parsed static_context.json (schema paper1-etapa75-static-context-v01). Edges (D-J4-01, deterministic from the inventory): one edge per
    (zone in zones, asset, service port of the asset). Returns the dict TFNet4 expects, plus the SC.build info."""
    from e8j2 import static_context as SC
    assets = [{"id": a["asset_id"], "services": list(a["services_tcp"])} for a in sc["assets"]]
    zones = [z["zone"] for z in sc["zones"]]
    edges = [(z, a["id"], p) for z in zones for a in assets for p in a["services"]]
    spec = SC.StaticSpec(assets, zones, edges)
    ent, rel, info = SC.build(spec, profile, drop_service_sets=drop_service_sets, drop_rel_ports=drop_rel_ports)
    return {"ent": ent, "rel": rel, "n_entity": len(assets)}, info


def load_hist_params(path):
    p = json.load(open(path))
    cols = p["columns"]
    names = [c["name"] for c in cols]
    if names != HIST_COLS:
        raise ValueError("HIST_SUM param columns differ from the contract: %s" % names)
    mean = np.array([float(c["mean_log1p"]) for c in cols], np.float64)
    std = np.array([float(c["std_log1p"]) for c in cols], np.float64)
    const = np.array([bool(c["constant"]) for c in cols])
    return {"mean": mean, "std": std, "const": const}


def hist_z(raw, params):
    """raw [n,11] float32 (HIST_SUM raw) -> z float32 with the FROZEN training parameters (log1p, z-score). Constant training columns -> 0. NaN is an error."""
    if np.isnan(raw).any():
        raise ValueError("HIST_SUM NaN in an eligible row (before T0): rows must be excluded from the population, never imputed")
    z = (np.log1p(raw.astype(np.float64)) - params["mean"]) / np.where(params["const"] | (params["std"] <= 0), 1.0, params["std"])
    z[:, params["const"] | (params["std"] <= 0)] = 0.0
    return z.astype(np.float32)


def build_extras(win, mt, regime, profile, hist_raw_stacked=None, hist_params=None, twin_drop=(), hist_drop=()):
    """win: loader Window (training or stacked). mt: mtdata.MT. hist_raw_stacked: [N,6,11] aligned with win rows (training; or train+val stacked).
    Returns dict with arrays aligned with mt.row_idx: twin_nodes [n,A,d_twin], twin_global [n,2], hist [n,11] (if provided) and a coverage report."""
    ri = win.regimes.index(regime)
    n = len(mt.row_idx)
    nodes = glob = None
    seen = np.zeros(n, bool)
    pos = {int(r): i for i, r in enumerate(mt.row_idx)}
    for t in mt.tasks:
        rs = win.rows(t, regime, need_twin=True)
        ix = rs.idx
        sel = np.array([pos[int(r)] for r in ix], np.int64)
        mb = win.model_batch(rs, profile, True, twin_drop=tuple(twin_drop))
        if mb.twin_nodes is None or mb.twin_global is None:
            raise ValueError("no twin tensors")
        tw, tg = mb.twin_nodes, mb.twin_global
        if nodes is None:
            nodes = np.zeros((n,) + tw.shape[1:], np.float32)
            glob = np.zeros((n, tg.shape[1]), np.float32)
        new = ~seen[sel]
        nodes[sel[new]], glob[sel[new]] = tw[new], tg[new]
        if (~new).any() and not (np.array_equal(nodes[sel[~new]], tw[~new]) and np.array_equal(glob[sel[~new]], tg[~new])):
            raise ValueError("inconsistent twin inputs for the same row across tasks")
        seen[sel] = True
    if not seen.all():
        raise ValueError("rows without twin tensors")
    out = {"twin_nodes": nodes, "twin_global": glob, "report": {"n_rows": int(n), "twin_view_width": int(nodes.shape[-1]), "n_nodes": int(nodes.shape[1])}}
    if hist_raw_stacked is not None:
        raw = hist_raw_stacked[mt.row_idx, ri]
        out["report"]["hist_nan_rows"] = int(np.isnan(raw).any(1).sum())
        z = hist_z(raw, hist_params)
        if hist_drop:
            bad = [c for c in hist_drop if c not in HIST_COLS]
            if bad:
                raise ValueError("unknown HIST_SUM columns %s" % bad)
            z = z[:, [i for i, c in enumerate(HIST_COLS) if c not in hist_drop]]
            out["report"]["hist_dropped"] = list(hist_drop)
        out["hist"] = z
    return out
