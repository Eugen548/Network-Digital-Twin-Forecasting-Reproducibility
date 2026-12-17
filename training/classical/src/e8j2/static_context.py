"""D-E8-01 static context for F1/F2 (design, builder, verification; no training). ASCII.
Static facts are constant for every row and run, so a constant vector adds no per-row information. They are given to the Transformer as
TOKENS (entity + relation). F1: entity tokens carry asset identity (id embedding in the model) and service sets; relation tokens carry
zone, asset and port flags. F2: identity-neutral: no entity features at all (the model uses learned slot tokens), relation tokens carry only
the source-zone one-hot (no asset, no port). Consequence (protocol): TF_static under F2 is a PLACEBO control, not evidence for H2.
The fact table is a SPEC supplied at run time (from the release's static inventory); nothing is hard-coded here as a data claim."""
import numpy as np

PORT_VOCAB = [22, 80, 443, 18080]


class StaticSpec:
    def __init__(self, assets, zones, edges):
        """assets: ordered list of {"id": str, "services": [ports]} (order = slot/asset order of the release); zones: list of str;
        edges: list of (zone, asset_id, port)."""
        self.assets, self.zones, self.edges = assets, zones, edges
        ids = [a["id"] for a in assets]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate asset ids")
        for z, a, p in edges:
            if z not in zones or a not in ids:
                raise ValueError("edge references unknown zone/asset: %s" % ((z, a, p),))


def build(spec, profile, drop_service_sets=False, drop_rel_ports=False, identity=None):
    """Returns (static_ent [A,len(PORT_VOCAB)] float32 or None, static_rel [E,Dr] float32, info).
    identity=None -> F1: True, F2: False. drop_* are the architecture-wide ablation switches (A_PORT)."""
    if profile not in ("F1", "F2") and not profile.startswith("F1_minus"):
        raise ValueError("profile")
    ident = (profile != "F2") if identity is None else identity
    Z = {z: i for i, z in enumerate(spec.zones)}
    A = {a["id"]: i for i, a in enumerate(spec.assets)}
    ent = None
    if ident:
        ent = np.zeros((len(spec.assets), len(PORT_VOCAB)), np.float32)
        if not drop_service_sets:
            for i, a in enumerate(spec.assets):
                for p in a["services"]:
                    if p in PORT_VOCAB:
                        ent[i, PORT_VOCAB.index(p)] = 1.0
    if ident:
        cols = len(spec.zones) + len(spec.assets) + (0 if drop_rel_ports else len(PORT_VOCAB))
    else:
        cols = len(spec.zones)
    rel = np.zeros((len(spec.edges), cols), np.float32)
    for k, (z, a, p) in enumerate(spec.edges):
        rel[k, Z[z]] = 1.0
        if ident:
            rel[k, len(spec.zones) + A[a]] = 1.0
            if not drop_rel_ports and p in PORT_VOCAB:
                rel[k, len(spec.zones) + len(spec.assets) + PORT_VOCAB.index(p)] = 1.0
    info = {"profile": profile, "identity": bool(ident), "d_ent": None if ent is None else int(ent.shape[1]), "d_rel": int(rel.shape[1]),
            "n_entity": len(spec.assets), "n_rel": len(spec.edges), "row_invariant": True,
            "carries": {"asset_identity": bool(ident), "service_sets": bool(ident and not drop_service_sets), "relation_ports": bool(ident and not drop_rel_ports), "zones": True}}
    return ent, rel, info


def info_for_model(spec, profile, **kw):
    ent, rel, info = build(spec, profile, **kw)
    return {"d_static": info["d_ent"] or 4, "d_rel": info["d_rel"], "n_entity": info["n_entity"], "n_rel": info["n_rel"]}
