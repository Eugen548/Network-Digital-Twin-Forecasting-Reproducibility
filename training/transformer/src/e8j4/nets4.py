"""J4 Transformer variants for the Digital-Twin contribution test (IMPL-004 J4.2). CPU only. ASCII.
Modes (all share the J3 TF_noDT backbone: Linear(F,d)+positions(T+1)+CLS+pre-LN encoder+final LN+single linear head):
  noDT   M1: telemetry tokens only (bit-identical to J3 TFNet(mode='noDT') for the same seed).
  static M2: + static entity tokens (F1: id embedding + service-set features; F2: learned slot tokens = PLACEBO, D-E8-01) + static relation tokens.
  HIST   M3: + ONE token from the 11 frozen z-scored HIST_SUM columns (causal-memory comparator, D75-F05); no entity/relation state.
  DT     M4: static tokens (as M2) + DT-N node tokens (F1 asset view d=12, F2 slot view d=11) + global token (fresh_age_s, peers_total_seen).
Capacity-matched control (`ctrl=True`): identical parameters and token structure, but the per-row dynamic inputs (hist / twin nodes / twin global) are replaced by
zeros inside forward, so only the INFORMATION differs, not the capacity (M4_ctrl vs M4, M3_ctrl vs M3).
`static_zero=True` zeroes the static entity/relation features (M2 capacity control).
Static tensors are model buffers (row-invariant constants), so `forward(x, hist, twin_nodes, twin_global)` is all the trainer has to feed."""
import torch
from torch import nn

TYPE_IDX = {"tel": 0, "ent": 1, "rel": 2, "node": 3, "glob": 4, "hist": 1}
N_TYPE = {"noDT": 1, "static": 3, "HIST": 2, "DT": 5}


class TFNet4(nn.Module):
    def __init__(self, fin, T, d, ffn, layers, nhead, heads, mode="noDT", profile="F1", dropout=0.1, static=None, d_hist=11,
                 d_twin=None, d_glob=2, n_node=2, ctrl=False, static_zero=False, drop=(), twin_drop_n=0):
        super().__init__()
        if mode not in N_TYPE:
            raise ValueError("mode")
        if profile not in ("F1", "F2"):
            raise ValueError("profile")
        self.mode, self.profile, self.T, self.d, self.ctrl, self.static_zero = mode, profile, T, d, bool(ctrl), bool(static_zero)
        self.drop = tuple(drop)   # refit ablations: tokens/branches REMOVED (not zeroed): subset of {"static","nodes","glob"} (DT mode only)
        if set(self.drop) - {"static", "nodes", "glob"} or (self.drop and mode != "DT") or set(self.drop) >= {"nodes", "glob"}:
            raise ValueError("drop")
        self.heads = heads
        self.inp = nn.Linear(fin, d)
        self.pos = nn.Parameter(torch.zeros(T + 1, d))
        self.typ = nn.Embedding(N_TYPE[mode], d)
        self.cls = nn.Parameter(torch.zeros(d))
        layer = nn.TransformerEncoderLayer(d, nhead, ffn, dropout=dropout, batch_first=True, norm_first=True, activation="relu")
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, heads.out)
        nn.init.normal_(self.pos, std=0.02)
        nn.init.normal_(self.cls, std=0.02)
        self.has_static = mode in ("static", "DT") and "static" not in self.drop
        if self.has_static:
            if static is None:
                raise ValueError("static dict (ent, rel) required")
            ent, rel = static["ent"], static["rel"]
            if (profile == "F1") != (ent is not None):
                raise ValueError("F1 needs entity features, F2 must have none (identity-neutral)")
            self.n_entity = int(static["n_entity"])
            self.register_buffer("static_rel", torch.as_tensor(rel, dtype=torch.float32))
            self.rel_proj = nn.Linear(self.static_rel.shape[1], d)
            if profile == "F1":
                self.register_buffer("static_ent", torch.as_tensor(ent, dtype=torch.float32))
                self.ent_proj = nn.Linear(self.static_ent.shape[1], d)
                self.ent_id = nn.Embedding(self.n_entity, d)
            else:
                self.slot_tok = nn.Parameter(torch.zeros(self.n_entity, d))
        if mode == "HIST":
            self.hist_proj = nn.Linear(d_hist, d)
            self.d_hist = d_hist
        if mode == "DT":
            base = 12 if profile == "F1" else 11
            self.d_twin = d_twin or (base - twin_drop_n)
            if self.d_twin != base - twin_drop_n or twin_drop_n < 0:
                raise ValueError("DT-N view width must be 12 (F1 asset view) / 11 (F2 slot view) minus the architecture-wide ablation columns")
            if "nodes" not in self.drop:
                self.node_proj = nn.Linear(self.d_twin, d)
            if "glob" not in self.drop:
                self.glob_proj = nn.Linear(d_glob, d)
            self.n_node = n_node
            if profile == "F1" and "nodes" not in self.drop:
                self.node_id = nn.Embedding(n_node, d)   # F1 only: nodes are asset-ordered and a set-encoder cannot see order otherwise (D-J4-02)

    def forward(self, x, hist=None, twin_nodes=None, twin_global=None):
        B = x.shape[0]
        seq = torch.cat([self.cls.expand(B, 1, self.d), self.inp(x)], 1) + self.pos.unsqueeze(0) + self.typ.weight[0]
        extra = []
        if self.has_static:
            if self.profile == "F1":
                f = torch.zeros_like(self.static_ent) if self.static_zero else self.static_ent
                e = self.ent_proj(f) + self.ent_id(torch.arange(self.n_entity)) + self.typ.weight[1]
            else:
                e = self.slot_tok + self.typ.weight[1]
            r = self.static_rel
            r = self.rel_proj(torch.zeros_like(r) if self.static_zero else r) + self.typ.weight[2]
            extra += [e.unsqueeze(0).expand(B, -1, -1), r.unsqueeze(0).expand(B, -1, -1)]
        if self.mode == "HIST":
            if hist is None:
                raise ValueError("hist input required")
            h = torch.zeros_like(hist) if self.ctrl else hist
            extra.append((self.hist_proj(h) + self.typ.weight[1]).unsqueeze(1))
        if self.mode == "DT":
            if twin_nodes is None or twin_global is None:
                raise ValueError("twin inputs required")
            tn = torch.zeros_like(twin_nodes) if self.ctrl else twin_nodes
            tg = torch.zeros_like(twin_global) if self.ctrl else twin_global
            if "nodes" not in self.drop:
                nd = self.node_proj(tn) + self.typ.weight[3]
                if self.profile == "F1":
                    nd = nd + self.node_id(torch.arange(self.n_node))
                extra.append(nd)
            if "glob" not in self.drop:
                extra.append((self.glob_proj(tg) + self.typ.weight[4]).unsqueeze(1))
        if extra:
            seq = torch.cat([seq] + extra, 1)
        return self.head(self.norm(self.enc(seq))[:, 0])


def n_params(m):
    return sum(p.numel() for p in m.parameters())
