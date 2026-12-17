"""Model skeletons for the J2 S1 smoke test (CPU only, synthetic data). NOT trained models.

Parameter conventions are chosen so that TF_noDT / GRU / LSTM counts equal the analytic table of the J1 protocol exactly:
  TF: Linear(F,d) + learned positions (T+1,d) + 1 type embedding + CLS + L x pre-LN encoder layer(d, ffn) + final LN + single Linear head.
  GRU/LSTM: recurrent stack + single Linear head on the last state.
Head layout (columns of the single linear head): [event(1) | stage(S) | target(2) | hazard(K)].
"""
import math
import torch
from torch import nn
import torch.nn.functional as Fn


class Heads:
    def __init__(self, n_stage, K, n_target=2):
        self.n_stage, self.K, self.n_target = n_stage, K, n_target
        self.out = 1 + n_stage + n_target + K

    def split(self, y):
        a = 1
        b = a + self.n_stage
        c = b + self.n_target
        return y[:, 0], y[:, a:b], y[:, b:c], y[:, c:]


class GRUNet(nn.Module):
    def __init__(self, fin, h, layers, heads, dropout=0.0, kind="gru"):
        super().__init__()
        cls = nn.GRU if kind == "gru" else nn.LSTM
        self.rnn = cls(fin, h, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(h, heads.out)
        self.heads = heads

    def forward(self, x, twin_nodes=None, twin_global=None):
        o, _ = self.rnn(x)
        return self.head(o[:, -1])


class TFNet(nn.Module):
    """Telemetry tokens (+ optional static entity/relation tokens, + optional DT-N node/global tokens).
    mode: 'noDT' | 'static' | 'DT'. profile: 'F1' (asset identity embeddings allowed) | 'F2' (identity-neutral slot tokens)."""

    def __init__(self, fin, T, d, ffn, layers, nhead, heads, mode="noDT", profile="F1", dropout=0.1,
                 n_entity=2, d_static=4, n_rel=3, d_rel=3, d_twin=12, d_glob=2):
        super().__init__()
        self.mode, self.profile, self.T, self.d = mode, profile, T, d
        n_type = {"noDT": 1, "static": 3, "DT": 5}[mode]
        self.inp = nn.Linear(fin, d)
        self.pos = nn.Parameter(torch.zeros(T + 1, d))
        self.typ = nn.Embedding(n_type, d)
        self.cls = nn.Parameter(torch.zeros(d))
        layer = nn.TransformerEncoderLayer(d, nhead, ffn, dropout=dropout, batch_first=True, norm_first=True, activation="relu")
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, heads.out)
        self.heads = heads
        nn.init.normal_(self.pos, std=0.02)
        nn.init.normal_(self.cls, std=0.02)
        if mode in ("static", "DT"):
            self.ent_proj = nn.Linear(d_static, d) if profile == "F1" else None
            self.ent_id = nn.Embedding(n_entity, d) if profile == "F1" else None   # F1 only: legitimate asset identity
            self.slot_tok = nn.Parameter(torch.zeros(n_entity, d)) if profile == "F2" else None  # F2: identity-neutral learned slot tokens
            self.rel_proj = nn.Linear(d_rel, d)
            self.n_entity, self.n_rel = n_entity, n_rel
        if mode == "DT":
            self.node_proj = nn.Linear(d_twin, d)
            self.glob_proj = nn.Linear(d_glob, d)

    def forward(self, x, twin_nodes=None, twin_global=None, static_ent=None, static_rel=None):
        B = x.shape[0]
        toks = [self.cls.expand(B, 1, self.d), self.inp(x)]
        seq = torch.cat(toks, dim=1) + self.pos.unsqueeze(0) + self.typ.weight[0]
        extra = []
        if self.mode in ("static", "DT"):
            if self.profile == "F1":
                ids = torch.arange(self.n_entity)
                e = self.ent_proj(static_ent.expand(B, -1, -1) if static_ent.dim() == 3 else static_ent.unsqueeze(0).expand(B, -1, -1)) + self.ent_id(ids) + self.typ.weight[1]
            else:
                e = self.slot_tok.unsqueeze(0).expand(B, -1, -1) + self.typ.weight[1]
            r = self.rel_proj(static_rel.unsqueeze(0).expand(B, -1, -1) if static_rel.dim() == 2 else static_rel) + self.typ.weight[2]
            extra += [e, r]
        if self.mode == "DT":
            extra.append(self.node_proj(twin_nodes) + self.typ.weight[3])
            extra.append(self.glob_proj(twin_global).unsqueeze(1) + self.typ.weight[4])
        if extra:
            seq = torch.cat([seq] + extra, dim=1)
        h = self.norm(self.enc(seq))
        return self.head(h[:, 0])


# ---------------------------------------------------------------- masked multi-task losses
def masked_mean(l, m):
    m = m.to(l.dtype)
    return (l * m).sum() / m.sum().clamp(min=1.0)


def multitask_loss(heads, out, y, weights=None):
    """y: dict with event[B] float, m_event[B], stage[B] long (observed-class index), m_stage[B], target[B] long, m_target[B],
    tte_t[B] float, tte_e[B] long, m_tte[B], b (bin width). Per-task loss normalised by the number of eligible rows; equal weights."""
    ev, st, tg, hz = heads.split(out)
    parts = {}
    parts["event"] = masked_mean(Fn.binary_cross_entropy_with_logits(ev, y["event"].float(), reduction="none"), y["m_event"])
    parts["stage"] = masked_mean(Fn.cross_entropy(st, y["stage"].clamp(min=0), reduction="none"), y["m_stage"])
    parts["target"] = masked_mean(Fn.cross_entropy(tg, y["target"].clamp(min=0), reduction="none"), y["m_target"])
    K = hz.shape[1]
    b = y["b"]
    kb = torch.clamp(torch.ceil(y["tte_t"] / b - 1e-9).long(), 1, K)
    mb = torch.clamp(torch.floor(y["tte_t"] / b + 1e-9).long(), 0, K)
    lh = Fn.logsigmoid(hz)
    l1 = Fn.logsigmoid(-hz)
    j = torch.arange(1, K + 1).unsqueeze(0)
    ev_loss = -lh.gather(1, (kb - 1).unsqueeze(1)).squeeze(1) - (l1 * (j < kb.unsqueeze(1)).to(l1.dtype)).sum(1)
    ce_loss = -(l1 * (j <= mb.unsqueeze(1)).to(l1.dtype)).sum(1)
    nll = torch.where(y["tte_e"] == 1, ev_loss, ce_loss)
    parts["tte"] = masked_mean(nll, y["m_tte"])
    w = weights or {k: 1.0 for k in parts}
    total = sum(w[k] * parts[k] for k in parts)
    return total, parts


def n_params(model):
    return sum(p.numel() for p in model.parameters())
