"""CPU trainer for GRU / LSTM / Transformer-without-DT with the J2 multi-head masked loss (IMPL-003 par.5,6). torch, 1 thread. ASCII.
Fit on `fit` rows only; early stopping on `es` rows (inside CV: a grouped inner split of the fold's training part; final fit: the validation split);
class weights / pos_weight from the FIT rows. Never uses rows outside fit for gradient steps. Deterministic for a given seed on the same machine/threads."""
import copy, hashlib, itertools, time
import numpy as np
import torch
from torch import nn
from .mtdata import HEAD_TASKS

NN_GRID = {
    "GRU": {"h": [32, 64, 128], "layers": [1, 2], "dropout": [0.0, 0.1], "lr": [1e-3, 3e-3]},
    "LSTM": {"h": [32, 64, 128], "layers": [1, 2], "dropout": [0.0, 0.1], "lr": [1e-3, 3e-3]},
    "TF_noDT": {"d": [32, 64], "layers": [1, 2], "nhead": [2, 4], "dropout": [0.1, 0.2], "lr": [5e-4, 1e-3]},
}
MAX_CAND = 8
BATCH, WD, MAX_EPOCHS, PATIENCE = 256, 1e-4, 150, 10
SEEDS = [11, 23, 37, 53, 71]


def candidates(family, seed=20261204):
    grid = NN_GRID[family]
    keys = sorted(grid)
    allc = [dict(zip(keys, v)) for v in itertools.product(*[grid[k] for k in keys])]
    rng = np.random.RandomState(seed + {"GRU": 3, "LSTM": 4, "TF_noDT": 5}[family])
    sel = sorted(rng.permutation(len(allc))[:MAX_CAND])
    out = []
    for j, i in enumerate(sel):
        c = dict(allc[i]); c["cand_id"] = "%s%02d" % (family.lower(), j); out.append(c)
    return out


def build_model(family, hp, fin, T, K, n_stage=5):
    from .e8j2_nets import Heads, GRUNet, TFNet
    heads = Heads(n_stage, K)
    if family in ("GRU", "LSTM"):
        return GRUNet(fin, hp["h"], hp["layers"], heads, hp["dropout"], kind=family.lower()), heads
    d = hp["d"]
    return TFNet(fin, T, d, 2 * d, hp["layers"], hp["nhead"], heads, mode="noDT", profile="F1", dropout=hp["dropout"]), heads


def _losses(heads, out, mt, ix, W, loss_fn):
    ev, st, tg, hz = heads.split(out)
    t = lambda a: torch.from_numpy(a[ix])
    y = {"event": t(mt.y["event"]).float(), "m_event": t(mt.mask["event"]).float(), "stage": t(mt.y["stage_first"]), "m_stage": t(mt.mask["stage_first"]).float(),
         "target": t(mt.y[mt.tasks[2]]), "m_target": t(mt.mask[mt.tasks[2]]).float(), "tte_t": t(mt.tte_t), "tte_e": t(mt.tte_e), "m_tte": t(mt.mask["tte"]).float(), "b": 1.0}
    return loss_fn(heads, out, y, W)


def _weighted_loss(heads, out, y, W):
    import torch.nn.functional as Fn
    from .e8j2_nets import masked_mean
    ev, st, tg, hz = heads.split(out)
    parts = {}
    parts["event"] = masked_mean(Fn.binary_cross_entropy_with_logits(ev, y["event"], reduction="none", pos_weight=W["pos_weight"]), y["m_event"])
    parts["stage"] = masked_mean(Fn.cross_entropy(st, y["stage"].clamp(min=0), weight=W["stage"], reduction="none"), y["m_stage"])
    parts["target"] = masked_mean(Fn.cross_entropy(tg, y["target"].clamp(min=0), weight=W["target"], reduction="none"), y["m_target"])
    K = hz.shape[1]
    kb = torch.clamp(torch.ceil(y["tte_t"] / y["b"] - 1e-9).long(), 1, K)
    mb = torch.clamp(torch.floor(y["tte_t"] / y["b"] + 1e-9).long(), 0, K)
    lh, l1 = Fn.logsigmoid(hz), Fn.logsigmoid(-hz)
    j = torch.arange(1, K + 1).unsqueeze(0)
    evl = -lh.gather(1, (kb - 1).unsqueeze(1)).squeeze(1) - (l1 * (j < kb.unsqueeze(1)).to(l1.dtype)).sum(1)
    cel = -(l1 * (j <= mb.unsqueeze(1)).to(l1.dtype)).sum(1)
    parts["tte"] = masked_mean(torch.where(y["tte_e"] == 1, evl, cel), y["m_tte"])
    return sum(parts.values()), parts


def class_weights(mt, fit):
    def bal(task, n):
        yy = mt.y[task][fit & mt.mask[task]]
        c = np.bincount(yy, minlength=n).astype(np.float64)
        w = np.where(c > 0, len(yy) / (n * np.maximum(c, 1)), 0.0)
        return torch.tensor(w, dtype=torch.float32)
    ye = mt.y["event"][fit & mt.mask["event"]]
    pos = max(1, int((ye == 1).sum())); neg = max(1, int((ye == 0).sum()))
    return {"pos_weight": torch.tensor(neg / pos, dtype=torch.float32), "stage": bal("stage_first", 5), "target": bal(mt.tasks[2], 2)}


def predict(model, heads, x, bs=1024):
    model.eval()
    outs = []
    with torch.no_grad():
        for a in range(0, len(x), bs):
            outs.append(model(torch.from_numpy(x[a:a + bs])))
    o = torch.cat(outs) if outs else torch.zeros(0, heads.out)
    ev, st, tg, hz = heads.split(o)
    return {"event": torch.sigmoid(ev).numpy().astype(np.float64), "stage": torch.softmax(st, 1).numpy().astype(np.float64),
            "target": torch.softmax(tg, 1).numpy().astype(np.float64), "hazard_logits": hz.numpy().astype(np.float64)}


def fit(family, hp, mt, fit_mask, es_mask, seed, max_epochs=MAX_EPOCHS, patience=PATIENCE, max_seconds=None):
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(seed); np.random.seed(seed)
    fin, T = mt.x.shape[2], mt.x.shape[1]
    model, heads = build_model(family, hp, fin, T, mt.K)
    W = class_weights(mt, fit_mask)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=WD)
    fit_ix, es_ix = np.flatnonzero(fit_mask), np.flatnonzero(es_mask)
    if len(es_ix) == 0:
        raise ValueError("empty early-stopping set")
    g = np.random.RandomState(seed)
    best, best_state, bad, hist, t0 = float("inf"), None, 0, [], time.time()
    for ep in range(1, max_epochs + 1):
        te = time.time(); model.train()
        perm = g.permutation(fit_ix)
        tot = 0.0
        for a in range(0, len(perm), BATCH):
            ix = perm[a:a + BATCH]
            out = model(torch.from_numpy(mt.x[ix]))
            loss, _ = _losses(heads, out, mt, ix, W, _weighted_loss)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            tot += float(loss) * len(ix)
        model.eval()
        with torch.no_grad():
            vl, vp = _losses(heads, model(torch.from_numpy(mt.x[es_ix])), mt, es_ix, W, _weighted_loss)
        vl = float(vl)
        hist.append({"epoch": ep, "train_loss": tot / max(1, len(perm)), "es_loss": vl, "sec": round(time.time() - te, 4), **{"es_" + k: float(v) for k, v in vp.items()}})
        if vl < best - 1e-6:
            best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
        if max_seconds and time.time() - t0 > max_seconds:
            break
    model.load_state_dict(best_state)
    return {"model": model, "heads": heads, "history": hist, "best_es_loss": best, "epochs_run": len(hist), "best_epoch": int(np.argmin([h["es_loss"] for h in hist]) + 1),
            "n_params": sum(p.numel() for p in model.parameters()), "wall_s": round(time.time() - t0, 3)}


def state_sha(model):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode()); h.update(v.numpy().tobytes())
    return h.hexdigest()
