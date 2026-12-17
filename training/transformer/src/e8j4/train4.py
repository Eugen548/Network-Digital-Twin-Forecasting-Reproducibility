"""Trainer for M1-M4 with extra inputs (IMPL-004). Re-uses the J3 loss/weights/early-stopping logic unchanged (e8nn.train); only the model call is generalised.
Hyper-parameter grids for the new variants are the TF_noDT grid (same backbone), <=8 candidates, selected by the same CV composite as J3."""
import copy, time
import numpy as np
import torch
from torch import nn
from e8nn import train as T3
from e8nn.e8j2_nets import Heads
from .nets4 import TFNet4

FAMILIES = {"M1": ("noDT", False), "M2": ("static", False), "M3": ("HIST", False), "M4": ("DT", False),
            "M3_ctrl": ("HIST", True), "M4_ctrl": ("DT", True)}
GRID = T3.NN_GRID["TF_noDT"]
SEED_OFFSET = {"M1": 5, "M2": 6, "M3": 7, "M4": 8, "M3_ctrl": 7, "M4_ctrl": 8}   # ctrl shares the candidate list of its twin family (same HP, capacity-matched)


def candidates(family, seed=20261204):
    import itertools
    keys = sorted(GRID)
    allc = [dict(zip(keys, v)) for v in itertools.product(*[GRID[k] for k in keys])]
    rng = np.random.RandomState(seed + SEED_OFFSET[family])
    sel = sorted(rng.permutation(len(allc))[:T3.MAX_CAND])
    return [dict(allc[i], cand_id="%s_%02d" % (family.lower(), j)) for j, i in enumerate(sel)]


def build_model(family, hp, fin, T, K, profile, static=None, n_stage=5, d_hist=11, drop=(), twin_drop_n=0):
    mode, ctrl = FAMILIES[family]
    heads = Heads(n_stage, K)
    d = hp["d"]
    return TFNet4(fin, T, d, 2 * d, hp["layers"], hp["nhead"], heads, mode=mode, profile=profile, dropout=hp["dropout"], static=static, ctrl=ctrl, d_hist=d_hist, drop=drop, twin_drop_n=twin_drop_n), heads


def _feed(mt, ex, ix):
    f = {}
    if ex:
        for k in ("hist", "twin_nodes", "twin_global"):
            if k in ex:
                f[k] = torch.from_numpy(ex[k][ix])
    return f


def predict(model, heads, x, ex=None, bs=1024):
    model.eval()
    outs = []
    with torch.no_grad():
        for a in range(0, len(x), bs):
            ix = np.arange(a, min(a + bs, len(x)))
            outs.append(model(torch.from_numpy(x[ix]), **_feed(None, ex, ix)))
    o = torch.cat(outs) if outs else torch.zeros(0, heads.out)
    ev, st, tg, hz = heads.split(o)
    return {"event": torch.sigmoid(ev).numpy().astype(np.float64), "stage": torch.softmax(st, 1).numpy().astype(np.float64),
            "target": torch.softmax(tg, 1).numpy().astype(np.float64), "hazard_logits": hz.numpy().astype(np.float64)}


def fit(family, hp, mt, ex, fit_mask, es_mask, seed, profile, static=None, max_epochs=T3.MAX_EPOCHS, patience=T3.PATIENCE, max_seconds=None, build_kw=None):
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(seed); np.random.seed(seed)
    fin, Tn = mt.x.shape[2], mt.x.shape[1]
    model, heads = build_model(family, hp, fin, Tn, mt.K, profile, static, **(build_kw or {}))
    W = T3.class_weights(mt, fit_mask)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=T3.WD)
    fit_ix, es_ix = np.flatnonzero(fit_mask), np.flatnonzero(es_mask)
    if len(es_ix) == 0:
        raise ValueError("empty early-stopping set")
    g = np.random.RandomState(seed)
    best, best_state, bad, hist, t0 = float("inf"), None, 0, [], time.time()
    for ep in range(1, max_epochs + 1):
        te = time.time(); model.train()
        perm = g.permutation(fit_ix); tot = 0.0
        for a in range(0, len(perm), T3.BATCH):
            ix = perm[a:a + T3.BATCH]
            out = model(torch.from_numpy(mt.x[ix]), **_feed(mt, ex, ix))
            loss, _ = T3._losses(heads, out, mt, ix, W, T3._weighted_loss)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            tot += float(loss) * len(ix)
        model.eval()
        with torch.no_grad():
            vl, vp = T3._losses(heads, model(torch.from_numpy(mt.x[es_ix]), **_feed(mt, ex, es_ix)), mt, es_ix, W, T3._weighted_loss)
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


state_sha = T3.state_sha
