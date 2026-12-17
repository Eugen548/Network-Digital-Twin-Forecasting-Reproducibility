"""Neural model loading + inference (eval/CPU, seed 11, no fit, no grad). weights_only=True; refusal without fallback."""
import os, sys, hashlib
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "e8v"))
import torch
from e8nn.e8j2_nets import Heads, GRUNet, TFNet
from e8j4.nets4 import TFNet4
from e8j4 import extras

FAM4 = {"M2": ("static", False), "M3": ("HIST", False), "M4": ("DT", False)}
class LoadRefused(Exception):
    pass


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_neural(path, expected_sha, predictor, profile, static_ctx):
    """predictor in M1,M2,M3,M4,GRU,LSTM. Returns (model, heads, meta). strict state_dict load (architecture must match exactly)."""
    if sha_file(path) != expected_sha:
        raise LoadRefused("model sha mismatch")
    try:
        ck = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:
        raise LoadRefused("weights_only load refused: %s" % type(e).__name__)      # no fallback to weights_only=False
    for k in ("state_dict", "hp", "F", "T", "K"):
        if k not in ck:
            raise LoadRefused("checkpoint key missing: %s" % k)
    if ck.get("profile", profile) != profile:
        raise LoadRefused("checkpoint profile %s != %s" % (ck.get("profile"), profile))
    hp, fin, T, K = ck["hp"], int(ck["F"]), int(ck["T"]), int(ck["K"])
    heads = Heads(5, K)
    torch.manual_seed(11)
    if predictor in ("GRU", "LSTM"):
        model = GRUNet(fin, hp["h"], hp["layers"], heads, hp["dropout"], kind=predictor.lower())
    elif predictor == "M1":
        d = hp["d"]
        model = TFNet(fin, T, d, 2 * d, hp["layers"], hp["nhead"], heads, mode="noDT", profile="F1", dropout=hp["dropout"])
    else:
        mode, ctrl = FAM4[predictor]
        sprof = ck.get("static_profile", profile)
        sd = ck.get("static_drop", [False, False])
        static = extras.static_from_json(static_ctx, sprof, bool(sd[0]), bool(sd[1]))[0]
        bk = {k: (tuple(v) if isinstance(v, list) else v) for k, v in (ck.get("build_kw") or {}).items()}
        d = hp["d"]
        model = TFNet4(fin, T, d, 2 * d, hp["layers"], hp["nhead"], heads, mode=mode, profile=ck.get("model_profile", profile), dropout=hp["dropout"],
                       static=static, ctrl=ctrl, d_hist=bk.pop("d_hist", 11), drop=bk.pop("drop", ()), twin_drop_n=bk.pop("twin_drop_n", 0))
    try:
        model.load_state_dict(ck["state_dict"], strict=True)
    except Exception as e:
        raise LoadRefused("state_dict strict load failed: %s" % str(e)[:200])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, heads, {"F": fin, "T": T, "K": K, "hp": hp, "family_in_ckpt": ck.get("family"), "stage": ck.get("stage")}


def forward(model, heads, predictor, inp):
    """inp from InputBuilder.build; returns dict of float64 event prob, stage, target, hazard logits for ONE row."""
    x = torch.from_numpy(inp["x"])
    with torch.no_grad():
        if predictor in ("GRU", "LSTM", "M1"):
            o = model(x)
        elif predictor == "M2":
            o = model(x)
        elif predictor == "M3":
            o = model(x, hist=torch.from_numpy(inp["hist"]))
        else:
            o = model(x, twin_nodes=torch.from_numpy(inp["twin_nodes"]), twin_global=torch.from_numpy(inp["twin_global"]))
    ev, st, tg, hz = heads.split(o)
    return {"event": float(torch.sigmoid(ev)[0]), "stage": torch.softmax(st, 1).numpy().astype(np.float64)[0],
            "target": torch.softmax(tg, 1).numpy().astype(np.float64)[0], "hazard_logits": hz.numpy().astype(np.float64)[0]}
