"""Immutable grouped, configuration-stratified K-fold registry (order MR-P1-ETAPA8-IMPL-002 par.5, D-E8-03). ASCII, numpy-free core.
Unit of grouping = run_key (a run is never split). Stratification = configuration: each configuration contributes
floor/ceil(n_c/K) runs to every fold; the remainder is rotated across configurations so fold sizes stay balanced.
Deterministic: order inside a configuration = sha256(seed|run_key). Same registry for every architecture and every window."""
import hashlib
import json


class FoldError(Exception):
    pass


def _h(seed, rk):
    return hashlib.sha256(("%d|%s" % (seed, rk)).encode()).hexdigest()


def make_registry(run_cfg, k=3, seed=20261204):
    """run_cfg: dict run_key -> configuration. Returns registry dict."""
    if k < 2 or not run_cfg:
        raise FoldError("bad k or empty run set")
    by = {}
    for rk, c in run_cfg.items():
        by.setdefault(c, []).append(rk)
    fold_of = {}
    rot = 0
    for c in sorted(by):
        runs = sorted(by[c], key=lambda r: (_h(seed, r), r))
        n = len(runs)
        extra = n % k
        sizes = [n // k] * k
        for j in range(extra):
            sizes[(rot + j) % k] += 1          # remainder rotates: balances total fold sizes
        rot = (rot + extra) % k
        pos = 0
        for f in range(k):
            for r in runs[pos:pos + sizes[f]]:
                fold_of[r] = f
            pos += sizes[f]
    reg = {"schema": "e8_cv_fold_registry_v1", "k": k, "seed": seed, "unit": "run_key", "stratified_by": "configuration",
           "n_runs": len(fold_of), "folds": []}
    for f in range(k):
        val = sorted(r for r, g in fold_of.items() if g == f)
        tr = sorted(r for r, g in fold_of.items() if g != f)
        reg["folds"].append({"fold": f, "inner_validation_runs": val, "train_runs": tr,
                             "n_val": len(val), "n_train": len(tr),
                             "val_per_configuration": {c: sum(1 for r in val if run_cfg[r] == c) for c in sorted(by)},
                             "train_per_configuration": {c: sum(1 for r in tr if run_cfg[r] == c) for c in sorted(by)}})
    reg["runs_per_configuration"] = {c: len(v) for c, v in sorted(by.items())}
    reg["caveat"] = ("FROZEN transform params were fit on all training runs before these folds existed. Fold scores are valid for "
                     "hyperparameter selection only; no refit, no use as generalization estimate; class weights are fit on each fold's train part only.")
    return reg


def verify_registry(reg, run_cfg):
    """Raises FoldError on any violation. Returns a dict of checks."""
    k = reg["k"]
    allruns = set(run_cfg)
    seen = []
    for f in reg["folds"]:
        v, t = set(f["inner_validation_runs"]), set(f["train_runs"])
        if v & t:
            raise FoldError("fold %d: train/validation overlap" % f["fold"])
        if v | t != allruns:
            raise FoldError("fold %d: train+validation != all runs" % f["fold"])
        seen += list(v)
    if len(seen) != len(set(seen)) or set(seen) != allruns:
        raise FoldError("validation parts do not partition the runs")
    sizes = [f["n_val"] for f in reg["folds"]]
    if max(sizes) - min(sizes) > 1:
        raise FoldError("fold sizes unbalanced %s" % sizes)
    for c in set(run_cfg.values()):
        cnt = [f["val_per_configuration"][c] for f in reg["folds"]]
        if max(cnt) - min(cnt) > 1:
            raise FoldError("configuration %s not stratified %s" % (c, cnt))
    return {"k": k, "n_runs": len(allruns), "val_sizes": sizes, "partition": True, "stratified": True}


def registry_bytes(reg):
    return (json.dumps(reg, sort_keys=True, indent=1) + "\n").encode("utf-8")


def registry_sha(reg):
    return hashlib.sha256(registry_bytes(reg)).hexdigest()


def fold_row_masks(reg, run_key_arr, fold):
    """Returns (train_mask, val_mask) boolean arrays over rows by run membership."""
    import numpy as np
    f = reg["folds"][fold]
    vs = set(f["inner_validation_runs"])
    val = np.array([r in vs for r in run_key_arr])
    tr = ~val
    ts = set(f["train_runs"])
    if not all(r in ts for r in run_key_arr[tr]):
        raise FoldError("row with run outside the registry")
    return tr, val
