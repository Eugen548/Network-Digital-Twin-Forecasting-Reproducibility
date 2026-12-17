"""Task definitions, canonical vocabularies, common-row policy and label mapping (order par.8). ASCII.
Canonical vocabularies are fixed here (not derived from the evaluated subset) so absent classes keep their place."""
import numpy as np

# stage_first canonical vocabulary: label values 0..4 (5 canonical stages as in y_stage_multi); values outside -> STOP (never remapped silently)
STAGE_VOCAB = [0, 1, 2, 3, 4]
VOCAB = {"event": [0, 1], "stage_first": STAGE_VOCAB, "target_abs": [0, 1], "target_slot": [0, 1]}
# profile -> tasks. target_abs exists with absolute identity (F1 only); target_slot is the identity-neutral F2 task. Their accuracies are NOT comparable.
TASKS_BY_PROFILE = {"F1": ["event", "stage_first", "target_abs"], "F2": ["event", "stage_first", "target_slot"]}
SELECTION_METRIC = {"event": "auprc", "stage_first": "macro_f1_supported", "target_abs": "macro_f1_supported",
                    "target_slot": "macro_f1_supported", "tte": "nll_mean"}     # J1 protocol hyperparameter_search.selection
HIGHER_IS_BETTER = {"auprc": True, "macro_f1_supported": True, "nll_mean": False}


class LabelError(Exception):
    pass


def to_index(task, y):
    vocab = VOCAB[task]
    y = np.asarray(y)
    bad = sorted(set(y.tolist()) - set(vocab))
    if bad:
        raise LabelError("task %s: labels %s outside canonical vocabulary %s" % (task, bad, vocab))
    lut = {v: i for i, v in enumerate(vocab)}
    return np.array([lut[v] for v in y.tolist()], dtype=np.int64)


def counts_by_class(task, yi):
    n = len(VOCAB[task])
    c = np.bincount(yi, minlength=n)
    return {VOCAB[task][i]: int(c[i]) for i in range(n)}
