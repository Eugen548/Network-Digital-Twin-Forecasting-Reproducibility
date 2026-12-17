# c10_targets.py - component 10: target generation from GT (zone B). LABEL SIDE ONLY.
# Never called by feature/twin code; its outputs go to Y/ only.
from .common import NS, STAGES, TARGETS_ABS, ROLE_CLASSES, TAU_AMBIG_NS, SENTINEL_I


def gt_index(gt):
    starts = sorted((g["timestamp_ns"], g["stage"], g["target"]) for g in gt if g["action"] == "start")
    ends = sorted((g["timestamp_ns"], g["stage"], g["target"]) for g in gt if g["action"] == "end")
    label_end = max(g["timestamp_ns"] for g in gt)   # end of the GT label window
    return {"starts": starts, "ends": ends, "label_end": label_end}


def labels(gi, c, win, slot_assets, asset_name_to_id, tau=TAU_AMBIG_NS):
    """labels for cutoff c. slot_assets: causal slot->asset id order (or None if undefined)."""
    H = int(win["horizon_s"] * NS)
    b = int(win["bin_s"] * NS)
    st = gi["starts"]
    inh = [x for x in st if c < x[0] <= c + H]
    past = [x for x in st if x[0] <= c]
    amb = any(abs(x[0] - c) <= tau or abs(x[0] - (c + H)) <= tau for x in st)
    E = gi["label_end"]
    if inh:
        state = "NEXT_STAGE"
    elif c + H <= E:
        state = "NO_EVENT_WITHIN_HORIZON"
    else:
        state = "CENSORED"
    multi = 1 if len(inh) >= 2 else 0
    tie = 0
    tie_diff_stage = tie_diff_target = False
    if inh:
        first = inh[0]
        tset = [x for x in inh if x[0] - first[0] < b]
        if len(set((x[1], x[2]) for x in tset)) > 1:
            tie = 1
        tie_diff_stage = len(set(x[1] for x in tset)) > 1
        tie_diff_target = len(set(x[2] for x in tset)) > 1
    y = {"state": state, "f_multi": multi, "f_tie": tie, "f_time_ambiguous": 1 if amb else 0}
    m_event = state != "CENSORED" and not amb
    y["y_event"] = (1 if state == "NEXT_STAGE" else 0) if m_event else SENTINEL_I
    y["m_event"] = 1 if m_event else 0
    nxt = state == "NEXT_STAGE" and not amb
    # FROZEN unknown-category policy (J4): label vocabularies are fixed (STAGES, TARGETS_ABS); a GT category outside
    # them never extends the schema - the affected categorical tasks are masked; y_event / y_tte are unaffected.
    unk_stage = any(x[1] not in STAGES for x in inh)
    unk_first_stage = bool(inh) and inh[0][1] not in STAGES
    unk_first_target = bool(inh) and inh[0][2] not in TARGETS_ABS
    y["f_unknown_category"] = 1 if (unk_stage or unk_first_target) else 0
    ok_multi = m_event and not unk_stage
    y["y_stage_multi"] = [1 if any(x[1] == s for x in inh) else 0 for s in STAGES] if ok_multi else [SENTINEL_I] * len(STAGES)
    y["m_stage_multi"] = 1 if ok_multi else 0
    ok = nxt and not tie_diff_stage and not unk_first_stage
    y["y_stage_first"] = STAGES.index(inh[0][1]) if ok else SENTINEL_I
    y["m_stage_first"] = 1 if ok else 0
    okt = nxt and not tie_diff_target and not unk_first_target
    y["y_target_abs"] = TARGETS_ABS.index(inh[0][2]) if okt else SENTINEL_I
    y["m_target_abs"] = 1 if okt else 0
    if okt:
        tgt = inh[0][2]
        if not past:
            role = "FIRST_TARGET"
        elif past[-1][2] == tgt:
            role = "SAME_AS_LAST"
        else:
            role = "OTHER_TARGET"
        y["y_target_role"] = ROLE_CLASSES.index(role)
    else:
        y["y_target_role"] = SENTINEL_I
    y["m_target_role"] = 1 if okt else 0
    if okt and slot_assets is not None:
        y["y_target_slot"] = slot_assets.index(asset_name_to_id[inh[0][2]])
        y["m_target_slot"] = 1
    else:
        y["y_target_slot"] = SENTINEL_I
        y["m_target_slot"] = 0
    # time to event (seconds), right-censored
    if amb:
        y["y_tte_s"], y["e_tte"], y["m_tte"] = float("nan"), SENTINEL_I, 0
    elif state == "NEXT_STAGE":
        y["y_tte_s"], y["e_tte"], y["m_tte"] = (inh[0][0] - c) / NS, 1, 1
    else:
        y["y_tte_s"], y["e_tte"], y["m_tte"] = max(0, min(H, E - c)) / NS, 0, 1
    return y


def twin_reference_state(gi, c, asset_names):
    """(A) GT-derived reference state at cutoff c: per asset (highest stage ordinal started, completed bitmask).
    LABEL / EVALUATION ONLY."""
    out = []
    for a in asset_names:
        hs = 0
        for ts, s, t in gi["starts"]:
            if ts <= c and t == a and s in STAGES:
                hs = max(hs, STAGES.index(s) + 1)
        done = 0
        for ts, s, t in gi["ends"]:
            if ts <= c and t == a and s in STAGES:
                done |= 1 << STAGES.index(s)
        out.append((hs, done))
    return out
