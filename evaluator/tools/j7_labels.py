"""J7 label builder for LIVE (R2) ledgers. Implements the FROZEN ETAPA7.5 label definitions (handoff section 6): horizon H, cutoff c, E = last GT start of the run.
NEXT_STAGE: a GT start in (c, c+H]. NO_EVENT: none and c+H <= E. CENSORED: none and c+H > E. TIME_AMBIGUOUS (flag over the states): a GT start within tau of c or of c+H.
m_event = not CENSORED and not ambiguous. Stage/target tasks need NEXT, not ambiguous, and no tie between different classes among starts in the first 1 s bin of the horizon.
TTE: NEXT -> y=t_start-c, e=1; otherwise y=min(H, E-c), e=0 (right censored); m_tte = not ambiguous. stdlib only. No GT is read by predictors; this module is evaluator-side only."""
STAGES = ("reconnaissance", "scanning", "initial_access", "lateral_movement", "exfiltration")
TARGETS_ABS = ("VM221", "VM222")
TAU_NS = 250_000_000
H_NS = 5_000_000_000
BIN_NS = 1_000_000_000


def label_row(c, starts, E, H=H_NS, tau=TAU_NS):
    """starts: list of (t_ns, stage_str, target_str). Returns dict with state, amb, y_event, m_event, y_stage, m_stage, y_target, m_target, y_tte, e_tte, m_tte."""
    inh = sorted(s for s in starts if c < s[0] <= c + H)
    amb = any(abs(s[0] - c) <= tau or abs(s[0] - (c + H)) <= tau for s in starts)
    if inh:
        state = "NEXT_STAGE"
    else:
        state = "NO_EVENT" if c + H <= E else "CENSORED"
    r = {"state": state, "amb": bool(amb), "y_event": 1 if state == "NEXT_STAGE" else 0}
    r["m_event"] = (state != "CENSORED") and not amb
    r.update(y_stage=-1, m_stage=False, y_target=-1, m_target=False)
    if state == "NEXT_STAGE" and not amb:
        first_bin = (inh[0][0] - c) // BIN_NS
        fb = [s for s in inh if (s[0] - c) // BIN_NS == first_bin]
        stages = {s[1] for s in fb}; tg = {s[2] for s in fb}
        if len(stages) == 1 and next(iter(stages)) in STAGES:
            r["y_stage"] = STAGES.index(next(iter(stages))); r["m_stage"] = True
        if len(tg) == 1 and next(iter(tg)) in TARGETS_ABS:
            r["y_target"] = TARGETS_ABS.index(next(iter(tg))); r["m_target"] = True
    if state == "NEXT_STAGE":
        r["y_tte"] = (inh[0][0] - c) / 1e9; r["e_tte"] = 1
    else:
        r["y_tte"] = min(H, E - c) / 1e9; r["e_tte"] = 0
    r["m_tte"] = not amb
    return r
