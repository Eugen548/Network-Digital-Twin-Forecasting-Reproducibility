# freeze.py - J4 methodology freeze (TRAINING only): J3 report reconciliation, constant-column detection,
# active feature lists, FROZEN transform parameters, FROZEN contract v01.3 (+diff, decision register).
# Reads the accepted J3 TRAINING release READ_ONLY. Never reads validation/testing.
import os, sys, json, math, collections, difflib, copy
from .common import WS75, npy_read, cjson, write_excl, sha, sha_file
from .frozen import FROZEN_SCHEMA

J3_CONTRACT_SHA = "857e529cb236d52235e015c70f1d2fc0b6421e08efe7cbcd620ffa4f7abcbd35"
WINDOWS = ("W_E", "W_A")
R1_MAIN = "R1_d0.1"


def verify_release(root, man_sha):
    mb = open(os.path.join(root, "MANIFEST.sha256"), "rb").read()
    if sha(mb) != man_sha:
        raise SystemExit("FAIL training MANIFEST sha %s" % sha(mb))
    n = 0
    for ln in mb.decode().splitlines():
        h, p = ln.split("  ", 1)
        if sha_file(os.path.join(root, p)) != h:
            raise SystemExit("FAIL training file hash %s" % p)
        n += 1
    return n


def load_window(root, wid):
    w = os.path.join(root, "windows", wid)
    rd = lambda rel: npy_read(open(os.path.join(w, rel), "rb").read())
    out = {"schema": json.load(open(os.path.join(w, "X/schema.json"))),
           "tp_bytes": open(os.path.join(w, "control/transform_params_train.json"), "rb").read(),
           "examples": [json.loads(x) for x in open(os.path.join(w, "control/examples.jsonl")).read().splitlines()]}
    out["tp"] = json.loads(out["tp_bytes"])
    for k in ("X/features.npy", "X/twin_dtn_asset.npy", "X/twin_global.npy", "control/primary.npy", "Y/state.npy",
              "Y/f_time_ambiguous.npy", "Y/m_event.npy", "Y/y_event.npy", "Y/m_stage_first.npy", "Y/y_stage_first.npy",
              "Y/m_target_abs.npy", "Y/y_target_abs.npy", "Y/m_target_role.npy", "Y/y_target_role.npy",
              "Y/m_target_slot.npy", "Y/y_target_slot.npy", "Y/m_tte.npy", "Y/elig_primary_event.npy",
              "Y/elig_primary_stage_first.npy", "Y/elig_primary_target_abs.npy", "Y/elig_primary_target_role.npy",
              "Y/elig_primary_target_slot.npy", "Y/elig_primary_tte.npy"):
        out[k] = rd(k)
    return out


def reconcile(W, ana):
    rec = {"source": "J3 TRAINING release + j3_training_analysis.json (already generated indexes, labels and masks); no rebuild",
           "items": {}, "machine_checks": {}}
    ok = True
    for wid in WINDOWS:
        w = W[wid]
        sch = w["schema"]
        R = len(sch["regimes"])
        rmi = sch["regimes"].index(R1_MAIN)
        prim = w["control/primary.npy"][1]
        N = len(prim)
        cnt = {t: sum(w["Y/elig_primary_%s.npy" % t][1]) for t in ("event", "stage_first", "target_abs", "target_role", "tte")}
        slot = w["Y/elig_primary_target_slot.npy"][1]
        cnt["target_slot_" + R1_MAIN] = sum(slot[i * R + rmi] for i in range(N))
        ec = ana[wid]["example_counts"]
        mc = {t: (cnt[t], ec.get("primary_eligible_" + t)) for t in cnt}
        match = all(a == b for a, b in mc.values())
        ok &= match
        rec["machine_checks"][wid] = {"recomputed_vs_reported": mc, "match": match}
        slot_only = sum(1 for i in range(N) if prim[i] and w["Y/m_target_abs.npy"][1][i] and not slot[i * R + rmi])
        rec["items"].setdefault("1_target_slot_eligibility", {})[wid] = {
            "elig_target_slot_" + R1_MAIN: cnt["target_slot_" + R1_MAIN], "elig_target_abs": cnt["target_abs"], "elig_target_role": cnt["target_role"],
            "rows_target_abs_eligible_but_slot_undefined": slot_only,
            "explanation": "y_target_slot uses the target_abs mask AND requires a defined causal slot order (>=1 asset contacted by inbound SYN under the regime); equal counts in W_A mean every target-eligible primary row had a defined slot order; W_E differs by the rows without one"}
        st = w["Y/state.npy"][1]
        amb = w["Y/f_time_ambiguous.npy"][1]
        me = w["Y/m_event.npy"][1]
        c2 = [i for i in range(N) if prim[i] and w["examples"][i]["configuration"] == "C2" and st[i] == 1]
        rec["items"].setdefault("4_C2_NO_EVENT_rows", {})[wid] = {
            "primary_NO_EVENT_rows_C2": len(c2), "of_which_TIME_AMBIGUOUS": sum(amb[i] for i in c2),
            "of_which_eligible_negatives": sum(me[i] for i in c2)}
        sc = ana[wid]["D1_stage_coverage"]
        rec["items"].setdefault("2_3_reachable_vs_eligible", {})[wid] = {
            k: {"gt_starts": v["gt_starts"], "reachable_full_history": v["reachable_full_history"], "eligible_event": v["eligible_event"],
                "eligible_stage_first": v["eligible_stage_first"], "reachable_partial_history": v["reachable_partial_history"]}
            for k, v in sorted(sc.items()) if k.split("|")[1] in ("scanning", "lateral_movement")}
        den = collections.Counter()
        for k, v in sc.items():
            den[k.split("|")[1]] += v["gt_starts"]
        rec["items"].setdefault("5_stage_denominators", {})[wid] = {
            "gt_starts_per_stage_all_configs": dict(sorted(den.items())),
            "reconnaissance_eligible_primary": sum(v["eligible_event"] for k, v in sc.items() if k.split("|")[1] == "reconnaissance")}
    rec["items"]["2_3_reachable_vs_eligible"]["explanation"] = (
        "reachable_full_history = >=1 FULL O_PRIM row has the GT start in its horizon (c, c+H]; eligible_event additionally requires "
        "m_event (not CENSORED, not TIME_AMBIGUOUS); eligible_stage_first additionally requires the start to be the FIRST start in the horizon "
        "and no tie of different stages")
    rec["documentary_corrections"] = [
        "J3 report table D1: 'reconnaissance 0/120' -> correct denominator is 180 GT reconnaissance starts (C1 30 + C2 30 + C3 60 + C4 60); 0/180 eligible in W_A and W_E. 120/720 was the J1 'unreachable' count (C1 recon 30, C3 recon 60, C5 initial_access 30), a different quantity",
        "J3 report D1 W_A scanning: the table gives ELIGIBLE (y_event) counts (C3 22/60, C4 21/60); the terminal block gives REACHABLE (full history) counts (C3 32/60, C4 33/60); both are correct, different definitions",
        "J3 report D1 W_A lateral_movement: REACHABLE full history C5 20/30, C6 18/30; ELIGIBLE (y_event) C5 18/30, C6 18/30; the table row '18/30 per C5 and C6' refers to ELIGIBLE",
        "J3 report D2 W_A C2: 2 primary NO_EVENT rows, of which 1 TIME_AMBIGUOUS -> 1 eligible negative (consistent with C2|event {0:1})",
        "J3 report: y_target_slot eligible = 759 (W_A) equals target_abs/role by data, not by definition (see item 1); W_E 1518 vs 1528"]
    rec["label_mask_eligibility_errors_found"] = 0 if ok else "MISMATCH"
    rec["status"] = "PASS" if ok else "ISSUE"
    return rec


def constants(W):
    out = {}
    for wid in WINDOWS:
        w = W[wid]
        sch = w["schema"]
        R, A = len(sch["regimes"]), 2
        Dn = len(sch["twin_dtn_columns"])
        prim = w["control/primary.npy"][1]
        tw = w["X/twin_dtn_asset.npy"][1]
        vals = collections.defaultdict(set)
        for i, p in enumerate(prim):
            if not p:
                continue
            for r in range(R):
                for a in range(A):
                    base = ((i * R + r) * A + a) * Dn
                    for j in range(Dn):
                        vals[j].add(tw[base + j])
        fx = w["X/features.npy"][1]
        T, F = sch["window"]["history_s"], len(sch["features_F1"])
        fv = collections.defaultdict(set)
        for i, p in enumerate(prim):
            if not p:
                continue
            for r in range(R):
                for t in range(T):
                    base = ((i * R + r) * T + t) * F
                    for j in range(F):
                        if len(fv[j]) < 2:
                            fv[j].add(fx[base + j])
        out[wid] = {"dtn_constant": [sch["twin_dtn_columns"][j] for j in range(Dn) if len(vals[j]) == 1],
                    "dtn_constant_values": {sch["twin_dtn_columns"][j]: list(vals[j])[0] for j in range(Dn) if len(vals[j]) == 1},
                    "f1_constant": [sch["features_F1"][j] for j in range(F) if len(fv[j]) == 1]}
    both = [c for c in out["W_E"]["dtn_constant"] if c in out["W_A"]["dtn_constant"]]
    excluded = [c for c in both if c.startswith("outbound_")]
    return out, excluded


def global_params(w):
    sch = w["schema"]
    R = len(sch["regimes"])
    ri = sch["regimes"].index(R1_MAIN)
    G = len(sch["twin_global_columns"])
    prim = w["control/primary.npy"][1]
    tg = w["X/twin_global.npy"][1]
    acc = [[0, 0.0, 0.0] for _ in range(G)]
    for i, p in enumerate(prim):
        if not p:
            continue
        base = (i * R + ri) * G
        for j in range(G):
            v = tg[base + j]
            if v == v:
                acc[j][0] += 1
                acc[j][1] += v
                acc[j][2] += v * v
    res = {}
    for j, c in enumerate(sch["twin_global_columns"]):
        n, s, ss = acc[j]
        m = s / n if n else 0.0
        res[c] = {"n": n, "mean": repr(m), "std": repr(math.sqrt(max(0.0, ss / n - m * m)) if n else 0.0)}
    return res


def per_config_majority(w):
    sch = w["schema"]
    R = len(sch["regimes"])
    ri = sch["regimes"].index(R1_MAIN)
    prim = w["control/primary.npy"][1]
    ex = w["examples"]
    res = {}
    for task, yk, mk, per in (("event", "Y/y_event.npy", "Y/m_event.npy", 1), ("stage_first", "Y/y_stage_first.npy", "Y/m_stage_first.npy", 1),
                              ("target_abs", "Y/y_target_abs.npy", "Y/m_target_abs.npy", 1), ("target_role", "Y/y_target_role.npy", "Y/m_target_role.npy", 1),
                              ("target_slot_" + R1_MAIN, "Y/y_target_slot.npy", "Y/m_target_slot.npy", R)):
        y, m = w[yk][1], w[mk][1]
        by = collections.defaultdict(collections.Counter)
        for i, p in enumerate(prim):
            k = i * per + (ri if per > 1 else 0)
            if p and m[k]:
                by[ex[i]["configuration"]][y[k]] += 1
        res[task] = {}
        for cfg in sorted(by):
            c = by[cfg]
            tot = sum(c.values())
            maj = max(sorted(c), key=lambda k: (c[k], -k))
            res[task][cfg] = {"counts": {str(k): c[k] for k in sorted(c)}, "n": tot, "majority_class": maj, "majority_accuracy": c[maj] / tot}
    return {"status": "DIAGNOSTIC_ONLY", "note": "conditioned on the KNOWN configuration; comparator, never an operational model input", "by_task": res}


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--training-release", required=True)
    ap.add_argument("--training-manifest-sha256", required=True)
    ap.add_argument("--j3-contract", required=True)
    ap.add_argument("--j3-analysis", required=True)
    ap.add_argument("--j3-analysis-sha256", required=True)
    ap.add_argument("--expect-tp", required=True, help="W_A_sha,W_E_sha of J3 proposed transform params")
    a = ap.parse_args(argv)
    if sha_file(a.j3_contract) != J3_CONTRACT_SHA or sha_file(a.j3_analysis) != a.j3_analysis_sha256:
        print("FAIL J3 contract/analysis sha")
        return 2
    nfiles = verify_release(a.training_release, a.training_manifest_sha256)
    W = {wid: load_window(a.training_release, wid) for wid in WINDOWS}
    etp = dict(zip(("W_A", "W_E"), a.expect_tp.split(",")))
    for wid in WINDOWS:
        if sha(W[wid]["tp_bytes"]) != etp[wid]:
            print("FAIL J3 transform params sha %s" % wid)
            return 2
    ana = json.load(open(a.j3_analysis))
    rec = reconcile(W, ana)
    const, excluded = constants(W)
    fp = {"schema": FROZEN_SCHEMA, "status": "FROZEN", "transform_fit_allowed": False,
          "fit_source": "TRAINING_ONLY: 180 runs, J3 release MANIFEST %s" % a.training_manifest_sha256,
          "source_j3_transform_params_sha256": etp, "windows": {}}
    act = {"schema": "paper1-etapa75-active-feature-lists-v1", "status": "FROZEN", "windows": {}}
    for wid in WINDOWS:
        w = W[wid]
        sch, tp = w["schema"], w["tp"]
        dtn = sch["twin_dtn_columns"]
        views = {}
        for vname, idx in sch["twin_column_sets"].items():
            views[vname] = [i for i in idx if dtn[i] not in excluded]
        regs = sch["regimes"]
        fp["windows"][wid] = {
            "window": sch["window"], "role": "PRIMARY" if wid == "W_E" else "SECONDARY",
            "feature_columns_order": sch["features_F1"], "active_feature_profiles": sch["column_sets"],
            "feature_transform": "z = (log1p(max(0,x)) - log1p_mean) / log1p_std (std 0 -> 1); no clipping",
            "feature_params": {"R0": tp["feature_normalisation"]["R0"], R1_MAIN: tp["feature_normalisation"][R1_MAIN]},
            "regime_param_policy": {r: ("R0" if r == "R0" else R1_MAIN) for r in regs},
            "regime_policy_note": "R1 sensitivity regimes REUSE the R1_d0.1 parameters; no implicit refit for sensitivity regimes; ablations reuse F1 column parameters",
            "twin": {"dtn_columns_order": dtn, "global_columns_order": sch["twin_global_columns"],
                     "excluded_constant_columns": excluded, "active_views": views,
                     "dtn_params": tp["twin_dtn_normalisation_" + R1_MAIN], "dtn_regime_policy": {r: R1_MAIN for r in regs},
                     "global_params": global_params(w), "dtz": "CONFOUNDED_SENSITIVITY_ONLY (not part of active inputs)",
                     "vprod_events_SECONDARY": "secondary representation; not part of active inputs"},
            "row_policy": {"primary": "O_PRIM AND FULL history (control/primary.npy)", "PARTIAL": "DIAGNOSTIC_ONLY - never in primary training or evaluation inputs; masks/NaN never inputs"},
            "encoders": tp["encoders"],
            "unknown_category_policy": "label vocabularies FROZEN (stage, target_abs, target_role, target_slot); unknown GT categories mask the affected categorical tasks and are counted (control/label_vocabulary_check.json); X has no open categorical vocabulary (ports bucketed, assets fixed by static context, peers anonymous)",
            "missing_value_policy": tp["missing_value_policy"],
            "unknown_data_policy": "values outside the training range are transformed unchanged (no clipping); NaN in a primary input is a violation",
            "majority_baselines_global": tp["majority_baselines_ETAPA8"],
            "majority_baselines_per_configuration": per_config_majority(w)}
        act["windows"][wid] = {
            "F1": [sch["features_F1"][i] for i in sch["column_sets"]["F1"]],
            "F2": [sch["features_F1"][i] for i in sch["column_sets"]["F2"]],
            "ablations": {k: [sch["features_F1"][i] for i in v] for k, v in sch["column_sets"].items() if k.startswith("F1_minus_")},
            "DTN_F1_asset_view_active": [dtn[i] for i in views["DTN_F1_asset_view"]],
            "DTN_F2_slot_view_active": [dtn[i] for i in views["DTN_F2_slot_view"]],
            "twin_global_active": sch["twin_global_columns"], "excluded_constant_twin_columns": excluded,
            "constancy_evidence_training": const[wid]}
    fpb = cjson(fp)
    fps = sha(fpb)
    actb = cjson(act)
    acts = sha(actb)
    recb = cjson(rec)
    recs = sha(recb)
    fdir = os.path.join(WS75, "frozen")
    cdir = os.path.join(WS75, "contracts")
    pths = {"params": os.path.join(fdir, "PAPER1_ETAPA75_FROZEN_TRANSFORM_PARAMS_v1.json"),
            "active": os.path.join(fdir, "PAPER1_ETAPA75_ACTIVE_FEATURE_LISTS_v1.json"),
            "recon": os.path.join(fdir, "PAPER1_ETAPA75_J3_REPORT_RECONCILIATION.json")}
    contract, diff, register = make_contract(a.j3_contract, fps, acts, recs, excluded, const, rec)
    cb = (json.dumps(contract, indent=1, sort_keys=True, ensure_ascii=True) + "\n").encode()
    pths["contract"] = os.path.join(cdir, "PAPER1_ETAPA75_ML_DATASET_CONTRACT_v01_3_FROZEN.json")
    pths["diff"] = os.path.join(cdir, "PAPER1_ETAPA75_CONTRACT_v01_2_J3_to_v01_3_FROZEN.diff")
    pths["register"] = os.path.join(cdir, "PAPER1_ETAPA75_FROZEN_DECISION_REGISTER.json")
    for k, b in (("params", fpb), ("active", actb), ("recon", recb), ("contract", cb), ("diff", diff.encode()), ("register", cjson(register))):
        write_excl(pths[k], b)
    for k in ("params", "active", "recon", "contract", "diff", "register"):
        print("%s_PATH=%s" % (k.upper(), pths[k]))
        print("%s_SHA256=%s" % (k.upper(), sha_file(pths[k])))
    print("TRAINING_FILES_REVERIFIED=%d" % nfiles)
    print("RECONCILIATION_STATUS=%s" % rec["status"])
    print("CONSTANT_TWIN_COLUMNS_W_E=%s" % ",".join(const["W_E"]["dtn_constant"]))
    print("CONSTANT_TWIN_COLUMNS_W_A=%s" % ",".join(const["W_A"]["dtn_constant"]))
    print("EXCLUDED_CONSTANT_TWIN_COLUMNS=%s" % ",".join(excluded))
    print("CONSTANT_F1_COLUMNS=%s" % json.dumps({w: const[w]["f1_constant"] for w in WINDOWS}))
    return 0 if rec["status"] == "PASS" else 5


def make_contract(j3_path, fps, acts, recs, excluded, const, rec):
    v = json.load(open(j3_path))
    c = copy.deepcopy(v)
    c["contract_id"] = "PAPER1_ETAPA75_ML_DATASET_CONTRACT_v01_3_FROZEN"
    c["order"] = "MR-P1-ETAPA75-IMPL-004 rev01"
    c["milestone"] = "J4 methodology freeze"
    c["status"] = "FROZEN"
    c["derived_from"] = {"contract_id": v["contract_id"], "sha256": J3_CONTRACT_SHA, "modified": False,
                         "lineage": v["derived_from"].get("lineage", []) + ["PAPER1_ETAPA75_ML_DATASET_CONTRACT_v01_1_J2 6e62d3378c0370017aa5683a4871a1d98670dc8a76d745d0ffc7054c250b1246",
                                                                            "PAPER1_ETAPA75_ML_DATASET_CONTRACT_v01_2_J3 " + J3_CONTRACT_SHA]}
    c["amendments_J3"] = v["amendments"]
    c["frozen_decisions"] = {
        "D75-F01": {"WINDOW_PRIMARY": "W_E (bin 1 s, history 5 s, stride 1 s, horizon 5 s)", "WINDOW_SECONDARY": "W_A (bin 1 s, history 10 s, stride 2 s, horizon 10 s)",
                    "W_D_W_B": "parameterised, not activated for final evaluation", "note": "W_A and W_E are different predictive tasks (different horizons); no parameter selection on validation/testing"},
        "D75-F02": {"PARTIAL_HISTORY": "DIAGNOSTIC_ONLY", "documented": ["reconnaissance unreachable in primary representations (0/180 GT starts)", "initial_access as first S04 stage unreachable",
                                                                        "partial-history length memorisation risk: NMI(n_observed; stage_first) 0.31 (W_A) / 0.50 (W_E)"]},
        "D75-F03": {"R0": "PRIMARY_RETROSPECTIVE_REGIME", "R1_MAIN_DELAY": "0.1 s", "R1_SENSITIVITY": ["0.001 s", "0.5 s", "1 s", "2 s"], "CLOCK_DOMAIN": "SUPPORTED_NOT_PROVEN",
                    "TAU_MAIN": "0.25 s", "TAU_SENSITIVITY": ["0.1 s", "0.5 s", "1 s"], "note": "tau values are methodological assumptions, not measured clock-error bounds; replay is not a demonstration of operational availability; R2 reserved for ETAPA9"},
        "D75-F04": {"F1": "NETWORK_METADATA (25)", "F2": "PROXY_RESTRICTED (13)", "kept": ["A_IP", "A_PORT", "A_SIZE", "A_BENIGN_HTTP", "HTTP_ONLY_HISTORY", "SERVICE_ONLY_HISTORY", "B_SCHED (ETAPA8)"],
                    "forbidden_inputs": ["application payload", "experimental markers", "run identifiers", "configuration", "experimental roles", "capture origin", "ground truth", "future information"],
                    "benign": "concurrent benign traffic kept; benign/attack provenance never filters the main predictor"},
        "D75-F05": {"DT_N": "PRIMARY", "DT_Z": "CONFOUNDED_SENSITIVITY_ONLY", "GT_REFERENCE_STATE": "LABEL_ONLY",
                    "outbound_columns": "kept in the canonical twin state tensors; excluded from ACTIVE inputs when constant on TRAINING: " + ",".join(excluded),
                    "vprod_events_SECONDARY": "secondary only (observability not demonstrable)",
                    "ETAPA8_comparator_HIST_SUM": "Transformer without Twin + causal history summaries: per row, cumulative sums since the replay start T0 (same causal memory as DT-N, availability rule of the regime) of the F2 per-bin quantities (pkt_count, tcp_syn, tcp_synack, tcp_rst, tcp_fin, tcp_psh, new_flows, failed_conn) and distinct counts (sources, destinations, destination ports), without entity/relation state; isolates the DT effect from longer temporal memory; NOT trained in ETAPA7.5"},
        "D75-F06": {"primary_tasks": ["y_event", "y_stage_first", "y_target_abs", "y_target_slot", "y_tte"], "secondary_tasks": ["y_stage_multi", "y_target_role"],
                    "rules": ["task-specific masks kept", "unavailable or censored labels never fabricated", "class FIRST_TARGET absent in training -> not evaluable", "configuration never a feature"]},
        "D75-F07": {"ETAPA8_comparators": ["global majority (training-fitted)", "simple temporal and sequential baselines", "B_SCHED", "Random Forest", "XGBoost", "GRU", "LSTM",
                                            "Transformer without DT", "Transformer + static context", "Transformer + dynamic DT", "Transformer + HIST_SUM (D75-F05)"],
                    "per_configuration_majority": "diagnostic comparators conditioned on the known configuration (not operational models)",
                    "evaluation": "run-level aggregation (metrics per run, then aggregated over runs; resampling at run level); overlapping windows are never independent observations"}}
    c["windows"]["primary"] = "W_E"
    c["windows"]["secondary"] = "W_A"
    c["frozen_transform_parameters"] = {"path": "frozen/PAPER1_ETAPA75_FROZEN_TRANSFORM_PARAMS_v1.json", "sha256": fps, "TRANSFORM_FIT_ALLOWED": False,
                                        "fit_source": "TRAINING_ONLY", "reuse": "identical parameters applied to training, validation and testing; no refit"}
    c["active_feature_lists"] = {"path": "frozen/PAPER1_ETAPA75_ACTIVE_FEATURE_LISTS_v1.json", "sha256": acts, "excluded_constant_twin_columns": excluded,
                                 "constancy_rule": "DT-N column constant over all TRAINING primary rows and all regimes in BOTH windows AND outbound_* (authorised by D75-F05)",
                                 "constancy_evidence": {w: const[w]["dtn_constant"] for w in const}}
    c["j3_report_reconciliation"] = {"path": "frozen/PAPER1_ETAPA75_J3_REPORT_RECONCILIATION.json", "sha256": recs, "status": rec["status"],
                                     "documentary_corrections": rec["documentary_corrections"]}
    c["holdout_processing"] = {"frozen_parameter_mode": "validation (30 = 6 x 5) and testing (90 = 6 x 15) built with the FROZEN contract and parameters; no refit; GT read only by label generation and independent validation",
                               "testing_evidence": "detailed testing target evidence sealed (restricted access) until the ETAPA8 final evaluation"}
    c["limitations"] = ["300 independent runs; windows overlap", "early stages unreachable (reconnaissance; first S04 stage)", "FIRST_TARGET absent", "regular stage schedule (B_SCHED)",
                        "negative-class imbalance; no benign-only runs", "IP/port/service/topology proxies (F2, ablations)", "PAPER1 marker neutralised by uniform payload exclusion",
                        "concurrent benign traffic SSH-dominated", "S04 vprod observability not demonstrable; constant outbound twin columns", "offline Digital Twin reconstruction",
                        "modelled availability (S01 measured only)", "clock compatibility supported, not proven", "C1/C2 provenance caveat OPEN", "testbed-specific generalisation"]
    c["authorization"] = {"ETAPA8": "NOT_AUTHORIZED", "ETAPA9": "NOT_AUTHORIZED", "DATASET_ELIGIBLE": False, "HOLDOUT_REFIT": "FORBIDDEN"}
    AM = [{"id": "AM-F-%02d" % (i + 1), "path": p, "justification": j} for i, (p, j) in enumerate([
        ("frozen_decisions", "MR-P1-ETAPA75-IMPL-004 section 3 D75-F01..F07"), ("windows.primary/secondary", "D75-F01"),
        ("frozen_transform_parameters", "section 6 transform freeze"), ("active_feature_lists", "D75-F05 constant outbound twin columns"),
        ("j3_report_reconciliation", "section 4"), ("holdout_processing", "sections 7-9"), ("limitations", "section 12")])]
    c["amendments"] = AM
    reg = {"contract": "v01_3_FROZEN", "decisions": [{"id": k, "decision": vv} for k, vv in c["frozen_decisions"].items()], "amendments": AM,
           "freeze_rule": "TRANSFORM_FIT_ALLOWED=FALSE after freeze; any change requires a new contract version"}
    a1 = json.dumps(v, indent=1, sort_keys=True, ensure_ascii=True).splitlines()
    b1 = json.dumps(c, indent=1, sort_keys=True, ensure_ascii=True).splitlines()
    d = "\n".join(difflib.unified_diff(a1, b1, "v01_2_J3 (857e529c)", "v01_3_FROZEN", lineterm="")) + "\n"
    return c, d, reg


if __name__ == "__main__":
    sys.exit(main())
