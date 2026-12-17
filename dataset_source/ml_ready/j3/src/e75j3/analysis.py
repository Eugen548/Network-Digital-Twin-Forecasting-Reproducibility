# analysis.py - J3 TRAINING design analysis (D1-D6, temporal guard sensitivity, availability, clock QC).
# Uses GT for label/coverage statistics only. Output is written OUTSIDE the release (design evidence).
import math, collections
from .common import NS, STAGES, ROLE_CLASSES, TARGETS_ABS, REGIMES, R1_MAIN, TAU_AMBIG_NS, TAU_SENSITIVITY_NS
from .c10_targets import labels
from .c05_replay import measured_s01_availability
from .c11_twin import DTN_COLUMNS, DTZ_COLUMNS

RI = {r[0]: i for i, r in enumerate(REGIMES)}
BENIGN_CFG = ("C2", "C4", "C6")
TASKS = (("event", "m_event"), ("stage_first", "m_stage_first"), ("stage_multi", "m_stage_multi"),
         ("target_abs", "m_target_abs"), ("target_role", "m_target_role"), ("tte", "m_tte"))


def q(v):
    v = sorted(v)
    if not v:
        return None
    pick = lambda p: v[min(len(v) - 1, int(round(p * (len(v) - 1))))]
    return {"n": len(v), "min": v[0], "p10": pick(0.1), "p50": pick(0.5), "p90": pick(0.9), "max": v[-1]}


def mutual_info(pairs):
    n = len(pairs)
    if not n:
        return None
    pxy = collections.Counter(pairs)
    px = collections.Counter(a for a, b in pairs)
    py = collections.Counter(b for a, b in pairs)
    mi = 0.0
    for (a, b), c in pxy.items():
        mi += c / n * math.log2((c / n) / ((px[a] / n) * (py[b] / n)))
    hy = -sum(c / n * math.log2(c / n) for c in py.values())
    return {"mi_bits": round(mi, 4), "h_label_bits": round(hy, 4), "normalised": round(mi / hy, 4) if hy else None, "n": n}


def first_start(gi, c, H):
    inh = [x for x in gi["starts"] if c < x[0] <= c + H]
    return inh[0] if inh else None


def analyse_window(wid, rows, cov, prim, win, ctx):
    H = int(win["horizon_s"] * NS)
    ri = RI[R1_MAIN]
    name2id = {a["inventory_name"]: i for i, a in enumerate(ctx["assets"])}
    out = {"window": win}
    # ---- example counts
    cnt = collections.Counter()
    for r, p in zip(rows, prim):
        cnt["rows"] += 1
        cnt["rows_" + r["profile"] + "_" + r["cls"]] += 1
        if p:
            cnt["primary"] += 1
            cnt["primary_" + r["y"]["state"]] += 1
            if r["y"]["f_time_ambiguous"]:
                cnt["primary_TIME_AMBIGUOUS"] += 1
            for t, mk in TASKS:
                cnt["primary_eligible_" + t] += r["y"][mk]
            cnt["primary_eligible_target_slot_" + R1_MAIN] += r["m_slot"][ri]
        elif r["profile"] == "O_PRIM":
            cnt["partial_" + r["y"]["state"]] += 1
            if r["y"]["f_time_ambiguous"]:
                cnt["partial_TIME_AMBIGUOUS"] += 1
    for c in cov:
        cnt["unobserved_" + c["profile"]] += c["UNOBSERVED"]
    out["example_counts"] = dict(sorted(cnt.items()))
    # ---- D2: state distribution per configuration / benign concurrency / class
    st = collections.defaultdict(collections.Counter)
    for r, p in zip(rows, prim):
        if r["profile"] != "O_PRIM":
            continue
        cfg = r["run"]["configuration"]
        cls = "FULL" if p else "PARTIAL"
        for key in (cfg + "|" + cls, ("BENIGN_CONCURRENT" if cfg in BENIGN_CFG else "NO_BENIGN") + "|" + cls, "ALL|" + cls):
            st[key][r["y"]["state"]] += 1
            if r["y"]["f_time_ambiguous"]:
                st[key]["TIME_AMBIGUOUS(flag)"] += 1
    out["D2_state_distribution"] = {k: dict(v) for k, v in sorted(st.items())}
    out["D2_profile_regime_note"] = "labels and eligibility are identical for F1/F2 and for all regimes by construction (labels depend on cutoff and GT only); y_target_slot depends on the regime (twin slot order) and is reported per regime"
    tk = collections.defaultdict(collections.Counter)
    for r, p in zip(rows, prim):
        if not p:
            continue
        cfg = r["run"]["configuration"]
        y = r["y"]
        for g in (cfg, "ALL"):
            if y["m_event"]:
                tk[g + "|event"][str(y["y_event"])] += 1
            if y["m_stage_first"]:
                tk[g + "|stage_first"][STAGES[y["y_stage_first"]]] += 1
            if y["m_target_abs"]:
                tk[g + "|target_abs"][TARGETS_ABS[y["y_target_abs"]]] += 1
            if y["m_target_role"]:
                tk[g + "|target_role"][ROLE_CLASSES[y["y_target_role"]]] += 1
            for rn, k in RI.items():
                if r["m_slot"][k]:
                    tk[g + "|target_slot_" + rn]["SLOT%d" % r["y_slot"][k]] += 1
            if y["m_tte"]:
                tk[g + "|tte"]["event" if y["e_tte"] == 1 else "censored"] += 1
    out["D2_D4_task_class_distribution_primary"] = {k: dict(sorted(v.items())) for k, v in sorted(tk.items())}
    absent = {}
    for k, v in tk.items():
        g, t = k.split("|", 1)
        if t == "event" and (v.get("0", 0) == 0 or v.get("1", 0) == 0):
            absent[k] = "single class: " + ",".join(sorted(v))
    out["D2_tasks_with_missing_class"] = dict(sorted(absent.items()))
    # runs without eligible examples per task
    by_run = collections.defaultdict(list)
    for r, p in zip(rows, prim):
        by_run[r["run"]["run_key"]].append((r, p))
    runs_no = collections.defaultdict(collections.Counter)
    for key, lst in by_run.items():
        cfg = lst[0][0]["run"]["configuration"]
        for t, mk in TASKS:
            if not any(p and r["y"][mk] for r, p in lst):
                runs_no[cfg][t] += 1
        if not any(p and r["m_slot"][ri] for r, p in lst):
            runs_no[cfg]["target_slot_" + R1_MAIN] += 1
        if not any(p for r, p in lst):
            runs_no[cfg]["any_primary_row"] += 1
        if not any(p and r["y"]["m_event"] and r["y"]["y_event"] == 0 for r, p in lst):
            runs_no[cfg]["event_negative(NO_EVENT)"] += 1
    out["runs_without_eligible_examples"] = {k: dict(v) for k, v in sorted(runs_no.items())}
    # ---- D1: event coverage per (configuration, stage, target)
    cov_by = {(c["run_key"], c["profile"]): c for c in cov}
    ev = collections.defaultdict(collections.Counter)
    distinct = collections.Counter()
    for key, lst in by_run.items():
        run = lst[0][0]["run"]
        gi = lst[0][0]["gi"]
        cfg = run["configuration"]
        cp = cov_by.get((key, "O_PRIM"))
        u0 = min(v["start_ns"] for v in cp["intervals"].values() if v) if cp else None
        span = cp["full_span"] if cp else None
        for s in gi["starts"]:
            k = "%s|%s|%s" % (cfg, s[1], s[2])
            e = ev[k]
            e["gt_starts"] += 1
            e["before_observability_start"] += int(u0 is None or s[0] <= u0)
            e["before_full_observation_start"] += int(span is None or s[0] <= span[0])
            inP = [r for r, p in lst if r["profile"] == "O_PRIM" and not p and r["cutoff"] < s[0] <= r["cutoff"] + H]
            inF = [r for r, p in lst if p and r["cutoff"] < s[0] <= r["cutoff"] + H]
            e["reachable_partial_history"] += int(bool(inP))
            e["reachable_full_history"] += int(bool(inF))
            e["eligible_event"] += int(any(r["y"]["m_event"] for r in inF))
            first = [r for r in inF if first_start(gi, r["cutoff"], H) == s]
            for t, mk in (("stage_first", "m_stage_first"), ("target_abs", "m_target_abs"), ("target_role", "m_target_role")):
                ok = any(r["y"][mk] for r in first)
                e["eligible_" + t] += int(ok)
                distinct[t] += int(ok)
            ok = any(r["y"]["m_tte"] and r["y"]["e_tte"] == 1 for r in first)
            e["eligible_tte"] += int(ok)
            distinct["tte"] += int(ok)
            ok = any(r["m_slot"][ri] for r in first)
            e["eligible_target_slot_" + R1_MAIN] += int(ok)
            distinct["target_slot_" + R1_MAIN] += int(ok)
            distinct["event"] += int(any(r["y"]["m_event"] for r in inF))
            firstP = [r for r in inP if first_start(gi, r["cutoff"], H) == s]
            e["eligible_partial_stage_first"] += int(any(r["y"]["m_stage_first"] for r in firstP))
            distinct["gt_starts"] += 1
    out["D1_event_coverage"] = {k: dict(v) for k, v in sorted(ev.items())}
    stage_cov = collections.defaultdict(collections.Counter)
    for k, v in ev.items():
        cfg, stg, _ = k.split("|")
        for kk, vv in v.items():
            stage_cov[cfg + "|" + stg][kk] += vv
    out["D1_stage_coverage"] = {k: dict(v) for k, v in sorted(stage_cov.items())}
    out["distinct_events_covered_per_task_primary"] = dict(distinct)
    # ---- D1 proxy check: does observed-history length / NaN pattern predict the label?
    pr = [(sum(r["bin_mask"]), r["y"]["state"]) for r, p in zip(rows, prim) if r["profile"] == "O_PRIM" and not p]
    allp = [("FULL" if p else "PARTIAL", r["y"]["state"]) for r, p in zip(rows, prim) if r["profile"] == "O_PRIM"]
    tab = collections.defaultdict(collections.Counter)
    for n, s in pr:
        tab[str(n)][s] += 1
    out["D1_proxy_check"] = {"partial_n_observed_vs_state": {k: dict(v) for k, v in sorted(tab.items(), key=lambda x: int(x[0]))},
                             "MI(n_observed; state) PARTIAL": mutual_info(pr),
                             "MI(FULL/PARTIAL; state) O_PRIM": mutual_info(allp),
                             "MI(n_observed; stage_first) PARTIAL": mutual_info([(sum(r["bin_mask"]), r["y"]["y_stage_first"]) for r, p in zip(rows, prim)
                                                                                 if r["profile"] == "O_PRIM" and not p and r["y"]["m_stage_first"]]),
                             "sequence_length": "fixed T for all rows (no length proxy); NaN pattern = observed-bin count (time since sensor start)"}
    # ---- D5: slices and twin proxies
    sl = collections.defaultdict(collections.Counter)
    for r, p in zip(rows, prim):
        if not p:
            continue
        cfg = r["run"]["configuration"]
        for nm, arr in (("http_only", r["slices"]), ("service_only", r["svc_slices"])):
            if arr[0]:
                sl[nm + "|" + cfg][r["y"]["state"]] += 1
                sl[nm + "|ALL"][r["y"]["state"]] += 1
    out["D5_slices_primary_R0"] = {k: dict(v) for k, v in sorted(sl.items())}
    grp = collections.defaultdict(lambda: [[0, 0.0] for _ in DTN_COLUMNS])
    grz = collections.defaultdict(lambda: [[0, 0.0] for _ in DTZ_COLUMNS])
    slot0_asset = collections.Counter()
    for r, p in zip(rows, prim):
        s = r["twin"][ri]
        if not p or s is None:
            continue
        g1 = "BENIGN_CONCURRENT" if r["run"]["configuration"] in BENIGN_CFG else "NO_BENIGN"
        for g in (g1, "STATE_" + r["y"]["state"]):
            for a in s[0]:
                for j, v in enumerate(a):
                    grp[g][j][0] += 1
                    grp[g][j][1] += v
            for a in s[1]:
                for j, v in enumerate(a):
                    grz[g][j][0] += 1
                    grz[g][j][1] += v
        slot0_asset[str(s[3][0])] += 1
    svc_counts = [len(a["services_tcp"]) for a in ctx["assets"]]
    out["D5_twin_proxy_checks"] = {
        "dtn_means_by_group_R1main": {g: {DTN_COLUMNS[j]: round(x[1] / x[0], 4) if x[0] else None for j, x in enumerate(v)} for g, v in sorted(grp.items())},
        "dtz_means_by_group_R1main_CONFOUNDED": {g: {DTZ_COLUMNS[j]: round(x[1] / x[0], 4) if x[0] else None for j, x in enumerate(v)} for g, v in sorted(grz.items())},
        "slot0_asset_distribution": dict(slot0_asset),
        "svc_static_count_per_asset": svc_counts,
        "svc_static_count_identifies_asset_in_slot_view": len(set(svc_counts)) == len(svc_counts),
        "mitigation": "DTN_F2_slot_view excludes svc_static_count; asset view (absolute identity) only with F1; DT-Z CONFOUNDED sensitivity only",
        "relations_note": "peer counts include any internal host; benign concurrency raises peers_in_seen (observable, not provenance) - report stratified"}
    # ---- temporal guard sensitivity (label side only)
    tau = {}
    evsets = {}
    for tv in TAU_SENSITIVITY_NS:
        c2 = collections.Counter()
        evs = set()
        for r, p in zip(rows, prim):
            if not p:
                continue
            y = labels(r["gi"], r["cutoff"], win, None, name2id, tau=tv)
            c2["ambiguous_rows"] += y["f_time_ambiguous"]
            for t, mk in TASKS:
                c2["eligible_" + t] += y[mk]
            if y["m_event"]:
                for s in r["gi"]["starts"]:
                    if r["cutoff"] < s[0] <= r["cutoff"] + H:
                        evs.add((r["run"]["run_key"], s))
        c2["events_eligible_event_task"] = len(evs)
        evsets[tv] = evs
        tau["%.2fs" % (tv / NS)] = c2
    for tv in TAU_SENSITIVITY_NS:
        d = dict(tau["%.2fs" % (tv / NS)])
        d["events_lost_vs_tau_0.25s"] = len(evsets[TAU_AMBIG_NS] - evsets[tv])
        d["events_gained_vs_tau_0.25s"] = len(evsets[tv] - evsets[TAU_AMBIG_NS])
        tau["%.2fs" % (tv / NS)] = d
    out["temporal_guard_sensitivity_primary"] = {"note": "tau is a conservative assumption, not a measured clock error", "by_tau": tau}
    return out


def analyse(runs, built, lifecycle, ctx):
    res = {"order": "MR-P1-ETAPA75-IMPL-003 rev01", "scope": "TRAINING only", "runs": len(runs),
           "config_coverage": dict(collections.Counter(r["configuration"] for r in runs))}
    for wid, (rows, cov, prim) in built.items():
        res[wid] = analyse_window(wid, rows, cov, prim, _win(wid), ctx)
    # ---- primary window selection rule (contract v01.2-J3 windows.primary_window_selection_rule), TRAINING only
    sel = {}
    for task in ("event", "tte", "stage_first", "target_abs", "target_role", "target_slot_" + R1_MAIN):
        cand = {}
        for wid in built:
            w = res[wid]
            per_cfg = collections.Counter()
            for k, v in w["D1_stage_coverage"].items():
                per_cfg[k.split("|")[0]] += v.get("eligible_" + task, 0)
            all_cfg = all(per_cfg[c] > 0 for c in res["config_coverage"])
            cls_ok = True
            if task == "event":
                dist = w["D2_D4_task_class_distribution_primary"].get("ALL|event", {})
                cls_ok = dist.get("0", 0) > 0 and dist.get("1", 0) > 0
            cand[wid] = {"distinct_eligible_events": w["distinct_events_covered_per_task_primary"].get(task, 0),
                         "eligible_events_per_config": dict(sorted(per_cfg.items())), "all_configs_covered": all_cfg, "both_event_classes": cls_ok}
        ok = [wid for wid, v in cand.items() if v["all_configs_covered"] and v["both_event_classes"]]
        pool = ok if ok else list(cand)
        best = max(pool, key=lambda wid: (cand[wid]["distinct_eligible_events"], wid == "W_A"))
        sel[task] = {"candidates": cand, "selected": best, "constraints_met": bool(ok)}
    res["primary_window_selection"] = sel
    res["proposed_primary_window"] = sel["event"]["selected"] if sel["event"]["selected"] == sel["tte"]["selected"] else "W_A (tie-break; event/tte disagree)"
    # ---- D6: GT structure per configuration (authentic GT terminology)
    pat = collections.defaultdict(collections.Counter)
    for run in runs:
        st = sorted((g["timestamp_ns"], g["stage"], g["target"]) for g in run["gt"] if g["action"] == "start")
        pat[run["configuration"]][" > ".join("%s@%s" % (s, t) for _, s, t in st)] += 1
    res["D6_gt_structure_per_configuration"] = {k: dict(v) for k, v in sorted(pat.items())}
    res["gt_stage_vocabulary"] = sorted(set(g["stage"] for run in runs for g in run["gt"]))
    res["gt_target_vocabulary"] = sorted(set(g["target"] for run in runs for g in run["gt"]))
    # ---- availability: measured (S01) vs modeled
    lags = []
    for run in runs:
        x = measured_s01_availability(run)
        if x:
            lags.extend(v / 1e6 for v in x)
    res["availability"] = {"s01_measured_available_minus_capture_ms": q(lags),
                           "s01_fraction_measured_lag_gt_d": {r[0]: (sum(1 for v in lags if v > (r[1] or 0) / 1e6) / len(lags)) if lags else None for r in REGIMES},
                           "modeled_only": "S02/S03/S04 captures: R1(d) modeled; no availability timestamps written"}
    # ---- clock causal-consistency QC + lifecycle summary (O_PRIM, W_A coverage)
    rows, cov, prim = built["W_A"]
    qc = collections.defaultdict(lambda: collections.defaultdict(list))
    viol = []
    lcs = collections.Counter()
    for run in runs:
        st = sorted(g["timestamp_ns"] for g in run["gt"] if g["action"] == "start")
        g0, gl = st[0], max(g["timestamp_ns"] for g in run["gt"])
        c0 = [c for c in cov if c["run_key"] == run["run_key"] and c["profile"] == "O_PRIM"][0]
        att = [m for m in c0["members"] if not m.startswith("s02")]
        fa = min(c0["intervals"][m]["first_packet_ns"] for m in att)
        la = max(c0["intervals"][m]["end_ns"] for m in att)
        cfg = run["configuration"]
        qc[cfg]["first_attack_packet_minus_first_gt_start_s"].append((fa - g0) / NS)
        qc[cfg]["last_gt_event_minus_last_attack_packet_s"].append((gl - la) / NS)
        for m in c0["members"]:
            qc[cfg]["sensor_start_minus_first_gt_start_s|" + m].append((c0["intervals"][m]["start_ns"] - g0) / NS)
            lcs["%s|%s|%s" % (cfg, m, c0["intervals"][m]["basis"].split("(")[0])] += 1
        if fa <= g0 or gl < la:
            viol.append(run["run_id"])
    res["clock_causal_consistency_qc"] = {cfg: {k: q(v) for k, v in sorted(d.items())} for cfg, d in sorted(qc.items())}
    res["clock_causal_consistency_violations"] = viol
    res["sensor_basis_counts"] = dict(sorted(lcs.items()))
    # ---- D3: vprod source
    vp = collections.defaultdict(list)
    for run in runs:
        if "s04_vprod.pcap" in run["captures"]:
            pk = run["captures"]["s04_vprod.pcap"]["packets"]
            if pk:
                vp["first_to_last_packet_s"].append((max(p["ts"] for p in pk) - min(p["ts"] for p in pk)) / NS)
                vp["packets"].append(len(pk))
    res["D3_vprod_packet_span"] = {k: q(v) for k, v in vp.items()}
    lcv = collections.Counter()
    for rid, e in lifecycle.items():
        for m, s in e.get("sensors", {}).items():
            lcv["%s:%s" % (m, s.get("status"))] += 1
        for k in e.get("d3_vprod_evidence", {}).get("findings", []):
            lcv["d3:" + k] += 1
    res["D3_lifecycle_status_counts"] = dict(sorted(lcv.items()))
    return res


def _win(wid):
    from .common import WIN, WIN_E
    return WIN if wid == "W_A" else WIN_E


def provenance_diag(built):
    """SEPARATE diagnostics (uses capture origin; never an input, label, filter or slice of the main predictor)."""
    out = {}
    for wid, (rows, cov, prim) in built.items():
        c = collections.Counter()
        ports = collections.Counter()
        for r, p in zip(rows, prim):
            if not p:
                continue
            dm = r["diag_member_counts"]
            tot = sum(dm.values())
            ben = sum(v for k, v in dm.items() if k.startswith("s02"))
            for nm, arr in (("http_only", r["slices"]), ("service_only", r["svc_slices"])):
                key = nm if arr[0] else "not_" + nm
                c[key + "_rows"] += 1
                c[key + "_history_packets"] += tot
                c[key + "_history_packets_from_benign_capture"] += ben
                if tot and ben == tot:
                    c[key + "_rows_benign_capture_only"] += 1
            if tot and ben == tot:
                for k, v in r["diag_ports"].items():
                    ports[k] += v
        out[wid] = {"counts": dict(sorted(c.items())), "service_port_histogram_benign_only_history_rows": dict(ports.most_common(20))}
    out["note"] = "diagnostics only; not an input, label, filter or slice of the main predictor"
    return out
