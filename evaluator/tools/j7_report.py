#!/usr/bin/env python3
"""J7 report writer: J7_RESULT.json -> CSV tables + markdown summary (no new statistics). usage: python3 -I j7_report.py RESULT.json OUTDIR"""
import csv, json, os, sys
R = json.load(open(sys.argv[1])); out = sys.argv[2]; os.makedirs(out, exist_ok=True); md = ["# J7 result summary", "", "mode: %s; confirmatory_valid: %s; verdict: %s; B=%s; seed=%s; wall_s=%s" % (R.get("mode"), R.get("confirmatory_valid"), R.get("verdict"), R.get("B"), R.get("seed"), R.get("wall_s")), ""]
for an, A in R["analyses"].items():
    if not isinstance(A, dict) or "families" not in A: continue
    for fn, F in A["families"].items():
        if "pairs" in F:
            with open(os.path.join(out, "%s__%s.csv" % (an, fn)), "w", newline="") as f:
                w = csv.writer(f); w.writerow(["a", "b", "profile", "auprc_a", "auprc_b", "diff", "ci95_lo", "ci95_hi", "p_two_sided", "p_holm", "B_valid"])
                for p in F["pairs"]:
                    s = p["STRAT_FIXED"]; w.writerow([p["a"], p["b"], p["profile"], p.get("auprc_a"), p.get("auprc_b"), s["diff"], s["ci95"][0], s["ci95"][1], s["p_two_sided"], s.get("p_holm"), s["B_valid"]])
            if an == "ALL":
                md.append("## %s (rows=%s, runs=%s)" % (fn, F["n_rows"], F["n_runs"])); md.append("| a | b | profil | diff | IC95% | p_Holm |"); md.append("|---|---|---|---|---|---|")
                for p in F["pairs"]:
                    s = p["STRAT_FIXED"]; ci = s["ci95"]; md.append("| %s | %s | %s | %.4f | [%s, %s] | %s |" % (p["a"], p["b"], p["profile"], s["diff"], "%.4f" % ci[0] if ci[0] is not None else "NA", "%.4f" % ci[1] if ci[1] is not None else "NA", "%.4g" % s["p_holm"] if s.get("p_holm") is not None else "NA"))
                md.append("")
    if an == "ALL":
        cov = A["coverage"]["per_run"]; tot = {}
        for v in cov.values():
            for k, x in v["rows"].items():
                if isinstance(x, (int, float)): tot[k] = tot.get(k, 0) + x
            tot["grid_miss"] = tot.get("grid_miss", 0) + (v["grid"]["miss"] or 0)
        md.append("## Coverage (all runs)"); md.append(json.dumps(tot)); md.append("")
A = R["analyses"].get("ALL", {}); ex = A.get("extended")
if ex:
    with open(os.path.join(out, "ALL__threshold_calibration.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["cell", "auroc", "auprc_point", "brier_raw", "ece_raw", "brier_cal", "ece_cal", "policy", "precision", "recall", "f1", "tp", "fp", "fn"])
        for c, o in sorted(ex["threshold_calibration"].items()):
            for p, q in o["policies"].items(): w.writerow([c, o["auroc"], o["auprc_point"], o["brier_raw"], o["ece_raw"], o.get("brier_calibrated"), o.get("ece_calibrated"), p, q.get("precision", q.get("status")), q.get("recall"), q.get("f1"), q.get("tp"), q.get("fp"), q.get("fn")])
    with open(os.path.join(out, "ALL__alarms.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["cell", "policy", "n_alarm_episodes", "positive_cutoffs", "confirmed", "unconfirmed", "events", "anticipated", "anticipated_proportion", "lead_mean_s", "lead_median_s"])
        for c, o in sorted(ex["alarms_C1_C6"].items()):
            for p, q in o.items():
                if "status" in q: w.writerow([c, p, q["status"]]); continue
                w.writerow([c, p, q["n_alarms"], q["positive_cutoffs"], q["n_confirmed"], q["n_unconfirmed"], q["n_events"], q["n_anticipated"], q["coverage"], q["lead_mean_s"], q["lead_median_s"]])
    EV = ex["events"]; md.append("## Events (C02): " + json.dumps(EV["event_sets"]) + " reasons=" + json.dumps(EV["not_eligible_reasons"])); md.append("")
    with open(os.path.join(out, "ALL__events_operational.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["cell", "policy", "observable", "eligible", "not_eligible", "hist_anticipated", "hist_cond", "hist_global", "op_DEMONSTRATED", "op_INDETERMINATE", "op_AFTER_EVENT", "op_NOT_PREDICTED", "op_demo_cond", "op_demo_global", "op_upper_global", "lead_op_median_s", "lead_op_conservative_median_s", "episodes", "epi_hist_anticipated", "epi_hist_cond", "epi_hist_global", "epi_op_DEMONSTRATED", "epi_op_INDETERMINATE", "epi_op_AFTER_EVENT", "epi_op_NOT_PREDICTED", "epi_op_demo_cond", "epi_op_demo_global", "epi_lead_op_median_s"])
        for c, o in sorted(EV["cells"].items()):
            for p, q in o.items():
                if "status" in q: w.writerow([c, p, q["status"]]); continue
                h = q["historical"]; op = q["operational"]; k = op["counts"]; ep = q["episode_based"]
                w.writerow([c, p, q["n_events_observable"], q["n_events_eligible"], q["n_events_not_eligible"], h["anticipated"], h["conditional_on_eligible"], h["global_over_observable"], k["DEMONSTRATED"], k["INDETERMINATE"], k["AFTER_EVENT"], k["NOT_PREDICTED"], op["demonstrated_conditional_on_eligible"], op["demonstrated_global_over_observable"], op["upper_bound_global_if_indeterminate_counted"], op["lead_op_point_median_s"], op["lead_op_conservative_median_s"]] + ([ep["n_alarm_episodes"], ep["historical"]["anticipated"], ep["historical"]["conditional_on_eligible"], ep["historical"]["global_over_observable"], ep["operational"]["counts"]["DEMONSTRATED"], ep["operational"]["counts"]["INDETERMINATE"], ep["operational"]["counts"]["AFTER_EVENT"], ep["operational"]["counts"]["NOT_PREDICTED"], ep["operational"]["demonstrated_conditional_on_eligible"], ep["operational"]["demonstrated_global_over_observable"], ep["operational"]["lead_op_point_median_s"]]))
    md.append("tau sensitivity (incl. tau + per-run GT bound): " + json.dumps({k: {"n_eligible": v["n_eligible"]} for k, v in ex["tau_sensitivity"].items()})); md.append("")
    md.append("## Availability"); md.append(json.dumps(ex["availability"])); md.append("")
    with open(os.path.join(out, "ALL__tte.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["model_profile", "status", "n_used", "c_index", "ibs_discrete_1_4s", "nll_mean"])
        for k, q in sorted(ex["tte"].items()): w.writerow([k, q.get("status", "OK"), q.get("n_rows_used"), q.get("c_index_harrell_horizon_risk"), q.get("ibs_discrete_mean_taus_1_4s"), q.get("nll_mean")])
    md.append("## Latency by configuration (ms): bounded"); md.append(json.dumps(ex["latency_bounded_ms"]["all"])); md.append("raw (point estimate, uncertainty NOT included)"); md.append(json.dumps(ex["latency_bounded_ms"]["raw_all"])); md.append("")
    md.append("## Resources hw01"); md.append(json.dumps(ex["resources_hw01"])); md.append("")
open(os.path.join(out, "J7_SUMMARY.md"), "w").write("\n".join(md)); print("REPORT_DONE")
