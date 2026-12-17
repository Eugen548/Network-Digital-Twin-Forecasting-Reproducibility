"""J7 synthetic tests. python3 -I test_j7.py STATS_PATH STATS_SHA WORKDIR. Synthetic data only."""
import json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); T = os.path.join(HERE, "..", "tools"); sys.path.insert(0, T)
import j7_labels as LB
stats, sha, wd = sys.argv[1:4]; ok = 0; bad = 0
def chk(name, cond):
    global ok, bad
    print(("PASS " if cond else "FAIL ") + name); ok += bool(cond); bad += (not cond)
S = 10**9
# --- labels (hand computed), H=5 s, tau=0.25 s
st = [(10 * S + 500_000_000, "initial_access", "VM221"), (10 * S + 800_000_000, "initial_access", "VM221"), (20 * S, "exfiltration", "VM222")]; E = 20 * S
r = LB.label_row(8 * S, st, E); chk("NEXT in horizon, first-bin same stage", r["state"] == "NEXT_STAGE" and r["m_event"] and r["m_stage"] and r["y_stage"] == 2 and r["y_target"] == 0 and abs(r["y_tte"] - 2.5) < 1e-9)
r = LB.label_row(2 * S, st, E); chk("NO_EVENT when no start and c+H<=E", r["state"] == "NO_EVENT" and r["m_event"] and r["y_event"] == 0)
r = LB.label_row(E + S, st, E); chk("CENSORED when no start after c and c+H>E (c beyond last start)", r["state"] == "CENSORED" and not r["m_event"] and r["e_tte"] == 0 and r["m_tte"])
r = LB.label_row(19 * S, st, E); chk("start at E inside horizon -> NEXT, not censored", r["state"] == "NEXT_STAGE")
r = LB.label_row(10 * S + 400_000_000, st, E); chk("TIME_AMBIGUOUS masks (start within tau of c)", r["amb"] and not r["m_event"] and not r["m_tte"])
r = LB.label_row(5 * S + 300_000_000, st, E); chk("start within tau of c+H -> ambiguous", r["amb"] and not r["m_event"])
st2 = [(10 * S + 100_000_000, "scanning", "VM221"), (10 * S + 600_000_000, "initial_access", "VM221")]
r = LB.label_row(8 * S, st2, 30 * S); chk("stage tie in first bin -> stage masked, event kept", r["m_event"] and not r["m_stage"] and r["m_target"])
st3 = [(10 * S + 100_000_000, "scanning", "VM221"), (10 * S + 600_000_000, "scanning", "VM222")]
r = LB.label_row(8 * S, st3, 30 * S); chk("target tie -> target masked", r["m_stage"] and not r["m_target"])
# --- end-to-end
def run(tag, args=()):
    d = os.path.join(wd, tag); subprocess.run([sys.executable, "-I", os.path.join(HERE, "synth_make.py"), d] + list(args) , check=True, capture_output=True) if False else None
    return d
def make(tag, brk):
    d = os.path.join(wd, tag); subprocess.run([sys.executable, "-I", os.path.join(HERE, "synth_make.py"), d, brk, stats, sha], check=True); return d
def ev(d, extra=()):
    return subprocess.run([sys.executable, "-I", os.path.join(T, "j7_eval.py"), "--config", os.path.join(d, "config.json"), "--out", os.path.join(d, "out"), "--B", "200", "--workers", "2"] + list(extra), capture_output=True, text=True)
d = make("ok", "ok"); p = ev(d); chk("evaluator runs on synthetic", p.returncode == 0 and "J7_DONE" in p.stdout)
R = json.load(open(os.path.join(d, "out", "J7_RESULT.json"))); A = R["analyses"]["ALL"]; F = A["families"]
chk("family sizes 18/8/8/4", [F[k]["n_pairs"] for k in ("PRIMARY_18", "DTEXT_8", "EXPL_M4_vs_DTN_8", "EXPL_BSCHED_4")] == [18, 8, 8, 4])
m4m1 = [x for x in F["PRIMARY_18"]["pairs"] if x["a"] == "M4" and x["b"] == "M1" and x["profile"] == "F1"][0]; chk("M4-M1 diff > 0 (planted skill)", m4m1["STRAT_FIXED"]["diff"] > 0)
bs = [x for x in F["EXPL_BSCHED_4"]["pairs"] if x["a"] == "M4"][0]; chk("M4-B_SCHED_OBS strongly positive", bs["STRAT_FIXED"]["diff"] > 0.1)
chk("Holm >= raw p everywhere (primary)", all(x["STRAT_FIXED"]["p_holm"] >= x["STRAT_FIXED"]["p_two_sided"] - 1e-12 for x in F["PRIMARY_18"]["pairs"]))
cov = A["coverage"]["per_run"]; edge = [k for k, v in cov.items() if v["grid"]["miss"] == 1]; chk("MISS accounted and consistent with declared", len(edge) == 2 and all(cov[k]["grid"]["consistent"] for k in cov))
chk("sensitivity analyses present (EXCL_EDGE_MISS/V1/09402)", all(k in R["analyses"] for k in ("EXCL_EDGE_MISS", "EXCL_COMPANION_V1", "EXCL_09402")))
chk("F2 target_slot marked NOT_EVALUABLE_FROM_LEDGER", F["SECONDARY_EXPLORATORY"]["target_slot|F2"]["status"] == "NOT_EVALUABLE_FROM_LEDGER")
chk("design = 4 runs per config strata", F["PRIMARY_18"]["design"] == {"C%d" % i: 4 for i in range(1, 7)})
chk("ABSTAIN = first 5 grid cutoffs minus MISS slot (common population)", all(v["rows"]["abstain"] == 5 - (v["grid"]["miss"] or 0) for v in cov.values()))
p1 = ev(make("ab", "abstain_noncommon")); chk("gate: ABSTAIN not common is refused", p1.returncode != 0 and "ABSTAIN not common" in (p1.stderr + p1.stdout))
p2 = ev(make("cl", "cells")); chk("gate: cell set != registry is refused", p2.returncode != 0 and "cells set" in (p2.stderr + p2.stdout))
c = json.load(open(os.path.join(d, "config.json"))); c["pins"]["j4_stats_sha256"] = "0" * 64; json.dump(c, open(os.path.join(d, "config_badsha.json"), "w"))
p3 = subprocess.run([sys.executable, "-I", os.path.join(T, "j7_eval.py"), "--config", os.path.join(d, "config_badsha.json"), "--out", os.path.join(d, "out_bad"), "--B", "50"], capture_output=True, text=True); chk("gate: j4_stats sha mismatch refused", p3.returncode != 0 and "sha mismatch" in (p3.stderr + p3.stdout))
# determinism
p4 = subprocess.run([sys.executable, "-I", os.path.join(T, "j7_eval.py"), "--config", os.path.join(d, "config.json"), "--out", os.path.join(d, "out2"), "--B", "200", "--workers", "1"], capture_output=True, text=True)
R2 = json.load(open(os.path.join(d, "out2", "J7_RESULT.json"))); chk("deterministic: same seed, workers 1 vs 2 identical estimates", json.dumps(R2["analyses"]["ALL"]["families"]["PRIMARY_18"], sort_keys=True) == json.dumps(F["PRIMARY_18"], sort_keys=True))
print("TESTS pass=%d fail=%d" % (ok, bad)); sys.exit(1 if bad else 0)
