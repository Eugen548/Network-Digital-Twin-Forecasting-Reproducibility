# gate.py - pre-holdout gate (MR-P1-ETAPA75-IMPL-004 section 8). Writes the methodology-freeze receipt.
# Holdout processing may start only if every condition holds.
import os, sys, json
from .common import WS75, cjson, write_excl, sha_file
from .freeze import verify_release
from .frozen import load_frozen


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--reconciliation", required=True)
    ap.add_argument("--contract", required=True)
    ap.add_argument("--contract-sha256", required=True)
    ap.add_argument("--params", required=True)
    ap.add_argument("--params-sha256", required=True)
    ap.add_argument("--active", required=True)
    ap.add_argument("--active-sha256", required=True)
    ap.add_argument("--tests-summary", required=True)
    ap.add_argument("--pilot-regression", required=True)
    ap.add_argument("--training-release", required=True)
    ap.add_argument("--training-manifest-sha256", required=True)
    ap.add_argument("--j3-analysis", required=True)
    ap.add_argument("--artifacts", nargs="*", default=[], help="extra path=sha pairs recorded in the receipt")
    a = ap.parse_args(argv)
    cond = {}
    rec = json.load(open(a.reconciliation))
    cond["J3_REPORT_RECONCILIATION"] = rec.get("status") == "PASS" and rec.get("label_mask_eligibility_errors_found") == 0
    c = json.loads(open(a.contract, "rb").read())
    cond["CONTRACT_FROZEN"] = sha_file(a.contract) == a.contract_sha256 and c.get("status") == "FROZEN" and \
        c["frozen_transform_parameters"]["sha256"] == a.params_sha256 and c["active_feature_lists"]["sha256"] == a.active_sha256
    try:
        p = load_frozen(a.params, a.params_sha256)
        cond["TRANSFORMS_FROZEN"] = p["transform_fit_allowed"] is False
    except Exception:
        cond["TRANSFORMS_FROZEN"] = False
    act = json.loads(open(a.active, "rb").read())
    cond["ACTIVE_LISTS_FROZEN"] = sha_file(a.active) == a.active_sha256 and act.get("status") == "FROZEN"
    ts = open(a.tests_summary).read()
    cond["REGRESSION_AND_ANTI_LEAKAGE_TESTS"] = "ALL_TESTS_PASS=TRUE" in ts and "FROZEN_MODE_TESTS_PASS=TRUE" in ts
    cond["PILOT_REGRESSION_J3"] = a.pilot_regression == "PASS"
    try:
        n = verify_release(a.training_release, a.training_manifest_sha256)
        cond["TRAINING_MANIFEST_VERIFIABLE"] = n > 0
    except SystemExit:
        cond["TRAINING_MANIFEST_VERIFIABLE"] = False
    ana = json.load(open(a.j3_analysis))
    cond["NO_MATERIAL_METHODOLOGICAL_CONTRADICTION"] = ana.get("clock_causal_consistency_violations") == [] and ana.get("proposed_primary_window") == "W_E"
    ok = all(cond.values())
    receipt = {"schema": "paper1-etapa75-freeze-receipt-v1", "order": "MR-P1-ETAPA75-IMPL-004 rev01", "gate": "PASS" if ok else "FAIL",
               "conditions": cond, "TRANSFORM_FIT_ALLOWED": False,
               "artifacts": {"frozen_contract": {"path": a.contract, "sha256": a.contract_sha256},
                             "frozen_transform_parameters": {"path": a.params, "sha256": a.params_sha256},
                             "active_feature_lists": {"path": a.active, "sha256": a.active_sha256},
                             "reconciliation": {"path": a.reconciliation, "sha256": sha_file(a.reconciliation)},
                             "training_release": {"path": a.training_release, "manifest_sha256": a.training_manifest_sha256},
                             "j3_analysis": {"path": a.j3_analysis, "sha256": sha_file(a.j3_analysis)},
                             "tests_summary": {"path": a.tests_summary, "sha256": sha_file(a.tests_summary)}}}
    for x in a.artifacts:
        k, v = x.split("=", 1)
        receipt["artifacts"][k] = {"sha256": v}
    for k, v in sorted(cond.items()):
        print("GATE_%s=%s" % (k, "PASS" if v else "FAIL"))
    if ok:
        p = os.path.join(WS75, "frozen", "PAPER1_ETAPA75_FREEZE_RECEIPT.json")
        write_excl(p, cjson(receipt))
        print("FREEZE_RECEIPT_PATH=%s" % p)
        print("FREEZE_RECEIPT_SHA256=%s" % sha_file(p))
    print("GATE=%s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 6


if __name__ == "__main__":
    sys.exit(main())
