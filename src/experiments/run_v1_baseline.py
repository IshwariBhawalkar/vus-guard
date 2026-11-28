"""Step 2: check that the harness reproduces V1 exactly, then record V1's baseline breakdown.

STOPS (exit code 1) if any reproduced V1 number differs from the frozen V1 reports.

Writes reports/v2_experiment/v1_baseline.json. Frozen V1 files are only read.
Run:  python3 -I src/experiments/run_v1_baseline.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import (ROOT, V1_ARM, auc, gene_grouped_cv, load_labelled, per_drug,  # noqa: E402
                     position_grouped_cv, subset_auc, v1)

OUT_DIR = os.path.join(ROOT, "reports", "v2_experiment")
TOL = 1e-9


def reproduce(lab, pos_runs, gene_runs) -> dict:
    frozen = json.load(open(os.path.join(ROOT, "reports", "metrics.json")))
    sanity = json.load(open(os.path.join(ROOT, "reports", "sanity_checks.json")))
    oof = pd.read_csv(os.path.join(ROOT, "reports", "oof_predictions.csv"))
    mis = (lab["effect"] == "missense_variant").values
    checks = {}
    for sub, mask in (("missense_only", mis), ("all_in_scope", np.ones(len(lab), bool))):
        got = subset_auc(lab, pos_runs, mask)
        want = frozen["summary"][sub]["models"]["logreg"]["roc_auc"]
        checks[f"{sub}_roc_auc"] = {"reproduced": got, "frozen": want,
                                    "match": abs(got["mean"] - want["mean"]) < TOL and abs(got["std"] - want["std"]) < TOL}
    # conformal decisions at alpha = 0.10 (missense), averaged over seeds as in train.summarise
    got = {k: float(np.nanmean([v1.metrics(r["y"][mis], r["p"][mis], r["decision"][mis], r["in_R"][mis],
                                           r["in_S"][mis])[k] for r in pos_runs]))
           for k in ("coverage", "abstain_rate", "acc_decided")}
    want = frozen["conformal"]["logreg"]["missense_only"]["0.1"]
    checks["missense_conformal_alpha_0.10"] = {"reproduced": got, "frozen": {k: want[k] for k in got},
                                               "match": all(abs(got[k] - want[k]) < TOL for k in got)}
    r0 = pos_runs[0]
    checks["oof_seed0_vs_reports_oof_predictions"] = {
        "max_abs_p_diff": float(np.abs(r0["p"] - oof["p"].values).max()),
        "decisions_identical": bool((r0["decision"] == oof["decision"].values).all()),
        "match": bool(np.abs(r0["p"] - oof["p"].values).max() < TOL and (r0["decision"] == oof["decision"].values).all())}
    got = [auc(r["y"][mis], r["p"][mis]) for r in gene_runs]
    want = sanity["leave_gene_out_missense_auc"]
    checks["gene_grouped_missense_auc"] = {"reproduced": got, "frozen": want,
                                           "match": all(abs(a - b) < TOL for a, b in zip(got, want))}
    return checks


def main():
    lab = load_labelled()
    pos_runs = position_grouped_cv(lab, V1_ARM)
    gene_runs = gene_grouped_cv(lab, V1_ARM)
    checks = reproduce(lab, pos_runs, gene_runs)
    ok = all(c["match"] for c in checks.values())
    mis = (lab["effect"] == "missense_variant").values
    alg = lab["algorithm_supported"].values
    out = {
        "purpose": "Step 2: the shared harness must reproduce the frozen V1 results exactly before any comparison.",
        "v1_reproduced_exactly": ok,
        "reproduction_checks": checks,
        "v1_baseline": {
            "missense_roc_auc": subset_auc(lab, pos_runs, mis),
            "missense_roc_auc_algorithm_supported_labels_only": subset_auc(lab, pos_runs, mis & alg),
            "missense_roc_auc_no_additional_criterion_only": subset_auc(lab, pos_runs, mis & (lab["label_origin"] == "algorithm").values),
            "missense_n": {"all": int(mis.sum()), "algorithm_supported": int((mis & alg).sum()),
                           "no_additional_criterion": int((mis & (lab["label_origin"] == "algorithm").values).sum())},
            "missense_per_drug": per_drug(lab, pos_runs, mis),
            "unseen_gene_missense_roc_auc": subset_auc(lab, gene_runs, mis),
        },
        "note": "Baseline breakdowns are V1's out-of-fold predictions re-scored on subsets; nothing is retrained differently.",
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "v1_baseline.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps({"v1_reproduced_exactly": ok, **{k: v["match"] for k, v in checks.items()}}, indent=2))
    if not ok:
        sys.exit("STOP: the harness did not reproduce V1. Investigate before any model comparison.")


if __name__ == "__main__":
    main()
