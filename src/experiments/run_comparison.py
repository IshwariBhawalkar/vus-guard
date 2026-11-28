"""Step 3: compare V1 with three pre-declared candidates under identical leakage-aware evaluation.

Every arm gets the same 1,800 rows, the same position-grouped folds (seeds 0-2), the same calibration
splits, the same gene-grouped folds and the same conformal alpha (0.10). Results are evaluated against
the four approved adoption criteria. Nothing here replaces V1: the frozen model and reports are only read.

Writes reports/v2_experiment/comparison_results.json and comparison_summary.md.
Run:  python3 -I src/experiments/run_comparison.py
"""
import json
import os
import sys

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import (MIN_N, MIN_PER_CLASS, ROOT, gene_grouped_cv, load_labelled,  # noqa: E402
                     position_grouped_cv, v1)
from arms import ARMS, CANDIDATES  # noqa: E402

OUT_DIR = os.path.join(ROOT, "reports", "v2_experiment")
N_BOOT, CI_LEVEL, BOOT_SEED = 2000, 0.9875, 20261128   # 98.75% = Bonferroni-corrected 95% (approved)
CRITERIA = {   # approved thresholds; do not change without the project owner's approval
    "c1a_min_missense_auc_gain": 0.010, "c1a_ci_lower_bound_above": 0.0,
    "c1b_min_gain_algorithm_supported": 0.000,
    "c2_min_point_change_per_drug": -0.05, "c2_ci_upper_bound_at_least": 0.0,
    "c3a_max_brier_increase": 0.005, "c3b_min_class_coverage": 0.87,
    "c3c_max_accuracy_drop": 0.01, "c3c_max_abstention_increase": 0.05,
    "c4_max_unseen_gene_auc_drop": 0.02,
}


# ---------------------------------------------------------------- metric helpers
def fast_auc(y, p):
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def platt(run):
    """Platt-calibrate each fold's test scores using that fold's own calibration split."""
    out = np.zeros_like(run["p"])
    for f in np.unique(run["fold"]):
        c = run["cal_fold"] == f
        m = LogisticRegression(C=1e4).fit(logit(run["cal_p"][c]).reshape(-1, 1), run["cal_y"][c])
        t = run["fold"] == f
        out[t] = m.predict_proba(logit(run["p"][t]).reshape(-1, 1))[:, 1]
    return out


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def mean_sd(vals):
    v = np.array([x for x in vals if x is not None and not np.isnan(x)])
    return {"mean": float(v.mean()), "sd": float(v.std())} if len(v) else None


def summarise_arm(lab, pos, gene, mask):
    y = pos[0]["y"]
    m = mask
    cal = [platt(r) for r in pos]
    out = {
        "roc_auc": mean_sd([fast_auc(y[m], r["p"][m]) for r in pos]),
        "pr_auc": mean_sd([average_precision_score(y[m], r["p"][m]) for r in pos]),
        "brier_raw": mean_sd([float(np.mean((r["p"][m] - y[m]) ** 2)) for r in pos]),
        "brier_calibrated": mean_sd([float(np.mean((c[m] - y[m]) ** 2)) for c in cal]),
        "ece_calibrated": mean_sd([ece(y[m], c[m]) for c in cal]),
        "unseen_gene_roc_auc": mean_sd([fast_auc(y[m], r["p"][m]) for r in gene]),
    }
    conf = []
    for r in pos:
        d = r["decision"][m]; yy = y[m]
        decided = d != "abstain"
        conf.append({"coverage_R": r["in_R"][m][yy == 1].mean(), "coverage_S": r["in_S"][m][yy == 0].mean(),
                     "abstain_rate": float((~decided).mean()),
                     "accuracy_on_answered": float(((d[decided] == "R").astype(int) == yy[decided]).mean()),
                     "sensitivity_on_answered": float((d[decided & (yy == 1)] == "R").mean()),
                     "specificity_on_answered": float((d[decided & (yy == 0)] == "S").mean())})
    out["conformal_alpha_0.10"] = {k: mean_sd([c[k] for c in conf]) for k in conf[0]}
    return out


# --------------------------------------------------------------- paired bootstrap
def resamples(groups, mask, rng):
    """N_BOOT row-index resamples drawing gene+position groups with replacement (rows in one group are dependent)."""
    rows = np.where(mask)[0]
    by_group = {}
    for i in rows:
        by_group.setdefault(groups[i], []).append(i)
    keys = list(by_group)
    members = [np.array(by_group[k]) for k in keys]
    return [np.concatenate([members[j] for j in rng.randint(0, len(keys), len(keys))]) for _ in range(N_BOOT)]


def paired_delta(y, arm_runs, v1_runs, mask, boots):
    point = (np.mean([fast_auc(y[mask], r["p"][mask]) for r in arm_runs])
             - np.mean([fast_auc(y[mask], r["p"][mask]) for r in v1_runs]))
    deltas = []
    for idx in boots:
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        deltas.append(np.mean([fast_auc(yb, a["p"][idx]) - fast_auc(yb, b["p"][idx])
                               for a, b in zip(arm_runs, v1_runs)]))
    a = (1 - CI_LEVEL) / 2
    lo, hi = np.percentile(deltas, [100 * a, 100 * (1 - a)])
    return {"delta_auc": float(point), "ci_lower": float(lo), "ci_upper": float(hi),
            "ci_level": CI_LEVEL, "n_boot_used": len(deltas)}


# --------------------------------------------------------------------------- main
def main():
    lab = load_labelled()
    y = (lab["label"] == "R").astype(int).values
    groups = lab["group"].values
    mis = (lab["effect"] == "missense_variant").values
    alg = mis & lab["algorithm_supported"].values
    drugs = {d: mis & (lab["drug"] == d).values for d in sorted(lab["drug"].unique())}
    sufficient = {d: bool(m.sum() >= MIN_N and min(y[m].sum(), m.sum() - y[m].sum()) >= MIN_PER_CLASS)
                  for d, m in drugs.items()}

    runs = {}
    for arm in ARMS:
        print(f"running {arm.name} ...", flush=True)
        pos = position_grouped_cv(lab, arm)
        gene = gene_grouped_cv(lab, arm)
        # leakage check: shuffle all labels, re-run the whole pipeline, score against the SHUFFLED labels
        # (standard permutation test; should be ~0.5). 3 permutations, CV seed 0.
        perm_aucs = []
        for ps in range(3):
            perm_lab = lab.copy()
            perm_lab["label"] = np.random.RandomState(ps).permutation(lab["label"].values)
            yp = (perm_lab["label"] == "R").astype(int).values
            perm = position_grouped_cv(perm_lab, arm, seeds=[0])
            perm_aucs.append(float(fast_auc(yp[mis], perm[0]["p"][mis])))
        runs[arm.name] = {"pos": pos, "gene": gene, "perm_auc_missense": mean_sd(perm_aucs)}

    rng = np.random.RandomState(BOOT_SEED)
    boots = {"missense": resamples(groups, mis, rng), "algorithm_supported": resamples(groups, alg, rng)}
    boots.update({d: resamples(groups, drugs[d], rng) for d in drugs if sufficient[d]})

    results = {"arms": {}, "comparisons": {}, "criteria_thresholds": CRITERIA,
               "evaluation": {"rows": int(len(lab)), "missense": int(mis.sum()), "algorithm_supported_missense": int(alg.sum()),
                              "position_cv_seeds": [r["seed"] for r in runs["v1_logreg"]["pos"]],
                              "bootstrap": {"n": N_BOOT, "unit": "gene+position group", "ci_level": CI_LEVEL,
                                            "seed": BOOT_SEED},
                              "sufficient_drugs": [d for d, s in sufficient.items() if s]}}
    for name, r in runs.items():
        pos, gene = r["pos"], r["gene"]
        a = {"missense": summarise_arm(lab, pos, gene, mis),
             "missense_algorithm_supported_roc_auc": mean_sd([fast_auc(y[alg], p["p"][alg]) for p in pos]),
             "all_in_scope_roc_auc": mean_sd([fast_auc(y, p["p"]) for p in pos]),
             "label_permutation_missense_auc": r["perm_auc_missense"],
             "per_drug_missense": {}}
        for d, m in drugs.items():
            n_r = int(y[m].sum())
            a["per_drug_missense"][d] = {"n": int(m.sum()), "n_R": n_r, "n_S": int(m.sum()) - n_r,
                                         "sufficient_data": sufficient[d],
                                         "roc_auc": mean_sd([fast_auc(y[m], p["p"][m]) for p in pos])}
        results["arms"][name] = a

    base = results["arms"]["v1_logreg"]
    for name in CANDIDATES:
        cand = results["arms"][name]
        c1 = paired_delta(y, runs[name]["pos"], runs["v1_logreg"]["pos"], mis, boots["missense"])
        c1b = paired_delta(y, runs[name]["pos"], runs["v1_logreg"]["pos"], alg, boots["algorithm_supported"])
        per_drug = {d: paired_delta(y, runs[name]["pos"], runs["v1_logreg"]["pos"], drugs[d], boots[d])
                    for d in drugs if sufficient[d]}
        cm, bm = cand["missense"], base["missense"]
        cc, bc = cm["conformal_alpha_0.10"], bm["conformal_alpha_0.10"]
        crit = {
            "1_discrimination": {
                "a_all_labels": c1, "b_algorithm_supported": c1b,
                "pass": bool(c1["delta_auc"] >= CRITERIA["c1a_min_missense_auc_gain"]
                             and c1["ci_lower"] > CRITERIA["c1a_ci_lower_bound_above"]
                             and c1b["delta_auc"] >= CRITERIA["c1b_min_gain_algorithm_supported"])},
            "2_no_drug_clearly_worse": {
                "per_drug": per_drug,
                "pass": bool(all(v["delta_auc"] >= CRITERIA["c2_min_point_change_per_drug"]
                                 and v["ci_upper"] >= CRITERIA["c2_ci_upper_bound_at_least"] for v in per_drug.values()))},
            "3_calibration_and_uncertainty": {
                "brier_calibrated": {"candidate": cm["brier_calibrated"]["mean"], "v1": bm["brier_calibrated"]["mean"]},
                "coverage_R": cc["coverage_R"]["mean"], "coverage_S": cc["coverage_S"]["mean"],
                "accuracy_on_answered": {"candidate": cc["accuracy_on_answered"]["mean"], "v1": bc["accuracy_on_answered"]["mean"]},
                "abstain_rate": {"candidate": cc["abstain_rate"]["mean"], "v1": bc["abstain_rate"]["mean"]},
                "pass": bool(cm["brier_calibrated"]["mean"] <= bm["brier_calibrated"]["mean"] + CRITERIA["c3a_max_brier_increase"]
                             and min(cc["coverage_R"]["mean"], cc["coverage_S"]["mean"]) >= CRITERIA["c3b_min_class_coverage"]
                             and cc["accuracy_on_answered"]["mean"] >= bc["accuracy_on_answered"]["mean"] - CRITERIA["c3c_max_accuracy_drop"]
                             and cc["abstain_rate"]["mean"] <= bc["abstain_rate"]["mean"] + CRITERIA["c3c_max_abstention_increase"])},
            "4_unseen_genes_not_worse": {
                "candidate": cm["unseen_gene_roc_auc"]["mean"], "v1": bm["unseen_gene_roc_auc"]["mean"],
                "pass": bool(cm["unseen_gene_roc_auc"]["mean"] >= bm["unseen_gene_roc_auc"]["mean"] - CRITERIA["c4_max_unseen_gene_auc_drop"])},
        }
        crit["all_four_pass"] = all(v["pass"] for v in crit.values())
        results["comparisons"][name] = crit

    passing = [n for n in CANDIDATES if results["comparisons"][n]["all_four_pass"]]
    results["outcome"] = {
        "candidates_passing_all_criteria": passing,
        "proposed": (max(passing, key=lambda n: results["comparisons"][n]["1_discrimination"]["a_all_labels"]["delta_auc"])
                     if passing else None),
        "note": "No model replaces V1 without the project owner's explicit approval.",
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "comparison_results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    with open(os.path.join(OUT_DIR, "comparison_summary.md"), "w") as fh:
        fh.write(render(results))
    print(json.dumps(results["outcome"], indent=2))


def render(R) -> str:
    f = lambda d: "n/a" if d is None else f"{d['mean']:.3f} ± {d['sd']:.3f}"   # noqa: E731
    arms = list(R["arms"])
    L = ["# Step 3: model comparison (internal, leakage-aware cross-validation)", "",
         f"Rows: {R['evaluation']['rows']} labelled; missense {R['evaluation']['missense']} "
         f"(algorithm-supported {R['evaluation']['algorithm_supported_missense']}). Position-grouped CV seeds "
         f"{R['evaluation']['position_cv_seeds']}; paired group bootstrap n = {N_BOOT}, {CI_LEVEL:.2%} intervals.", "",
         "## Overall (missense unless stated; mean ± SD over 3 seeds)", "",
         "| Metric | " + " | ".join(arms) + " |", "|---|" + "---:|" * len(arms)]
    rows = [("ROC-AUC", lambda a: f(a["missense"]["roc_auc"])),
            ("ROC-AUC, algorithm-supported labels", lambda a: f(a["missense_algorithm_supported_roc_auc"])),
            ("ROC-AUC, all in-scope (incl. rule labels)", lambda a: f(a["all_in_scope_roc_auc"])),
            ("PR-AUC", lambda a: f(a["missense"]["pr_auc"])),
            ("ROC-AUC, unseen genes", lambda a: f(a["missense"]["unseen_gene_roc_auc"])),
            ("Brier, raw score", lambda a: f(a["missense"]["brier_raw"])),
            ("Brier, Platt-calibrated", lambda a: f(a["missense"]["brier_calibrated"])),
            ("ECE, Platt-calibrated", lambda a: f(a["missense"]["ece_calibrated"])),
            ("Conformal coverage R", lambda a: f(a["missense"]["conformal_alpha_0.10"]["coverage_R"])),
            ("Conformal coverage S", lambda a: f(a["missense"]["conformal_alpha_0.10"]["coverage_S"])),
            ("Abstention rate", lambda a: f(a["missense"]["conformal_alpha_0.10"]["abstain_rate"])),
            ("Accuracy on answered", lambda a: f(a["missense"]["conformal_alpha_0.10"]["accuracy_on_answered"])),
            ("Label-permutation AUC, 3 shuffles (should be ~0.5)", lambda a: f(a["label_permutation_missense_auc"]))]
    for label, fn in rows:
        L.append(f"| {label} | " + " | ".join(fn(R["arms"][a]) for a in arms) + " |")
    L += ["", "## Per drug (missense ROC-AUC)", "",
          "| Drug | n (R/S) | sufficient | " + " | ".join(arms) + " |", "|---|---|---|" + "---:|" * len(arms)]
    for d, v in R["arms"]["v1_logreg"]["per_drug_missense"].items():
        L.append(f"| {d} | {v['n']} ({v['n_R']}/{v['n_S']}) | {'yes' if v['sufficient_data'] else 'no'} | "
                 + " | ".join(f(R["arms"][a]["per_drug_missense"][d]["roc_auc"]) for a in arms) + " |")
    L += ["", "## Adoption criteria (candidate vs V1)", "",
          "| Criterion | " + " | ".join(R["comparisons"]) + " |", "|---|" + "---|" * len(R["comparisons"])]

    def c1(c):
        a, b = c["1_discrimination"]["a_all_labels"], c["1_discrimination"]["b_algorithm_supported"]
        return (f"ΔAUC {a['delta_auc']:+.3f} [{a['ci_lower']:+.3f}, {a['ci_upper']:+.3f}]; "
                f"alg-supported {b['delta_auc']:+.3f} → **{'PASS' if c['1_discrimination']['pass'] else 'FAIL'}**")

    def c2(c):
        worst = min(c["2_no_drug_clearly_worse"]["per_drug"].items(), key=lambda kv: kv[1]["delta_auc"])
        return (f"worst: {worst[0]} {worst[1]['delta_auc']:+.3f} [{worst[1]['ci_lower']:+.3f}, {worst[1]['ci_upper']:+.3f}] "
                f"→ **{'PASS' if c['2_no_drug_clearly_worse']['pass'] else 'FAIL'}**")

    def c3(c):
        x = c["3_calibration_and_uncertainty"]
        return (f"Brier {x['brier_calibrated']['candidate']:.3f} vs {x['brier_calibrated']['v1']:.3f}; "
                f"cov R/S {x['coverage_R']:.2f}/{x['coverage_S']:.2f}; acc {x['accuracy_on_answered']['candidate']:.3f} "
                f"vs {x['accuracy_on_answered']['v1']:.3f}; abst {x['abstain_rate']['candidate']:.3f} vs "
                f"{x['abstain_rate']['v1']:.3f} → **{'PASS' if x['pass'] else 'FAIL'}**")

    def c4(c):
        x = c["4_unseen_genes_not_worse"]
        return f"{x['candidate']:.3f} vs {x['v1']:.3f} → **{'PASS' if x['pass'] else 'FAIL'}**"

    for label, fn in [("1 Discrimination", c1), ("2 No drug clearly worse", c2),
                      ("3 Calibration & uncertainty", c3), ("4 Unseen genes", c4)]:
        L.append(f"| {label} | " + " | ".join(fn(c) for c in R["comparisons"].values()) + " |")
    L.append("| **All four** | " + " | ".join("**PASS**" if c["all_four_pass"] else "**FAIL**"
                                             for c in R["comparisons"].values()) + " |")
    L += ["", f"Outcome: {R['outcome']}", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
