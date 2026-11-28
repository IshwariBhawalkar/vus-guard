"""Leakage-aware evaluation harness shared by V1 and every candidate model.

It reuses the frozen V1 code (src/train.py, src/features.py) for folds, calibration splits,
hotspot features and conformal prediction, so every model sees exactly the same data and splits:

  position-grouped CV  (V1 protocol, train.run_cv): seeds 0-2, 5 folds grouped by gene+position;
                       25% of training groups held out for conformal calibration (seed*100+fold);
                       hotspot features computed from the proper-training rows only.
  gene-grouped CV      (V1 protocol, sanity_checks.cv_auc): seeds 0-2, 5 folds grouped by gene.

A model "arm" supplies only (a) a feature function and (b) a model factory.
"""
import os
import sys
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
import train as v1  # noqa: E402  (frozen V1 code; importing does not train or write anything)

LABEL_PROVENANCE = os.path.join(ROOT, "data", "processed", "label_provenance.csv")
SEEDS = list(v1.SEEDS)              # [0, 1, 2]
GENE_CV_SEEDS = [0, 1, 2]           # as in src/sanity_checks.py
MIN_N, MIN_PER_CLASS = 20, 5        # per-drug "sufficient data" rule (approved criterion 2)


@dataclass
class Arm:
    name: str
    features: Callable              # (target_df, reference_df) -> X
    model: Callable                 # (seed) -> unfitted sklearn estimator


V1_ARM = Arm("v1_logreg", v1.make_X, lambda seed: v1.make_model("logreg", seed))


def load_labelled() -> pd.DataFrame:
    """V1's labelled in-scope rows (same order as train.py), with label provenance attached."""
    base = v1.load_data()
    lab = base[base["label"].isin(["R", "S"])].reset_index(drop=True)
    prov = pd.read_csv(LABEL_PROVENANCE)
    assert (prov[["drug", "variant", "label"]].values == lab[["drug", "variant", "label"]].values).all(), \
        "label_provenance.csv does not match V1's training labels"
    lab["label_origin"] = prov["label_origin"].values
    lab["algorithm_supported"] = prov["algorithm_supported"].values
    return lab


def position_grouped_cv(lab: pd.DataFrame, arm: Arm, seeds=SEEDS, alpha=v1.ALPHA) -> list:
    """Out-of-fold predictions per seed under V1's protocol, with conformal decisions at `alpha`."""
    y = (lab["label"] == "R").astype(int).values
    runs = []
    for seed in seeds:
        fold = v1.group_folds(lab["group"].values, seed, v1.N_FOLDS)
        p = np.zeros(len(lab))
        dec = np.empty(len(lab), dtype=object)
        in_r, in_s = np.zeros(len(lab), bool), np.zeros(len(lab), bool)
        cal_p, cal_y, cal_bin, cal_fold = [], [], [], []
        for f in range(v1.N_FOLDS):
            te = fold == f
            tr_all = lab[~te]
            is_cal = v1.split_groups(tr_all["group"].values, v1.CAL_FRAC, seed * 100 + f)
            proper, cal, test = tr_all[~is_cal], tr_all[is_cal], lab[te]
            m = arm.model(seed).fit(arm.features(proper, proper), (proper["label"] == "R").astype(int).values)
            pc = m.predict_proba(arm.features(cal, proper))[:, 1]
            pt = m.predict_proba(arm.features(test, proper))[:, 1]
            yc = (cal["label"] == "R").astype(int).values
            q = v1.conformal_thresholds(pc, yc, v1.bin_of(cal["effect"]), alpha)
            d, r, s = v1.conformal_decide(pt, v1.bin_of(test["effect"]), q)
            idx = np.where(te)[0]
            p[idx], dec[idx], in_r[idx], in_s[idx] = pt, d, r, s
            cal_p.append(pc); cal_y.append(yc); cal_bin.append(v1.bin_of(cal["effect"])); cal_fold.append(np.full(len(pc), f))
        runs.append({"seed": seed, "y": y, "p": p, "decision": dec, "in_R": in_r, "in_S": in_s, "fold": fold,
                     "cal_p": np.concatenate(cal_p), "cal_y": np.concatenate(cal_y),
                     "cal_bin": np.concatenate(cal_bin), "cal_fold": np.concatenate(cal_fold)})
    return runs


def gene_grouped_cv(lab: pd.DataFrame, arm: Arm, seeds=GENE_CV_SEEDS) -> list:
    """Out-of-fold predictions per seed when whole genes are held out (V1 sanity-check protocol)."""
    y = (lab["label"] == "R").astype(int).values
    runs = []
    for seed in seeds:
        fold = v1.group_folds(lab["gene"].values, seed, v1.N_FOLDS)
        p = np.full(len(lab), np.nan)
        for f in range(v1.N_FOLDS):
            te = fold == f
            tr = lab[~te]
            m = arm.model(seed).fit(arm.features(tr, tr), (tr["label"] == "R").astype(int).values)
            p[te] = m.predict_proba(arm.features(lab[te], tr))[:, 1]
        runs.append({"seed": seed, "y": y, "p": p})
    return runs


def auc(y, p):
    return float(roc_auc_score(y, p)) if len(set(y)) == 2 else None


def mean_std(values):
    v = [x for x in values if x is not None]
    return {"mean": float(np.mean(v)), "std": float(np.std(v))} if v else None


def subset_auc(lab, runs, mask) -> dict:
    """AUC per seed on a row subset, then mean and std over seeds (V1's way of summarising)."""
    mask = np.asarray(mask)
    return mean_std([auc(r["y"][mask], r["p"][mask]) for r in runs])


def per_drug(lab, runs, mask) -> dict:
    """Per-drug AUC (mean over seeds) with sample sizes and the 'sufficient data' flag."""
    out = {}
    mask = np.asarray(mask)
    for drug in sorted(lab["drug"].unique()):
        m = mask & (lab["drug"] == drug).values
        y = runs[0]["y"][m]
        n_r, n_s = int(y.sum()), int(len(y) - y.sum())
        out[drug] = {"n": int(m.sum()), "n_R": n_r, "n_S": n_s,
                     "sufficient_data": bool(m.sum() >= MIN_N and min(n_r, n_s) >= MIN_PER_CLASS),
                     "roc_auc": subset_auc(lab, runs, m) if min(n_r, n_s) > 0 else None}
    return out
