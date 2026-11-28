"""The four pre-declared model arms for step 3. Settings are fixed in advance, not tuned on results.

  v1_logreg      frozen V1: logistic regression on V1 features (identical to models/vus_guard.joblib's recipe)
  random_forest  V1 features; V1's own random-forest settings (n_jobs=1 for bit-reproducibility)
  grad_boosting  V1 features; scikit-learn HistGradientBoosting with conventional small-data settings
  logreg_bio     logistic regression (V1 settings) on V1 features with biologically motivated changes:
                   - raw codon position (not comparable across genes) replaced by position relative to
                     the H37Rv gene/protein length, plus upstream distance
                   - JOHNSON structure-derived substitution score (Johnson & Overington 1993,
                     J Mol Biol 233:716, PMID 8411177; shipped with Biopython) alongside V1's BLOSUM62
                   - amino-acid physicochemical class change
                   - hotspot counts at +/-3 and +/-30 in addition to V1's +/-10 (same leakage-safe rule:
                     reference rows only, the row's own gene+position group excluded)
All arms use balanced class weights (class imbalance) and the same conformal procedure.
"""
import numpy as np
import pandas as pd
from Bio.Align import substitution_matrices
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from harness import V1_ARM, Arm, v1  # harness puts src/ on the path; v1 = frozen src/train.py

import features as v1f  # noqa: E402  (frozen V1 feature code)
from vusguard.reference import load_reference  # noqa: E402  (verified H37Rv reference)

JOHNSON = substitution_matrices.load("JOHNSON")
AA_CLASS = {**dict.fromkeys("AVLIM", "aliphatic"), **dict.fromkeys("FWY", "aromatic"),
            **dict.fromkeys("STNQ", "polar"), **dict.fromkeys("DE", "acidic"), **dict.fromkeys("KRH", "basic"),
            "G": "glycine", "P": "proline", "C": "cysteine"}
BIO_EXTRA = ["rel_pos", "is_upstream", "log_upstream_dist", "johnson", "class_change", "nR3", "nS3", "nR30", "nS30"]
BIO_NUM = [c for c in v1f.NUM_COLS if c != "pos"] + BIO_EXTRA


def _johnson(r, a):
    if r not in AA_CLASS or a not in AA_CLASS:
        return 0.0
    x = JOHNSON[r, a]
    return float(x if not np.isnan(x) else JOHNSON[a, r])


def neighbour_counts(target, ref, windows=(3, 30)):
    """Labelled R/S reference positions within +/-w of the target (same drug, gene, coordinate type),
    excluding the target's own gene+position group: the same leakage rule as V1's hotspot features."""
    out = np.zeros((len(target), 2 * len(windows)))
    ref = ref[ref["has_pos"] > 0]
    lookup = {k: (g["pos"].values, g["label"].values, g["group"].values)
              for k, g in ref.groupby(["drug", "gene", "ctype"])}
    for i, (drug, gene, ctype, pos, has_pos, grp) in enumerate(
            target[["drug", "gene", "ctype", "pos", "has_pos", "group"]].values):
        if has_pos <= 0 or (drug, gene, ctype) not in lookup:
            continue
        rpos, rlab, rgrp = lookup[(drug, gene, ctype)]
        keep = rgrp != grp
        d = np.abs(rpos[keep] - pos)
        lab = rlab[keep]
        for j, w in enumerate(windows):
            out[i, 2 * j] = ((d <= w) & (lab == "R")).sum()
            out[i, 2 * j + 1] = ((d <= w) & (lab == "S")).sum()
    cols = [f"n{c}{w}" for w in windows for c in ("R", "S")]
    return pd.DataFrame(out, index=target.index, columns=cols)


_REF = None


def bio_features(target, ref):
    global _REF
    if _REF is None:
        _REF = load_reference()
    X = v1.make_X(target, ref)
    parsed = [v1f.parse_mutation(m) for m in target["mutation"]]
    pos, ctype = target["pos"].values, target["ctype"].values
    rel = np.zeros(len(target))
    for i, (g, c, p, hp) in enumerate(zip(target["gene"], ctype, pos, target["has_pos"].values)):
        if hp <= 0 or p <= 0 or g not in _REF.genes:
            continue
        e = _REF.genes[g]
        length = len(e["protein"]) if (c == "p" and e["kind"] == "protein_coding") else e["length_nt"]
        rel[i] = min(p / length, 1.0)
    X["rel_pos"] = rel
    X["is_upstream"] = ((pos < 0) & (target["has_pos"].values > 0)).astype(float)
    X["log_upstream_dist"] = np.where(X["is_upstream"] > 0, np.log1p(np.abs(pos)), 0.0)
    X["johnson"] = [_johnson(p["ref_aa"], p["alt_aa"]) for p in parsed]
    X["class_change"] = [float(p["ref_aa"] in AA_CLASS and p["alt_aa"] in AA_CLASS
                               and AA_CLASS[p["ref_aa"]] != AA_CLASS[p["alt_aa"]]) for p in parsed]
    X = pd.concat([X, neighbour_counts(target, ref)], axis=1)
    return X[v1f.CAT_COLS + BIO_NUM]


def _rf(seed):
    clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=1,
                                 class_weight="balanced_subsample", random_state=seed)
    return Pipeline([("prep", v1.preprocessor()), ("clf", clf)])


def _gb(seed):
    prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), v1f.CAT_COLS),
                              ("num", "passthrough", v1f.NUM_COLS)])
    clf = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=10,
                                         l2_regularization=1.0, class_weight="balanced", early_stopping=False,
                                         random_state=seed)
    return Pipeline([("prep", prep), ("clf", clf)])


def _lr_bio(seed):
    prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), v1f.CAT_COLS),
                              ("num", StandardScaler(), BIO_NUM)])
    return Pipeline([("prep", prep), ("clf", LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"))])


ARMS = [
    V1_ARM,
    Arm("random_forest", v1.make_X, _rf),
    Arm("grad_boosting", v1.make_X, _gb),
    Arm("logreg_bio", bio_features, _lr_bio),
]
CANDIDATES = [a.name for a in ARMS[1:]]
