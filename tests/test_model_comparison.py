"""Step 3: model comparison. Leakage safety of new features, fixed criteria, reproducible results."""
import json
import os
import sys

import numpy as np
import pytest

from vusguard.paths import ROOT

sys.path.insert(0, os.path.join(ROOT, "src", "experiments"))
RESULTS = os.path.join(ROOT, "reports", "v2_experiment", "comparison_results.json")


@pytest.fixture(scope="module")
def lab():
    from harness import load_labelled
    return load_labelled()


def test_candidate_set_and_thresholds_are_the_approved_ones():
    from arms import ARMS, CANDIDATES
    import run_comparison as rc
    assert [a.name for a in ARMS] == ["v1_logreg", "random_forest", "grad_boosting", "logreg_bio"]
    assert CANDIDATES == ["random_forest", "grad_boosting", "logreg_bio"]
    assert rc.CRITERIA == {"c1a_min_missense_auc_gain": 0.010, "c1a_ci_lower_bound_above": 0.0,
                           "c1b_min_gain_algorithm_supported": 0.000, "c2_min_point_change_per_drug": -0.05,
                           "c2_ci_upper_bound_at_least": 0.0, "c3a_max_brier_increase": 0.005,
                           "c3b_min_class_coverage": 0.87, "c3c_max_accuracy_drop": 0.01,
                           "c3c_max_abstention_increase": 0.05, "c4_max_unseen_gene_auc_drop": 0.02}
    assert (rc.CI_LEVEL, rc.N_BOOT) == (0.9875, 2000)


def test_new_hotspot_counts_never_see_own_label(lab):
    """Flipping the labels of a row's own gene+position group must not change its features."""
    from arms import bio_features
    cats = ["drug", "gene", "effect", "ctype"]
    candidates = lab[(lab.gene.isin(["rpoB", "pncA", "katG"])) & (lab.effect == "missense_variant")]
    for i in candidates.sample(12, random_state=0).index:      # one row at a time
        target = lab.loc[[i]]
        ref = lab.copy()
        before = bio_features(target, ref).drop(columns=cats).values
        own = ref.group == lab.at[i, "group"]
        ref.loc[own, "label"] = ref.loc[own, "label"].map({"R": "S", "S": "R"})
        after = bio_features(target, ref).drop(columns=cats).values
        assert np.allclose(before, after), lab.at[i, "mutation"]
        # sanity: flipping a NEIGHBOUR's label does change the counts (the check is not vacuous)
    nb = ref.group != lab.at[i, "group"]
    ref.loc[nb, "label"] = "S"
    assert not np.allclose(before, bio_features(target, ref).drop(columns=cats).values)


def test_bio_feature_values_are_sane(lab):
    from arms import bio_features, _johnson
    X = bio_features(lab, lab)
    assert X["rel_pos"].between(0, 1).all()
    assert set(X["is_upstream"].unique()) <= {0.0, 1.0}
    assert _johnson("S", "L") == _johnson("L", "S") and _johnson("S", "S") > _johnson("S", "W")
    assert "pos" not in X.columns              # raw cross-gene codon position removed
    assert not X.isna().any().any()


def test_committed_results_outcome():
    R = json.load(open(RESULTS))
    assert R["criteria_thresholds"]["c1a_min_missense_auc_gain"] == 0.010
    assert R["outcome"]["proposed"] is None                      # no candidate met all four criteria
    v1 = R["arms"]["v1_logreg"]["missense"]["roc_auc"]["mean"]
    assert v1 == pytest.approx(0.962, abs=5e-4)                  # same V1 number as the frozen report
    for arm in R["arms"].values():                               # permutation check: no leakage
        assert abs(arm["label_permutation_missense_auc"]["mean"] - 0.5) < 0.05


@pytest.mark.slow
def test_experiment_reproduces(tmp_path, monkeypatch):
    """Re-running the comparison reproduces the committed results.

    Deterministic outputs (structure, key order, integers, strings, and every pass / all_four_pass /
    outcome decision flag) must match exactly. Float metric values are compared with a tolerance far
    tighter than any meaningful model difference (a real change moves a metric by >1e-3) but looser
    than cross-machine floating-point noise (~1e-15). Byte-for-byte identity is NOT required across
    different hardware; it holds only within one machine.
    """
    import run_comparison as rc
    monkeypatch.setattr(rc, "OUT_DIR", str(tmp_path))
    rc.main()
    got = json.load(open(tmp_path / "comparison_results.json"))
    want = json.load(open(RESULTS))

    def compare(a, b, path=""):
        assert type(a) is type(b), f"{path}: type {type(a).__name__} != {type(b).__name__}"
        if isinstance(a, dict):
            assert list(a.keys()) == list(b.keys()), f"{path}: keys or their order differ"
            for k in a:
                compare(a[k], b[k], f"{path}.{k}")
        elif isinstance(a, list):
            assert len(a) == len(b), f"{path}: length {len(a)} != {len(b)}"
            for i, (x, y) in enumerate(zip(a, b)):
                compare(x, y, f"{path}[{i}]")
        elif isinstance(a, bool):                    # decision flags (pass / all_four_pass): exact
            assert a == b, f"{path}: {a} != {b}"
        elif isinstance(a, float):                   # metric values: tolerant to cross-machine float noise
            assert np.isclose(a, b, rtol=1e-6, atol=1e-9), f"{path}: {a} != {b}"
        else:                                        # ints, strings, None (counts, names, ordering): exact
            assert a == b, f"{path}: {a!r} != {b!r}"

    compare(got, want)
    # deterministic outputs asserted exactly, independent of the float tolerance above
    assert got["outcome"] == want["outcome"]                     # proposed model, passing candidates
    assert got["criteria_thresholds"] == want["criteria_thresholds"]
    assert got["evaluation"] == want["evaluation"]              # rows, counts, seeds, bootstrap config, drug order
    for name, comp in got["comparisons"].items():
        assert comp["all_four_pass"] == want["comparisons"][name]["all_four_pass"], name
        for crit, v in comp.items():
            if isinstance(v, dict) and "pass" in v:
                assert v["pass"] == want["comparisons"][name][crit]["pass"], (name, crit)
