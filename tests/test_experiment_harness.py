"""Step 2: label provenance and the shared experiment harness."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

from vusguard.paths import CATALOGUE_SLIM, ROOT
from vusguard.provenance import load_json, sha256_file

sys.path.insert(0, os.path.join(ROOT, "src", "experiments"))
PROV_CSV = os.path.join(ROOT, "data", "processed", "label_provenance.csv")


def test_label_provenance_file_checksum():
    assert load_json("label_provenance.json")["output"]["sha256"] == sha256_file(PROV_CSV)


def test_label_provenance_does_not_change_labels():
    """Every label equals V1's rule (WHO final grade 1/2 -> R, 4/5 -> S) on the frozen slim catalogue."""
    prov = pd.read_csv(PROV_CSV)
    slim = pd.read_csv(CATALOGUE_SLIM).set_index(["drug", "variant"])
    grades = slim.loc[list(zip(prov.drug, prov.variant)), "final_grade"].values
    assert (grades == prov.final_grade.values).all()
    assert (prov.label.values == pd.Series(grades).str[0].map({"1": "R", "2": "R", "4": "S", "5": "S"}).values).all()


def test_label_provenance_counts():
    prov = pd.read_csv(PROV_CSV)
    assert (len(prov), (prov.label == "R").sum(), (prov.label == "S").sum()) == (1800, 1383, 417)
    by = prov.groupby(["label_origin", "label"]).size().to_dict()
    assert by == {("algorithm", "R"): 378, ("algorithm", "S"): 375, ("algorithm_qualified", "R"): 78,
                  ("expert_rule", "R"): 895, ("external_evidence", "R"): 32, ("external_evidence", "S"): 42}
    r = prov[prov.label == "R"]
    assert (r.initial_grade.astype(str).str[0] == "3").sum() == 920
    assert (prov.label_origin[prov.label == "S"] != "expert_rule").all()     # no WHO rule creates an S label
    mis = prov[prov.effect == "missense_variant"]
    assert int(mis.algorithm_supported.sum()) == 523


def test_harness_uses_v1_training_rows():
    from harness import load_labelled
    lab = load_labelled()
    assert len(lab) == 1800 and lab["label_origin"].notna().all()


@pytest.fixture(scope="module")
def v1_runs():
    from harness import V1_ARM, gene_grouped_cv, load_labelled, position_grouped_cv
    lab = load_labelled()
    return lab, position_grouped_cv(lab, V1_ARM), gene_grouped_cv(lab, V1_ARM)


def test_harness_reproduces_v1_exactly(v1_runs):
    """If this fails, STOP: no model comparison is valid until V1 is reproduced."""
    from run_v1_baseline import reproduce
    lab, pos, gene = v1_runs
    checks = reproduce(lab, pos, gene)
    assert all(c["match"] for c in checks.values()), checks
    assert checks["missense_only_roc_auc"]["reproduced"]["mean"] == pytest.approx(0.962, abs=5e-4)


def test_committed_v1_baseline_matches(v1_runs):
    from harness import subset_auc
    lab, pos, _ = v1_runs
    b = json.load(open(os.path.join(ROOT, "reports", "v2_experiment", "v1_baseline.json")))
    assert b["v1_reproduced_exactly"] is True
    mis = (lab.effect == "missense_variant").values
    alg = mis & lab.algorithm_supported.values
    assert np.isclose(b["v1_baseline"]["missense_roc_auc_algorithm_supported_labels_only"]["mean"],
                      subset_auc(lab, pos, alg)["mean"], atol=1e-12)
