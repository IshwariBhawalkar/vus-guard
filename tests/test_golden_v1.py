"""P0 golden regression: the frozen V1 model must reproduce its original outputs exactly."""
import os

import numpy as np
import pandas as pd
import pytest

from vusguard.paths import ROOT


def test_frozen_model_reproduces_original_vus_predictions(batch):
    v1 = pd.read_csv(os.path.join(ROOT, "reports", "vus_predictions.csv"))
    assert len(batch) == len(v1) == 33906
    assert (batch[["drug", "gene", "mutation", "effect"]].values == v1[["drug", "gene", "mutation", "effect"]].values).all()
    assert np.array_equal(batch.v1_p_resistant.values, v1.p_resistant.values)
    assert (batch.v1_decision.values == v1.decision.values).all()
    assert v1.decision.value_counts().to_dict() == {"S": 30431, "R": 1744, "abstain": 1731}


def test_original_v1_predict_one_unchanged():
    """The original single-variant code still behaves exactly as audited (kept for comparison)."""
    import joblib
    from predict import predict_one
    art = joblib.load(os.path.join(ROOT, "models", "vus_guard.joblib"))
    cat = pd.read_csv(os.path.join(ROOT, "models", "catalogue_lookup.csv"))
    r = predict_one(art, cat, "Rifampicin", "rpoB", "p.Ala450Leu")       # wrong residue, V1 does not check
    assert r["decision"] == "R" and r["p_resistant"] == pytest.approx(0.928, abs=1e-3)
    assert predict_one(art, cat, "Rifampicin", "rpoB", "p.Ser450Leu")["status"] == "in_catalogue"


@pytest.mark.slow
def test_retraining_reproduces_v1(tmp_path):
    from vusguard.reproduce_v1 import reproduce
    res = reproduce(str(tmp_path / "repro"), plots=False)
    assert res["reproduced"], res
