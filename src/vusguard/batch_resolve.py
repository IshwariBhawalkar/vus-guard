"""Write the V1.1 resolved predictions for all WHO grade-3 variants as NEW versioned files.

The original V1 outputs (reports/vus_predictions.csv etc.) are never modified.
Outputs:
  reports/v1.1_resolved/vus_predictions_resolved_v1.1.csv   (5 MB; regenerated, not committed to git)
  reports/v1.1_resolved/resolution_summary_v1.1.json         (committed)

Run:  python3 src/vusguard/batch_resolve.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vusguard import DECISION_LAYER_VERSION, MODEL_VERSION  # noqa: E402
from vusguard.paths import REPORTS, RESOLVED_DIR  # noqa: E402
from vusguard.provenance import verify_frozen_v1  # noqa: E402
from vusguard.resolve import Resolver  # noqa: E402
from vusguard.safety import REASONS  # noqa: E402

CSV = os.path.join(RESOLVED_DIR, f"vus_predictions_resolved_v{DECISION_LAYER_VERSION}.csv")
SUMMARY = os.path.join(RESOLVED_DIR, f"resolution_summary_v{DECISION_LAYER_VERSION}.json")


def build() -> pd.DataFrame:
    b = Resolver().resolve_catalogue_vus()
    b["v1_p_resistant"] = b["v1_p_resistant"].round(4)        # same precision as the V1 file
    return b


def check_against_v1(b: pd.DataFrame) -> dict:
    """The frozen model must reproduce the original V1 batch exactly."""
    v1 = pd.read_csv(os.path.join(REPORTS, "vus_predictions.csv"))
    same_rows = bool((v1[["drug", "gene", "mutation"]].values == b[["drug", "gene", "mutation"]].values).all())
    return {"rows": int(len(b)), "same_rows_and_order": same_rows,
            "p_resistant_identical": bool(same_rows and np.array_equal(v1.p_resistant.values, b.v1_p_resistant.values)),
            "v1_decision_identical": bool(same_rows and (v1.decision.values == b.v1_decision.values).all())}


def summarise(b: pd.DataFrame, v1check: dict) -> dict:
    trans = pd.crosstab(b.v1_decision, b.final_decision)
    reasons = {}
    for codes in b.reason_codes:
        for c in codes.split(";"):
            reasons[c] = reasons.get(c, 0) + 1
    changed = b[b.decision_changed]
    return {
        "decision_layer_version": DECISION_LAYER_VERSION,
        "model_version": f"{MODEL_VERSION} (frozen, unchanged)",
        "interpretation": (
            "These are decision-layer corrections applied AROUND the unchanged V1 model. They change which "
            "model outputs are reported, not the model. They do not improve, and must not be described as "
            "improving, ML performance: the metrics in reports/metrics.json and reports/sanity_checks.json "
            "describe the V1 model only, measured by internal cross-validation on WHO-labelled variants. "
            "None of these predictions has been validated against laboratory phenotypes."),
        "inputs": "WHO catalogue 2023 grade-3 (uncertain significance) variants with in-scope effects",
        "frozen_v1_reproduction": v1check,
        "counts_v1": b.v1_decision.value_counts().to_dict(),
        "counts_resolved": b.final_decision.value_counts().to_dict(),
        "transitions_v1_to_resolved": {r: trans.loc[r].to_dict() for r in trans.index},
        "decisions_changed": int(len(changed)),
        "r_s_flips": int(((b.v1_decision == "R") & (b.final_decision == "S")).sum()
                         + ((b.v1_decision == "S") & (b.final_decision == "R")).sum()),
        "changed_by_reason": changed.groupby("reason_codes").size().sort_values(ascending=False).to_dict(),
        "changed_by_effect": changed.groupby("effect").size().sort_values(ascending=False).to_dict(),
        "reason_code_counts": reasons,
        "reason_code_meanings": {k: REASONS[k] for k in reasons},
        "reference_check": b.reference_check.value_counts().to_dict(),
    }


def main():
    verify_frozen_v1()
    b = build()
    v1check = check_against_v1(b)
    if not all(v for k, v in v1check.items() if k != "rows"):
        sys.exit(f"Frozen V1 model did not reproduce the original predictions: {v1check}")
    os.makedirs(RESOLVED_DIR, exist_ok=True)
    b.to_csv(CSV, index=False)
    s = summarise(b, v1check)
    with open(SUMMARY, "w") as fh:
        json.dump(s, fh, indent=2)
    verify_frozen_v1()                       # originals still untouched
    print(json.dumps({k: s[k] for k in ("frozen_v1_reproduction", "counts_v1", "counts_resolved",
                                        "decisions_changed", "r_s_flips")}, indent=2))
    print(f"wrote {CSV}\nwrote {SUMMARY}")


if __name__ == "__main__":
    main()
