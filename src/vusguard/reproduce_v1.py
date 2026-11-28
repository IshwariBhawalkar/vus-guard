"""Re-run the original V1 pipeline in an isolated copy and compare with the frozen artifacts.

The frozen files in models/ and reports/ are never touched: training runs under
build/repro_v1/ (or a directory you pass). Comparison rules (see provenance/frozen_v1_manifest.json):
  * reports/vus_predictions.csv and reports/sanity_checks.json must be identical
  * out-of-fold decisions must be identical; probabilities may differ by < 1e-9 (floating point)

Run:  python3 src/vusguard/reproduce_v1.py [output_dir]
"""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vusguard.paths import ROOT  # noqa: E402
from vusguard.provenance import sha256_file  # noqa: E402

V1_FILES = ["src/features.py", "src/train.py", "src/sanity_checks.py", "src/plots.py", "src/predict.py",
            "data/processed/catalogue_slim.csv"]


def reproduce(out_dir: str, plots: bool = True) -> dict:
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    for f in V1_FILES:
        os.makedirs(os.path.dirname(os.path.join(out_dir, f)), exist_ok=True)
        shutil.copy2(os.path.join(ROOT, f), os.path.join(out_dir, f))
    steps = ["src/train.py", "src/sanity_checks.py"] + (["src/plots.py"] if plots else [])
    for s in steps:
        subprocess.run([sys.executable, "-I", s], cwd=out_dir, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    f = lambda *p: os.path.join(ROOT, *p)       # noqa: E731
    r = lambda *p: os.path.join(out_dir, *p)    # noqa: E731
    a, b = pd.read_csv(f("reports", "oof_predictions.csv")), pd.read_csv(r("reports", "oof_predictions.csv"))
    res = {
        "vus_predictions_identical": sha256_file(f("reports", "vus_predictions.csv")) == sha256_file(r("reports", "vus_predictions.csv")),
        "sanity_checks_identical": sha256_file(f("reports", "sanity_checks.json")) == sha256_file(r("reports", "sanity_checks.json")),
        "catalogue_lookup_identical": sha256_file(f("models", "catalogue_lookup.csv")) == sha256_file(r("models", "catalogue_lookup.csv")),
        "oof_decisions_identical": bool((a.decision.values == b.decision.values).all()),
        "oof_max_abs_p_diff": float(np.abs(a.p.values - b.p.values).max()),
        "selected_model_identical": (json.load(open(f("reports", "metrics.json")))["selected_model"]
                                     == json.load(open(r("reports", "metrics.json")))["selected_model"]),
        "output_dir": out_dir,
    }
    res["reproduced"] = bool(res["vus_predictions_identical"] and res["sanity_checks_identical"]
                             and res["catalogue_lookup_identical"] and res["oof_decisions_identical"]
                             and res["oof_max_abs_p_diff"] < 1e-9 and res["selected_model_identical"])
    return res


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "build", "repro_v1")
    result = reproduce(out)
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["reproduced"] else 1)
