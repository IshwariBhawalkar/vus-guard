#!/usr/bin/env bash
# Reproduce everything from public sources without touching the frozen V1 artifacts.
#   1. fetch the WHO catalogue at the pinned commit and verify the frozen slim CSV
#   2. retrain V1 in build/repro_v1/ and compare with the frozen model outputs
#   3. regenerate the decision-layer summary, the label-provenance file and the V1 baseline
#   4. run the test suite
# The H37Rv reference tables are committed; rebuild them with src/vusguard/build_reference.py.
set -euo pipefail
cd "$(dirname "$0")"
pip install -r requirements-dev.txt
python3 -I src/prepare_data.py
python3 -I src/vusguard/reproduce_v1.py build/repro_v1
python3 -I src/vusguard/batch_resolve.py
python3 -I src/vusguard/build_label_provenance.py
python3 -I src/experiments/run_v1_baseline.py   # stops if V1 is not reproduced exactly
python3 -I src/experiments/run_comparison.py
python3 -m pytest
echo "Done. Launch the app with:  streamlit run app/app.py"
