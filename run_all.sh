#!/usr/bin/env bash
# Reproduce everything from public sources without touching the frozen V1 artifacts.
#   1. fetch the WHO catalogue at the pinned commit and verify the frozen slim CSV
#   2. retrain V1 in build/repro_v1/ and compare with the frozen model outputs
#   3. regenerate the V1.1 resolved predictions (new versioned files)
#   4. run the test suite
# The H37Rv reference tables are committed; rebuild them with src/vusguard/build_reference.py.
set -euo pipefail
cd "$(dirname "$0")"
pip install -r requirements-dev.txt
python3 -I src/prepare_data.py
python3 -I src/vusguard/reproduce_v1.py build/repro_v1
python3 -I src/vusguard/batch_resolve.py
python3 -m pytest
echo "Done. Launch the app with:  streamlit run app/app.py"
