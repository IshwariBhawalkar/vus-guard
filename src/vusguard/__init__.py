"""VUS-Guard decision layer (V1.1) around the frozen V1 model.

The V1 model, its feature code (src/features.py) and training code (src/train.py) are
unchanged. This package adds provenance checks, variant normalisation, H37Rv reference
validation, WHO-documented expert rules and safety checks. None of it changes the ML
model or its measured performance.
"""
DECISION_LAYER_VERSION = "1.1"
MODEL_VERSION = "v1"
