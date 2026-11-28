"""Repository paths used by the decision layer."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "src")
PROVENANCE = os.path.join(ROOT, "provenance")
MODELS = os.path.join(ROOT, "models")
REPORTS = os.path.join(ROOT, "reports")
RESOLVED_DIR = os.path.join(REPORTS, "v1.1_resolved")
CATALOGUE_SLIM = os.path.join(ROOT, "data", "processed", "catalogue_slim.csv")
REFERENCE_DIR = os.path.join(ROOT, "data", "reference")
REFERENCE_JSON = os.path.join(REFERENCE_DIR, "h37rv_who_candidate_genes.json")
RAW = os.path.join(ROOT, "data", "raw")


def rel(path: str) -> str:
    return os.path.relpath(path, ROOT).replace(os.sep, "/")
