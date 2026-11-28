"""P0: frozen artifacts, pinned environment and pinned data sources."""
import json
import os
import re
from importlib.metadata import version

import pytest

from vusguard.paths import PROVENANCE, REFERENCE_JSON, ROOT
from vusguard.provenance import load_json, sha256_file, verify_files, verify_frozen_v1


def test_frozen_v1_artifacts_unchanged():
    """The original model, inputs, reports and predictions must never be modified."""
    results = verify_files(load_json("frozen_v1_manifest.json")["files"])
    bad = {k: got for k, (ok, got) in results.items() if not ok}
    assert not bad, f"frozen V1 files changed: {bad}"
    assert len(results) == 11


def test_model_sha256():
    want = load_json("frozen_v1_manifest.json")["files"]["models/vus_guard.joblib"]
    assert sha256_file(os.path.join(ROOT, "models", "vus_guard.joblib")) == want


def test_verify_frozen_v1_detects_tampering(tmp_path, monkeypatch):
    import vusguard.provenance as prov
    fake = tmp_path / "models"
    fake.mkdir()
    (fake / "vus_guard.joblib").write_bytes(b"not the model")
    monkeypatch.setattr(prov, "ROOT", str(tmp_path))
    with pytest.raises(prov.ProvenanceError):
        prov.verify_frozen_v1(["models/vus_guard.joblib"])
    monkeypatch.undo()
    verify_frozen_v1()


def _pins():
    pins = {}
    for line in open(os.path.join(ROOT, "requirements.txt")):
        m = re.match(r"^([A-Za-z0-9_.-]+)==([^\s#]+)", line.strip())
        if m:
            pins[m.group(1).lower()] = m.group(2)
    return pins


def test_requirements_pinned_to_training_environment():
    pins = _pins()
    env = load_json("frozen_v1_manifest.json")["training_environment"]
    for pkg in ("scikit-learn", "pandas", "numpy"):
        assert pins[pkg] == env[pkg], f"{pkg} pin {pins[pkg]} != training {env[pkg]}"
    assert "pyarrow" in pins, "pyarrow is required to unpickle the model's reference table"
    for line in open(os.path.join(ROOT, "requirements.txt")):
        s = line.split("#")[0].strip()
        assert not s or "==" in s, f"unpinned requirement: {s}"


def test_installed_versions_match_pins():
    for pkg, want in _pins().items():
        assert version(pkg) == want, f"{pkg}: installed {version(pkg)}, pinned {want}"


def test_model_loads_and_is_the_documented_model():
    import joblib
    art = joblib.load(os.path.join(ROOT, "models", "vus_guard.joblib"))
    assert art["model_name"] == "logreg" and art["alpha"] == 0.10
    assert (art["n_train"], art["n_cal"]) == (1333, 467)
    assert art["thresholds"][(1, "other")] == pytest.approx(0.017673956001498237)
    assert art["thresholds"][(0, "missense")] == pytest.approx(0.8388227752455598)


def test_who_source_pinned_and_consistent():
    who = load_json("who_catalogue_v2.json")
    assert re.fullmatch(r"[0-9a-f]{40}", who["commit"])
    slim = who["derived"]["data/processed/catalogue_slim.csv"]["sha256"]
    assert slim == load_json("frozen_v1_manifest.json")["files"]["data/processed/catalogue_slim.csv"]
    assert "ODC-By" in who["licence"]["data"]


def test_reference_provenance():
    prov = load_json("reference_genome.json")
    v = prov["verification"]
    assert v["length"] == 4411532
    assert v["independent_sources_identical"] is True
    assert v["who_reference_alleles_checked"] == v["who_reference_alleles_concordant"] == 144964
    assert v["catalogue_reference_checks"]["mismatches"] == 0
    assert prov["derived_file"]["sha256"] == sha256_file(REFERENCE_JSON)
    for src in prov["sources"].values():
        assert re.fullmatch(r"[0-9a-f]{40}", src["commit"])


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "data", "raw", "repo", "Final Result Files")),
                    reason="raw WHO files not downloaded (run src/prepare_data.py)")
def test_raw_who_files_match_pinned_checksums():
    who = load_json("who_catalogue_v2.json")
    res = verify_files(who["files"], os.path.join(ROOT, "data", "raw", "repo"))
    assert all(ok for ok, _ in res.values()), res


def test_provenance_files_are_valid_json():
    for f in os.listdir(PROVENANCE):
        json.load(open(os.path.join(PROVENANCE, f)))
