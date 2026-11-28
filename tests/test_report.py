"""Phase 2: the downloadable research report reflects the actual prediction and invents nothing."""
from datetime import datetime, timezone

import pytest

from vusguard.report import DEVELOPER, DISCLAIMER, build_report, report_filename

NOW = datetime(2026, 11, 29, 8, 0, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def mi(resolver):
    return {"model_name": resolver.art["model_name"], "alpha": resolver.art["alpha"]}


def _report(resolver, mi, drug, gene, mut):
    return build_report(resolver.resolve(drug, gene, mut), mi, now=NOW)


def test_report_has_all_required_sections(resolver, mi):
    md = _report(resolver, mi, "Rifampicin", "rpoB", "p.Leu430Val")
    for needed in ["# VUS-Guard", DEVELOPER, "Date of analysis", "2026-11-29",
                   "Submitted mutation", "p.Leu430Val", "Drug:** Rifampicin", "Predicted outcome",
                   "V1 model score", "WHO evidence", "Mutation validation", "Model version",
                   "Limitations", "Disclaimer", DISCLAIMER]:
        assert needed in md, needed


def test_report_reflects_resistant_who_rule(resolver, mi):
    md = _report(resolver, mi, "Rifampicin", "rpoB", "p.Leu430Val")
    assert "RESISTANT" in md and "WHO-documented expert rule" in md
    assert "WHO_RULE_RRDR" in md and "426" in md                 # the real rule, cited


def test_report_reflects_catalogue_grade(resolver, mi):
    md = _report(resolver, mi, "Rifampicin", "rpoB", "p.Ser450Leu")
    assert "RESISTANT" in md and "WHO catalogue 2023 grade" in md and "Assoc w R" in md


def test_report_reflects_invalid_input(resolver, mi):
    md = _report(resolver, mi, "Rifampicin", "rpoB", "p.Ala450Leu")   # wrong reference residue
    assert "INPUT REJECTED" in md and "REFERENCE_MISMATCH" in md
    assert "FAIL" in md                                          # the failing check appears in the table


def test_report_reflects_abstain(resolver, mi):
    md = _report(resolver, mi, "Rifampicin", "rpoB", "p.Ser450Ter")   # truncation, no WHO LoF
    assert "ABSTAIN" in md and "TRUNCATION_NO_WHO_LOF" in md


def test_report_does_not_claim_clinical_certainty(resolver, mi):
    md = _report(resolver, mi, "Streptomycin", "rrs", "n.1401A>G")
    assert "not a calibrated probability" in md
    low = md.lower()
    assert "diagnosis" not in low and "clinically validated" not in low.replace("not clinically validated", "")


def test_filename_is_safe_and_descriptive(resolver, mi):
    r = resolver.resolve("Isoniazid", "katG", "p.Trp191fs")
    fn = report_filename(r, now=NOW)
    assert fn.startswith("VUS-Guard_") and fn.endswith(".md") and "katG" in fn
    assert all(c.isalnum() or c in "._-" for c in fn)


def test_report_marks_unavailable_evidence(resolver, mi):
    """A valid model-only prediction states plainly that it is a model hypothesis, not WHO-graded."""
    md = _report(resolver, mi, "Streptomycin", "rrs", "n.1401A>G")
    assert "research hypothesis" in md.lower() or "machine-learning model" in md.lower()
