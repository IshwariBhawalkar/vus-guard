"""Decision layer. Every audited safety defect has a regression test here."""
import json
import os

import numpy as np
import pytest

from vusguard.paths import RESOLVED_DIR


@pytest.mark.parametrize("drug, gene, mutation, decision, basis, codes", [
    # catalogue lookup after normalisation (V1 missed these or zeroed features)
    ("Rifampicin", "rpoB", "p.Ser450Leu", "R", "WHO_CATALOGUE", ["WHO_GRADE"]),
    ("Rifampicin", "rpoB", "p.S450L", "R", "WHO_CATALOGUE", ["WHO_GRADE"]),
    ("Rifampicin", "rpoB", "p.ser450leu", "R", "WHO_CATALOGUE", ["WHO_GRADE"]),
    ("Rifampicin", "rpoB", "c.1349C>T", "R", "WHO_CATALOGUE", ["WHO_GRADE"]),
    ("Isoniazid", "katG", "p.Met1Thr", "R", "WHO_CATALOGUE", ["WHO_GRADE"]),
    # D1: reference-sequence validation
    ("Rifampicin", "rpoB", "p.Ala450Leu", "invalid", "INVALID_INPUT", ["REFERENCE_MISMATCH"]),
    ("Rifampicin", "rpoB", "p.Ser99999Leu", "invalid", "INVALID_INPUT", ["REFERENCE_MISMATCH"]),
    ("Pyrazinamide", "pncA", "c.-3000A>G", "invalid", "INVALID_INPUT", ["REFERENCE_MISMATCH"]),
    ("Streptomycin", "rrs", "p.Ser10Leu", "invalid", "INVALID_INPUT", ["REFERENCE_MISMATCH"]),
    ("Isoniazid", "katG", "c.570del", "invalid", "INVALID_INPUT", ["REFERENCE_MISMATCH"]),  # use p. notation
    ("Rifampicin", "katG", "p.Ser315Thr", "invalid", "INVALID_INPUT", ["GENE_NOT_CANDIDATE"]),
    ("Rifampicin", "rpoB", "banana", "invalid", "INVALID_INPUT", ["PARSE_ERROR"]),
    # WHO-documented rules for novel variants
    ("Rifampicin", "rpoB", "p.Leu430Val", "R", "WHO_RULE", ["WHO_RULE"]),
    ("Isoniazid", "katG", "p.Trp191fs", "R", "WHO_RULE", ["WHO_RULE"]),
    ("Isoniazid", "katG", "p.Trp191*", "R", "WHO_RULE", ["WHO_RULE"]),
    # D3: truncation in rpoB: WHO's RRDR rule wording applies, but no LoF mechanism -> abstain
    ("Rifampicin", "rpoB", "p.Ser450Ter", "abstain", "ABSTAIN", ["TRUNCATION_NO_WHO_LOF"]),
    # D5: duplication uses the non-missense conformal threshold
    ("Bedaquiline", "Rv0678", "p.Ala99dup", "abstain", "ABSTAIN", ["MODEL_UNCERTAIN"]),
    # silent change: out of scope
    ("Rifampicin", "rpoB", "p.Ser450=", "abstain", "ABSTAIN", ["SILENT_OUT_OF_SCOPE"]),
])
def test_resolution_cases(resolver, drug, gene, mutation, decision, basis, codes):
    r = resolver.resolve(drug, gene, mutation)
    assert (r.final_decision, r.decision_basis, r.reason_codes) == (decision, basis, codes)


@pytest.mark.parametrize("gene, mutation, failed_check", [
    ("rpoB", "p.Ala450Leu", "REFERENCE_RESIDUE"),
    ("rpoB", "p.Ser99999Leu", "POSITION_IN_RANGE"),
    ("rrs", "p.Ser10Leu", "NOTATION"),
    ("katG", "c.570del", "SUPPORTED_NOTATION"),
])
def test_rejections_show_which_check_failed(resolver, gene, mutation, failed_check):
    drug = {"rpoB": "Rifampicin", "rrs": "Streptomycin", "katG": "Isoniazid"}[gene]
    r = resolver.resolve(drug, gene, mutation)
    assert failed_check in [c["check"] for c in r.checks if not c["passed"]]


def test_who_rule_evidence_is_named(resolver):
    assert resolver.resolve("Rifampicin", "rpoB", "p.Leu430Val").who_evidence["rule"] == "WHO_RULE_RRDR"
    assert resolver.resolve("Isoniazid", "katG", "p.Trp191fs").who_evidence["rule"] == "WHO_RULE_LOF"
    r = resolver.resolve("Rifampicin", "rpoB", "p.Ser450Ter")       # rule shown even though VUS-Guard abstains
    assert r.who_evidence["rule"] == "WHO_RULE_RRDR" and any("WHO expert rule" in n for n in r.notes)


def test_rpob_truncation_outside_rrdr_abstains(resolver, reference):
    m = f"p.{reference.residue('rpoB', 100)}100*"
    r = resolver.resolve("Rifampicin", "rpoB", m)
    assert r.final_decision == "abstain" and r.reason_codes == ["TRUNCATION_NO_WHO_LOF"]
    assert r.model.computed                     # V1 output is still shown


def test_pooled_lof_uncertain_blocks_model_call(resolver, catalogue):
    """Frameshift in a pair whose pooled LoF WHO graded 'uncertain' -> abstain, whatever the model says."""
    assert catalogue.pooled_lof_grade("Isoniazid", "Rv2752c").startswith("3")
    df = catalogue.df
    fs = df[(df.drug == "Isoniazid") & (df.gene == "Rv2752c") & (df.effect == "frameshift")].iloc[0]
    r = resolver.resolve("Isoniazid", "Rv2752c", fs.mutation)
    assert r.final_decision == "abstain" and "TRUNCATION_NO_WHO_LOF" in r.reason_codes


def test_unseen_region_abstains(resolver):
    r = resolver.resolve("Amikacin", "bacA", "c.-18T>C")          # WHO grade 3; no labelled bacA data
    assert r.final_decision == "abstain" and r.reason_codes == ["UNSEEN_GENE"]
    assert r.model.conformal_decision == "S"                       # the V1 batch reported S here


def test_ml_prediction_is_labelled_as_model(resolver):
    r = resolver.resolve("Streptomycin", "rrs", "n.1401A>G")      # WHO grade 3 for streptomycin
    assert r.decision_basis == "ML_MODEL" and r.reason_codes == ["MODEL_PREDICTION"]
    assert r.who_evidence["grade"].startswith("3") and r.who_evidence["call"] is None
    assert r.model.computed


def test_invalid_input_never_scored(resolver):
    assert not resolver.resolve("Rifampicin", "rpoB", "p.Ser99999Leu").model.computed


# ----------------------------------------------------------------- batch invariants
def test_decision_layer_only_withdraws_calls(batch):
    """It may turn R/S into abstain; it never flips R<->S and never creates a call from an abstention."""
    assert not ((batch.v1_decision == "R") & (batch.final_decision == "S")).any()
    assert not ((batch.v1_decision == "S") & (batch.final_decision == "R")).any()
    assert not ((batch.v1_decision == "abstain") & (batch.final_decision != "abstain")).any()
    kept = batch.final_decision.isin(["R", "S"])
    assert (batch.decision_basis[kept] == "ML_MODEL").all()        # grade-3 rows: no WHO call exists


def test_batch_counts(batch):
    assert batch.final_decision.value_counts().to_dict() == {"S": 23319, "abstain": 8891, "R": 1696}
    assert int(batch.decision_changed.sum()) == 7160


def test_app_and_batch_paths_agree(resolver, batch):
    """D2: the single-variant (app) path and the batch path give the same decision for the same variant."""
    rng = np.random.RandomState(0)
    idx = set(rng.choice(len(batch), 250, replace=False))
    idx |= set(batch.index[batch.decision_changed][:: max(1, batch.decision_changed.sum() // 150)])
    idx |= set(batch.index[batch.reference_check != "pass"])
    for i in sorted(idx):
        row = batch.loc[i]
        r = resolver.resolve(row.drug, row.gene, row.mutation)
        assert r.final_decision == row.final_decision, (row.gene, row.mutation)
        assert ";".join(r.reason_codes) == row.reason_codes, (row.gene, row.mutation)
        assert round(r.model.p_resistant, 4) == row.v1_p_resistant, (row.gene, row.mutation)


def test_who_graded_variants_pass_through(resolver, catalogue):
    df = catalogue.df
    graded = df[~df.final_grade.str.startswith("3")].sample(300, random_state=1)
    for d, g, m, gr in graded[["drug", "gene", "mutation", "final_grade"]].values:
        r = resolver.resolve(d, g, m)
        assert r.decision_basis == "WHO_CATALOGUE"
        assert r.final_decision == ("R" if gr[0] in "12" else "S")


def test_summary_matches_regeneration(batch):
    s = json.load(open(os.path.join(RESOLVED_DIR, "resolution_summary_v1.1.json")))
    assert s["frozen_v1_reproduction"]["v1_decision_identical"] is True
    assert s["counts_resolved"] == batch.final_decision.value_counts().to_dict()
    assert s["changed_by_reason"] == batch[batch.decision_changed].groupby("reason_codes").size().to_dict()
    assert s["r_s_flips"] == 0
    assert "not" in s["interpretation"] and "improv" in s["interpretation"]
