"""P1: WHO-documented expert rules (RRDR, LoF) reproduced from WHO's grading code."""
import pandas as pd
import pytest

from vusguard.hgvs import ParseError, parse
from vusguard.who_rules import (SENSSPEC_LOF_GENES_ANY_DRUG, SENSSPEC_LOF_GENES_DELAMANID, grade_call,
                                lof_rule, rrdr_rule)


def test_lof_rule_pairs_match_who_sensspec_constants(catalogue):
    """Data-driven set (pooled LoF graded 1/2) equals WHO's SensSpec.R gene lists, on catalogue pairs."""
    derived = catalogue.lof_rule_pairs()
    from_constants = {(d, g) for d, g in catalogue.pairs
                      if g in SENSSPEC_LOF_GENES_ANY_DRUG or (d == "Delamanid" and g in SENSSPEC_LOF_GENES_DELAMANID)}
    from_constants &= set(catalogue.pooled_lof)        # pairs with a pooled LoF entry
    assert derived == from_constants
    assert ("Isoniazid", "katG") in derived and ("Rifampicin", "rpoB") not in derived


@pytest.mark.parametrize("codons, fires", [([425], False), ([426], True), ([452], True), ([453], False),
                                           ([425, 426], True), ([453, 454], False)])
def test_rrdr_boundaries(codons, fires):
    assert (rrdr_rule("Rifampicin", "rpoB", "missense_variant", codons) is not None) == fires


def test_rrdr_only_rifampicin_rpob_and_not_silent():
    assert rrdr_rule("Rifampicin", "rpoC", "missense_variant", [430]) is None
    assert rrdr_rule("Isoniazid", "rpoB", "missense_variant", [430]) is None
    assert rrdr_rule("Rifampicin", "rpoB", "synonymous_variant", [430]) is None
    hit = rrdr_rule("Rifampicin", "rpoB", "inframe_deletion", [430, 432])
    assert hit.call == "R" and hit.grade.startswith("2") and "Grading.R" in hit.citation


def test_lof_rule(catalogue):
    assert lof_rule(catalogue, "Isoniazid", "katG", "frameshift").call == "R"
    assert lof_rule(catalogue, "Pyrazinamide", "pncA", "stop_gained").call == "R"
    assert lof_rule(catalogue, "Isoniazid", "katG", "missense_variant") is None
    assert lof_rule(catalogue, "Rifampicin", "rpoB", "stop_gained") is None          # no pooled LoF entry
    assert lof_rule(catalogue, "Isoniazid", "Rv2752c", "frameshift") is None         # pooled LoF graded 3


def test_rules_agree_with_who_final_grades(catalogue):
    """WHO applied these rules to every variant initially graded 3. So no variant WHO left at grade 3
    may trigger them; if one did, our rule implementation would disagree with WHO's."""
    df = catalogue.df
    unc = df[df.final_grade.str.startswith("3") & (df.mutation != "LoF")]
    fired = []
    for d, g, m, e in unc[["drug", "gene", "mutation", "effect"]].values:
        try:
            codons = parse(m).positions if m.startswith("p.") else []
        except ParseError:
            codons = []
        if rrdr_rule(d, g, e, codons) or lof_rule(catalogue, d, g, e):
            fired.append((d, g, m))
    assert fired == []


def test_rules_reproduce_who_upgrades(catalogue):
    """Every catalogue rpoB RRDR non-silent variant and every LoF-type variant in an LoF-rule pair is graded R."""
    df = catalogue.df
    rrdr = df[(df.drug == "Rifampicin") & (df.gene == "rpoB") & df.mutation.str.startswith("p.")]
    for m, e, gr in rrdr[["mutation", "effect", "final_grade"]].values:
        try:
            codons = parse(m).positions
        except ParseError:
            continue
        if rrdr_rule("Rifampicin", "rpoB", e, codons):
            assert grade_call(gr) == "R", (m, gr)
    pairs = catalogue.lof_rule_pairs()
    lof = df[df.effect.isin(["frameshift", "stop_gained", "start_lost", "feature_ablation"])]
    for d, g, m, gr in lof[["drug", "gene", "mutation", "final_grade"]].values:
        if (d, g) in pairs:
            assert grade_call(gr) == "R", (d, g, m, gr)


def test_grade_call():
    assert [grade_call(g) for g in ["1) Assoc w R", "2) Assoc w R - Interim", "3) Uncertain significance",
                                    "4) Not assoc w R - Interim", "5) Not assoc w R", None]] == \
           ["R", "R", None, "S", "S", None]
