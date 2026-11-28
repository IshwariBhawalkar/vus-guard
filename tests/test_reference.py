"""P1: H37Rv reference validation and reference-dependent annotation."""
import os

import pandas as pd
import pytest

from vusguard.paths import CATALOGUE_SLIM, ROOT

IRREGULAR_WHO_NAMES = {("Rv0565c", "p.TrpLeu266*"), ("gyrA", "p.Ter839delins???")}


def test_reference_covers_all_who_candidate_genes(reference):
    cat = pd.read_csv(CATALOGUE_SLIM)
    assert set(cat.gene) == set(reference.genes)
    assert len(reference.genes) == 65
    rna = {g for g, e in reference.genes.items() if e["kind"] == "rRNA"}
    assert rna == {"rrs", "rrl"}
    for g, e in reference.genes.items():
        assert len(e["sequence"]) == e["length_nt"] + e["upstream_flank_nt"]
        if e["kind"] == "protein_coding":
            assert e["protein"].startswith("M") and "*" not in e["protein"]
            assert e["length_nt"] == 3 * (len(e["protein"]) + 1)


def test_entire_who_catalogue_validates_against_reference(reference):
    """All 30,699 distinct WHO variants: 0 reference mismatches; WHO effect and name reproduced."""
    res = reference.check_catalogue(pd.read_csv(CATALOGUE_SLIM))
    assert res["distinct_variants"] == 30699
    assert res["mismatches"] == 0, res["mismatch_examples"]
    assert res["effect_disagreements"] == 0, res["effect_examples"]
    assert res["name_disagreements"] == 0, res["name_examples"]
    assert res["parse_errors"] == 2
    assert {tuple(x.split(": ")[0].split(" ", 1)) for x in res["parse_examples"]} == IRREGULAR_WHO_NAMES


@pytest.mark.parametrize("gene, mutation, failed_check", [
    ("rpoB", "p.Ala450Leu", "REFERENCE_RESIDUE"),        # codon 450 is Ser
    ("rpoB", "p.Ser99999Leu", "POSITION_IN_RANGE"),
    ("rpoB", "p.Ser0Leu", "POSITION_IN_RANGE"),
    ("katG", "p.Ala315Thr", "REFERENCE_RESIDUE"),        # codon 315 is Ser
    ("rpoB", "p.Ter1000Glnext*?", "POSITION_IN_RANGE"),  # not the stop codon
    ("pncA", "c.-3000A>G", "POSITION_IN_RANGE"),          # beyond WHO's 2,000 bp window
    ("rrs", "n.99999A>G", "POSITION_IN_RANGE"),
    ("rrs", "p.Ser10Leu", "NOTATION"),
    ("rpoB", "n.10A>G", "NOTATION"),
    ("rpoB", "c.1349G>T", "REFERENCE_BASE"),             # c.1349 is C (codon 450 TCG)
    ("rpoB", "c.100_102delAAAinsTTT", "REFERENCE_BASE"),
    ("rpoB", "c.10_12del", "SUPPORTED_NOTATION"),        # in-frame coding indel: give protein notation
])
def test_reference_rejections(reference, gene, mutation, failed_check):
    a = reference.annotate(gene, mutation)
    assert not a.ok
    assert failed_check in [c.name for c in a.checks if not c.passed]


def test_known_reference_residues(reference):
    assert reference.residue("rpoB", 450) == "Ser"
    assert reference.residue("katG", 315) == "Ser"
    assert reference.residue("rpoB", reference.protein_length("rpoB") + 1) == "Ter"


def test_coding_snv_converted_to_protein_name(reference):
    a = reference.annotate("rpoB", "c.1349C>T")
    assert a.ok and (a.canonical, a.effect) == ("p.Ser450Leu", "missense_variant")


def test_coding_snv_synonymous_and_stop(reference):
    # third base of rpoB codon 450 (TCG): TCG -> TCA is still Ser
    a = reference.annotate("rpoB", "c.1350G>A")
    assert a.ok and a.effect == "synonymous_variant" and a.canonical == "c.1350G>A"


@pytest.mark.parametrize("mutation", ["c.570del", "c.570dup", "c.570dupG", "c.570_571insG", "c.10_12del"])
def test_coding_indels_must_use_protein_notation(reference, mutation):
    a = reference.annotate("katG", mutation)
    assert not a.ok and "SUPPORTED_NOTATION" in [c.name for c in a.checks if not c.passed]


def test_multi_base_substitution_still_supported(reference):
    """WHO names some synonymous changes this way; all must keep validating."""
    a = reference.annotate("katG", "c.421_423delTTGinsCTC")
    assert a.ok and a.effect == "synonymous_variant"


def test_rv1129c_anchor_correction_recorded(reference):
    assert "Rv1129c" in reference.meta["anchor_notes"]


def test_upstream_wraps_circular_genome(reference):
    """dnaA starts at genome position 1; its upstream region is at the end of the chromosome."""
    g = reference.genes["dnaA"]
    assert g["c1_genomic_position"] == 1 and len(g["sequence"]) == g["length_nt"] + 2000


RAW_COORDS = os.path.join(ROOT, "data", "raw", "repo", "Final Result Files",
                          "WHO-UCN-TB-2023.7-eng_genomic_coordinates.txt")


@pytest.mark.skipif(not os.path.exists(RAW_COORDS), reason="raw WHO coordinates not downloaded")
def test_coding_snv_mapping_agrees_with_who_coordinates(reference):
    """For every WHO-named c./n. SNV, the reference base at that position equals WHO's REF allele."""
    cat = pd.read_csv(CATALOGUE_SLIM)
    snv = cat[cat.mutation.str.fullmatch(r"[cn]\.-?\d+[ACGT]>[ACGT]")].drop_duplicates(["gene", "mutation"])
    for gene, mut in snv[["gene", "mutation"]].values:
        n, refb = int(mut[2:-3]), mut[-3]
        assert reference.base(gene, n) == refb, (gene, mut)
