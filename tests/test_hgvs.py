"""P1: mutation-string parsing and normalisation (no reference needed)."""
import pytest

from vusguard.hgvs import ParseError, parse


@pytest.mark.parametrize("raw, canonical, effect", [
    ("p.Ser450Leu", "p.Ser450Leu", "missense_variant"),
    ("p.S450L", "p.Ser450Leu", "missense_variant"),
    ("p.ser450leu", "p.Ser450Leu", "missense_variant"),
    ("P.SER450LEU", "p.Ser450Leu", "missense_variant"),
    ("S450L", "p.Ser450Leu", "missense_variant"),
    ("  p.Ser450Leu ", "p.Ser450Leu", "missense_variant"),
    ("p.(Ser450Leu)", "p.Ser450Leu", "missense_variant"),
    ("p.Ser450=", "p.Ser450=", "synonymous_variant"),
    ("p.Gln10*", "p.Gln10*", "stop_gained"),
    ("p.Gln10Ter", "p.Gln10*", "stop_gained"),
    ("p.Q10*", "p.Gln10*", "stop_gained"),
    ("p.Q10X", "p.Gln10*", "stop_gained"),
    ("p.Ala12fs", "p.Ala12fs", "frameshift"),
    ("p.Ala12GlyfsTer5", "p.Ala12fs", "frameshift"),
    ("p.A12fs*5", "p.Ala12fs", "frameshift"),
    ("p.Ala285dup", "p.Ala285dup", "inframe_insertion"),
    ("p.Arg473_Gly474dup", "p.Arg473_Gly474dup", "inframe_insertion"),
    ("p.Leu430_Ser431insArg", "p.Leu430_Ser431insArg", "inframe_insertion"),
    ("p.L430_S431insR", "p.Leu430_Ser431insArg", "inframe_insertion"),
    ("p.Leu95del", "p.Leu95del", "inframe_deletion"),
    ("p.Val3_Thr4del", "p.Val3_Thr4del", "inframe_deletion"),
    ("p.Pro14_Val301delinsLeu", "p.Pro14_Val301delinsLeu", "inframe_deletion"),
    ("p.Met1?", "p.Met1?", "start_lost"),
    ("p.M1T", "p.Met1?", "start_lost"),
    ("p.Ter559Glnext*?", "p.Ter559Glnext*?", "stop_lost"),
    ("p.*559Q", "p.Ter559Glnext*?", "stop_lost"),
    ("c.-15C>T", "c.-15C>T", "upstream_gene_variant"),
    ("c.-15c>t", "c.-15C>T", "upstream_gene_variant"),
    ("c.-8delC", "c.-8delC", "upstream_gene_variant"),
    ("c.-101_-100insG", "c.-101_-100insG", "upstream_gene_variant"),
    ("n.-117delT", "n.-117delT", "upstream_gene_variant"),
    ("n.1401A>G", "n.1401A>G", "non_coding_transcript_exon_variant"),
    ("n.10_11delACinsGT", "n.10_11delACinsGT", "non_coding_transcript_exon_variant"),
    ("LoF", "LoF", "LoF"),
    ("lof", "LoF", "LoF"),
    ("deletion", "deletion", "feature_ablation"),
])
def test_normalisation(raw, canonical, effect):
    pv = parse(raw)
    assert (pv.canonical, pv.effect) == (canonical, effect)


def test_coding_snv_effect_needs_reference():
    assert parse("c.1349C>T").effect is None


def test_duplication_is_not_missense_regression():
    """V1 bug D5: the regex [A-Za-z]{3} matched 'dup', so duplications were scored as missense."""
    from predict import infer_effect          # original V1 function, kept unchanged
    assert infer_effect("p.Ala285dup") == "missense_variant"          # documents the V1 behaviour
    assert parse("p.Ala285dup").effect == "inframe_insertion"          # WHO effect class


@pytest.mark.parametrize("bad", ["banana", "", "p.Ser450", "p.Xyz450Leu", "p.Leu430_Ser432insArg",
                                 "c.0A>G", "c.10A>A", "p.Ser12?", "p.Ala10_Ala8del", "450", "c.10_12delAC"])
def test_rejects_malformed(bad):
    with pytest.raises(ParseError):
        parse(bad)


def test_normalisation_notes_are_recorded():
    pv = parse("p.S450L")
    assert any("one-letter" in n for n in pv.notes)
