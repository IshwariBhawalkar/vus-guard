"""WHO catalogue 2023 lookup and the WHO-documented expert rules for novel variants.

Only rules that WHO itself documents and applies to previously ungraded variants are
reproduced. Source (pinned in provenance/who_catalogue_v2.json):
  GTB-tbsequencing/mutation-catalogue-2023 @ 0bb3914, "Solo algorithm - R implementation":
    Constants.R  RRDR_INT = 426:452; POOLED_EFFECTS LoF = feature_ablation, frameshift,
                 start_lost, stop_gained; SILENT_EFFECTS; EXTENDED_ADD_GENES
    Grading.R    rule 22 "RRDR": any non-silent rpoB variant whose first or second affected
                 codon is in 426-452 -> grade 2 (Assoc w R - Interim) for rifampicin
                 rule 23 "LoF": if the pooled LoF entry of a drug-gene pair is graded 1 or 2,
                 any LoF-type variant in that pair -> grade 2
    SensSpec.R   applies the RRDR and LoF rules to previously ungraded variants

WHO applies these rules only to variants that are not heterozygous (allele frequency
>= 0.75, MAF_THRESHOLD_REGULAR). VUS-Guard receives no allele frequency, so a rule result
assumes a fixed (high-frequency) variant; this is stated in every rule result.

Catalogued variants already carry WHO's final grade (rules included), so the rules are
evaluated only for variants that are NOT in the catalogue.
"""
from dataclasses import dataclass
from typing import Optional

import pandas as pd

from .hgvs import LOF_EFFECTS, SILENT_EFFECTS
from .paths import CATALOGUE_SLIM

WHO_SOURCE = "WHO catalogue of mutations in M. tuberculosis complex, 2nd ed. (WHO/UCN/TB/2023.7)"
RULE_CODE_SOURCE = ("GTB-tbsequencing/mutation-catalogue-2023 @0bb3914, "
                    "'Solo algorithm - R implementation/Grading.R'")
RRDR_GENE, RRDR_DRUG, RRDR_CODONS = "rpoB", "Rifampicin", range(426, 453)
FIXED_VARIANT_ASSUMPTION = ("WHO applies expert rules only to non-heterozygous calls (allele frequency >= 0.75); "
                            "VUS-Guard has no allele frequency and assumes a fixed variant.")

# Constants.R / SensSpec.R (version 2): genes for which an ungraded LoF-type variant is
# graded 2. Kept as a cross-check of the data-driven set derived from the catalogue.
SENSSPEC_LOF_GENES_ANY_DRUG = frozenset({"katG", "pncA", "Rv0678", "pepQ", "tlyA", "ethA", "gid"})
SENSSPEC_LOF_GENES_DELAMANID = frozenset({"ddn", "fbiA", "fbiB", "fbiC", "fgd1", "Rv2983"})


def grade_call(grade: Optional[str]) -> Optional[str]:
    """WHO grade text -> 'R' (1, 2), 'S' (4, 5) or None (3 / missing)."""
    if not isinstance(grade, str) or not grade:
        return None
    return {"1": "R", "2": "R", "4": "S", "5": "S"}.get(grade[0])


@dataclass
class RuleHit:
    rule: str          # WHO_RULE_RRDR | WHO_RULE_LOF
    call: str          # 'R'
    grade: str         # the grade WHO's rule assigns
    detail: str
    citation: str


class Catalogue:
    """The WHO 2023 catalogue (all 48,152 drug-variant rows of the slim CSV)."""

    def __init__(self, path: str = CATALOGUE_SLIM):
        self.df = pd.read_csv(path)
        self._index = {(d, g, m): i for i, (d, g, m) in
                       enumerate(zip(self.df.drug, self.df.gene, self.df.mutation))}
        self.pairs = set(zip(self.df.drug, self.df.gene))
        lof = self.df[self.df.mutation == "LoF"]
        self.pooled_lof = {(d, g): gr for d, g, gr in zip(lof.drug, lof.gene, lof.final_grade)}

    def lookup(self, drug: str, gene: str, mutation: str) -> Optional[dict]:
        i = self._index.get((drug, gene, mutation))
        return None if i is None else self.df.iloc[i].to_dict()

    def is_candidate_pair(self, drug: str, gene: str) -> bool:
        return (drug, gene) in self.pairs

    def pooled_lof_grade(self, drug: str, gene: str) -> Optional[str]:
        return self.pooled_lof.get((drug, gene))

    def lof_rule_pairs(self) -> set:
        """Drug-gene pairs whose pooled LoF entry is graded 1 or 2 (Grading.R rule 23)."""
        return {k for k, gr in self.pooled_lof.items() if grade_call(gr) == "R"}


def rrdr_rule(drug: str, gene: str, effect: Optional[str], codons) -> Optional[RuleHit]:
    if drug != RRDR_DRUG or gene != RRDR_GENE or effect in SILENT_EFFECTS or not codons:
        return None
    hit = [c for c in codons[:2] if c in RRDR_CODONS]
    if not hit:
        return None
    return RuleHit("WHO_RULE_RRDR", "R", "2) Assoc w R - Interim",
                   f"non-silent rpoB change at codon {hit[0]}, inside the rifampicin resistance-determining "
                   f"region (codons 426-452). {FIXED_VARIANT_ASSUMPTION}",
                   f"{WHO_SOURCE}; expert rule 22 'RRDR' in {RULE_CODE_SOURCE}")


def lof_rule(cat: Catalogue, drug: str, gene: str, effect: Optional[str]) -> Optional[RuleHit]:
    if effect not in LOF_EFFECTS:
        return None
    pooled = cat.pooled_lof_grade(drug, gene)
    if grade_call(pooled) != "R":
        return None
    return RuleHit("WHO_RULE_LOF", "R", "2) Assoc w R - Interim",
                   f"{effect} in {gene}: WHO grades pooled loss-of-function variants of {gene} for {drug} as "
                   f"'{pooled}'. {FIXED_VARIANT_ASSUMPTION}",
                   f"{WHO_SOURCE}; expert rule 23 'Indel frameshift or premature stop codon (LoF)' in {RULE_CODE_SOURCE}")
