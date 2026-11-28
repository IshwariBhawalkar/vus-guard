"""Reason codes and the truncation safety check.

The safety checks are VUS-Guard policies, not WHO rules, and they do not change the ML model.
Each one can only turn a model call into ABSTAIN; none can create an R or S call.
"""
from typing import Optional

from .hgvs import LOF_EFFECTS
from .who_rules import Catalogue, grade_call

REASONS = {
    # input rejected
    "PARSE_ERROR": "The mutation could not be read. Use HGVS-style notation, e.g. p.Ser450Leu or c.-15C>T.",
    "GENE_NOT_CANDIDATE": "This gene is not a WHO catalogue candidate gene for this drug.",
    "REFERENCE_MISMATCH": ("The mutation does not fit the H37Rv reference (NC_000962.3): wrong reference residue or "
                           "base, position outside the gene or its 2,000 bp upstream window, notation unsuitable "
                           "for the gene, or a coding indel not given at protein level. See the checks."),
    # WHO evidence
    "WHO_GRADE": "Graded by the WHO catalogue 2023.",
    "WHO_RULE": "A WHO-documented expert rule applies (RRDR or loss of function).",
    # abstentions
    "SILENT_OUT_OF_SCOPE": "Silent change (synonymous, initiator-codon or stop-retained) not graded by WHO; out of scope.",
    "TRUNCATION_NO_WHO_LOF": ("Truncating variant (frameshift, premature stop, start loss, gene deletion or pooled LoF) "
                              "in a drug-gene pair where WHO does not grade loss of function as resistance-associated "
                              "(no pooled LoF entry, or pooled LoF graded 'uncertain'). VUS-Guard does not let the "
                              "model call these."),
    "UNSEEN_GENE": ("No labelled training mutations for this drug, gene and coordinate type; the model does not "
                    "transfer to unseen genes (leave-gene-out AUC about 0.54)."),
    "MODEL_UNCERTAIN": "The model's conformal prediction set (alpha = 0.10) contains both R and S, or neither.",
    # ML
    "MODEL_PREDICTION": "VUS-Guard V1 model with conformal prediction: a research hypothesis, not a WHO grade.",
}


def truncation_check(cat: Catalogue, drug: str, gene: str, effect: Optional[str]) -> bool:
    """True if a truncating variant falls in a drug-gene pair without a WHO LoF mechanism.

    'LoF' is WHO's pooled loss-of-function entry itself and is treated the same way.
    A pair has a WHO LoF mechanism when its pooled LoF entry is graded 1 or 2.
    """
    if effect not in LOF_EFFECTS and effect != "LoF":
        return False
    return grade_call(cat.pooled_lof_grade(drug, gene)) != "R"
