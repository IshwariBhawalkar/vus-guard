"""Build a downloadable Markdown research report for a single VUS-Guard prediction.

Pure text generation from a Resolution (src/vusguard/resolve.py). It invents nothing:
every line is taken from the actual prediction, its WHO evidence and its checks.
"""
from datetime import datetime, timezone
from typing import Optional

from .resolve import Resolution

TITLE = "VUS-Guard — Uncertainty-aware prediction of drug resistance in Mycobacterium tuberculosis"
DEVELOPER = "Ishwari Bhawalkar"
DISCLAIMER = ("Research prototype. Not clinically validated and not medical advice. Predictions on WHO "
             "'uncertain significance' variants are hypotheses and have not been checked against laboratory "
             "phenotypes. Validation to date is internal cross-validation on WHO-labelled variants only.")

OUTCOME = {"R": "RESISTANT (associated with resistance)",
           "S": "SUSCEPTIBLE (not associated with resistance)",
           "abstain": "ABSTAIN (no confident call reported)",
           "invalid": "INPUT REJECTED (no prediction made)"}
BASIS = {"WHO_CATALOGUE": "WHO catalogue 2023 grade",
         "WHO_RULE": "WHO-documented expert rule",
         "ML_MODEL": "VUS-Guard V1 machine-learning model (research hypothesis)",
         "ABSTAIN": "Safety check — abstained",
         "INVALID_INPUT": "Input / reference-sequence check failed"}


def _who_block(r: Resolution) -> list:
    w = r.who_evidence
    if w is None:
        return ["Not listed in the WHO catalogue 2023, and no WHO expert rule applies to this variant."]
    if w["type"] == "catalogue_grade":
        return [f"- WHO catalogue 2023 grade for **{r.drug}**: **{w['grade']}**",
                f"- Catalogue variant: `{w['variant']}` ({w['effect']})",
                f"- Source: {w['source']}"]
    return [f"- WHO expert rule **{w['rule']}** would assign grade **{w['grade']}**",
            f"- {w['detail']}",
            f"- Source: {w['citation']}"]


def build_report(r: Resolution, model_info: Optional[dict] = None, now: Optional[datetime] = None) -> str:
    """Return a self-contained Markdown report for one prediction."""
    now = now or datetime.now(timezone.utc)
    mi = model_info or {}
    m = r.model
    lines = [
        f"# {TITLE}",
        "",
        f"**Developer:** {DEVELOPER}  ",
        f"**Date of analysis:** {now.strftime('%Y-%m-%d %H:%M UTC')}  ",
        f"**Model version:** VUS-Guard {r.model_version} "
        f"({mi.get('model_name', 'logistic regression')}, conformal alpha = {mi.get('alpha', 0.10)})  ",
        f"**Decision layer version:** {r.decision_layer_version}",
        "",
        "---",
        "",
        "## Query",
        "",
        f"- **Submitted mutation:** `{r.input_mutation}`",
        f"- **Drug:** {r.drug}",
        f"- **Gene:** {r.gene}",
    ]
    if r.canonical_mutation and r.canonical_mutation != str(r.input_mutation).strip():
        lines.append(f"- **Interpreted as:** `{r.canonical_mutation}`" + (f" ({r.effect})" if r.effect else ""))
    elif r.effect:
        lines.append(f"- **Variant class:** {r.effect}")
    lines += [
        "",
        "## Result",
        "",
        f"- **Predicted outcome:** {OUTCOME.get(r.final_decision, r.final_decision)}",
        f"- **Basis of decision:** {BASIS.get(r.decision_basis, r.decision_basis)}",
    ]
    if m is not None and m.computed:
        lines += [
            f"- **V1 model score for resistance:** {m.p_resistant:.3f} "
            "(a model score, not a calibrated probability or clinical certainty)",
            f"- **Conformal prediction set (alpha = {mi.get('alpha', 0.10)}):** {m.prediction_set}; "
            f"model decision {m.conformal_decision}",
        ]
    else:
        lines.append("- **V1 model score:** not computed (input rejected, WHO-graded, or outside the model's scope)")

    lines += ["", "## Explanation", ""]
    for code, why in zip(r.reason_codes, r.reasons):
        lines.append(f"- **{code}:** {why}")
    for n in r.notes:
        lines.append(f"- Note: {n}")

    lines += ["", "## WHO evidence", ""] + _who_block(r)

    lines += ["", "## Mutation validation (vs H37Rv NC_000962.3)", ""]
    if r.checks:
        lines.append("| Check | Result | Detail |")
        lines.append("|---|---|---|")
        for c in r.checks:
            lines.append(f"| {c['check']} | {'pass' if c['passed'] else 'FAIL'} | {c['detail']} |")
    else:
        lines.append("No reference checks were run (the mutation string could not be parsed).")

    lines += [
        "",
        "## Limitations",
        "",
        "- VUS-Guard V1 was validated by internal cross-validation on WHO-labelled variants only; no independent "
        "external validation (e.g. CRyPTIC) has been performed.",
        "- The model does not transfer to genes without labelled data (leave-gene-out ROC-AUC about 0.54); the "
        "system abstains there.",
        "- Conformal coverage guarantees need not hold for WHO 'uncertain significance' variants.",
        "- Safety checks only withhold model calls; they do not change or improve the model.",
        "",
        "## Disclaimer",
        "",
        DISCLAIMER,
        "",
        "---",
        "",
        "_Generated by VUS-Guard. Data: WHO catalogue of mutations in M. tuberculosis complex, 2nd ed. 2023 "
        "(WHO/UCN/TB/2023.7; ODC-By 1.0). Reference genome: H37Rv NC_000962.3._",
        "",
    ]
    return "\n".join(lines)


def report_filename(r: Resolution, now: Optional[datetime] = None) -> str:
    now = now or datetime.now(timezone.utc)
    mut = (r.canonical_mutation or str(r.input_mutation) or "variant").replace(" ", "")
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in f"{r.drug}_{r.gene}_{mut}")
    return f"VUS-Guard_{safe}_{now.strftime('%Y%m%d')}.md"
