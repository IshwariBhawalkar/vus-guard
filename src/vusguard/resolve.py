"""Decision layer: WHO evidence first, then safety checks, then the frozen V1 model.

The FROZEN V1 model is used exactly as trained (same features, same conformal thresholds).
This layer only decides whether its output may be reported. It never changes the model, so
it cannot change (and must not be described as changing) the model's measured performance.

Order (first match wins):
  1. mutation cannot be read                                   -> invalid   PARSE_ERROR
  2. gene is not a WHO candidate gene for the drug             -> invalid   GENE_NOT_CANDIDATE
  3. variant graded 1/2 (R) or 4/5 (S) in the WHO catalogue    -> R / S     WHO_GRADE
  4. H37Rv reference check fails                               -> invalid   REFERENCE_MISMATCH
  5. silent change not in the catalogue                        -> abstain   SILENT_OUT_OF_SCOPE
  6. truncation without a WHO loss-of-function mechanism       -> abstain   TRUNCATION_NO_WHO_LOF
  7. WHO expert rule (RRDR / LoF) for a variant not catalogued -> R         WHO_RULE
  8. no labelled training data for this drug/gene region       -> abstain   UNSEEN_GENE
  9. V1 conformal set {R} or {S}                               -> R / S     MODEL_PREDICTION
     otherwise                                                 -> abstain   MODEL_UNCERTAIN
"""
import os
import sys
from dataclasses import asdict, dataclass, field
from typing import List, Optional

import joblib
import pandas as pd

from . import DECISION_LAYER_VERSION, MODEL_VERSION
from .hgvs import SILENT_EFFECTS, ParseError, parse
from .paths import MODELS, SRC
from .provenance import verify_frozen_v1
from .reference import Annotation, load_reference
from .safety import REASONS, truncation_check
from .who_rules import WHO_SOURCE, Catalogue, grade_call, lof_rule, rrdr_rule

if SRC not in sys.path:
    sys.path.insert(0, SRC)
from features import IN_SCOPE_EFFECTS, build_base_table  # noqa: E402  (frozen V1 code)
from train import bin_of, conformal_decide, make_X  # noqa: E402  (frozen V1 code)


@dataclass
class ModelOutput:
    """Original V1 ML output (frozen model + frozen conformal thresholds)."""
    computed: bool
    p_resistant: Optional[float] = None
    conformal_decision: Optional[str] = None       # 'R' | 'S' | 'abstain'
    prediction_set: Optional[str] = None           # '{R}' | '{S}' | '{R,S}' | '{}'


@dataclass
class Resolution:
    drug: str
    gene: str
    input_mutation: str
    canonical_mutation: Optional[str]
    effect: Optional[str]
    final_decision: str                            # 'R' | 'S' | 'abstain' | 'invalid'
    decision_basis: str                            # WHO_CATALOGUE | WHO_RULE | ML_MODEL | ABSTAIN | INVALID_INPUT
    reason_codes: List[str]
    reasons: List[str]
    checks: List[dict] = field(default_factory=list)
    who_evidence: Optional[dict] = None
    model: Optional[ModelOutput] = None
    notes: List[str] = field(default_factory=list)
    decision_layer_version: str = DECISION_LAYER_VERSION
    model_version: str = MODEL_VERSION

    def to_dict(self):
        return asdict(self)


def prediction_set(in_r: bool, in_s: bool) -> str:
    return "{" + ",".join(c for c, f in (("R", in_r), ("S", in_s)) if f) + "}"


def decide(*, drug, gene, mutation, ann: Annotation, cat_row: Optional[dict], candidate_pair: bool,
           rule_hit, safety_codes: List[str], model: ModelOutput, effect: Optional[str],
           canonical: Optional[str]) -> Resolution:
    """Pure decision function shared by the app (single variant) and the batch."""
    checks = [{"check": c.name, "passed": c.passed, "detail": c.detail} for c in ann.checks]
    notes = list(ann.notes)

    def make(decision, basis, codes, who=None):
        return Resolution(drug, gene, mutation, canonical, effect, decision, basis, codes,
                          [REASONS[c] for c in codes], checks, who, model, notes)

    if cat_row is None and ann.error:
        return make("invalid", "INVALID_INPUT", ["PARSE_ERROR"])
    if not candidate_pair:
        return make("invalid", "INVALID_INPUT", ["GENE_NOT_CANDIDATE"])

    who = None
    if cat_row is not None:
        who = {"source": WHO_SOURCE, "type": "catalogue_grade", "grade": cat_row["final_grade"],
               "variant": cat_row["variant"], "effect": cat_row["effect"],
               "call": grade_call(cat_row["final_grade"])}
        if who["call"] is not None:
            return make(who["call"], "WHO_CATALOGUE", ["WHO_GRADE"], who)
        if ann.error:
            notes.append(f"Reference check not performed: WHO's own name for this variant could not be parsed "
                         f"({ann.error}). The variant is listed by WHO.")

    if any(not c.passed for c in ann.checks):
        return make("invalid", "INVALID_INPUT", ["REFERENCE_MISMATCH"], who)
    if cat_row is None and effect in SILENT_EFFECTS:
        return make("abstain", "ABSTAIN", ["SILENT_OUT_OF_SCOPE"])

    if rule_hit is not None:
        who = {"source": WHO_SOURCE, "type": "expert_rule", "rule": rule_hit.rule, "grade": rule_hit.grade,
               "call": rule_hit.call, "detail": rule_hit.detail, "citation": rule_hit.citation}
    if "TRUNCATION_NO_WHO_LOF" in safety_codes:
        if rule_hit is not None:
            notes.append(f"WHO expert rule {rule_hit.rule} would assign '{rule_hit.grade}', but truncating "
                         "variants are not a WHO-documented resistance mechanism in this gene; VUS-Guard abstains.")
        return make("abstain", "ABSTAIN", safety_codes, who)
    if rule_hit is not None:
        return make(rule_hit.call, "WHO_RULE", ["WHO_RULE"], who)
    if safety_codes:
        return make("abstain", "ABSTAIN", safety_codes, who)
    if model.conformal_decision in ("R", "S"):
        return make(model.conformal_decision, "ML_MODEL", ["MODEL_PREDICTION"], who)
    return make("abstain", "ABSTAIN", ["MODEL_UNCERTAIN"], who)


class Resolver:
    def __init__(self, verify: bool = True):
        if verify:
            verify_frozen_v1(["models/vus_guard.joblib", "models/catalogue_lookup.csv",
                              "data/processed/catalogue_slim.csv"])
        self.art = joblib.load(os.path.join(MODELS, "vus_guard.joblib"))
        self.ref_table = self.art["reference"]
        self.catalogue = Catalogue()
        self.reference = load_reference()
        self._regions = set(zip(self.ref_table.drug, self.ref_table.gene, self.ref_table.ctype))

    def score(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Frozen V1 model + conformal thresholds on rows with drug, gene, mutation, effect."""
        df = rows[["drug", "gene", "mutation", "effect"]].copy()
        df["variant"] = df["gene"] + "_" + df["mutation"]
        df["lab"], df["final_grade"] = "U", "3) Uncertain significance"
        base = build_base_table(df.reset_index(drop=True))
        p = self.art["model"].predict_proba(make_X(base, self.ref_table))[:, 1]
        dec, in_r, in_s = conformal_decide(p, bin_of(base["effect"]), self.art["thresholds"])
        out = pd.DataFrame({"p_resistant": p, "conformal_decision": dec, "in_R": in_r, "in_S": in_s,
                            "ctype": base["ctype"].values})
        out.index = rows.index
        return out

    def _components(self, drug, gene, ann, cat_row, model_row):
        effect = cat_row["effect"] if cat_row is not None else ann.effect
        canonical = cat_row["mutation"] if cat_row is not None else ann.canonical
        rule_hit = None
        if cat_row is None and ann.ok:              # WHO already applied its rules to catalogued variants
            codons = []
            if canonical and canonical.startswith("p."):
                try:
                    codons = parse(canonical).positions
                except ParseError:
                    codons = []
            rule_hit = rrdr_rule(drug, gene, effect, codons) or lof_rule(self.catalogue, drug, gene, effect)
        safety = []
        if truncation_check(self.catalogue, drug, gene, effect):
            safety.append("TRUNCATION_NO_WHO_LOF")
        if model_row is not None and (drug, gene, model_row["ctype"]) not in self._regions:
            safety.append("UNSEEN_GENE")
        if model_row is None:
            model = ModelOutput(False)
        else:
            model = ModelOutput(True, float(model_row["p_resistant"]), str(model_row["conformal_decision"]),
                                prediction_set(bool(model_row["in_R"]), bool(model_row["in_S"])))
        return effect, canonical, rule_hit, safety, model

    def resolve(self, drug: str, gene: str, mutation: str) -> Resolution:
        """Single variant (used by the app)."""
        raw = "" if mutation is None else str(mutation)
        cat_row = self.catalogue.lookup(drug, gene, raw.strip())
        ann = self.reference.annotate(gene, raw)
        if cat_row is None and ann.canonical:
            cat_row = self.catalogue.lookup(drug, gene, ann.canonical)
            if cat_row is not None and ann.canonical != raw.strip():
                ann.notes.append(f"matched WHO catalogue entry '{ann.canonical}'")
        effect = cat_row["effect"] if cat_row is not None else ann.effect
        canonical = cat_row["mutation"] if cat_row is not None else ann.canonical
        model_row = None
        if (self.catalogue.is_candidate_pair(drug, gene) and effect in IN_SCOPE_EFFECTS
                and (cat_row is None or grade_call(cat_row["final_grade"]) is None)
                and (ann.ok or (cat_row is not None and ann.error))):
            row = pd.DataFrame([{"drug": drug, "gene": gene, "mutation": canonical, "effect": effect}])
            model_row = self.score(row).iloc[0]
        effect, canonical, rule_hit, safety, model = self._components(drug, gene, ann, cat_row, model_row)
        return decide(drug=drug, gene=gene, mutation=raw, ann=ann, cat_row=cat_row,
                      candidate_pair=self.catalogue.is_candidate_pair(drug, gene), rule_hit=rule_hit,
                      safety_codes=safety, model=model, effect=effect, canonical=canonical)

    def resolve_catalogue_vus(self) -> pd.DataFrame:
        """Batch: every WHO grade-3 in-scope variant, i.e. the rows of reports/vus_predictions.csv."""
        cat = self.catalogue.df
        vus = cat[(cat.final_grade.str[0] == "3") & cat.effect.isin(IN_SCOPE_EFFECTS)].reset_index(drop=True)
        scores = self.score(vus)
        records = []
        for i, r in vus.iterrows():
            cat_row = r.to_dict()
            ann = self.reference.annotate(r.gene, r.mutation)
            effect, canonical, rule_hit, safety, model = self._components(r.drug, r.gene, ann, cat_row,
                                                                          scores.iloc[i])
            res = decide(drug=r.drug, gene=r.gene, mutation=r.mutation, ann=ann, cat_row=cat_row,
                         candidate_pair=True, rule_hit=rule_hit, safety_codes=safety, model=model,
                         effect=effect, canonical=canonical)
            records.append({
                "drug": r.drug, "gene": r.gene, "mutation": r.mutation, "variant": r.variant,
                "effect": r.effect, "who_grade": r.final_grade,
                "v1_p_resistant": model.p_resistant, "v1_prediction_set": model.prediction_set,
                "v1_decision": model.conformal_decision,
                "reference_check": "pass" if ann.ok else ("not performed: irregular WHO name" if ann.error
                                                          else "fail"),
                "final_decision": res.final_decision, "decision_basis": res.decision_basis,
                "reason_codes": ";".join(res.reason_codes),
                "decision_changed": res.final_decision != model.conformal_decision,
            })
        return pd.DataFrame.from_records(records)
