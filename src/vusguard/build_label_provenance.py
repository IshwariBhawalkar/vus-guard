"""Derive the origin of every V1 training label from the pinned WHO 2023 release.

Output (one row per labelled in-scope variant, in the same order as V1's training set):
  data/processed/label_provenance.csv
  provenance/label_provenance.json         (source, checksums, counts)

Nothing is changed: labels are exactly V1's (WHO final grade 1/2 -> R, 4/5 -> S). This file only
adds WHO's own record of HOW each grade was reached, from two columns of the same pinned sheet:
  'INITIAL CONFIDENCE GRADING'           grade from WHO's statistical (SOLO) algorithm
  'Additional grading criteria applied'  expert rule / other evidence WHO used afterwards

label_origin:
  algorithm             no additional criterion: grade comes from WHO's statistics alone
  algorithm_qualified   statistical grade adjusted by a WHO data qualifier
                        (Evidence from ALL dataset only, Interim based on WHO dataset, Potentially inflated PPV)
  expert_rule           WHO expert rule (LoF, RRDR, Borderline, FQ / INH-ETO / BDQ-CFZ cross-resistance)
  external_evidence     literature, allelic-exchange selection evidence, WHO-endorsed assay, previous WHO guidance
algorithm_supported: WHO's initial statistical grade was itself R (1, 2) or S (4, 5), i.e. not 'uncertain'.

Run:  python3 src/prepare_data.py   (fetches the pinned WHO files)
      python3 -I src/vusguard/build_label_provenance.py
"""
import datetime
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vusguard.paths import CATALOGUE_SLIM, PROVENANCE, RAW, ROOT, rel  # noqa: E402
from vusguard.provenance import check_hashes, load_json, sha256_file  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "src"))
from features import IN_SCOPE_EFFECTS  # noqa: E402  (frozen V1 definition of in-scope effects)

XLSX = os.path.join(RAW, "repo", "Final Result Files", "WHO-UCN-TB-2023.7-eng.xlsx")
OUT = os.path.join(ROOT, "data", "processed", "label_provenance.csv")

QUALIFIERS = {"Evidence from ALL dataset only", "Interim based on WHO dataset", "Potentially inflated PPV"}
EXPERT_RULES = {"Indel frameshift or premature stop codon (LoF)", "RRDR", "Borderline", "FQ cross-resistance",
                "INH-ETO cross-resistance", "BDQ-CFZ cross-resistance"}
EXTERNAL_PREFIXES = ("Literature evidence", "Selection evidence", "WHO-endorsed gDST assay", "Previous WHO guidance")


def origin(criterion) -> str:
    if not isinstance(criterion, str) or not criterion.strip():
        return "algorithm"
    if criterion in QUALIFIERS:
        return "algorithm_qualified"
    if criterion in EXPERT_RULES:
        return "expert_rule"
    if criterion.startswith(EXTERNAL_PREFIXES):
        return "external_evidence"
    raise ValueError(f"unclassified WHO grading criterion: {criterion!r}")


def build() -> pd.DataFrame:
    who = load_json("who_catalogue_v2.json")
    check_hashes({k: v for k, v in who["files"].items() if k.endswith(".xlsx")}, os.path.join(RAW, "repo"))
    m = pd.read_excel(XLSX, sheet_name="Catalogue_master_file", header=2, usecols=[0, 1, 3, 48, 104, 105])
    m.columns = ["drug", "gene", "variant", "initial_grade", "additional_grading_criteria", "final_grade"]
    slim = pd.read_csv(CATALOGUE_SLIM)
    # same rows, same order, same final grades as the frozen V1 input: no label can change
    assert (m[["drug", "variant", "final_grade"]].values == slim[["drug", "variant", "final_grade"]].values).all()
    keep = slim.effect.isin(IN_SCOPE_EFFECTS) & slim.final_grade.str[0].isin(list("1245"))
    out = slim.loc[keep, ["drug", "gene", "mutation", "variant", "effect", "final_grade"]].copy()
    out["label"] = out.final_grade.str[0].map({"1": "R", "2": "R", "4": "S", "5": "S"})
    out["initial_grade"] = m.loc[keep, "initial_grade"].values
    out["additional_grading_criteria"] = m.loc[keep, "additional_grading_criteria"].values
    out["label_origin"] = [origin(c) for c in out.additional_grading_criteria]
    init = out.initial_grade.astype(str).str[0]
    out["algorithm_supported"] = init.isin(list("1245"))
    assert (out.label[out.algorithm_supported] == init[out.algorithm_supported].map(
        {"1": "R", "2": "R", "4": "S", "5": "S"})).all(), "initial and final grade directions disagree"
    return out.reset_index(drop=True)


def main():
    out = build()
    out.to_csv(OUT, index=False)
    mis = out.effect == "missense_variant"
    counts = {
        "rows": int(len(out)), "R": int((out.label == "R").sum()), "S": int((out.label == "S").sum()),
        "label_origin_by_label": {o: out[out.label_origin == o].label.value_counts().to_dict()
                                  for o in ["algorithm", "algorithm_qualified", "expert_rule", "external_evidence"]},
        "R_labels_initially_uncertain": int(((out.label == "R") & (out.initial_grade.astype(str).str[0] == "3")).sum()),
        "R_labels_without_initial_grade": int(((out.label == "R") & out.initial_grade.isna()).sum()),
        "algorithm_supported": out[out.algorithm_supported].label.value_counts().to_dict(),
        "missense": {"all": out[mis].label.value_counts().to_dict(),
                     "algorithm_supported": out[mis & out.algorithm_supported].label.value_counts().to_dict(),
                     "label_origin_algorithm_only": out[mis & (out.label_origin == "algorithm")].label.value_counts().to_dict()},
    }
    who = load_json("who_catalogue_v2.json")
    prov = {
        "description": "Origin of each V1 training label (WHO final grade 1/2 -> R, 4/5 -> S; in-scope effects). "
                       "Labels are unchanged; this only records how WHO reached each grade.",
        "source": {"repository": who["repository"], "commit": who["commit"],
                   "file": "Final Result Files/WHO-UCN-TB-2023.7-eng.xlsx",
                   "sha256": who["files"]["Final Result Files/WHO-UCN-TB-2023.7-eng.xlsx"],
                   "sheet": "Catalogue_master_file (header row 3)",
                   "columns": ["INITIAL CONFIDENCE GRADING (col 48)", "Additional grading criteria applied (col 104)",
                               "FINAL CONFIDENCE GRADING (col 105)"],
                   "licence": "ODC-By 1.0"},
        "verified": "Rows, order and final grades are identical to data/processed/catalogue_slim.csv (frozen V1 input).",
        "label_origin_definitions": {
            "algorithm": "no additional criterion; grade from WHO's statistical (SOLO) algorithm",
            "algorithm_qualified": sorted(QUALIFIERS),
            "expert_rule": sorted(EXPERT_RULES),
            "external_evidence": list(EXTERNAL_PREFIXES)},
        "algorithm_supported_definition": "WHO's initial statistical grade was 1, 2, 4 or 5 (not 3 'uncertain', not missing)",
        "evaluation_use": "Training labels are never changed. Models are additionally SCORED on the algorithm-supported "
                          "subset to check that performance is not only recovery of WHO expert rules.",
        "output": {"path": rel(OUT), "sha256": sha256_file(OUT)},
        "counts": counts,
        "built": datetime.date.today().isoformat(),
    }
    with open(os.path.join(PROVENANCE, "label_provenance.json"), "w") as fh:
        json.dump(prov, fh, indent=2)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
