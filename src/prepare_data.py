"""Fetch the WHO TB mutation catalogue (2023, ODC-By) at a PINNED commit and build the slim CSV.

Source: https://github.com/GTB-tbsequencing/mutation-catalogue-2023
        commit and SHA256 checksums: provenance/who_catalogue_v2.json
Only these columns are kept: drug, gene, mutation, variant, tier, effect, FINAL CONFIDENCE GRADING, silent.

data/processed/catalogue_slim.csv is a FROZEN V1 input. This script regenerates it and checks
that the result is byte-identical; it never overwrites a differing frozen file.
It also fetches the WHO files needed to rebuild the H37Rv reference tables
(src/vusguard/build_reference.py): the genomic-coordinates table and gene locations.

Run: python3 src/prepare_data.py
"""
import os
import sys
import tempfile

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vusguard.provenance import check_hashes, fetch_git_files, load_json, sha256_file  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw", "repo")
XLSX_REL = "Final Result Files/WHO-UCN-TB-2023.7-eng.xlsx"
EXTRA_FILES = ["Final Result Files/WHO-UCN-TB-2023.7-eng_genomic_coordinates.txt",
               "Input data files for Solo algorithms/additional-data/gene_locations.csv",
               "Input data files for Solo algorithms/additional-data/gene_promoters.csv"]
OUT = os.path.join(ROOT, "data", "processed", "catalogue_slim.csv")


def fetch_who():
    prov = load_json("who_catalogue_v2.json")
    needed = [XLSX_REL] + EXTRA_FILES
    if not all(os.path.exists(os.path.join(RAW, f)) for f in needed):
        fetch_git_files(prov["repository"], prov["commit"], needed, RAW)
    check_hashes(prov["files"], RAW)       # fails loudly if the source is not the pinned version
    return prov


def build_slim(xlsx_path: str) -> pd.DataFrame:
    # header row is row 3; column positions are fixed in the WHO sheet (105 = FINAL CONFIDENCE GRADING)
    df = pd.read_excel(xlsx_path, sheet_name="Catalogue_master_file", header=2,
                       usecols=[0, 1, 2, 3, 4, 5, 105, 109])
    df.columns = ["drug", "gene", "mutation", "variant", "tier", "effect", "final_grade", "silent"]
    assert df["final_grade"].str[0].isin(list("12345")).all(), "unexpected grade values: sheet layout changed?"
    return df


def main():
    prov = fetch_who()
    df = build_slim(os.path.join(RAW, XLSX_REL))
    want = prov["derived"]["data/processed/catalogue_slim.csv"]["sha256"]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, dir=os.path.dirname(OUT)) as tmp:
        df.to_csv(tmp.name, index=False)
    got = sha256_file(tmp.name)
    if got != want:
        regen = OUT.replace(".csv", ".regenerated.csv")
        os.replace(tmp.name, regen)
        sys.exit(f"Regenerated catalogue differs from the frozen V1 input (sha256 {got} != {want}). "
                 f"Frozen file left untouched; regenerated copy written to {regen}.")
    if os.path.exists(OUT):
        os.remove(tmp.name)
        if sha256_file(OUT) != want:
            sys.exit(f"{OUT} has been modified: it no longer matches provenance/who_catalogue_v2.json.")
        print(f"verified: {len(df)} rows, byte-identical to frozen {OUT}")
    else:
        os.replace(tmp.name, OUT)
        print(f"saved {len(df)} rows -> {OUT} (sha256 verified)")


if __name__ == "__main__":
    main()
