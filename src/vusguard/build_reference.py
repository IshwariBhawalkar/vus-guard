"""Build the verified H37Rv (NC_000962.3) reference tables for the 65 WHO candidate genes.

Nothing here is invented: every number is derived from pinned public sources and checked.

Sources (pinned commits, see provenance/reference_genome.json):
  * NC_000962.3 sequence from two independent public repositories, which must be identical:
      - Mykrobe-tools/mykrobe   tests/ref_data/NC_000962.3.fasta   (MIT)
      - jodyphelan/tbdb         genome.fasta                       (cross-check only, not redistributed)
  * WHO catalogue 2023 (pinned in provenance/who_catalogue_v2.json):
      - genomic-coordinates table (every reference allele must match the genome)
      - gene_locations.csv (gene boundaries and strand)

Gene anchoring: the genomic position of c.1/n.1 is taken from WHO's own coordinate table
(the mapping WHO used to name variants) and must give a single consistent offset per gene.
Disagreements with gene_locations.csv are recorded, not hidden.

Coding sequences must translate as a complete CDS with NCBI table 11 (valid start, no
internal stop, terminal stop). Every reference residue / nucleotide named in the WHO
catalogue must then match the derived reference.

Run:  python3 src/prepare_data.py   (fetches the WHO files)
      python3 src/vusguard/build_reference.py
"""
import datetime
import json
import os
import re
import sys

import pandas as pd
from Bio.Seq import Seq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vusguard.paths import CATALOGUE_SLIM, PROVENANCE, RAW, REFERENCE_JSON, rel  # noqa: E402
from vusguard.provenance import fetch_git_files, sha256_file  # noqa: E402

GENOME_LENGTH = 4411532            # NC_000962.3
FLANK = 2000                       # WHO annotation used snpEff -upDownStreamLen 2000
SEQ_SHA256 = "72cab373ca5626cda25fae724432fd4da863ebeac9462f18b151c7a889be8284"  # uppercase sequence only
SOURCES = {
    "mykrobe": {"repository": "https://github.com/Mykrobe-tools/mykrobe",
                "commit": "110b4c76120b15750a44991bff4fd961de3b07d7",
                "path": "tests/ref_data/NC_000962.3.fasta", "licence": "MIT"},
    "tbdb": {"repository": "https://github.com/jodyphelan/tbdb",
             "commit": "618cf0ff5f22886971bd437929d2c49defa6c7bf",
             "path": "genome.fasta", "licence": "LGPL-3.0 (used for cross-checking only; not redistributed)"},
}
WHO_RAW = os.path.join(RAW, "repo")
WHO_COORDS = os.path.join(WHO_RAW, "Final Result Files", "WHO-UCN-TB-2023.7-eng_genomic_coordinates.txt")
WHO_LOC = os.path.join(WHO_RAW, "Input data files for Solo algorithms", "additional-data", "gene_locations.csv")
RNA_GENES = {"rrs", "rrl"}         # catalogue uses n. notation only for these


def read_fasta(path):
    with open(path) as fh:
        return "".join(line.strip() for line in fh if not line.startswith(">")).upper()


def fetch_genomes():
    seqs = {}
    for name, s in SOURCES.items():
        dest = os.path.join(RAW, "reference", name)
        if not os.path.exists(os.path.join(dest, s["path"])):
            fetch_git_files(s["repository"], s["commit"], [s["path"]], dest)
        seqs[name] = read_fasta(os.path.join(dest, s["path"]))
    return seqs


def circ(genome, pos1):
    """1-based circular access."""
    return genome[(pos1 - 1) % GENOME_LENGTH]


def strand_seq(genome, a, b, strand):
    """Sequence from genomic position a to b inclusive, read on `strand` (a is the 5' end)."""
    step = 1 if strand == 1 else -1
    bases = [circ(genome, p) for p in range(a, b + step, step)]
    s = "".join(bases)
    return s if strand == 1 else s.translate(str.maketrans("ACGT", "TGCA"))


def naive_genomic(start, end, strand, n):
    """Position of c.n relative to the gene_locations 5' end (no correction, no wrap)."""
    if strand == 1:
        return start + n - 1 if n > 0 else start + n
    return end - n + 1 if n > 0 else end - n


def main():
    seqs = fetch_genomes()
    g = seqs["mykrobe"]
    import hashlib
    checks = {
        "length": len(g),
        "sha256_uppercase_sequence": hashlib.sha256(g.encode()).hexdigest(),
        "independent_sources_identical": seqs["mykrobe"] == seqs["tbdb"],
    }
    assert checks["length"] == GENOME_LENGTH, checks
    assert checks["independent_sources_identical"], "Mykrobe and tbdb NC_000962.3 sequences differ"
    assert checks["sha256_uppercase_sequence"] == SEQ_SHA256, checks

    coords = pd.read_csv(WHO_COORDS, sep="\t")
    ok = [circ(g, p) == r[0] and all(circ(g, p + i) == r[i] for i in range(len(r)))
          for p, r in zip(coords["position"], coords["reference_nucleotide"])]
    checks["who_reference_alleles_checked"] = int(len(ok))
    checks["who_reference_alleles_concordant"] = int(sum(ok))
    checks["who_distinct_positions_checked"] = int(coords["position"].nunique())
    assert all(ok), "genome disagrees with WHO reference alleles"

    loc = pd.read_csv(WHO_LOC).rename(columns={"gene name": "gene"}).set_index("gene")
    cat = pd.read_csv(CATALOGUE_SLIM)
    snv = coords[(coords.reference_nucleotide.str.len() == 1) & (coords.alternative_nucleotide.str.len() == 1)]
    snv_pos = snv.groupby("variant")["position"].apply(set).to_dict()

    genes, anchor_notes = {}, {}
    for gene, row in loc.iterrows():
        start, end, strand = int(row.start), int(row.end), int(row.strand)
        # anchor from WHO coordinates of named c./n. single-nucleotide variants
        offsets = set()
        for var, mut in cat.loc[cat.gene == gene, ["variant", "mutation"]].drop_duplicates().values:
            m = re.fullmatch(r"[cn]\.(-?\d+)[ACGT]>[ACGT]", mut)
            if m and var in snv_pos:
                n = int(m.group(1))
                for p in snv_pos[var]:
                    offsets.add((p - naive_genomic(start, end, strand, n)) % GENOME_LENGTH)
        if len(offsets) != 1:
            raise SystemExit(f"{gene}: cannot derive a single c.1 anchor from WHO coordinates: {offsets}")
        off = offsets.pop()
        off = off - GENOME_LENGTH if off > GENOME_LENGTH // 2 else off
        five = (start if strand == 1 else end) + (off if strand == 1 else off)
        three = end if strand == 1 else start
        if off:
            anchor_notes[gene] = (f"WHO variant naming places c.1 at {five}, {abs(off)} bp "
                                  f"{'beyond' if (off > 0) == (strand == -1) else 'inside'} the gene_locations.csv "
                                  f"boundary ({end if strand == -1 else start}); WHO naming used.")
        length = (three - five + 1) if strand == 1 else (five - three + 1)
        body = strand_seq(g, five, three, strand)
        upstream = strand_seq(g, five - FLANK if strand == 1 else five + FLANK,
                              five - 1 if strand == 1 else five + 1, strand)
        entry = {"strand": strand, "c1_genomic_position": five, "three_prime_genomic_position": three,
                 "length_nt": length, "upstream_flank_nt": FLANK, "sequence": upstream + body,
                 "who_gene_locations": {"start": start, "end": end, "strand": strand}}
        if gene in RNA_GENES:
            entry["kind"] = "rRNA"
        else:
            entry["kind"] = "protein_coding"
            entry["protein"] = str(Seq(body).translate(table=11, cds=True))   # raises if not a valid CDS
        genes[gene] = entry

    # every reference residue / nucleotide named by WHO must match
    from vusguard.reference import Reference
    ref = Reference(genes)
    cat_checks = ref.check_catalogue(cat)
    checks["catalogue_reference_checks"] = cat_checks
    assert cat_checks["mismatches"] == 0, cat_checks

    out = {"meta": {"accession": "NC_000962.3", "assembly": "GCA_000195955.2 (ASM19595v2)",
                    "genetic_code": "NCBI table 11", "built": datetime.date.today().isoformat(),
                    "coordinates": "c.N / n.N are 1-based on the gene strand; c.-N is N bases upstream of c.1",
                    "anchor_notes": anchor_notes},
           "genes": genes}
    with open(REFERENCE_JSON, "w") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
    prov = {
        "name": "Mycobacterium tuberculosis H37Rv reference genome, NC_000962.3",
        "sources": SOURCES,
        "who_sources": {"genomic_coordinates": rel(WHO_COORDS), "gene_locations": rel(WHO_LOC),
                        "pinned_in": "provenance/who_catalogue_v2.json"},
        "verification": checks,
        "derived_file": {"path": rel(REFERENCE_JSON), "sha256": sha256_file(REFERENCE_JSON),
                         "contents": f"{len(genes)} WHO candidate genes; gene sequence plus {FLANK} bp upstream "
                                     "on the gene strand; protein translation for coding genes"},
        "anchor_notes": anchor_notes,
        "built": datetime.date.today().isoformat(),
    }
    with open(os.path.join(PROVENANCE, "reference_genome.json"), "w") as fh:
        json.dump(prov, fh, indent=2)
    print(json.dumps(checks, indent=2))
    print("anchor notes:", anchor_notes)
    print(f"wrote {REFERENCE_JSON}")


if __name__ == "__main__":
    main()
