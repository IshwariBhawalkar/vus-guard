# Reference data

| File | Content | Provenance |
|---|---|---|
| `h37rv_who_candidate_genes.json` | For each of the 65 WHO candidate genes: strand, the genomic position of c.1/n.1, length, gene sequence plus 2,000 bp upstream on the gene strand, and the protein (NCBI table 11) | Built by `src/vusguard/build_reference.py`; checks and SHA256 in `provenance/reference_genome.json` |

## Verification of the H37Rv reference

- NC_000962.3 sequence (4,411,532 bp) is taken from Mykrobe (`tests/ref_data/NC_000962.3.fasta`, MIT, commit
  `110b4c7`). It is cross-checked against an independent copy in tbdb (`genome.fasta`, assembly GCA_000195955.2,
  commit `618cf0f`). The two are identical.
- All 144,964 reference alleles in WHO's genomic-coordinates table (41,719 positions) match the sequence.
- Each gene's c.1 position is taken from WHO's own coordinate table and must be consistent for every named SNV of
  that gene.
- Every coding gene translates as a complete CDS: valid start, no internal stop, terminal stop.
- All 30,699 distinct WHO catalogue variants validate. Every named residue and base matches, and WHO's effect class
  and name are reproduced, except for two irregular WHO names.
