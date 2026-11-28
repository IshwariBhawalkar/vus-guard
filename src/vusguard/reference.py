"""Validation and reference-dependent annotation against the verified H37Rv reference.

The reference tables (data/reference/h37rv_who_candidate_genes.json) are built and verified
by build_reference.py; their provenance is in provenance/reference_genome.json.

Checks performed for a parsed variant in a gene:
  * notation fits the gene type (p./c. for protein-coding genes, n. for rrs/rrl)
  * every named position lies inside the gene, or at most 2,000 bp upstream (the window WHO
    used for annotation)
  * every named reference residue / base matches H37Rv
Coding c. SNVs are converted to the WHO protein-level name (missense, stop_gained,
start_lost, stop_lost) or kept as c. for synonymous / initiator-codon / stop-retained changes.
"""
import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import List, Optional

from Bio.Data import CodonTable

from .hgvs import AA1, AA3, ParseError, ParsedVariant, parse
from .paths import REFERENCE_JSON

TABLE11 = CodonTable.unambiguous_dna_by_id[11]
START_CODONS = frozenset(TABLE11.start_codons)


@dataclass
class Check:
    name: str
    passed: bool
    detail: str


@dataclass
class Annotation:
    gene: str
    input: str
    canonical: Optional[str] = None
    effect: Optional[str] = None
    parsed: Optional[ParsedVariant] = None
    checks: List[Check] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    error: Optional[str] = None            # parse error or failed check summary

    @property
    def ok(self) -> bool:
        return self.error is None and all(c.passed for c in self.checks)

    def fail(self, name, detail):
        self.checks.append(Check(name, False, detail))

    def ok_check(self, name, detail):
        self.checks.append(Check(name, True, detail))


def _codon_aa(codon: str) -> str:
    if codon in TABLE11.stop_codons:
        return "Ter"
    return AA1[TABLE11.forward_table[codon]]


class Reference:
    def __init__(self, genes: dict, meta: Optional[dict] = None):
        self.genes = genes
        self.meta = meta or {}

    # ------------------------------------------------------------------ lookups
    def has_gene(self, gene: str) -> bool:
        return gene in self.genes

    def protein_length(self, gene: str) -> int:
        return len(self.genes[gene]["protein"])

    def residue(self, gene: str, codon: int) -> Optional[str]:
        """3-letter reference residue at codon (1-based); 'Ter' at the stop codon; None outside."""
        prot = self.genes[gene]["protein"]
        if 1 <= codon <= len(prot):
            return AA1[prot[codon - 1]]
        if codon == len(prot) + 1:
            return "Ter"
        return None

    def base(self, gene: str, n: int) -> Optional[str]:
        g = self.genes[gene]
        if n == 0 or n > g["length_nt"] or n < -g["upstream_flank_nt"]:
            return None
        i = g["upstream_flank_nt"] + (n - 1 if n > 0 else n)
        return g["sequence"][i]

    def bases(self, gene: str, a: int, b: int) -> Optional[str]:
        out = []
        for n in range(a, b + 1):
            if n == 0:
                continue
            x = self.base(gene, n)
            if x is None:
                return None
            out.append(x)
        return "".join(out)

    def codon(self, gene: str, k: int) -> str:
        return self.bases(gene, 3 * k - 2, 3 * k)

    # -------------------------------------------------------------- annotation
    def annotate(self, gene: str, mutation: str) -> Annotation:
        ann = Annotation(gene=gene, input=mutation)
        try:
            pv = parse(mutation)
        except ParseError as e:
            ann.error = f"PARSE_ERROR: {e}"
            return ann
        ann.parsed, ann.canonical, ann.effect = pv, pv.canonical, pv.effect
        ann.notes.extend(pv.notes)
        if not self.has_gene(gene):
            ann.fail("REFERENCE_AVAILABLE", f"no verified H37Rv reference for gene '{gene}'")
            return ann
        ann.ok_check("REFERENCE_AVAILABLE", "H37Rv NC_000962.3 (verified against WHO coordinates)")
        if pv.kind == "token":
            ann.ok_check("NOTATION", f"pooled WHO entry '{pv.canonical}' (gene level, no position)")
            return ann
        g = self.genes[gene]
        rna = g["kind"] == "rRNA"
        if (pv.coord in ("p", "c") and rna) or (pv.coord == "n" and not rna):
            want = "n." if rna else "p. or c."
            ann.fail("NOTATION", f"{gene} is {'an rRNA' if rna else 'a protein-coding'} gene; use {want} notation")
            return ann
        ann.ok_check("NOTATION", f"{pv.coord}. notation suits a {g['kind'].replace('_', '-')} gene")
        if pv.coord == "p":
            self._check_protein(ann, gene, pv)
        else:
            self._check_nucleotide(ann, gene, pv)
            if ann.ok and pv.effect is None:
                self._annotate_coding(ann, gene, pv)
        return ann

    def _check_protein(self, ann, gene, pv):
        L = self.protein_length(gene)
        for p in pv.positions:
            if not 1 <= p <= L + 1:
                ann.fail("POSITION_IN_RANGE", f"codon {p} is outside {gene} (protein length {L} aa, stop codon {L + 1})")
                return
            range_end_at_stop = (p == pv.end and pv.kind in ("del", "delins") and (pv.ref or "").endswith("Ter"))
            if p == L + 1 and pv.kind not in ("stop_lost", "stop_retained") and not range_end_at_stop:
                ann.fail("POSITION_IN_RANGE", f"codon {p} of {gene} is the stop codon")
                return
        if pv.kind == "stop_lost" and pv.start != L + 1:
            ann.fail("POSITION_IN_RANGE", f"{gene} stop codon is codon {L + 1}, not {pv.start}")
            return
        ann.ok_check("POSITION_IN_RANGE", f"codon(s) {pv.positions} within {gene} (1-{L}, stop {L + 1})")
        named = [pv.ref[i:i + 3] for i in range(0, len(pv.ref or ""), 3)]
        for p, r in zip(pv.positions, named):
            want = self.residue(gene, p)
            if r != want:
                ann.fail("REFERENCE_RESIDUE", f"{gene} codon {p} is {want} in H37Rv, not {r}")
                return
        ann.ok_check("REFERENCE_RESIDUE", "named residue(s) match H37Rv: "
                     + ", ".join(f"{r}{p}" for p, r in zip(pv.positions, named)))

    def _check_nucleotide(self, ann, gene, pv):
        g = self.genes[gene]
        lo, hi = -g["upstream_flank_nt"], g["length_nt"]
        for p in pv.positions:
            if not lo <= p <= hi or p == 0:
                where = "upstream window" if p < 0 else "gene"
                ann.fail("POSITION_IN_RANGE", f"position {p} is outside the {gene} {where} "
                         f"({lo}..-1 upstream, 1..{hi} in gene)")
                return
        ann.ok_check("POSITION_IN_RANGE", f"position(s) {pv.positions} within {gene} ({lo}..{hi})")
        if pv.ref:
            a, b = pv.start, pv.end if pv.end is not None else pv.start
            want = self.bases(gene, a, b)
            if pv.ref != want:
                ann.fail("REFERENCE_BASE", f"{gene} {pv.coord}.{a}{'_' + str(b) if b != a else ''} is {want} in H37Rv, not {pv.ref}")
                return
            ann.ok_check("REFERENCE_BASE", f"named base(s) {pv.ref} match H37Rv")

    def _annotate_coding(self, ann, gene, pv):
        L = self.protein_length(gene)
        if pv.kind == "snv":
            n = pv.start
            k, off = (n - 1) // 3 + 1, (n - 1) % 3
            ref_codon = self.codon(gene, k)
            alt_codon = ref_codon[:off] + pv.alt + ref_codon[off + 1:]
            ra, aa = _codon_aa(ref_codon), _codon_aa(alt_codon)
            if k == 1:
                if alt_codon in START_CODONS:
                    ann.effect = "initiator_codon_variant"
                else:
                    ann.effect, ann.canonical = "start_lost", "p.Met1?"
            elif k == L + 1:
                if aa == "Ter":
                    ann.effect = "stop_retained_variant"
                else:
                    ann.effect, ann.canonical = "stop_lost", f"p.Ter{k}{aa}ext*?"
            elif ra == aa:
                ann.effect = "synonymous_variant"
            elif aa == "Ter":
                ann.effect, ann.canonical = "stop_gained", f"p.{ra}{k}*"
            else:
                ann.effect, ann.canonical = "missense_variant", f"p.{ra}{k}{aa}"
            if ann.canonical != pv.canonical:
                ann.notes.append(f"coding SNV {pv.canonical} ({ref_codon}>{alt_codon}) is {ann.canonical}; "
                                 "WHO names this change at protein level")
            return
        # equal-length substitutions of several bases (WHO uses these names for some synonymous changes)
        if (pv.kind == "delins" and pv.start >= 1 and pv.ref is not None
                and len(pv.alt) == pv.end - pv.start + 1):
            self._annotate_mnv(ann, gene, pv)
            return
        # any other coding insertion/deletion: WHO names these at protein level, so ask for that
        ann.fail("SUPPORTED_NOTATION", "insertions/deletions inside a coding gene must be entered at protein level, "
                 "as WHO names them (e.g. p.Gly12fs, p.Leu95del, p.Ala285dup, p.Leu430_Ser431insArg)")

    def _annotate_mnv(self, ann, gene, pv):
        """Equal-length coding substitution (multi-nucleotide variant), e.g. c.421_423delTTGinsCTC."""
        L = self.protein_length(gene)
        k1, k2 = (pv.start - 1) // 3 + 1, (pv.end - 1) // 3 + 1
        if k1 == 1 or k2 > L:
            ann.fail("SUPPORTED_NOTATION", "multi-nucleotide changes touching the start or stop codon: "
                     "please give the protein-level change")
            return
        cds = {n: self.base(gene, n) for n in range(3 * k1 - 2, 3 * k2 + 1)}
        for i, n in enumerate(range(pv.start, pv.end + 1)):
            cds[n] = pv.alt[i]
        changed = []
        for k in range(k1, k2 + 1):
            alt_codon = "".join(cds[n] for n in range(3 * k - 2, 3 * k + 1))
            ra, aa = self.residue(gene, k), _codon_aa(alt_codon)
            if ra != aa:
                changed.append((k, ra, aa))
        if not changed:
            ann.effect = "synonymous_variant"
        elif len(changed) == 1:
            k, ra, aa = changed[0]
            ann.effect, ann.canonical = (("stop_gained", f"p.{ra}{k}*") if aa == "Ter"
                                         else ("missense_variant", f"p.{ra}{k}{aa}"))
            ann.notes.append(f"multi-nucleotide change {pv.canonical} is {ann.canonical}; "
                             "WHO names this change at protein level")
        else:
            ann.fail("SUPPORTED_NOTATION", f"multi-nucleotide change alters {len(changed)} codons; "
                     "please give each protein-level change separately")

    # --------------------------------------------------------- catalogue audit
    def check_catalogue(self, cat) -> dict:
        """Validate every distinct (gene, mutation) in the WHO catalogue against the reference."""
        rows = cat[["gene", "mutation", "effect"]].drop_duplicates()
        res = {"distinct_variants": int(len(rows)), "mismatches": 0, "mismatch_examples": [],
               "effect_disagreements": 0, "effect_examples": [], "name_disagreements": 0, "name_examples": [],
               "parse_errors": 0, "parse_examples": []}
        for gene, mut, eff in rows.values:
            a = self.annotate(gene, mut)
            if a.error:
                res["parse_errors"] += 1
                res["parse_examples"] = (res["parse_examples"] + [f"{gene} {mut}: {a.error}"])[:10]
                continue
            failed = [c for c in a.checks if not c.passed]
            if failed:
                res["mismatches"] += 1
                res["mismatch_examples"] = (res["mismatch_examples"] + [f"{gene} {mut}: {failed[0].detail}"])[:10]
                continue
            if a.effect != eff:
                res["effect_disagreements"] += 1
                res["effect_examples"] = (res["effect_examples"] + [f"{gene} {mut}: WHO {eff}, parsed {a.effect}"])[:20]
            if a.canonical != mut:
                res["name_disagreements"] += 1
                res["name_examples"] = (res["name_examples"] + [f"{gene} {mut} -> {a.canonical}"])[:20]
        return res


@lru_cache(maxsize=1)
def load_reference(path: str = REFERENCE_JSON) -> Reference:
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing: run src/vusguard/build_reference.py")
    with open(path) as fh:
        d = json.load(fh)
    return Reference(d["genes"], d["meta"])


__all__ = ["Reference", "Annotation", "Check", "load_reference", "AA3"]
