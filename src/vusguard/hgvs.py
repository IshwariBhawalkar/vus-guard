"""Mutation-string parsing and normalisation to the WHO catalogue 2023 naming conventions.

WHO conventions (verified against all 48,152 rows of data/processed/catalogue_slim.csv):
  missense          p.Ser450Leu             stop_gained        p.Gln10*
  frameshift        p.Ala12fs               start_lost         p.Met1?
  stop_lost         p.Ter559Glnext*?        inframe_deletion   p.Leu95del, p.Val3_Thr4del, p.X_Ydelins...
  inframe_insertion p.Ala285dup, p.X_Ydup, p.Leu430_Ser431insArg
  upstream          c.-15C>T, c.-8delC, n.-117delT   (c./n. with a negative position)
  rRNA              n.1401A>G, n.1_2insA, ...
  coding c. SNVs    only synonymous, initiator_codon or stop_retained (needs the reference to tell)
  pooled entries    LoF (loss of function), deletion (feature_ablation: whole-gene deletion)

This module is pure string handling. Reference-dependent annotation and validation live in
reference.py. It does NOT replace features.parse_mutation, which the frozen V1 model uses.
"""
import re
from dataclasses import dataclass, field
from typing import List, Optional

AA3 = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E",
       "Gly": "G", "His": "H", "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F",
       "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V", "Ter": "*"}
AA1 = {v: k for k, v in AA3.items()}
_AA3_LOWER = {k.lower(): k for k in AA3}

# effect classes used by WHO; LoF set = WHO POOLED_EFFECTS (Constants.R)
LOF_EFFECTS = frozenset({"feature_ablation", "frameshift", "start_lost", "stop_gained"})
SILENT_EFFECTS = frozenset({"initiator_codon_variant", "stop_retained_variant", "synonymous_variant"})


class ParseError(ValueError):
    pass


@dataclass
class ParsedVariant:
    raw: str
    canonical: str                     # WHO-style name (may be revised by reference annotation)
    coord: Optional[str]               # 'p', 'c', 'n' or None for pooled tokens
    kind: str                          # snv | missense | synonymous | stop_gained | frameshift | start_lost |
                                       # stop_lost | stop_retained | del | delins | dup | ins | token
    effect: Optional[str]              # WHO effect class; None = needs the reference (coding c. SNV)
    start: Optional[int] = None        # codon (p.) or nucleotide (c./n.) position, negative = upstream
    end: Optional[int] = None
    ref: Optional[str] = None          # p.: 3-letter residues joined; c./n.: bases (may be None)
    alt: Optional[str] = None
    notes: List[str] = field(default_factory=list)

    @property
    def positions(self):
        return [p for p in (self.start, self.end) if p is not None]


def _aa(token: str, notes: list) -> str:
    """One residue token (3-letter any case, 1-letter, '*', 'X' as stop) -> canonical 3-letter."""
    if token.lower() in _AA3_LOWER:
        canon = _AA3_LOWER[token.lower()]
        if canon != token:
            notes.append(f"normalised residue case '{token}' -> '{canon}'")
        return canon
    if token == "*":
        return "Ter"
    if len(token) == 1 and token.upper() in AA1:
        canon = AA1[token.upper()]
        notes.append(f"converted one-letter residue '{token}' -> '{canon}'")
        return canon
    if token.upper() == "X":
        notes.append("interpreted 'X' as a stop codon (deprecated HGVS usage)")
        return "Ter"
    raise ParseError(f"unknown amino-acid code '{token}'")


def _aa_seq(s: str, notes: list) -> str:
    """Inserted residue string such as 'ArgGly', 'RG' or 'argGly' -> 'ArgGly'."""
    out, i = [], 0
    while i < len(s):
        if s[i:i + 3].lower() in _AA3_LOWER:
            out.append(_aa(s[i:i + 3], notes)); i += 3
        elif s[i] in AA1 or s[i].upper() in AA1:
            out.append(_aa(s[i], notes)); i += 1
        else:
            raise ParseError(f"cannot read inserted residues '{s}'")
    if not out:
        raise ParseError("empty inserted sequence")
    return "".join(out)


_RES = r"([A-Za-z]{3}|[A-Za-z*])"   # 3-letter (any case) or 1-letter / '*'


def _parse_protein(body: str, raw: str, notes: list) -> ParsedVariant:
    # tolerate common case slips in keywords
    b = re.sub(r"(?i)(delins|del|dup|ins|fs|ext)", lambda m: m.group(1).lower(), body)
    b = re.sub(r"(?i)ter", "Ter", b)
    if b != body:
        notes.append(f"normalised keyword case '{body}' -> '{b}'")

    m = re.fullmatch(_RES + r"(\d+)(?:_" + _RES + r"(\d+))?(delins|del|dup|ins)(.*)", b)
    if m:
        r1, p1, r2, p2, op, tail = m.groups()
        ref1, p1 = _aa(r1, notes), int(p1)
        ref2, p2 = (_aa(r2, notes), int(p2)) if r2 else (None, None)
        if p2 is not None and p2 <= p1:
            raise ParseError("range end must be after range start")
        rng = f"{ref1}{p1}" + (f"_{ref2}{p2}" if ref2 else "")
        if op == "ins":
            if p2 is None or p2 != p1 + 1:
                raise ParseError("an insertion must lie between two adjacent residues, e.g. p.Leu430_Ser431insArg")
            ins = _aa_seq(tail, notes)
            return ParsedVariant(raw, f"p.{rng}ins{ins}", "p", "ins", "inframe_insertion",
                                 p1, p2, ref1 + ref2, ins, notes)
        if op == "delins":
            ins = _aa_seq(tail, notes)
            return ParsedVariant(raw, f"p.{rng}delins{ins}", "p", "delins", "inframe_deletion",
                                 p1, p2, ref1 + (ref2 or ""), ins, notes)
        if tail and not re.fullmatch(r"[A-Za-z]*", tail):
            raise ParseError(f"unexpected text after '{op}': '{tail}'")
        if tail:
            notes.append(f"ignored redundant residues after '{op}' ('{tail}')")
        eff = "inframe_deletion" if op == "del" else "inframe_insertion"
        return ParsedVariant(raw, f"p.{rng}{op}", "p", op, eff, p1, p2, ref1 + (ref2 or ""), None, notes)

    m = re.fullmatch(_RES + r"(\d+)(?:" + _RES + r")?fs.*", b)
    if m:
        ref, pos = _aa(m.group(1), notes), int(m.group(2))
        canon = f"p.{ref}{pos}fs"
        if canon != f"p.{b}":
            notes.append(f"frameshift written in WHO form '{canon}' (WHO does not encode the new reading frame)")
        return ParsedVariant(raw, canon, "p", "frameshift", "frameshift", pos, None, ref, None, notes)

    m = re.fullmatch(_RES + r"(\d+)" + _RES + r"?ext.*", b)
    if m:
        ref, pos = _aa(m.group(1), notes), int(m.group(2))
        if ref != "Ter":
            raise ParseError("an extension (stop_lost) must start at the stop codon, e.g. p.Ter559Glnext*?")
        alt = _aa(m.group(3), notes) if m.group(3) else None
        canon = f"p.Ter{pos}{alt or ''}ext*?"
        return ParsedVariant(raw, canon, "p", "stop_lost", "stop_lost", pos, None, "Ter", alt, notes)

    m = re.fullmatch(_RES + r"(\d+)(\?|=|" + _RES + r")", b)
    if m:
        ref, pos, tok = _aa(m.group(1), notes), int(m.group(2)), m.group(3)
        if tok == "?":
            if pos != 1 or ref != "Met":
                raise ParseError("'?' is only used for loss of the start codon, i.e. p.Met1?")
            return ParsedVariant(raw, "p.Met1?", "p", "start_lost", "start_lost", 1, None, "Met", None, notes)
        alt = ref if tok == "=" else _aa(tok, notes)
        if pos == 1 and ref == "Met" and alt != "Met":
            notes.append("a change of the initiator methionine is a start_lost variant; WHO names it p.Met1?")
            return ParsedVariant(raw, "p.Met1?", "p", "start_lost", "start_lost", 1, None, "Met", alt, notes)
        if ref == "Ter" and alt == "Ter":
            return ParsedVariant(raw, f"p.Ter{pos}=", "p", "stop_retained", "stop_retained_variant",
                                 pos, None, "Ter", "Ter", notes)
        if ref == "Ter":
            notes.append("a stop codon changed to an amino acid is a stop_lost variant")
            return ParsedVariant(raw, f"p.Ter{pos}{alt}ext*?", "p", "stop_lost", "stop_lost", pos, None, "Ter", alt, notes)
        if alt == ref:
            return ParsedVariant(raw, f"p.{ref}{pos}=", "p", "synonymous", "synonymous_variant",
                                 pos, None, ref, ref, notes)
        if alt == "Ter":
            return ParsedVariant(raw, f"p.{ref}{pos}*", "p", "stop_gained", "stop_gained", pos, None, ref, "Ter", notes)
        return ParsedVariant(raw, f"p.{ref}{pos}{alt}", "p", "missense", "missense_variant", pos, None, ref, alt, notes)
    raise ParseError(f"unrecognised protein change '{raw}'")


def _parse_nucleotide(coord: str, body: str, raw: str, notes: list) -> ParsedVariant:
    b = re.sub(r"[acgt]", lambda m: m.group(0).upper(), body)
    if b != body:
        notes.append(f"normalised nucleotide case '{body}' -> '{b}'")
    pos = r"(-?\d+)"
    m = re.fullmatch(pos + r"([ACGT])>([ACGT])", b)
    if m:
        p, r, a = int(m.group(1)), m.group(2), m.group(3)
        if p == 0:
            raise ParseError("position 0 does not exist in c./n. coordinates")
        if r == a:
            raise ParseError("reference and alternative bases are identical")
        return ParsedVariant(raw, f"{coord}.{p}{r}>{a}", coord, "snv", _nt_effect(coord, p), p, None, r, a, notes)
    m = re.fullmatch(pos + r"(?:_" + pos + r")?(delins|del|dup|ins)([ACGT]*)(?:ins([ACGT]+))?", b)
    if m:
        p1, p2, op, s1, s2 = m.groups()
        p1 = int(p1); p2 = int(p2) if p2 is not None else None
        if 0 in (p1, p2):
            raise ParseError("position 0 does not exist in c./n. coordinates")
        if p2 is not None and p2 <= p1:
            raise ParseError("range end must be after range start")
        rng = f"{p1}" + (f"_{p2}" if p2 is not None else "")
        if op == "del" and s2:                      # c.10_12delACGinsT written as del...ins
            op, ref, alt = "delins", s1 or None, s2
        elif op == "delins":
            ref, alt = None, s1
            if not alt:
                raise ParseError("delins needs the inserted bases")
        elif op == "ins":
            if p2 is None or p2 != p1 + 1:
                raise ParseError("an insertion must lie between two adjacent positions, e.g. n.100_101insA")
            if not s1:
                raise ParseError("ins needs the inserted bases")
            ref, alt = None, s1
        else:                                        # del / dup
            ref, alt = (s1 or None), None
        span = (p2 - p1 + 1) if p2 is not None else 1
        if ref is not None and op in ("del", "dup", "delins") and len(ref) != span:
            raise ParseError(f"{len(ref)} bases given for a {span}-base range")
        if op == "delins":
            canon = f"{coord}.{rng}del{ref or ''}ins{alt}"
        elif op == "ins":
            canon = f"{coord}.{rng}ins{alt}"
        else:
            canon = f"{coord}.{rng}{op}{ref or ''}"
        return ParsedVariant(raw, canon, coord, op, _nt_effect(coord, p1, indel=True), p1, p2, ref, alt, notes)
    raise ParseError(f"unrecognised nucleotide change '{raw}'")


def _nt_effect(coord: str, p: int, indel: bool = False) -> Optional[str]:
    if p < 0:
        return "upstream_gene_variant"
    if coord == "n":
        return "non_coding_transcript_exon_variant"
    return None                                     # coding c. change: needs the reference


def parse(raw: str) -> ParsedVariant:
    """Parse a user- or catalogue-supplied mutation string into a WHO-style ParsedVariant."""
    if raw is None:
        raise ParseError("empty mutation")
    s = str(raw).strip()
    notes: List[str] = []
    if s != str(raw):
        notes.append("removed surrounding whitespace")
    if not s:
        raise ParseError("empty mutation")
    if s.lower() == "lof":
        return ParsedVariant(raw, "LoF", None, "token", "LoF", notes=notes)
    if s.lower() == "deletion":
        return ParsedVariant(raw, "deletion", None, "token", "feature_ablation", notes=notes)
    m = re.fullmatch(r"([pPcCnN])\.(.+)", s)
    if m:
        coord, body = m.group(1).lower(), m.group(2)
        if m.group(1) != coord:
            notes.append(f"normalised prefix '{m.group(1)}.' -> '{coord}.'")
    elif re.fullmatch(_RES + r"\d+.*", s) and not re.fullmatch(r"-?\d+.*", s):
        coord, body = "p", s
        notes.append("assumed protein notation (added 'p.')")
    else:
        raise ParseError("use HGVS-style notation such as p.Ser450Leu, p.S450L, c.-15C>T, n.1401A>G, "
                         "p.Gly12fs, p.Gln10*, p.Ala285dup, p.Leu95del, LoF")
    if coord == "p":
        body = re.sub(r"^\((.*)\)$", r"\1", body)       # p.(Ser450Leu) -> predicted-consequence brackets
        return _parse_protein(body, raw, notes)
    return _parse_nucleotide(coord, body, raw, notes)
