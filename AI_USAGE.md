# AI usage disclosure
- **Tool:** Claude (Anthropic) was used to propose the problem framing, write the first version of the code
  (`src/`, `app/`), run the experiments and draft the README.
- **Dates:** all code in this repository was written on or after 25 Nov 2026 (hackathon week 24-30 Nov 2026).
- **Data:** only the open WHO catalogue (ODC-By). No existing repositories or earlier projects were reused.
- **Team responsibility:** the team reviewed and can explain every component (see `docs/viva_cheatsheet.md`).
- **Human decisions to record here:** `<fill in: what you changed, checked or chose yourself>`

## V1.1 upgrade (P0 + P1), 28 Nov 2026
- **Tool:** Claude Code (Anthropic) carried out the technical/scientific audit and implemented P0 (pinned
  environment, checksums, golden tests, CI, pinned WHO provenance) and P1 (variant normalisation, H37Rv
  reference validation, WHO expert rules, safety checks, unified decision layer, app update).
- **Frozen model:** the V1 model, its training code and its outputs were not modified (SHA256-verified by tests).
- **Sources:** only public, pinned sources: the WHO catalogue repository and two public copies of H37Rv
  NC_000962.3 (Mykrobe, tbdb). See `provenance/`.
- **Decisions approved by the project owner:** architecture/roadmap, resolved decision shown by default with
  the original V1 output kept for comparison, scope limited to P0 and P1.
