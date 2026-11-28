# Changelog

## Model-improvement step 3: comparison of candidate models (V1 retained)
- `src/experiments/arms.py`: four pre-declared arms (V1 logistic regression, Random Forest, gradient boosting,
  logistic regression with biologically motivated features). Settings fixed in advance.
- `src/experiments/run_comparison.py`: identical leakage-aware evaluation for every arm, with paired group-bootstrap
  98.75% CIs and the four approved adoption criteria. Results are byte-reproducible.
- Outcome: no candidate met the criteria; V1 is unchanged and remains the model. The app is not changed.

## Model-improvement step 2: label provenance and experiment harness
- `data/processed/label_provenance.csv` (+ `provenance/label_provenance.json`): the origin of each of the 1,800 V1
  training labels, from the same pinned WHO sheet. Labels are unchanged.
- Correction: **920** (not 917) R labels had an initial WHO statistical grade of 'uncertain'. 917 counted only those
  upgraded to grade 2; 3 rpoB borderline mutations were upgraded to grade 1.
- `src/experiments/harness.py`: shared leakage-aware evaluation (V1's own folds, calibration splits, hotspot features
  and conformal code). `run_v1_baseline.py` reproduces every frozen V1 result exactly and records V1's per-drug and
  algorithm-supported-label baselines. Audit per-drug figures (single seed) are replaced by these 3-seed figures.

## Simplification (approved scope: focus on improving the ML model)
- Reason codes reduced from 20 to 10 plain-language codes, with identical decisions for all 33,906 WHO grade-3
  variants (tested).
- Removed the separate WHO-rule/safety conflict branch: such truncations simply abstain, and the WHO rule is still
  shown as evidence.
- Removed the essential-gene mechanism and its empty file. No verified source was available; truncations are covered
  by `TRUNCATION_NO_WHO_LOF`.
- Coding-sequence indels are no longer given approximate protein names. They are rejected with a request for
  protein notation (stricter).
- App reduced to 3 sections plus a collapsible checks panel; removed the V1-app comparison panel.
- Merged the documentation into `docs/METHODS_AND_LIMITATIONS.md`.
- The 5 MB resolved CSV is regenerated locally and no longer committed; its summary JSON is.

## V1.1 decision layer (P0 foundations + P1 variant safety layer)

The model is unchanged: VUS-Guard V1 remains frozen and SHA256-verified. Nothing below changes the model or
its measured performance.

### P0: foundations
- `requirements.txt` is pinned to the verified training environment and now includes `pyarrow`, which the
  model needs to load. `requirements-dev.txt` adds pytest.
- `provenance/`: SHA256 manifest of every frozen V1 artifact, the pinned WHO source commit and checksums, and the
  provenance of the H37Rv reference.
- `src/prepare_data.py` fetches WHO at the pinned commit, verifies checksums, and refuses to overwrite a differing
  frozen CSV. The output was verified byte-identical.
- `src/vusguard/reproduce_v1.py` retrains V1 in an isolated directory and compares the result. `run_all.sh` no
  longer overwrites frozen files.
- pytest suite (`tests/`) and GitHub Actions CI (`.github/workflows/tests.yml`).
- README rewritten: fixed the truncated text and encoding, and states every limitation. Added
  `docs/METHODS_AND_LIMITATIONS.md`.

### P1: variant safety layer
- Verified H37Rv reference tables (`data/reference/`) for the 65 WHO candidate genes.
- HGVS normalisation: case, one-letter codes, `Ter`/`*`/`X`, frameshift forms, dup/del/delins/ins, start_lost,
  stop_lost, `c.` coding SNV to protein-level name, multi-nucleotide changes, and the pooled `LoF`/`deletion` entries.
- Reference checks: position range, reference residue or base, and notation appropriate to the gene type.
- WHO expert rules for novel variants (RRDR, LoF), reproduced from WHO's grading code with citations.
- Safety checks for truncations without a WHO loss-of-function mechanism and for unseen drug/gene regions. The unseen-region check now applies to the batch as well as the app.
- One decision function shared by the app and the batch.
- New versioned outputs in `reports/v1.1_resolved/`. The original V1 outputs are untouched.
- The app shows the resolved decision by default, followed by the reasons, WHO evidence, checks and original V1
  ML prediction, plus the original V1 app output for comparison. The clinical-instruction wording was removed and
  metrics are now read from the report files.

### Fixed defects from the audit
D1 reference validation · D2 batch/app inconsistency · D3 truncations in genes without a WHO LoF mechanism ·
D4 pyarrow and pinning · D5 `dup` scored as missense · D6 lowercase input · D7 unparseable WHO formats ·
D8 WHO LoF rule not applied · D9 hard-coded metric and defaults · D10 clinical instruction · D11 unpinned WHO source.
