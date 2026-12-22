# Changes

## v1.0.2 — consolidated manuscript reproducibility (2026-12-22)

- Unified figure regeneration for all four manuscript figures in `redraw_figures.py`, including the reconstruction of Fig. 3 from 18 primary and eight secondary-confirmatory frozen paired contrasts.
- Retained all four canonical manuscript PDFs and all eight evidence CSVs byte-for-byte from v1.0.1. Regenerated Fig. 3 uses the same observed differences, confidence intervals, and Holm-adjusted p-values, with minor visual-rendering differences from the archived PDF. No statistical inference is recomputed.
- Completed author ORCID metadata and synchronized the versioned documentation and SHA-256 manifest. The existing software releases v1.0.0 and v1.0.1 are retained.
- No new experimental runs, refitting, threshold adjustment, reserved-test access, or changes to the frozen numerical evidence, selected weights, underlying source references, and separate Zenodo v1.0.0 deposit.

## v1.0.1 — manuscript alignment (2026-12-22)

- Updated the logical architecture (readiness gate, scheduled cutoff, dynamic state, common eligibility and separate workload/evaluation paths) and temporal contract PDFs to the manuscript's final schematics.
- Regenerate both schematics and the unchanged operational trade-off figure with `redraw_figures.py`.
- Added a reproducible selected-hyperparameter CSV underlying manuscript Table I, derived from the frozen selection records and selected-model registry.
- Updated the author/citation and data-availability documentation and the SHA-256 manifest. The original software release v1.0.0 is retained.
- No new experimental runs, retraining, thresholds, model predictions, inference/evaluation implementation changes or changes to the seven numerical evidence tables. The separate Zenodo v1.0.0 deposit and DOI are unchanged.
