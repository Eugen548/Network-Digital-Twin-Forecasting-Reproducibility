# Evaluating a Network Digital Twin for Multi-Stage Cyberattack Forecasting: Predictive Gains and Operational Trade-Offs

**Software artifact version 1.0.2.** The software and aggregate evidence in this repository are separate from the archived numerical inputs and model weights. The associated research artifact collection is published on Zenodo, version 1.0.0, at DOI [10.5281/zenodo.25339442](https://doi.org/10.5281/zenodo.25339442).

This repository contains the numerical reproduction code and selected immutable source references for CPU-only forecasting evaluated on 180 independent prospective attack-bearing runs and 30 benign-only runs, across 26 model/profile cells. It preserves positive and adverse findings. The benign alarm diagnostic and retrospective IDS analysis are not confirmatory model comparisons.

## Authors

Cătălin-Eugen Bucur; Anamaria Rădoi; Elena-Grațiela Robe-Voinea; Georgiana Crihan; Claudia-Gabriela Leu.

The previous software releases [v1.0.0](https://github.com/Eugen548/Network-Digital-Twin-Forecasting-Reproducibility/releases/tag/v1.0.0) and [v1.0.1](https://github.com/Eugen548/Network-Digital-Twin-Forecasting-Reproducibility/releases/tag/v1.0.1) are preserved unchanged. Version 1.0.2 completes the figure-regeneration workflow and citation metadata for the submission manuscript. All eight evidence CSVs, all four canonical figure PDFs, source aggregates, selected model IDs and weight hashes, frozen training/evaluation source references, and numerical recomputation code are unchanged from v1.0.1. See [CHANGELOG.md](CHANGELOG.md).

## Reproduce the manuscript evidence

From a fresh checkout, use Python 3.12 and install the pinned numerical dependencies:
```bash
sha256sum -c SHA256SUMS
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python -B rebuild_tables.py --out rebuilt_tables
diff -r evidence rebuilt_tables
python -B redraw_figures.py --out rebuilt_figures
```
The seven numerical evidence tables are recreated from the archived aggregate results. An eighth CSV, `table_selected_hyperparameters.csv`, reports the selected candidates (26 model/profile cells, including the two schedule entries without learned parameters) from frozen selection records for manuscript Table I; it is not a new experiment or a direct readback of serialized weights. The additional-information column and named candidate settings correspond to Table I.

Figure mapping to the manuscript:
- Fig. 1: `figures/fig1_logical_architecture.pdf` (regenerated).
- Fig. 2: `figures/fig2_time_contract.pdf` (regenerated).
- Fig. 3: `figures/fig4_paired_auprc.pdf` (regenerated from the 18 primary and eight secondary-confirmatory contrasts in `evidence/table_all_38_paired_contrasts.csv`; historical filename).
- Fig. 4: `figures/fig5_tradeoff.pdf` (regenerated from unchanged numerical evidence; historical filename).

The four archived manuscript PDFs are canonical and remain byte-identical to v1.0.1. The script regenerates all four figures in a new output directory; it does not overwrite the archived PDFs or recompute any statistical inference. The reconstructed Fig. 3 uses the same frozen differences, nominal 95% confidence intervals and Holm-adjusted p-values; minor visual-rendering differences from the canonical PDF are expected. PDF bytes may vary with rendering environment.

From the published numerical evidence deposit, obtain the archive described in [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md), extract to a fresh directory, and run:
```bash
python -B recompute_prospective.py --data /path/to/prospective_numeric --out offline_point_check --point-only
```
This recalculates point AUPRC and coverage across five analysis populations plus the full benign-only episode accounting and bootstrap. It does not rerun the real documentary gate. The optional full command (omit --point-only) invokes the original statistical routines; the complete portable full bootstrap has not been independently run in this staging environment.

See [CODE_REFERENCE.md](CODE_REFERENCE.md) for reproduction boundaries and [LICENSE_STATUS.md](LICENSE_STATUS.md) for the file-scoped license terms and completed seven-file reference-origin check. The original 300-run corpus comprises 180 training, 30 validation and 90 reserved-test runs; the reserved-test split is not distributed or used in the reported evaluation. The archived and machine-learning representations describe the same runs, distinct from the 210-run prospective campaign. CICIDS2017, ToN-IoT and DAPT 2020 are methodological precedents, not experimental benchmarks in this study.
