# Evaluating a Network Digital Twin for Multi-Stage Cyberattack Forecasting: Predictive Gains and Operational Trade-Offs

**Software artifact version 1.0.0.** The software and aggregate evidence in this repository are separate from the archived numerical inputs and model weights. The associated research artifact collection is published on Zenodo, version 1.0.0, at DOI [10.5281/zenodo.25339442](https://doi.org/10.5281/zenodo.25339442).

This repository contains the numerical reproduction code and selected immutable source references for CPU-only forecasting evaluated on 180 independent prospective attack-bearing runs and 30 benign-only runs, across 26 model/profile cells. It preserves positive and adverse findings. The benign alarm diagnostic and retrospective IDS analysis are not confirmatory model comparisons.

## Authors

Cătălin-Eugen Bucur; Anamaria Rădoi; Elena-Grațiela Robe-Voinea; Georgiana Crihan; Claudia-Gabriela Leu.

The original software release [v1.0.0](https://github.com/Eugen548/Network-Digital-Twin-Forecasting-Reproducibility/releases/tag/v1.0.0) is preserved unchanged. The citation metadata on the main branch reflects the updated manuscript and Zenodo author list.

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
The seven tables are recreated from the archived aggregate results; the logical architecture and operational trade-off figures are regenerated. The temporal contract and paired-contrast PDFs are supplied as static final figures. PDF bytes may vary with rendering environment.

From the published numerical evidence deposit, obtain the archive described in [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md), extract to a fresh directory, and run:
```bash
python -B recompute_prospective.py --data /path/to/prospective_numeric --out offline_point_check --point-only
```
This recalculates point AUPRC and coverage across five analysis populations plus the full benign-only episode accounting and bootstrap. It does not rerun the real documentary gate. The optional full command (omit --point-only) invokes the original statistical routines; the complete portable full bootstrap has not been independently run in this staging environment.

See [CODE_REFERENCE.md](CODE_REFERENCE.md) for reproduction boundaries and [LICENSE_STATUS.md](LICENSE_STATUS.md) for the file-scoped license terms and completed seven-file reference-origin check. The reserved testing split is not distributed.
