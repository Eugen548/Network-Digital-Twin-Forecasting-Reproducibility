# Data and code availability

The associated research artifact collection is published on Zenodo, version 1.0.0, at DOI [10.5281/zenodo.25339442](https://doi.org/10.5281/zenodo.25339442). The rights holder approved the stated license policy and retained experimental metadata. The seven-file source-origin check is complete.

Software repository: [Network-Digital-Twin-Forecasting-Reproducibility](https://github.com/Eugen548/Network-Digital-Twin-Forecasting-Reproducibility). Software artifact version: v1.0.2. The software repository was released independently of the data deposit. The artifact DOI identifies the separate dataset deposit, not the software itself.

- Prospective numerical evidence (180 attack-bearing and 30 benign-only runs): original recorded numerical inputs preserved in the verified offline derivative; includes timestamps and run identifiers.
- Selected weights (24 files): separate archive with unchanged weight SHA-256 values, source-path metadata removed. Only load trusted serialized weights in an isolated environment.
- Development auxiliary files: original validation predictions, history-summary inputs and learning-curve subsets.
- Exact development dataset (180 training and 30 validation runs): controlled access proposed; contains internal metadata. No direct alteration of pinned data.
- Reserved testing examples and labels (90 runs), raw PCAP and internal deployment archives are not distributed.

The frozen pre-publication record `provenance/deposit_assets.json` retains the candidate archive hashes and the approval state at the time of staging; its historical approval flags are not a current access-status statement. The older private inventory `external_assets.json` retains original commitments, not public download links. The software patch does not change the separate Zenodo deposit or its DOI. The public numerical archives are available through the Zenodo record; this document does not grant access to the controlled-access development dataset. Numerical reproduction is not independent live replication or evidence of autonomous defensive effectiveness.
