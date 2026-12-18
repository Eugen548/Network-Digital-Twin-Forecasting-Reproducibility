# Data and code availability

The associated Zenodo artifact deposit has reserved DOI [10.5281/zenodo.25339442](https://doi.org/10.5281/zenodo.25339442). It is not yet registered or publicly available; file upload is incomplete. The rights holder approved the stated license policy and retained experimental metadata; public distribution of the separate Zenodo assets remains pending publication and verification of public access. The seven-file source-origin check is complete.

Software repository: [Network-Digital-Twin-Forecasting-Reproducibility](https://github.com/Eugen548/Network-Digital-Twin-Forecasting-Reproducibility). Software artifact version: v1.0.0. The software repository can be released independently of the data deposit. The artifact DOI identifies the separate dataset deposit, not the software itself.

- Prospective numerical evidence (180 attack-bearing and 30 benign-only runs): original recorded numerical inputs preserved in the verified offline derivative; includes timestamps and run identifiers.
- Selected weights (24 files): separate archive with unchanged weight SHA-256 values, source-path metadata removed. Only load trusted serialized weights in an isolated environment.
- Development auxiliary files: original validation predictions, history-summary inputs and learning-curve subsets.
- Exact development dataset (180 training and 30 validation runs): controlled access proposed; contains internal metadata. No direct alteration of pinned data.
- Reserved testing examples and labels (90 runs), raw PCAP and internal deployment archives are not distributed.

See `provenance/deposit_assets.json` for current candidate archive hashes; the older private inventory `external_assets.json` retains original commitments, not public download links. Access is not granted by this document. Numerical reproduction is not independent live replication or evidence of autonomous defensive effectiveness.
