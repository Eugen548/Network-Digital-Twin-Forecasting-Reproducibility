# Source reference and reproduction boundaries

- `evaluator/`: final evaluator and synthetic regression suite, retained unchanged. The confirmatory documentary gate requires authentic private source evidence and cannot be reconstructed from this public candidate alone.
- `dataset_source/`, `training/`, `forecasting_reference/`: selected original numerical source references, **not standalone runnable pipelines**. Internal configurations and source files containing private addressing/path constants were withheld, not rewritten. Their absence can prevent imports and execution. Do not invent replacements or disable integrity checks to make these pipelines run.
- `provenance/release_selection.json`: exact private-to-candidate file mapping, hashes and exclusions. Original source archives are privately preserved. Source names and versions are historical identifiers.
- `provenance/selected_models.json`: 24 selected weight files, with exact hashes; scheduling baselines do not require weight files. The weights themselves are not embedded.
- The DT-extension original VM work directory was unavailable in the checked location; historical package verification and source pins are retained, not a claim of direct VM readback.
- Dataset construction, complete independent retraining and live replication have not been independently validated from this candidate. No new experiments or threshold adjustment were performed.

## Synthetic evaluator tests
From the repository root:
```bash
cd evaluator
W=$(mktemp -d)
mkdir -p "$W/t1" "$W/t02"
python -B -I tests/test_j7.py vendor/j4_stats.py c25c846622638da91902bff2f5d5de5288ef1b7df8dd366b32808fa9adebf4d8 "$W/t1"
python -B -I tests/test_j7_v02.py "$W/t02"
python -B -I tests/test_j7_v03.py "$W/t03"
python -B -I tests/test_j7_v04.py "$W/t04"
```
