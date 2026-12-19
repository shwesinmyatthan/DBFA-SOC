# Datasets

Raw network captures are NOT distributed in this repository due to size and
licensing. Obtain them from the official sources:

- CICIDS2017: University of New Brunswick Canadian Institute for Cybersecurity.
  https://www.unb.ca/cic/datasets/ids-2017.html
- CIC-UNSW-NB15 2024: University of New Brunswick Canadian Institute for
  Cybersecurity. https://www.unb.ca/cic/datasets/unswnb15.html

Prepare features with the documented cleaning rules: strip column names,
normalise label strings, remove exact duplicate rows before splitting, fit all
transformations on training data only, and keep validation and test splits
sealed until final evaluation.

## Frozen deployment bundles on Zenodo

Version DOI: https://doi.org/10.5281/zenodo.25412139
Record: https://zenodo.org/records/25412139

```bash
curl -L -o dbfa_soc_cicids2017_frozen_31files.zip "https://zenodo.org/records/25412139/files/dbfa_soc_cicids2017_frozen_31files.zip?download=1"
wget -O dbfa_soc_unsw_frozen_31files.zip "https://zenodo.org/records/25412139/files/dbfa_soc_unsw_frozen_31files.zip?download=1"
```

Verify the archives against `manifests/cicids2017_31file_sha256.json` and
`manifests/unsw_31file_sha256.json` before running the locked evaluation.
