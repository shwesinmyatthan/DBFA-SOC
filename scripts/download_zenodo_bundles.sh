#!/usr/bin/env bash
set -euo pipefail
curl -L -o dbfa_soc_cicids2017_frozen_31files.zip "https://zenodo.org/records/25412139/files/dbfa_soc_cicids2017_frozen_31files.zip?download=1"
wget -O dbfa_soc_unsw_frozen_31files.zip "https://zenodo.org/records/25412139/files/dbfa_soc_unsw_frozen_31files.zip?download=1"
echo "Downloaded bundles from https://doi.org/10.5281/zenodo.25412139"
