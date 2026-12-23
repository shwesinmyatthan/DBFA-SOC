# DBFA-SOC

Leakage audited two tier edge to SOC intrusion detection with uncertainty aware
heterogeneous routing and validation locked false positive governance.

[![CI Verification](https://github.com/shwesinmyatthan/DBFA-SOC/actions/workflows/verify.yml/badge.svg)](https://github.com/shwesinmyatthan/DBFA-SOC/actions/workflows/verify.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25412139.svg)](https://doi.org/10.5281/zenodo.25412139)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Venue](https://img.shields.io/badge/Target%20Venue-Computer%20Networks%20(Elsevier)-007398)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## Overview

DBFA-SOC separates a sub 1 MiB FP16 edge detector from a Tier 2 SOC ensemble that
fuses four heterogeneous experts through an uncertainty aware FlowGate. Validation
locked calibrators govern false positive budgets and support zero retraining
switching between Mode A triage and Mode B rare attack hunting. All threshold and
gate parameters are fitted on validation data only, and every frozen artifact is
covered by SHA-256 manifests.

Key Features:

1. Sub 1 MiB decoder pruned FP16 edge model with four query native attention.
2. Uncertainty aware FlowGate fusion of Edge, LightGBM, XGBoost, and CatBoost.
3. Validation locked FPR governance with zero retraining Mode A and Mode B switching.
4. Fail safe bounded queue escalation with zero silent drops under adversarial flood.

Project State: Active (Frozen Q1 Artifact Release v1.0)
Maintainers: NETsys Research Lab, University of Information Technology (UIT), Yangon, Myanmar.

Navigation: [Architecture](#architecture) | [Components](#components) |
[Getting Started](#getting-started) | [Headline Results](#headline-results) |
[Zenodo Bundles](#full-62-file-frozen-bundles) | [Citation](#citation)

## Architecture

![DBFA-SOC System Architecture](assets/Fig1_System_Architecture.png)

![DBFA-Edge and FlowGate Architecture](assets/Fig2_DBFA_Edge_FlowGate.png)

## Components

| Path | Purpose |
|---|---|
| `src/models/` | DBFA-Edge, UNSW Edge, FlowGate, and Mode A and Mode B calibrators. |
| `src/evaluation/` | Locked cascade, dedup audit, Beta-Binomial comparator, and flood simulation. |
| `src/live_prototype/` | Two process sensor, fail safe sensor, SOC server, dashboard, and PCAP fixture. |
| `weights_edge_fp16/` | Sub 1 MiB FP16 edge checkpoints for CICIDS2017 and CIC-UNSW-NB15. |
| `manifests/` | SHA-256 proofs for the 62 frozen bundle files and distributed weights. |
| `results_frozen/` | Audited frozen JSON summaries used by the quickstart. |
| `notebooks/` | Interactive CPU demo notebook for VS Code and Jupyter. |

## Getting Started

Option 1: VS Code on Windows, macOS, or Linux. Open this folder in VS Code, press
`F5` and choose `DBFA-SOC: Run Quick Demo`, or open
`notebooks/DBFA_SOC_Quick_Demo.ipynb` and run all cells.

Option 2: Command Line. On Linux and macOS run `bash scripts/run_quick_demo.sh`.
On Windows run `scripts\run_quick_demo.bat` or, in PowerShell,
`./scripts/run_quick_demo.ps1`.

Option 3: Browser with zero install. Click `Code`, then `Codespaces`, then
`Create codespace on main`.

After cloning, the runner installs the small CPU demo stack automatically:

```bash
git clone https://github.com/shwesinmyatthan/DBFA-SOC.git
cd DBFA-SOC
bash scripts/run_quick_demo.sh
```

On Windows use `scripts\run_quick_demo.bat`. Full evaluation dependencies
remain in `requirements.txt`.

The demo needs no raw datasets and completes on CPU in under 15 seconds.

Python 3.10+ is supported (CI: 3.11, Codespaces: 3.12, manuscript CPU
benchmark harness: 3.14.3).

Python 3.10+ is supported (CI: 3.11, Codespaces: 3.12, manuscript CPU
benchmark harness: 3.14.3).

## Headline Results

| Result | Value |
|---|---|
| Mode A Cascade / Standalone benign FPR | 0.0617 percent |
| Standalone UNSW Mode A macro F1 | 63.26 percent |
| Mode B (Mode-A-Anchored Cascade) | 79.48 percent F1, 0.1800 percent FPR |
| Locked Joint Cascade escalation rate | 4.83 percent |
| Deduplication overlap UNSW and CICIDS2017 | 0.00 percent and 0.10 percent |
| CPU bounded queue speedup | 3.78x to 4.19x |
| Native attention speedup over exact TreeSHAP | 18.1x to 116.5x |
| Kali live burst throughput | 1,462.71 flows per second |
| Kali live hot swap RTT P50 | 0.3134 ms |

![Escalation-Flood Resilience](assets/Fig9_Escalation_Flood_Resilience.png)

![Live Kali Linux SOC Operator Console](assets/FigS3_Kali_Live_SOC_Console.png)


## Results Traceability

| Headline metric | Source |
|---|---|
| 0.0617 percent Mode A FPR, 4.83 percent escalation | `results_frozen/locked_cascade_holdout_summary.json` and manuscript Table 4 |
| 79.48 percent F1, 0.1800 percent Mode B FPR, 9 silent misses | `results_frozen/locked_cascade_holdout_summary.json` and manuscript Table 4 |
| 0.00 percent UNSW and 0.10 percent CICIDS2017 dedup overlap | `results_frozen/dedup_provenance_summary.json` and Supplement Table S4 |
| 0.7429 percent and 6.2074 percent overshoot | `src/evaluation/beta_binomial_comparator.py` and Remark 1 |
| 15.38 percent, 11.31 percent, 9.67 percent flood knees | `src/evaluation/flood_saturation.py` and Eq. (5) |
| 3.78x to 4.19x speedup, 18.1x to 116.5x XAI speedup | `results_frozen/escalation_flood_summary.json` and manuscript Table 7 |
| 1,462.71 flows per second, 0.3134 ms hot swap P50 | `results_frozen/kali_live_benchmark_summary.json` and manuscript Table 9 |
| 31 file bundle integrity per dataset | `manifests/` and Zenodo 10.5281/zenodo.25412139 |

## Full 62-File Frozen Bundles

Version DOI: `10.5281/zenodo.25412139` (https://doi.org/10.5281/zenodo.25412139)
Concept DOI: `10.5281/zenodo.25412138` (https://doi.org/10.5281/zenodo.25412138)
Zenodo record: https://zenodo.org/records/25412139

Download the two frozen archives with one line each:

```bash
curl -L -o dbfa_soc_cicids2017_frozen_31files.zip "https://zenodo.org/records/25412139/files/dbfa_soc_cicids2017_frozen_31files.zip?download=1"
wget -O dbfa_soc_unsw_frozen_31files.zip "https://zenodo.org/records/25412139/files/dbfa_soc_unsw_frozen_31files.zip?download=1"
```

Verify them against `manifests/cicids2017_31file_sha256.json` and
`manifests/unsw_31file_sha256.json`, then follow `data/README.md` to reproduce
the locked holdout evaluation.

## Citation

```bibtex
@article{dbfasoc2026,
  title={DBFA-SOC: A Leakage-Audited Two-Tier Edge-to-SOC Intrusion Detection Architecture},
  author={Shwe Sin Myat Than and Aung Htein Maw},
  journal={Computer Networks},
  year={2026},
  doi={10.5281/zenodo.25412139}
}
```

## License

MIT License. Copyright 2026 NETsys Research Lab, University of Information
Technology, Yangon, Myanmar.
