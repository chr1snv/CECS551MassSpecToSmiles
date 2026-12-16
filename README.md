# CASMI 2026 MassSpecToSmiles v9 (CSULB CECS 551)

Predicts a ranked top-25 list of SMILES for each MS/MS spectrum (CASMI 2026).

**Paper:** [Team Overfitters (Overleaf)](https://www.overleaf.com/project/6aff8acb23ab8bed9824daca/share#9665b9b3cef374670566e69e8cdc1e14e39eca4868f3bde1)

## Pipeline
| Step | Script | Output (in `kaggle/working/v9_cache/`) |
|---|---|---|
| 0 | `GlobalDefines.py` (config, imported by all) | – |
| 1 | `EnvAndInputs.py` | `cell2_env_manifest.json` |
| 2 | `SpectralLibraryAndRank1Guard.py` | `cell3_*.parquet` |
| 3 | `DreaMSAndFPNetRetrieval.py` | `cell4_*.parquet/.npy` |
| 4 | `ConditionalBricsMutator.py` | `cell5_brics_candidates.parquet` |
| 5 | `ForwardSimulators.py` (ICEBERG 2.1 + GLACIER) | `cell6_pooled_scored_candidates.parquet` |
| 6 | `LightGBMReranker.py` | `lgbm_v9_bundle.pkl`, ablation/SHAP CSV + LaTeX |
| 7 | `SubmissionPipeline.py` | `kaggle/working/submission.csv` |

Architecture diagram and per-step latency: [docs/architecture.md](docs/architecture.md).

## Prerequisites
- Python 3.13 (the Kaggle notebook environment), NVIDIA GPU recommended (T4 targeted)
- `pip install -r requirements.txt`

## Data and external assets (not in this repo)
- CASMI 2026 competition data (`train.parquet`, `test.parquet`): [Enveda CASMI 2026 on Kaggle](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
- DreaMS checkpoint `ssl_model.ckpt`: auto-downloaded from Zenodo (MD5 checked) when online
- FPNet fold checkpoints: [dmitriigluzdov/casmi26-fold-safe-fpnet](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-fold-safe-fpnet) (the `casmi/` package is in `src/casmi/`)
- ICEBERG 2.1 / GLACIER packages (`ms_pred` source, shim, checkpoints, wheels): [ahmedberatozer/casmi26-iceberg](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-iceberg), [ahmedberatozer/casmi26-glacier](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-glacier)
  - The runner scripts are in `external/`. Copy `external/iceberg/ice_runner.py` and `external/glacier/gl_runner.py` into the top folder of the matching package under `kaggle/input/`, next to its model files. The pipeline does not run them from `external/`.
- PubChem 105M fingerprint index, LOTUS/NP/PubChemLite parquet files, cleared GNPS/MassBank libraries: <source>

Place everything under `kaggle/input/` (folder names don't matter; files are discovered by pattern, see `ASSET_PATTERNS` in `GlobalDefines.py`).

## Third-party code
The following files were **not written by our team**. They are publicly available on Kaggle.

| File | Author | Source |
|---|---|---|
| `external/iceberg/ice_runner.py` | Ahmed Berat Özer | [ahmedberatozer/casmi26-iceberg](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-iceberg) → `ice_runner.py` |
| `external/glacier/gl_runner.py` | Ahmed Berat Özer | [ahmedberatozer/casmi26-glacier](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-glacier) → `gl_runner.py` |
| `src/casmi/fpnet.py` | Ahmed Berat Özer | [ahmedberatozer/casmi26-v3-models](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-v3-models) → `code/casmi/fpnet.py` |
| `src/casmi/chem.py` | Ahmed Berat Özer | [ahmedberatozer/casmi26-v3-models](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-v3-models) → `code/casmi/chem.py` |
| `src/fingerprint_index.py` | Dmitrii Gluzdov | [dmitriigluzdov/casmi26-pubchem-popularity-prior](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-pubchem-popularity-prior) → `fingerprint_index.py` |

## Run
```bash
pip install -r requirements.txt
CASMI_PATH_MODE=relative ./run_all.sh      # full pipeline
```
On Kaggle: open `notebooks/casmi26_v9_kaggle.ipynb` and Run All.
Key settings are environment variables in `GlobalDefines.py` (e.g. `CASMI_V9_R1_COS`, `CASMI_V9_ICE_BUDGET_SEC`).

## Expected output
`kaggle/working/submission.csv` with columns `molecule_id, smiles`: 25 ranked guesses per spectrum.
Online runs also write the ablation table and TreeSHAP importances (`cecs551_ablation.tex`, `cecs551_shap.tex`).

## Results

## Kaggle leaderboard (MRR@25)
| Submission | Public | Private | Note |
|---|---|---|---|
| v9 - submission version 25 | 0.229 | 0.253 |
| v9 - submission version 28 | **0.272** | **0.263** | best |
| v9 - submission version 32 | 0.201 | 0.225 |
| v9 - submission version 34 | 0.245 | 0.245 | 

## Development history
We developed this project in Kaggle notebooks rather than on GitHub, so the
GitHub commit log does not show our development timeline. This repository
contains the code for v9 only.

| Version | Design change |
|---|---|
| v1 | Baseline spectrum-to-SMILES model: batched fp16 decoding, peak filtering with sqrt scaling, and Reciprocal Rank Fusion across spectra of the same molecule |
| v2 | Metadata conditioning (adduct, ion mode, instrument, collision energy), Q-TOF/timsTOF upweighting and ±10 ppm mass jitter |
| v3 | Offline library retrieval (Modified Cosine / FlashEntropy), backfilled with model predictions |
| v4 | CNN+GRU and Transformer backbones, switchable or ensembled with weighted RRF |
| v5 | LightGBM reranking of candidates using model, mass-error and chemistry features |
| v6 | Hybrid of v2 neural candidates and v3 library analogs, LightGBM reranking and InChIKey14 group validation |
| v7 | Formula-budget logit masking, BRICS fragment recombination and a 24-feature reranker |
| v8 | Design idea only (iterative generate-score-modify-prune loop), not implemented |
| v9 | Retrieve-and-rerank pipeline: DreaMS and FPNet retrieval over PubChem and natural-product databases, BRICS, ICEBERG 2.1 / GLACIER simulation and a LightGBM LambdaRanker |

### Kaggle version history
![Kaggle version history, part 1](docs/kaggle_history/version_history1.png)
![Kaggle version history, part 2](docs/kaggle_history/version_history2.png)
![Kaggle version history, part 3](docs/kaggle_history/version_history3.png)
