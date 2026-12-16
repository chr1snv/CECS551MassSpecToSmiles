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

- CASMI 2026 competition data (`train.parquet`, `test.parquet`): [Enveda CASMI 2026 on Kaggle](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra). 
  - Sign in to Kaggle and accept the competition rules to gain access to the data.
  - Download the competition data from the **Data** tab.
  - Place `train.parquet` and `test.parquet` under `kaggle/input/`. The pipeline discovers files by pattern, so the exact folder names do not matter.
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
`src/` contains the v9
pipeline. Earlier versions are kept in [notebooks/archive/](notebooks/archive/)
with outputs removed.

| Version | Design change | Code |
|---|---|---|
| v1 | Baseline spectrum-to-SMILES model: batched fp16 decoding, peak filtering with sqrt scaling, and Reciprocal Rank Fusion across spectra of the same molecule | [v1-v5](notebooks/archive/notebook-v1-v5.ipynb) |
| v2 | Metadata conditioning (adduct, ion mode, instrument, collision energy), Q-TOF/timsTOF upweighting and ±10 ppm mass jitter | [v1-v5](notebooks/archive/notebook-v1-v5.ipynb) |
| v3 | Offline library retrieval (Modified Cosine / FlashEntropy), backfilled with model predictions | [v1-v5](notebooks/archive/notebook-v1-v5.ipynb) |
| v4 | CNN+GRU and Transformer backbones, switchable or ensembled with weighted RRF | [v1-v5](notebooks/archive/notebook-v1-v5.ipynb) |
| v5 | LightGBM reranking of candidates using model, mass-error and chemistry features | [v1-v5](notebooks/archive/notebook-v1-v5.ipynb) |
| v6 | Hybrid of v2 neural candidates and v3 library analogs, LightGBM reranking and InChIKey14 group validation | [v6](notebooks/archive/notebook-v6.ipynb) |
| v7 | Formula-budget logit masking, BRICS fragment recombination and a 24-feature reranker | [v7](notebooks/archive/notebook-v7.ipynb) |
| v8 | Never built. It was only an idea (an iterative generate-score-modify-prune loop). Our self-trained models were not working well enough, so we skipped to v9 | none |
| v9 | Pretrained models and libraries: DreaMS and FPNet retrieval, BRICS, ICEBERG 2.1 / GLACIER simulation and a LightGBM LambdaRanker | [src/](src/), [notebook](notebooks/notebook-v9.ipynb) |

The self-trained models started from the
[CASMI de novo tutorial notebook](https://www.kaggle.com/code/inversion/casmi-denovo-tutorial-notebook).

### Kaggle version history
We wrote and ran our code in Kaggle notebooks, which save a new version each time we commit. These screenshots serve as our development history, since the GitHub commit log only reflects when the files were uploaded here.

![Kaggle version history, part 1](docs/kaggle_history/version_history1.png)
![Kaggle version history, part 2](docs/kaggle_history/version_history2.png)
![Kaggle version history, part 3](docs/kaggle_history/version_history3.png)
