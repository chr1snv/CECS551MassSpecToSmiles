# CASMI 2026 MassSpecToSmiles v9 (CSULB CECS 551)

Predicts a ranked top-25 list of SMILES for each MS/MS spectrum (CASMI 2026). <!-- TODO: one-sentence paper summary + link to paper -->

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
- Python 3.13 (tested on Kaggle), NVIDIA GPU recommended (T4 used)
- `pip install -r requirements.txt`

## Data and external assets (not in this repo)
<!-- TODO: fill each with exact source + how to download -->
- CASMI 2026 competition data (`train.parquet`, `test.parquet`): <link / Kaggle competition>
- DreaMS checkpoint `ssl_model.ckpt`: auto-downloaded from Zenodo (MD5 checked) when online
- FPNet fold checkpoints + `casmi/` package (`fpnet.py`, `chem.py`): <source>
- ICEBERG 2.1 / GLACIER runners (`ice_runner.py`, `gl_runner.py`): <source>
- PubChem 105M fingerprint index, LOTUS/NP/PubChemLite parquet files, cleared GNPS/MassBank libraries: <source>

Place everything under `kaggle/input/` (folder names don't matter; files are discovered by pattern, see `ASSET_PATTERNS` in `GlobalDefines.py`).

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
<!-- TODO: paste ablation table + leaderboard/score; copy files into results/ -->
