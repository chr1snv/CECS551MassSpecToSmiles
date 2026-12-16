# CASMI 2026 MassSpecToSmiles v9 — Architecture, Latency & CSULB CECS 551 Summary

## 1. End-to-End Multi-Modal Pipeline Architecture (Zero Pretraining)

```text
+------------------------------------------------------------------------------+
| Cell 1: GlobalDefines.py (Single Source of Truth: schemas, paths, budgets)   |
|   • Peak cols: ms2_mzs / ms2_normalized_intensities | normalized_smiles      |
|   • Exact dirs: casmi26-iceberg, casmi26-glacier, SITE_DIR = "none"          |
|   • USE_MSG_WEIGHTS=True  | Blocklist: external_reference_spectra/ & CC-*-ND  |
+------------------------------------------------------------------------------+
                                      │
                                      ▼
+------------------------------------------------------------------------------+
| Cell 2: EnvAndInputs.py -> cache/cell2_env_manifest.json                     |
|   • Zero pip boilerplate (preinstalled Kaggle stack) + shim/src sys.path     |
|   • DreaMS ssl_model.ckpt check -> Zenodo MD5 stream (4deee91dd4486c2b...)   |
+------------------------------------------------------------------------------+
                 │                                      │
                 ▼                                      ▼
+------------------------------------+  +--------------------------------------+
| Cell 3: SpectralLibraryAndRank1    |  | Cell 4: DreaMSAndFPNetRetrieval      |
|  • Streaming 2.54M train.parquet + |  |  • DreaMS (ssl_model.ckpt) + 5-fold  |
|    cleared GNPS & MassBank (±10ppm)|  |    casmi26-fold-safe-fpnet           |
|  • Rank-1 Guard (>=0.94/0.50,<=5ppm) |  |  • Bio-filtered PubChem105M Top-60 +   |
|  • lotus_structure_genus lookup    |  |    curated NP & PubChemLite union    |
+------------------------------------+  +--------------------------------------+
                 │                                      │
                 └──────────────────┬───────────────────┘
                                    ▼
+------------------------------------------------------------------------------+
| Cell 5: ConditionalBricsMutator.py -> cache/cell5_brics_candidates.parquet   |
|   • Triggered ONLY if cands < 25 OR top-1 conf < 0.62 (30 ms/mol CPU cap)    |
+------------------------------------------------------------------------------+
                                    │
                                    ▼
+------------------------------------------------------------------------------+
| Cell 6: ForwardSimulators.py -> cache/cell6_pooled_scored_candidates.parquet |
|   • Tautomer-canonical 2D InChIKey14 dedup + balanced Bio/NP shortlist       |
|   • Isolated subprocess CLIs with --site none --any-rdkit (Py3.13 + RDKit26):|
|       ice_runner.py (--budget 420s) + gl_runner.py (--budget 420s)           |
|   • Vectorized subformula peak-intensity explainability                      |
+------------------------------------------------------------------------------+
                                    │   (Cached .parquet enables <30s reruns!)
                                    ▼
+------------------------------------------------------------------------------+
| Cell 7: LightGBMReranker.py -> cell7_ranked.parquet + lgbm_v9_bundle.pkl     |
|   • Auto mode via IS_SUBMISSION_RUN = not is_internet_enabled()              |
|   • Online: 26-feat 5-fold IK14 LGBM + /kaggle/working/cecs551_*.tex         |
|   • Offline submission: auto-load **/lgbm_v9_bundle.pkl (<3s test scoring)   |
+------------------------------------------------------------------------------+
                                    │
                                    ▼
+------------------------------------------------------------------------------+
| Cell 8: SubmissionPipeline.py -> /kaggle/working/submission.csv              |
|   • Rank-1 Guard lock + Ranks 2–25 + ±15 ppm backfill + RDKit 2D verify     |
+------------------------------------------------------------------------------+
```

## 2. Per-Cell Latency Budget (~2,500 Hidden Test Spectra on Kaggle 1× T4 GPU + 4-Core CPU)

| Cell | Module | Hardware | Cached Artifact | Est. Latency |
| :--- | :--- | :--- | :--- | ---: |
| **Cell 1** | `GlobalDefines.py` | CPU | `GlobalDefines.py` | 0.02 min |
| **Cell 2** | `EnvAndInputs.py` (single-pass + `casmi/fpnet.py` auto-discovery) | CPU | `cell2_env_manifest.json` | 0.15 min |
| **Cell 3** | `SpectralLibraryAndRank1Guard.py` (streaming 2.54M) | CPU | `cell3_*.parquet` + LOTUS genus | 2.60 min |
| **Cell 4** | `DreaMSAndFPNetRetrieval.py` (Native `casmi.fpnet` Top-60 + NP union) | GPU/CPU | `cell4_*.parquet / .npy` | 6.00 min |
| **Cell 5** | `ConditionalBricsMutator.py` | CPU | `cell5_brics_candidates.parquet` | 0.50 min |
| **Cell 6** | `ForwardSimulators.py` (CLI ICEBERG 2.1 + GLACIER) | GPU (fp16) | `cell6_pooled_scored_candidates.parquet` | 14.00 min |
| **Cell 7** | `LightGBMReranker.py` (Offline <3s cached 26-feat LGBM) | CPU | `cell7_ranked / lgbm_v9_bundle.pkl` | 0.05 min |
| **Cell 8** | `SubmissionPipeline.py` | CPU | `/kaggle/working/submission.csv` | 0.65 min |
| **Total** | **Full End-to-End Private Submission** | **1× T4 + CPU** | **100% Valid Top-25 CSV** | **~24.0 min (<35 min cap)** |

## 3. CSULB CECS 551 Paper Contributions & Ablation Protocol

1. **Zero-Pretraining Multi-Modal Fusion with Subprocess Isolation (`--site none --any-rdkit`):** Invokes pretrained ICEBERG 2.1 (`ice_runner.py`) and GLACIER (`gl_runner.py`) via isolated CLI subprocesses passing `--site none --any-rdkit` on a calibrated native `casmi.fpnet` + biological/literature shortlist so Kaggle's preinstalled Python 3.13 + RDKit 2026 runs directly on CUDA without `install_site()` or RDKit version errors.
2. **Native `casmi.fpnet` + `casmi.chem` 105.87M PubChem Retrieval + Curated NP Union:** Auto-discovers `**/casmi/fpnet.py`, maps adducts via `chem.ADDUCT_LIST`, runs `fpnet.prep_peaks(mz, it, prec)`, `fpnet.collate`, and `fpnet.load_model` across all 5 folds (zero fallback), unpacks 10,226-bit PubChem fingerprints in exact big-endian order via `fpnet.unpack_gpu(packed_fp, 10226)` to compute `fpnet_bayes_score = bits @ z`, ranks strict `bio_filter` windows by `fpnet_z + 0.25 * bio_literature_prior_z` (Top-60), and unions `natural_products.parquet` & `pubchemlite_annotations.parquet`.
3. **Calibrated 26-Feature 5-Fold IK14 LightGBM LambdaRanker:** Combines GLACIER, ICEBERG 2.1, native `fpnet_bayes_score`/`fpnet_z`/`fpnet_rank_pct`/`fwd_x_fpnet`, `subformula_explained_int`, `ppm_error`, and PubChem/LOTUS priors with explicit `[Cell7][FPNet-Audit]` polarity verification and automatic online/offline `lgbm_v9_bundle.pkl` switching.
