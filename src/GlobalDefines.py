"""
Cell 1: GlobalDefines.py — Single Source of Truth for CASMI 2026 MassSpecToSmiles v9
ALL paths, column names, thresholds, VRAM tiers, CLI budgets, blocklists & model params
live here. Cells 2–8 import GlobalDefines as GD and never hardcode config literals.
"""
import bisect
import glob
import importlib.util
import inspect
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ==============================================================================
# 1. Pipeline Identity, Feature Flags & Strict Compliance Blocklists
# ==============================================================================
VERSION = "v9"
PAPER_TITLE = "CASMI 2026 MassSpecToSmiles v9 — CSULB CECS 551"
RANDOM_SEED = 42
PATH_MODE = os.environ.get("CASMI_PATH_MODE", "auto").strip().lower()

USE_MSG_WEIGHTS = True
SKIP_IF_CACHED = True
ENABLE_CONDITIONAL_BRICS = True
ENABLE_ICEBERG = True
ENABLE_GLACIER = True
ENABLE_RANK1_GUARD = True
ENABLE_LGBM_RERANKER = True
ENABLE_SHAP_LOGGING = True

# STRICT CASMI 2026 compliance blocklists (enforced in single-pass scanner & every loader)
BLOCKED_DIR_TOKENS: Tuple[str, ...] = (
    "external_reference_spectra",
    "external-reference-spectra",
)
BLOCKLIST_SUBSTRINGS: Tuple[str, ...] = BLOCKED_DIR_TOKENS  # backward-compatible alias
BLOCKED_LICENSE_SUBSTRINGS: Tuple[str, ...] = (
    "cc-by-nd",
    "cc-by-nc-nd",
    "cc by-nd",
    "cc by-nc-nd",
    "noderivs",
    "-nd",
)
MAX_WALK_DEPTH = 8

# ==============================================================================
# 2. Portable Path Roots, Centralized Filename Patterns & Disk Caches (Zero Hardcoded Dirs)
# ==============================================================================
def resolve_root_paths(mode: str = PATH_MODE) -> Dict[str, str]:
    m = str(mode).strip().lower()
    if m not in ("auto", "global", "relative"):
        m = "auto"
    use_global = True if m == "global" else (False if m == "relative" else os.path.isdir("/kaggle/input"))
    kaggle_root = "/kaggle" if use_global else os.path.abspath("kaggle")
    tmp_root = "/tmp" if use_global else os.path.abspath("tmp")
    input_dir = os.path.join(kaggle_root, "input")
    working_dir = os.path.join(kaggle_root, "working")
    cache_dir = os.path.join(working_dir, "v9_cache")
    os.makedirs(working_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(tmp_root, exist_ok=True)
    return {
        "mode": "global" if use_global else "relative",
        "kaggle_root": kaggle_root,
        "input_dir": input_dir,
        "working_dir": working_dir,
        "cache_dir": cache_dir,
        "tmp_root": tmp_root,
    }


PATHS = resolve_root_paths(PATH_MODE)
INPUT_DIR = PATHS["input_dir"]
WORKING_DIR = PATHS["working_dir"]
CACHE_DIR = PATHS["cache_dir"]
TMP_ROOT = PATHS["tmp_root"]
SUBMISSION_PATH = os.path.join(WORKING_DIR, "submission.csv")
SCAN_ROOTS: Tuple[str, ...] = (WORKING_DIR, INPUT_DIR)

# Centralized filename/glob patterns resolved in ONE single-pass walk in Cell 2 (zero hardcoded dataset dirs!)
ASSET_PATTERNS: Dict[str, str] = {
    "fp_index_json": "**/INDEX.json",
    "fp_index_module": "**/fingerprint_index.py",
    "casmi_fpnet": "**/casmi/fpnet.py",
    "pc_mass": "**/pc_mass.npy",
    "pc_lpmid": "**/pc_lpmid.npy",
    "dreams_ckpt": "**/ssl_model.ckpt",
    "iceberg_runner": "**/ice_runner.py",
    "glacier_runner": "**/gl_runner.py",
    "fpnet_ckpts": "**/fpnet_fold*.pt",
    "lotus_genus": "**/lotus_structure_genus.parquet",
    "np_table": "**/natural_products.parquet",
    "pubchemlite_annotations": "**/pubchemlite_annotations.parquet",
    "structures_folds": "**/structures.parquet",
    "model_inputs_json": "**/MODEL_INPUTS.json",
    "lgbm_bundle": "**/lgbm_v9_bundle.pkl",
}

INTERNET_PROBE_TIMEOUT_S = 2.0
INTERNET_PROBE_TARGETS: Tuple[Tuple[str, int], ...] = (("1.1.1.1", 443), ("8.8.8.8", 53))
INTERNET_PROBE_URL = "https://clients3.google.com/generate_204"

PUBCHEM_N_ROWS = 105_875_489
PUBCHEM_FP_INDEX_MODULE = "fingerprint_index.py"
PUBCHEM_FP_COLLECTION = "pubchem"
PUBCHEM_FP_VIEW = "public"
PUBCHEM_FP_SHARD_GLOB = "fingerprints-*.bin"
PUBCHEM_MODEL_INPUTS_JSON = "MODEL_INPUTS.json"
PUBCHEM_PRIOR_COLS: Tuple[str, ...] = ("pc_lpmid", "pc_lotus_refs", "pc_np", "pc_lsynonyms", "pc_n_vendors")
SITE_DIR = "none"  # Use Kaggle preinstalled Python 3.13 + RDKit 2026 directly (skip cp312 wheel install_site)
MS_PRED_SITE_DIR = SITE_DIR  # backward-compatible alias
FWD_CLI_EXTRA_ARGS: Tuple[str, ...] = ("--site", SITE_DIR, "--any-rdkit")

# DreaMS pretrained checkpoint (resolved via ASSET_PATTERNS["dreams_ckpt"] across WORKING_DIR & INPUT_DIR -> Zenodo fallback)
DREAMS_CKPT_FILENAME = "ssl_model.ckpt"
DREAMS_BLOCKED_FILENAMES: Tuple[str, ...] = ("embedding_model.ckpt",)
DREAMS_WORK_CKPT = os.path.join(WORKING_DIR, DREAMS_CKPT_FILENAME)
DREAMS_ZENODO_URL = "https://zenodo.org/records/10997887/files/ssl_model.ckpt?download=1"
DREAMS_EXPECTED_MD5 = "4deee91dd4486c2b6cbcde1f200b8f50"
DREAMS_DOWNLOAD_CHUNK_BYTES = 1024 * 1024
DREAMS_DOWNLOAD_TIMEOUT_SEC = 30

# Filename & keyword hints for auxiliary library/catalog discovery in Cell 2
FPNET_DATASET_HINTS: Tuple[str, ...] = ("casmi26-fold-safe-fpnet", "fpnet", "fp_net")
FPNET_SRC_HINTS: Tuple[str, ...] = ("casmi26-v3-models", "casmi26-fold-safe-fpnet", "fpnet")
CLEARED_GNPS_HINTS: Tuple[str, ...] = ("casmi26-extlib-gnps-full", "gnps")
CLEARED_MASSBANK_HINTS: Tuple[str, ...] = ("casmi-2026-spectral-library-massbankharmonized", "massbank")
NATURAL_PRODUCTS_FILENAME = "natural_products.parquet"
LOTUS_GENUS_FILENAME = "lotus_structure_genus.parquet"
STRUCTURES_FILENAME = "structures.parquet"
CANDIDATE_DB_KEYWORDS: Tuple[str, ...] = ("pubchem", "lotus", "coconut", "npatlas", "chembl")

# Standardized intermediate disk caches (.parquet / .npy / .json / .csv)
CACHE_FILES: Dict[str, str] = {
    "env_manifest": os.path.join(CACHE_DIR, "cell2_env_manifest.json"),
    "queries": os.path.join(CACHE_DIR, "cell3_queries.parquet"),
    "lib_candidates": os.path.join(CACHE_DIR, "cell3_library_candidates.parquet"),
    "rank1_guard": os.path.join(CACHE_DIR, "cell3_rank1_guard.parquet"),
    "lotus_genus_lookup": os.path.join(CACHE_DIR, "cell3_lotus_genus_lookup.json"),
    "dreams_fpnet_candidates": os.path.join(CACHE_DIR, "cell4_dreams_fpnet_candidates.parquet"),
    "query_embeddings": os.path.join(CACHE_DIR, "cell4_query_embeddings.npy"),
    "brics_candidates": os.path.join(CACHE_DIR, "cell5_brics_candidates.parquet"),
    "fwd_in_json": os.path.join(CACHE_DIR, "cell6_fwd_in.json"),
    "fwd_out_ice_json": os.path.join(CACHE_DIR, "cell6_fwd_out_ice.json"),
    "fwd_out_gl_json": os.path.join(CACHE_DIR, "cell6_fwd_out_gl.json"),
    "pooled_scored": os.path.join(CACHE_DIR, "cell6_pooled_scored_candidates.parquet"),
    "val_fwd_in_json": os.path.join(CACHE_DIR, "cell7_val_fwd_in.json"),
    "val_fwd_out_ice_json": os.path.join(CACHE_DIR, "cell7_val_fwd_out_ice.json"),
    "val_fwd_out_gl_json": os.path.join(CACHE_DIR, "cell7_val_fwd_out_gl.json"),
    "val_pool": os.path.join(CACHE_DIR, "cell7_val_pool.parquet"),
    "lgbm_bundle": os.path.join(CACHE_DIR, "lgbm_v9_bundle.pkl"),
    "ranked_candidates": os.path.join(CACHE_DIR, "cell7_ranked_candidates.parquet"),
    "ablation_metrics": os.path.join(CACHE_DIR, "cell7_ablation_metrics.csv"),
    "shap_importance": os.path.join(CACHE_DIR, "cell7_shap_importance.csv"),
    "latex_ablation": os.path.join(WORKING_DIR, "cecs551_ablation.tex"),
    "latex_shap": os.path.join(WORKING_DIR, "cecs551_shap.tex"),
}


def is_path_blocked(path: str) -> bool:
    norm = str(path or "").replace("\\", "/").lower()
    return any(tok in norm for tok in BLOCKLIST_SUBSTRINGS)


def is_license_allowed(license_str: Any) -> bool:
    if license_str is None:
        return True
    s = str(license_str).strip().lower()
    if not s or s in ("nan", "none", "null"):
        return True
    return not any(tok in s for tok in BLOCKED_LICENSE_SUBSTRINGS)


def safe_array(val: Any) -> np.ndarray:
    """Safely converts array-like peak columns (np.ndarray, list, None, NaN) to 1D float64 without truth-value ambiguity."""
    if val is None or (isinstance(val, (float, np.floating)) and np.isnan(val)):
        return np.empty(0, dtype=np.float64)
    arr = np.asarray(val, dtype=np.float64)
    if arr.ndim == 0:
        return np.empty(0, dtype=np.float64) if np.isnan(arr) else arr.reshape(1)
    return arr.ravel()


def safe_str(val: Any, default: str = "") -> str:
    """Safely converts any scalar or array-like parquet cell to a clean string without pd.isna/pd.notna array ambiguity."""
    if val is None:
        return default
    if isinstance(val, (list, tuple, np.ndarray)):
        flat = np.asarray(val, dtype=object).ravel()
        vals = [str(x).strip() for x in flat if x is not None and str(x).strip().lower() not in ("", "nan", "none", "null")]
        return vals[0] if vals else default
    if isinstance(val, (float, np.floating)) and np.isnan(val):
        return default
    s = str(val).strip()
    return default if (not s or s.lower() in ("nan", "none", "null")) else s


def safe_ce_list(val: Any, default: float = 20.0) -> list:
    """Safely extracts collision energy list[float] from scalar, list, np.ndarray, or NaN without ValueError."""
    arr = safe_array(val)
    arr = arr[np.isfinite(arr)]
    return [float(x) for x in arr.tolist()] if arr.size > 0 else [float(default)]


def normalize_ik14(val: Any) -> str:
    """Normalizes any InChIKey / InChIKey14 value to canonical uppercase 14-char connectivity key."""
    s = safe_str(val, "").upper()
    return s[:14] if len(s) >= 14 else ""


def normalize_ion_mode(mode: Any) -> str:
    """Normalizes ionization mode ('POSITIVE'/'positive'/1/'+1' -> 'positive', negative -> 'negative')."""
    s = str(mode if mode is not None else "positive").strip().lower()
    if s in ("negative", "neg", "-", "-1", "negative_mode", "n"):
        return "negative"
    return "positive"


def normalize_adduct(adduct: Any, ion_mode: Any = None) -> str:
    """Normalizes adduct strings to exact canonical form (e.g., '[M+H]+', '[M+Na]+', '[M-H]-')."""
    if adduct is not None:
        s = str(adduct).strip().replace(" ", "")
        if s and s.lower() not in ("nan", "none", "null"):
            if s in ADDUCT_TABLE:
                return s
            # Handle '[M+H]1+' -> '[M+H]+' and 'M+H' -> '[M+H]+'
            s_clean = s.replace("]1+", "]+").replace("]1-", "]-")
            if s_clean in ADDUCT_TABLE:
                return s_clean
            low = s_clean.lower()
            for key in ADDUCT_TABLE:
                kl = key.lower()
                if kl == low or kl.strip("[]") == low or kl.strip("[]+-") == low.strip("[]+-"):
                    return key
    return "[M-H]-" if normalize_ion_mode(ion_mode) == "negative" else "[M+H]+"


def normalize_ce_units(units: Any) -> str:
    """Normalizes collision energy unit labels to 'eV' or 'NCE' when recognizable."""
    s = str(units if units is not None else "").strip()
    low = s.lower()
    if not s or low in ("nan", "none", "null"):
        return "eV"
    if "nce" in low or "norm" in low or "%" in low:
        return "NCE"
    if "ev" in low or "volt" in low:
        return "eV"
    return s


# ==============================================================================
# 3. Exact Verified Competition & External Library Column Schemas
# ==============================================================================
PEAK_MZ_COLS: Tuple[str, ...] = ("ms2_mzs", "mzs", "peaks_mz", "mz", "spectrum_mz")
PEAK_INT_COLS: Tuple[str, ...] = ("ms2_normalized_intensities", "intensities", "peaks_intensity", "intensity", "spectrum_intensity")
SMILES_COLS: Tuple[str, ...] = ("normalized_smiles", "smiles", "canonical_smiles", "smiles_2d", "structure_smiles")
IK14_COLS: Tuple[str, ...] = ("inchikey14", "ik14", "inchikey", "structure_inchikey", "structure_inchikey_2d", "inchikey_2d", "inchi_key", "inchikey_14")
LOTUS_REF_COLS: Tuple[str, ...] = ("n_references", "reference_count", "n_refs", "paper_count", "n_papers", "citations")
LOTUS_SPECIES_COLS: Tuple[str, ...] = ("n_species", "species_count", "n_organisms", "organism_count", "n_taxa", "n_genera", "genus_count")
NP_CATALOG_HINTS: Tuple[str, ...] = ("lotus", "coconut", "npatlas", "natural_product")
NP_CITATION_COLS: Tuple[str, ...] = (
    "n_references", "reference_count", "n_refs", "paper_count", "n_papers",
    "citation_count", "citations", "doc_count", "source_count", "n_sources",
    "db_count", "n_databases", "n_dbs",
)
NP_PUBMED_COLS: Tuple[str, ...] = ("pubmed_count", "n_pubmed", "pmid_count")
NP_SOURCE_TEXT_COLS: Tuple[str, ...] = ("sources", "source", "databases", "database", "db", "origin", "collections")
NP_PATHWAY_COLS: Tuple[str, ...] = ("pathway", "np_pathway", "npclassifier_pathway", "superclass")
FORMULA_COLS: Tuple[str, ...] = ("molecular_formula", "formula")
MOL_ID_COLS: Tuple[str, ...] = ("molecule_id", "mol_id", "id")
PRECURSOR_COLS: Tuple[str, ...] = ("precursor_mz", "pepmass", "parent_mass")
ADDUCT_COLS: Tuple[str, ...] = ("adduct", "precursor_type")
ION_MODE_COLS: Tuple[str, ...] = ("ionization_mode", "ion_mode", "polarity")
INSTRUMENT_COLS: Tuple[str, ...] = ("instrument_type", "instrument", "mass_analyzer")
CE_EV_COLS: Tuple[str, ...] = ("collision_energy_ev", "collision_energy", "ce")
CE_ORIG_COLS: Tuple[str, ...] = ("collision_energy_orig",)
CE_UNITS_COLS: Tuple[str, ...] = ("collision_energy_orig_units",)
LICENSE_COLS: Tuple[str, ...] = ("license", "licence", "sp_license")

# ==============================================================================
# 4. Hardware & VRAM-Adaptive Batching Tiers
# ==============================================================================
VRAM_TIERS: Tuple[Dict[str, Any], ...] = (
    {"min_gb": 22.0, "name": "24GB+", "dreams_bs": 128, "fpnet_bs": 128, "iceberg_bs": 96, "glacier_bs": 96, "fp16": True},
    {"min_gb": 14.0, "name": "16GB-T4/P100", "dreams_bs": 64, "fpnet_bs": 64, "iceberg_bs": 64, "glacier_bs": 64, "fp16": True},
    {"min_gb": 10.0, "name": "12GB", "dreams_bs": 48, "fpnet_bs": 48, "iceberg_bs": 48, "glacier_bs": 48, "fp16": True},
    {"min_gb": 6.5, "name": "8GB", "dreams_bs": 32, "fpnet_bs": 32, "iceberg_bs": 24, "glacier_bs": 24, "fp16": True},
    {"min_gb": 0.1, "name": "<=6GB", "dreams_bs": 16, "fpnet_bs": 16, "iceberg_bs": 12, "glacier_bs": 12, "fp16": True},
    {"min_gb": 0.0, "name": "CPU", "dreams_bs": 16, "fpnet_bs": 16, "iceberg_bs": 16, "glacier_bs": 16, "fp16": False},
)
MAX_CPU_WORKERS = 4


def resolve_vram_profile(vram_gb: float, gpu_name: str, num_gpus: int) -> Dict[str, Any]:
    chosen = VRAM_TIERS[-1]
    for tier in VRAM_TIERS:
        if vram_gb >= tier["min_gb"]:
            chosen = tier
            break
    cpu_cnt = max(1, int(os.cpu_count() or 2))
    return {
        "device": "cuda" if vram_gb > 0.0 else "cpu",
        "torch_device": "cuda:0" if vram_gb > 0.0 else "cpu",
        "gpu_name": gpu_name,
        "num_gpus": int(num_gpus),
        "vram_gb": round(float(vram_gb), 2),
        "tier": chosen["name"],
        "dreams_bs": chosen["dreams_bs"],
        "fpnet_bs": chosen["fpnet_bs"],
        "iceberg_bs": chosen["iceberg_bs"],
        "glacier_bs": chosen["glacier_bs"],
        "use_fp16": chosen["fp16"],
        "num_workers": min(MAX_CPU_WORKERS, cpu_cnt),
        "cpu_count": cpu_cnt,
    }


# ==============================================================================
# 5. Stage Thresholds, Streaming Chunk Sizes, CLI Budgets & LightGBM Params
# ==============================================================================
# Cell 3: Streaming Exact-Mass Library Search & Rank-1 Guard
MASS_TOL_PPM = float(os.environ.get("CASMI_V9_MASS_PPM", "10"))
STREAM_BATCH_ROWS = 100000
LIB_PEAK_TOL_DA = 0.02
LIB_MAX_PEAKS = 64
LIB_TOP_K_PER_MOL = 20
LIB_MIN_SIM_KEEP = 0.15
RANK1_GUARD_COS_MIN = float(os.environ.get("CASMI_V9_R1_COS", "0.94"))
RANK1_GUARD_COSINE = RANK1_GUARD_COS_MIN  # backward-compatible alias
RANK1_GUARD_PPM_MAX = float(os.environ.get("CASMI_V9_R1_PPM", "5.0"))
RANK1_GUARD_ENTROPY = float(os.environ.get("CASMI_V9_R1_ENT", "0.5"))
RANK1_GUARD_MARGIN = float(os.environ.get("CASMI_V9_R1_MARGIN", "0.02"))
RANK1_GUARD_MIN_PEAKS = int(os.environ.get("CASMI_V9_R1_PEAKS", "6"))

# Cell 4: Strict Bio-Filtered 105.87M PubChem + NP/PubChemLite Union + Native casmi.fpnet & casmi.chem Retrieval
FPNET_N_FOLDS = 5
FPNET_NBITS = 10226
FPNET_MAX_PEAKS = 128
FPNET_N_ADDUCTS = 60
FPNET_D_MODEL = 512
FPNET_N_HEADS = 8
FPNET_N_BLOCKS = 8
FPNET_N_ELEMS = 10
FPNET_LOADER_TAG = "casmi_fpnet_native_v2"
FP_NBITS = 2048  # Morgan fallback bit-width when FingerprintIndex is absent
FP_RADIUS = 2
DREAMS_EMBED_DIM = 1024
PREFILTER_TOP_K = 250
MAX_MASS_WINDOW_ROWS = 25000  # Upper cap after strict bio_mask prefilter (~5x smaller disk reads)
PREFILTER_POP_CAP = MAX_MASS_WINDOW_ROWS  # backward-compatible alias
USE_PUBCHEM_BIO_FILTER = True  # Strictly keep biological/literature compounds (pc_np | pc_lotus_refs | pc_lpmid)
BIO_FILTER_MIN_ROWS = 30  # Fall back to vendor/synonym rows ONLY if strict bio_mask.sum() < 30
BIO_FILTER_VERSION = 5  # Cache invalidation tag for native casmi.fpnet/chem + big-endian unpack_gpu + 0.25 bio_prior DECODE_TOP_K=60
CURATED_NP_UNION_MAX_PER_MOL = 48  # Guarantee exact-mass matches from natural_products + pubchemlite reach Cell 6
SKIP_RANK1_GUARD_IN_RETRIEVAL = True  # Skip molecules already locked at Rank 1 by Cell 3 Guard
FP_READ_CHUNK_ROWS = 65536  # Sequential sorted row chunk size for FingerprintIndex.get() (eliminates random disk seeks)
GPU_UNPACK_CHUNK_SIZE = 4096
GPU_QUERY_BATCH_SIZE = 64  # Queries per batched cuBLAS GEMM over unpacked CUDA bit sub-batch
FPNET_BIO_PRIOR_WEIGHT = 0.25  # Pre-decode rank = fpnet_z + 0.25 * bio_literature_prior_z
RETRIEVAL_BIO_PRIOR_WEIGHT = FPNET_BIO_PRIOR_WEIGHT  # backward-compatible alias
POP_RANK_BLEND_WEIGHT = FPNET_BIO_PRIOR_WEIGHT  # backward-compatible alias
DECODE_TOP_K = int(os.environ.get("CASMI_V9_DECODE_TOP_K", "60"))
RETRIEVAL_TOP_K = DECODE_TOP_K  # backward-compatible alias
DREAMS_FPNET_TOP_K = DECODE_TOP_K  # backward-compatible alias
RDKIT_CANON_CHUNK_SIZE = 256
RDKIT_PARALLEL_N_JOBS = -1
MAX_CATALOG_ROWS_PER_DB = 250000

# Cell 5: Conditional CPU RDKit BRICS + NP Motif Mutator
ENABLE_BRICS_WHEN_PUBCHEM105M = False  # Skip slow BRICS when PubChem105M yields >= BRICS_PUBCHEM_MIN_HITS (~18 min saved on 2,500 spectra)
BRICS_PUBCHEM_MIN_HITS = 10
CONFIDENCE_TRIGGER = float(os.environ.get("CASMI_V9_CONF_TRIGGER", "0.62"))
BRICS_TOP_K_SEEDS = 8
BRICS_MAX_CANDS_PER_MOL = 18
BRICS_TIME_BUDGET_MS = int(os.environ.get("CASMI_V9_BRICS_MS", "30"))
BRICS_MAX_DEPTH = 2
BRICS_MAX_FRAGS = 18
BRICS_MAX_BUILD_ITER = 120
NP_SMARTS_RULES: Tuple[Tuple[str, float, str], ...] = (
    ("hydroxylation_arom", +15.994915, "[cH1:1]>>[c:1]O"),
    ("hydroxylation_aliph", +15.994915, "[CH2:1]>>[CH1:1]O"),
    ("dehydroxylation", -15.994915, "[c,C:1][OH1]>>[c,C:1]"),
    ("o_methylation", +14.015650, "[O;H1:1]>>[O:1]C"),
    ("n_methylation", +14.015650, "[N;H1,H2:1]>>[N:1]C"),
    ("o_demethylation", -14.015650, "[O:1][CH3]>>[O:1]"),
    ("n_demethylation", -14.015650, "[N:1][CH3]>>[N:1]"),
    ("o_acetylation", +42.010565, "[O;H1:1]>>[O:1]C(=O)C"),
    ("deacetylation", -42.010565, "[O,N:1]C(=O)[CH3]>>[O,N:1]"),
    ("c_prenylation", +68.062600, "[cH1:1]>>[c:1]CC=C(C)C"),
    ("o_prenylation", +68.062600, "[O;H1:1]>>[O:1]CC=C(C)C"),
    ("o_deprenylation", -68.062600, "[O:1]CC=C(C)C>>[O:1]"),
    ("o_glucosylation", +162.052823, "[O;H1:1]>>[O:1]C1OC(CO)C(O)C(O)C1O"),
    ("o_deglycosylation", -162.052823, "[O:1]C2OC(CO)C(O)C(O)C2O>>[O:1]"),
    ("dehydration", -18.010565, "[C;H1,H2:1][C:2][OH1]>>[C:1]=[C:2]"),
)

# Cell 6: Tautomer Canonicalization, Subprocess ICEBERG 2.1 / GLACIER & Subformula Physics
SKIP_RANK1_GUARD_IN_FWD_SIM = True
TAUTOMER_MAX_COUNT = 64
TAUTOMER_MAX_TRANSFORMS = 128
FWD_TOP_K = int(os.environ.get("CASMI_V9_MAX_FWD", "28"))
MAX_FORWARD_CANDS = FWD_TOP_K  # backward-compatible alias
FWD_SHORTLIST_WEIGHTS: Dict[str, float] = {
    "lib": 1.40,
    "curated": 1.15,
    "pc_np": 1.05,
    "pc_lpmid": 0.65,
    "pc_lotus_refs": 0.85,
    "pc_lsynonyms": 0.25,
    "fpnet": 0.90,
    "brics": 0.30,
    "rank": 0.55,
}
ICE_BUDGET_SEC = int(os.environ.get("CASMI_V9_ICE_BUDGET_SEC", "420"))
GL_BUDGET_SEC = int(os.environ.get("CASMI_V9_GL_BUDGET_SEC", "420"))
FWD_SUBPROCESS_GRACE_SEC = 120
SUBFORMULA_TOL_DA = 0.015
SUBFORMULA_MAX_PEAKS = 64
SUBFORMULA_MAX_CORES = 4500

# Cell 7: Automatic Online-Build / Offline-Submission 5-Fold IK14 LightGBM LambdaRanker + LaTeX
CV_N_SPLITS = 5
VAL_SAMPLE_MOLECULES = 200
VAL_MAX_DISTRACTORS = 28
VAL_TRAIN_SCAN_ROWS = 400000
VAL_SYNTH_MS1_JITTER_PPM = 2.0
ENABLE_VAL_FWD_SIM = True
VAL_FWD_BUDGET_SEC = int(os.environ.get("CASMI_V9_VAL_FWD_SEC", "180"))
LGBM_MAX_TRAIN_SECONDS = 28.0
LGBM_EVAL_AT: Tuple[int, ...] = (25,)
PPM_ERROR_CLIP = 25.0
WITHIN_MOL_Z_EPS = 1e-6
WITHIN_MOL_Z_CLIP = 4.0
LGBM_FEATURE_COLS: Tuple[str, ...] = (
    "iceberg_score",
    "glacier_score",
    "fpnet_bayes_score",
    "dreams_sim",
    "lib_mod_cos",
    "lib_flash_ent",
    "subformula_explained_int",
    "log1p_lotus_n_references",
    "log1p_lotus_n_species",
    "ppm_error",
    "lotus_gated_prior",
    "is_known_np",
    "fwd_mean",
    "fwd_max",
    "fwd_x_fpnet",
    "iceberg_z",
    "glacier_z",
    "fpnet_z",
    "iceberg_rank_pct",
    "glacier_rank_pct",
    "fpnet_rank_pct",
    "pc_lpmid",
    "pc_lotus_refs",
    "pc_np",
    "pc_lsynonyms",
    "pc_n_vendors",
)
RERANK_FEATURE_NAMES = LGBM_FEATURE_COLS  # backward-compatible alias
# Enforce physical monotonicity (+1 higher=better, -1 lower=better) so LOO lib_mod_cos/lib_flash_ent can never invert
LGBM_MONOTONE_CONSTRAINTS: Tuple[int, ...] = (
    1,   # iceberg_score
    1,   # glacier_score
    1,   # fpnet_bayes_score
    1,   # dreams_sim
    1,   # lib_mod_cos
    1,   # lib_flash_ent
    1,   # subformula_explained_int
    1,   # log1p_lotus_n_references
    1,   # log1p_lotus_n_species
    -1,  # ppm_error
    1,   # lotus_gated_prior
    1,   # is_known_np
    1,   # fwd_mean
    1,   # fwd_max
    1,   # fwd_x_fpnet
    1,   # iceberg_z
    1,   # glacier_z
    1,   # fpnet_z
    1,   # iceberg_rank_pct
    1,   # glacier_rank_pct
    1,   # fpnet_rank_pct
    1,   # pc_lpmid
    1,   # pc_lotus_refs
    1,   # pc_np
    1,   # pc_lsynonyms
    1,   # pc_n_vendors
)
LGBM_PARAMS: Dict[str, Any] = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "n_estimators": 250,
    "learning_rate": 0.03,
    "num_leaves": 7,
    "max_depth": 3,
    "min_child_samples": 25,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "monotone_constraints": list(LGBM_MONOTONE_CONSTRAINTS),
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
    "verbose": -1,
}
LGBM_EARLY_STOPPING_ROUNDS = 25
RRF_K = 22.0
LGBM_RRF_BLEND_ALPHA = 0.78
LOTUS_PRIOR_WEIGHT = float(os.environ.get("CASMI_V9_LOTUS_W", "0.18"))
LOTUS_TIE_MARGIN = 0.06
LOTUS_PRIOR_CAP = 6.5
PATHWAY_BOOSTS: Dict[str, float] = {
    "terpenoid": 1.32, "terpene": 1.32, "alkaloid": 1.30, "shikimate": 1.24,
    "phenylpropanoid": 1.24, "polyketide": 1.18, "amino acid": 1.12, "peptide": 1.12,
    "fatty acid": 1.08, "carbohydrate": 1.06,
}

# Cell 8: Submission Pipeline & Exact-Mass Backfill
TOP_K_SUBMISSION = 25
BACKFILL_TOL_PPM = float(os.environ.get("CASMI_V9_BACKFILL_PPM", "15"))
BACKFILL_WIDEN_PPMS: Tuple[float, ...] = (BACKFILL_TOL_PPM, max(50.0, BACKFILL_TOL_PPM * 3.0), 250.0)
STATIC_FALLBACK_SMILES: Tuple[str, ...] = (
    "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
    "COc1cc(C=CC(=O)O)ccc1O",
    "O=C(O)c1cc(O)c(O)c(O)c1",
    "CC(=O)Oc1ccccc1C(=O)O",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",
    "CC(C)=CCCC(C)=CCO",
    "O=C(O)c1ccccc1O",
    "COc1ccc(C=O)cc1O",
    "Oc1ccc(C=Cc2cc(O)cc(O)c2)cc1",
    "O=C(O)C1CC(O)C(O)C(O)C1",
    "CC(=O)c1ccc(O)cc1",
    "O=c1ccc2ccc(O)cc2o1",
    "COc1cc2c(cc1O)CCN(C)C2",
    "CC1=CC(=O)CC(C)(C)C1",
    "O=C(O)C=Cc1ccc(O)c(O)c1",
    "COc1ccc2cc(O)ccc2c1",
    "CC(C)c1ccc(C)cc1O",
    "O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",
    "O=C(O)CC(O)(CC(=O)O)C(=O)O",
    "OCC1OC(O)C(O)C(O)C1O",
    "NCC(=O)O",
    "CC(N)C(=O)O",
    "O=C(O)CCC(=O)O",
    "O=C(O)c1ccc(O)cc1",
)

# ==============================================================================
# 6. Shared Mass Spectrometry Chemistry Constants
# ==============================================================================
PROTON_MASS = 1.007276466812
ELECTRON_MASS = 0.000548579909
ATOMIC_MASSES: Dict[str, float] = {
    "H": 1.00782503223, "C": 12.0, "N": 14.00307400443, "O": 15.99491461957,
    "F": 18.99840316273, "Na": 22.9897692820, "P": 30.97376199842, "S": 31.9720711744,
    "Cl": 34.968852682, "K": 38.9637064864, "Br": 78.9183376, "I": 126.9044719,
    "B": 11.00930536, "Si": 27.97692653465,
}
ADDUCT_TABLE: Dict[str, Tuple[float, float, int]] = {
    "[M+H]+": (1.0, PROTON_MASS, 1),
    "[M+Na]+": (1.0, 22.98922070, 1),
    "[M+K]+": (1.0, 38.96315791, 1),
    "[M+NH4]+": (1.0, 18.03382555, 1),
    "[M+H-H2O]+": (1.0, PROTON_MASS - 18.01056468, 1),
    "[M+H-2H2O]+": (1.0, PROTON_MASS - 36.02112937, 1),
    "[M+2H]2+": (1.0, 2.0 * PROTON_MASS, 2),
    "[2M+H]+": (2.0, PROTON_MASS, 1),
    "[M]+": (1.0, -ELECTRON_MASS, 1),
    "[M-H]-": (1.0, -PROTON_MASS, 1),
    "[M+Cl]-": (1.0, 34.96940126, 1),
    "[M+HCOO]-": (1.0, 44.99820285, 1),
    "[M+CH3COO]-": (1.0, 59.01385292, 1),
    "[M-H2O-H]-": (1.0, -18.01056468 - PROTON_MASS, 1),
    "[2M-H]-": (2.0, -PROTON_MASS, 1),
    "[M-2H]2-": (1.0, -2.0 * PROTON_MASS, 2),
}
COMMON_NEUTRAL_LOSSES: Tuple[float, ...] = (
    0.0, 18.010565, 17.026549, 27.994915, 28.031300, 32.026215, 42.010565,
    43.989829, 46.005479, 56.062600, 60.021129, 68.062600, 132.042259,
    146.057909, 162.052823, 176.032088,
)


# ==============================================================================
# 7. Shared Memory-Mapped 105.87M PubChem Tier + 10,226-Bit Fingerprint Store
# ==============================================================================
def _load_fingerprint_index_cls(
    fp_index_module_path: Optional[str] = None,
    search_dirs: Tuple[Optional[str], ...] = (),
) -> Optional[Any]:
    """Dynamically imports native FingerprintIndex from resolved fingerprint_index.py (zero hardcoded dirs)."""
    candidates: List[str] = []
    if fp_index_module_path:
        candidates.append(fp_index_module_path)
    for d in search_dirs:
        if d:
            candidates.append(os.path.join(d, PUBCHEM_FP_INDEX_MODULE))
    # Last resort: the copy shipped with this repository
    candidates.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), PUBCHEM_FP_INDEX_MODULE))
    seen = set()
    for mod_path in candidates:
        if not mod_path or mod_path in seen or not os.path.isfile(mod_path) or is_path_blocked(mod_path):
            continue
        seen.add(mod_path)
        try:
            mod_dir = os.path.dirname(mod_path)
            if mod_dir not in sys.path:
                sys.path.insert(0, mod_dir)
            spec = importlib.util.spec_from_file_location("casmi26_pubchem_fingerprint_index", mod_path)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                cls = getattr(mod, "FingerprintIndex", None)
                if cls is not None:
                    return cls
        except Exception as e:
            print(f"[GlobalDefines][PubChemMmap] Could not import FingerprintIndex from {mod_path}: {e}")
    return None


def import_casmi_modules(casmi_code_dir: Optional[str] = None) -> Tuple[Any, Any]:
    """Inserts auto-discovered casmi_code_dir into sys.path and imports native (casmi.fpnet, casmi.chem) with ZERO fallback."""
    if casmi_code_dir and os.path.isdir(casmi_code_dir) and not is_path_blocked(casmi_code_dir):
        if casmi_code_dir not in sys.path:
            sys.path.insert(0, casmi_code_dir)
    from casmi import chem as _casmi_chem
    from casmi import fpnet as _casmi_fpnet
    return _casmi_fpnet, _casmi_chem


def import_casmi_fpnet(casmi_code_dir: Optional[str] = None) -> Optional[Any]:
    """Safe probe helper returning native casmi.fpnet module (or None during pre-check)."""
    try:
        fpnet_mod, _ = import_casmi_modules(casmi_code_dir)
        return fpnet_mod
    except Exception:
        return None


def unpack_bits_gpu(
    packed_uint8: np.ndarray,
    n_bits: int,
    dev: Any,
    casmi_fpnet_mod: Optional[Any] = None,
    shifts: Optional[Any] = None,
) -> Any:
    """Unpacks uint8 fingerprint bytes on GPU using native big-endian casmi.fpnet.unpack_gpu(packed_gpu, 10226) (shifts 7..0)."""
    import torch

    packed_arr = np.ascontiguousarray(packed_uint8, dtype=np.uint8)
    use_cuda = str(dev).startswith("cuda") and torch.cuda.is_available()
    packed_gpu = torch.from_numpy(packed_arr).to(device=dev, non_blocking=use_cuda)
    if casmi_fpnet_mod is not None and hasattr(casmi_fpnet_mod, "unpack_gpu"):
        bits = casmi_fpnet_mod.unpack_gpu(packed_gpu, int(n_bits))
        return bits.to(device=dev, dtype=torch.float32)[:, : int(n_bits)]
    # Big-endian bit-shift (7..0) matching casmi.fpnet.unpack_gpu verbatim
    sh = shifts if shifts is not None else torch.arange(7, -1, -1, device=dev, dtype=torch.uint8)
    return ((packed_gpu.unsqueeze(-1) >> sh) & 1).reshape(packed_arr.shape[0], -1)[:, : int(n_bits)].float()


class PubChemMmapStore:
    """Zero-copy mmap reader supporting separate pc_tier_dir (pc_mass/off/smiles), pc_priors_dir (pc_*.npy) & fp_index_dir (INDEX.json)."""

    def __init__(
        self,
        pc_tier_dir: str,
        pc_priors_dir: Optional[str] = None,
        fp_index_dir: Optional[str] = None,
        fp_index_module_path: Optional[str] = None,
        model_inputs_path: Optional[str] = None,
        casmi_code_dir: Optional[str] = None,
    ) -> None:
        self.base_dir = pc_tier_dir
        self.pc_tier_dir = pc_tier_dir
        self.pc_priors_dir = pc_priors_dir or pc_tier_dir
        self.fp_index_dir = fp_index_dir or pc_tier_dir
        self.casmi_code_dir = casmi_code_dir
        self.casmi_fpnet = import_casmi_fpnet(casmi_code_dir)

        self.mass = np.load(os.path.join(pc_tier_dir, "pc_mass.npy"), mmap_mode="r")
        self.off = np.load(os.path.join(pc_tier_dir, "pc_off.npy"), mmap_mode="r")
        self.smiles = np.load(os.path.join(pc_tier_dir, "pc_smiles.npy"), mmap_mode="r")
        self.n_rows = int(self.mass.shape[0])

        prior_dirs = [d for d in dict.fromkeys([self.pc_priors_dir, self.pc_tier_dir, self.fp_index_dir]) if d and os.path.isdir(d)]

        def _opt_load(fn: str) -> Optional[np.ndarray]:
            for d in prior_dirs:
                p = os.path.join(d, fn)
                if os.path.isfile(p):
                    return np.load(p, mmap_mode="r")
            return None

        self.lpmid = _opt_load("pc_lpmid.npy")
        self.lotus_refs = _opt_load("pc_lotus_refs.npy")
        self.np_flag = _opt_load("pc_np.npy")
        self.lsynonyms = _opt_load("pc_lsynonyms.npy")
        self.n_vendors = _opt_load("pc_n_vendors.npy")

        self.n_bits = FPNET_NBITS
        mi_cands = [model_inputs_path] + [os.path.join(d, PUBCHEM_MODEL_INPUTS_JSON) for d in prior_dirs]
        for mi_path in mi_cands:
            if mi_path and os.path.isfile(mi_path):
                try:
                    with open(mi_path, encoding="utf-8") as mf:
                        mi = json.load(mf)
                    if isinstance(mi, dict) and int(mi.get("output_bits") or 0) > 0:
                        self.n_bits = int(mi["output_bits"])
                        break
                except Exception:
                    pass

        # Native FingerprintIndex(fp_index_dir, collection="pubchem") using dynamically discovered INDEX.json parent dir
        self.fp_index: Optional[Any] = None
        fp_cls = _load_fingerprint_index_cls(
            fp_index_module_path=fp_index_module_path,
            search_dirs=(self.fp_index_dir, self.pc_priors_dir, self.pc_tier_dir),
        )
        if fp_cls is not None:
            for root_cand in dict.fromkeys([self.fp_index_dir, self.pc_tier_dir, self.pc_priors_dir]):
                if root_cand and os.path.isdir(root_cand):
                    try:
                        self.fp_index = fp_cls(root_cand, collection=PUBCHEM_FP_COLLECTION)
                        self.fp_index_dir = root_cand
                        break
                    except Exception as e:
                        print(f"[GlobalDefines][PubChemMmap] FingerprintIndex({root_cand}, collection={PUBCHEM_FP_COLLECTION}) failed: {e}")

        self.has_fp_index = self.fp_index is not None
        self.has_fp_shards = self.has_fp_index  # backward-compatible alias
        self.fp_mode = f"FingerprintIndex({PUBCHEM_FP_COLLECTION}/{PUBCHEM_FP_VIEW}@{os.path.basename(self.fp_index_dir)})" if self.has_fp_index else "priors_only"

    def search_mass_range(self, neutral_mass: float, tol_ppm: float = MASS_TOL_PPM) -> Tuple[int, int]:
        if neutral_mass <= 1.0:
            return 0, 0
        tol_da = neutral_mass * tol_ppm * 1e-6
        lo = int(np.searchsorted(self.mass, neutral_mass - tol_da, side="left"))
        hi = int(np.searchsorted(self.mass, neutral_mass + tol_da, side="right"))
        return max(0, lo), min(self.n_rows, hi)

    def decode_smiles(self, idx: int) -> str:
        s0 = int(self.off[idx])
        s1 = int(self.off[idx + 1])
        return self.smiles[s0:s1].tobytes().decode("ascii", errors="ignore")

    def decode_smiles_batch(self, idxs: np.ndarray) -> List[str]:
        """Batch-slices SMILES byte spans from mmap pc_off/pc_smiles using one vectorized offset lookup."""
        arr = np.asarray(idxs, dtype=np.int64)
        if arr.size == 0:
            return []
        starts = self.off[arr].tolist()
        ends = self.off[arr + 1].tolist()
        buf = self.smiles
        return [buf[s0:s1].tobytes().decode("ascii", errors="ignore") for s0, s1 in zip(starts, ends)]

    def get_priors(self, idxs: np.ndarray) -> Dict[str, np.ndarray]:
        n = int(len(idxs))
        zeros = np.zeros(n, dtype=np.float32)
        if n == 0:
            return {k: zeros.copy() for k in PUBCHEM_PRIOR_COLS}
        return {
            "pc_lpmid": np.nan_to_num(self.lpmid[idxs].astype(np.float32), nan=0.0) if self.lpmid is not None else zeros.copy(),
            "pc_lotus_refs": self.lotus_refs[idxs].astype(np.float32) if self.lotus_refs is not None else zeros.copy(),
            "pc_np": self.np_flag[idxs].astype(np.float32) if self.np_flag is not None else zeros.copy(),
            "pc_lsynonyms": np.nan_to_num(self.lsynonyms[idxs].astype(np.float32), nan=0.0) if self.lsynonyms is not None else zeros.copy(),
            "pc_n_vendors": self.n_vendors[idxs].astype(np.float32) if self.n_vendors is not None else zeros.copy(),
        }

    def fetch_native_fingerprints(self, rows: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """Calls native FingerprintIndex.get(rows, view='public') -> (packed_fp, formulas, status)."""
        if not self.has_fp_index or len(rows) == 0:
            return None, None, None
        packed_fp, formulas, status = self.fp_index.get(np.asarray(rows, dtype=np.int64), view=PUBCHEM_FP_VIEW)
        return packed_fp, formulas, status

    def unpack_bits(self, packed_fp: np.ndarray) -> np.ndarray:
        """Big-endian CPU bit unpacking (shifts 7..0) matching casmi.fpnet.unpack_gpu verbatim."""
        if packed_fp is None or packed_fp.shape[0] == 0:
            return np.zeros((0, self.n_bits), dtype=np.float32)
        return np.unpackbits(np.asarray(packed_fp, dtype=np.uint8), axis=1, bitorder="big")[:, : self.n_bits].astype(np.float32)

    def _fit_query_vec(self, vec: np.ndarray) -> np.ndarray:
        arr = np.asarray(vec, dtype=np.float32).ravel()
        if arr.size > self.n_bits:
            return arr[: self.n_bits]
        if arr.size < self.n_bits:
            return np.pad(arr, (0, self.n_bits - arr.size))
        return arr

    @staticmethod
    def _zscore_1d(arr: np.ndarray) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float32)
        if a.size < 2:
            return np.zeros_like(a)
        std = float(np.std(a))
        return ((a - float(np.mean(a))) / std).astype(np.float32) if std > 1e-6 else np.zeros_like(a)

    @staticmethod
    def _rank_pct_1d(arr: np.ndarray) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float64)
        n = int(a.size)
        if n <= 1 or float(np.ptp(a)) <= 1e-12:
            return np.full(n, 0.5, dtype=np.float32)
        order = np.argsort(a, kind="mergesort")
        ranks = np.empty(n, dtype=np.float32)
        ranks[order] = np.linspace(0.0, 1.0, n, dtype=np.float32)
        return ranks

    def score_packed_fps_gpu(
        self,
        packed_uint8: np.ndarray,
        z_logits: np.ndarray,
        q_probs: np.ndarray,
        chunk_size: int = GPU_UNPACK_CHUNK_SIZE,
        device: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Exact big-endian GPU unpacking (casmi.fpnet.unpack_gpu) computing Bayes log-likelihood (bits @ z) & active-bit cosine."""
        n = int(packed_uint8.shape[0])
        if n == 0:
            empty = np.empty(0, dtype=np.float32)
            return empty, empty

        z_vec = self._fit_query_vec(z_logits)
        p_vec = self._fit_query_vec(q_probs)
        logit_out = np.empty(n, dtype=np.float32)
        cos_out = np.empty(n, dtype=np.float32)

        try:
            import torch
            use_cuda = (device is None or str(device).startswith("cuda")) and torch.cuda.is_available()
            dev = torch.device(device if (device and (not str(device).startswith("cuda") or torch.cuda.is_available())) else ("cuda" if use_cuda else "cpu"))
            if not hasattr(self, "_gpu_shifts") or self._gpu_shifts_dev != str(dev):
                self._gpu_shifts = torch.arange(7, -1, -1, device=dev, dtype=torch.uint8)
                self._gpu_shifts_dev = str(dev)
            shifts = self._gpu_shifts
            z_gpu = torch.as_tensor(z_vec, dtype=torch.float32, device=dev)
            p_gpu = torch.as_tensor(p_vec, dtype=torch.float32, device=dev)
            p_norm = p_gpu.norm().clamp_min(1e-6)
            packed_arr = np.ascontiguousarray(packed_uint8, dtype=np.uint8)
            with torch.inference_mode():
                for s in range(0, n, chunk_size):
                    e = min(s + chunk_size, n)
                    bits = unpack_bits_gpu(packed_arr[s:e], self.n_bits, dev, self.casmi_fpnet, shifts=shifts)
                    logit_chunk = bits @ z_gpu
                    cos_chunk = (bits @ p_gpu) / (bits.sum(dim=1).sqrt() * p_norm + 1e-6)
                    logit_out[s:e] = logit_chunk.detach().cpu().numpy()
                    cos_out[s:e] = cos_chunk.detach().cpu().numpy()
            return logit_out, cos_out
        except Exception:
            p_norm_np = max(float(np.linalg.norm(p_vec)), 1e-6)
            for s in range(0, n, chunk_size):
                e = min(s + chunk_size, n)
                bits = self.unpack_bits(packed_uint8[s:e])
                logit_out[s:e] = bits @ z_vec
                cos_out[s:e] = (bits @ p_vec) / (np.sqrt(np.maximum(bits.sum(axis=1), 0.0)) * p_norm_np + 1e-6)
            return logit_out, cos_out

    def select_window_rows(
        self,
        neutral_mass: float,
        tol_ppm: float = MASS_TOL_PPM,
        max_window_rows: int = MAX_MASS_WINDOW_ROWS,
        use_bio_filter: bool = USE_PUBCHEM_BIO_FILTER,
        min_bio_rows: int = BIO_FILTER_MIN_ROWS,
    ) -> np.ndarray:
        """Returns sorted ascending int64 PubChem rows in +/-tol_ppm, filtering out combinatorial patent haystack via bio_mask."""
        lo, hi = self.search_mass_range(neutral_mass, tol_ppm)
        if hi <= lo:
            return np.empty(0, dtype=np.int64)
        rows = np.arange(lo, hi, dtype=np.int64)
        if use_bio_filter and rows.size > 0:
            sl = slice(lo, hi)
            # Strict biological/literature filter (excludes synthetic screening vendor/synonym rows)
            bio_mask = np.zeros(rows.size, dtype=bool)
            if self.np_flag is not None:
                bio_mask |= (self.np_flag[sl] > 0)
            if self.lotus_refs is not None:
                bio_mask |= (self.lotus_refs[sl] > 0)
            if self.lpmid is not None:
                bio_mask |= (np.nan_to_num(self.lpmid[sl], nan=0.0) > 0)
            if int(np.count_nonzero(bio_mask)) >= int(min_bio_rows):
                rows = rows[bio_mask]
            else:
                # Fallback to vendor/synonym rows ONLY if strict bio_mask.sum() < 30
                ext_mask = bio_mask.copy()
                if self.n_vendors is not None:
                    ext_mask |= (self.n_vendors[sl] > 0)
                if self.lsynonyms is not None:
                    ext_mask |= (np.nan_to_num(self.lsynonyms[sl], nan=0.0) > 0)
                if int(np.count_nonzero(ext_mask)) >= int(min_bio_rows):
                    rows = rows[ext_mask]

        cap = int(max_window_rows)
        if rows.size <= cap:
            return rows
        masses_sel = np.asarray(self.mass[rows], dtype=np.float64)
        ppm_sel = np.abs(masses_sel - neutral_mass) / max(neutral_mass, 1e-6) * 1e6
        pri = self.get_priors(rows)
        pop_sc = (
            2.2 * pri["pc_np"]
            + 1.6 * np.clip(pri["pc_lpmid"], 0.0, 20.0)
            + 1.8 * np.log1p(np.maximum(pri["pc_lotus_refs"], 0.0))
            + 1.0 * np.clip(pri["pc_lsynonyms"], 0.0, 15.0)
            + 0.4 * np.log1p(np.maximum(pri["pc_n_vendors"], 0.0))
            - 0.02 * ppm_sel.astype(np.float32)
        )
        n_pop = max(1, int(cap * 0.85))
        n_mass = max(1, cap - n_pop)
        top_pop = np.argpartition(pop_sc, -n_pop)[-n_pop:]
        top_mass = np.argpartition(ppm_sel, n_mass)[:n_mass]
        loc_sel = np.unique(np.concatenate([top_pop, top_mass]))  # sorted ascending!
        return rows[loc_sel]

    @staticmethod
    def compute_bio_prior_score(pri: Dict[str, np.ndarray], ppm_err: Optional[np.ndarray] = None) -> np.ndarray:
        """Biological/literature prior + mild mass-accuracy tie-breaker: 2.0*log1p(lotus) + 1.5*np + 1.0*lpmid + 0.3*lsyn + 0.2*log1p(nvend)."""
        sc = (
            2.0 * np.log1p(np.maximum(pri["pc_lotus_refs"], 0.0))
            + 1.5 * pri["pc_np"]
            + 1.0 * np.clip(pri["pc_lpmid"], 0.0, 20.0)
            + 0.3 * np.clip(pri["pc_lsynonyms"], 0.0, 15.0)
            + 0.2 * np.log1p(np.maximum(pri["pc_n_vendors"], 0.0))
        ).astype(np.float32)
        if ppm_err is not None:
            sc = (sc - 0.02 * np.minimum(np.asarray(ppm_err, dtype=np.float32), 25.0)).astype(np.float32)
        return sc

    def score_and_prefilter(
        self,
        neutral_mass: float,
        q_fp: Optional[np.ndarray],
        q_logits: Optional[np.ndarray] = None,
        query_formula: str = "",
        tol_ppm: float = MASS_TOL_PPM,
        top_k: int = DECODE_TOP_K,
        max_window_rows: int = MAX_MASS_WINDOW_ROWS,
        pop_cap: Optional[int] = None,
        device: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray], List[str], Optional[np.ndarray]]:
        cap = int(pop_cap if pop_cap is not None else max_window_rows)
        rows = self.select_window_rows(neutral_mass, tol_ppm=tol_ppm, max_window_rows=cap)
        if rows.size == 0:
            empty_i = np.empty(0, dtype=np.int64)
            empty_f = np.empty(0, dtype=np.float32)
            return empty_i, np.empty(0, dtype=np.float64), empty_f, empty_f, {k: empty_f for k in PUBCHEM_PRIOR_COLS}, [], None
        masses = np.asarray(self.mass[rows], dtype=np.float64)

        q_form = str(query_formula or "").strip()
        cand_rows = rows
        cand_masses = masses
        cand_f_arr: Optional[np.ndarray] = None
        packed_valid: Optional[np.ndarray] = None

        if self.has_fp_index:
            packed_fp, formulas, status = self.fetch_native_fingerprints(rows)
            if status is not None and packed_fp is not None:
                valid = np.asarray(status) == 0
                f_arr = np.asarray(formulas) if formulas is not None else None
                if q_form and f_arr is not None and f_arr.shape[0] == len(rows):
                    try:
                        q_cmp = q_form.encode("ascii") if f_arr.dtype.kind == "S" else q_form
                        exact_mask = valid & (f_arr == q_cmp)
                    except Exception:
                        exact_mask = valid & np.array([str(x or "").strip() == q_form for x in f_arr], dtype=bool)
                    if np.any(exact_mask):
                        valid = exact_mask
                if np.any(valid):
                    v_idx = np.flatnonzero(valid)
                    cand_rows = rows[v_idx]
                    cand_masses = masses[v_idx]
                    cand_f_arr = f_arr[v_idx] if (f_arr is not None and f_arr.shape[0] == len(rows)) else None
                    packed_valid = np.asarray(packed_fp[v_idx], dtype=np.uint8)

        pri = self.get_priors(cand_rows)
        cand_ppm = np.abs(cand_masses - neutral_mass) / max(neutral_mass, 1e-6) * 1e6
        prior_rank_score = self.compute_bio_prior_score(pri, cand_ppm)
        has_q = (
            packed_valid is not None
            and packed_valid.shape[0] > 0
            and ((q_logits is not None and bool(np.any(q_logits != 0.0))) or (q_fp is not None and bool(np.any(q_fp > 0.0))))
        )
        if has_q and packed_valid is not None:
            if q_fp is not None and bool(np.any(q_fp > 0.0)):
                p_vec = self._fit_query_vec(q_fp)
            else:
                z_tmp = np.clip(self._fit_query_vec(q_logits), -30.0, 30.0)
                p_vec = (1.0 / (1.0 + np.exp(-z_tmp))).astype(np.float32)

            if q_logits is not None and bool(np.any(q_logits != 0.0)):
                z_vec = self._fit_query_vec(q_logits)
            else:
                p_clip = np.clip(p_vec, 1e-6, 1.0 - 1e-6)
                z_vec = np.log(p_clip / (1.0 - p_clip)).astype(np.float32)

            fp_logits, fp_sims = self.score_packed_fps_gpu(
                packed_valid, z_vec, p_vec, chunk_size=GPU_UNPACK_CHUNK_SIZE, device=device
            )
            fpnet_logit_z = self._zscore_1d(fp_logits)
            bio_prior_z = self._zscore_1d(prior_rank_score)
            rank_key = (fpnet_logit_z + FPNET_BIO_PRIOR_WEIGHT * bio_prior_z).astype(np.float32)
        else:
            fp_sims = np.zeros(len(cand_rows), dtype=np.float32)
            fp_logits = np.zeros(len(cand_rows), dtype=np.float32)
            rank_key = prior_rank_score

        k_take = min(int(top_k), len(cand_rows))
        if len(cand_rows) > k_take:
            top_local = np.argpartition(rank_key, -k_take)[-k_take:]
            top_local = top_local[np.argsort(-rank_key[top_local], kind="mergesort")]
        else:
            top_local = np.argsort(-rank_key, kind="mergesort")

        # Unpack bits & decode formula strings ONLY for the top DECODE_TOP_K winning rows!
        sel_bits = self.unpack_bits(packed_valid[top_local]) if packed_valid is not None else None
        if cand_f_arr is not None:
            raw_f = cand_f_arr[top_local].tolist()
            sel_forms = [x.decode("ascii", errors="ignore").strip() if isinstance(x, (bytes, bytearray)) else str(x or "").strip() for x in raw_f]
        else:
            sel_forms = [""] * len(top_local)
        return (
            cand_rows[top_local],
            cand_masses[top_local],
            fp_sims[top_local],
            fp_logits[top_local],
            {k: v[top_local] for k, v in pri.items()},
            sel_forms,
            sel_bits,
        )

    def lookup_exact_smiles(
        self,
        neutral_mass: float,
        target_smiles: str,
        q_fp: Optional[np.ndarray] = None,
        q_logits: Optional[np.ndarray] = None,
        tol_ppm: float = 5.0,
        max_scan: int = 4000,
    ) -> Optional[Tuple[float, float, Dict[str, float]]]:
        """O(log N) exact-mass scan for a known SMILES to attach real PubChem priors, active-bit cosine & raw logit dot-product."""
        lo, hi = self.search_mass_range(neutral_mass, tol_ppm)
        if hi <= lo or (hi - lo) > max_scan:
            return None
        tgt = str(target_smiles or "").strip()
        if not tgt:
            return None
        found_idx = -1
        for i in range(lo, hi):
            if self.decode_smiles(i) == tgt:
                found_idx = i
                break
        if found_idx < 0:
            return None
        idx_arr = np.asarray([found_idx], dtype=np.int64)
        pri = self.get_priors(idx_arr)
        pri_scalar = {k: float(v[0]) for k, v in pri.items()}
        fp_sim, fp_logit = 0.0, 0.0
        has_q = (q_logits is not None and bool(np.any(q_logits != 0.0))) or (q_fp is not None and bool(np.any(q_fp > 0.0)))
        if has_q and self.has_fp_index:
            packed_fp, _, status = self.fetch_native_fingerprints(idx_arr)
            if status is not None and packed_fp is not None and int(status[0]) == 0:
                if q_fp is not None and bool(np.any(q_fp > 0.0)):
                    p_vec = self._fit_query_vec(q_fp)
                else:
                    z_tmp = np.clip(self._fit_query_vec(q_logits), -30.0, 30.0)
                    p_vec = (1.0 / (1.0 + np.exp(-z_tmp))).astype(np.float32)
                if q_logits is not None and bool(np.any(q_logits != 0.0)):
                    z_vec = self._fit_query_vec(q_logits)
                else:
                    p_clip = np.clip(p_vec, 1e-6, 1.0 - 1e-6)
                    z_vec = np.log(p_clip / (1.0 - p_clip)).astype(np.float32)
                bits = self.unpack_bits(packed_fp)[0]
                fp_logit = float(np.dot(bits, z_vec))
                fp_sim = float(np.dot(bits, p_vec) / (math.sqrt(max(float(np.sum(bits)), 0.0)) * max(float(np.linalg.norm(p_vec)), 1e-6) + 1e-6))
        return fp_sim, fp_logit, pri_scalar


def open_pubchem_mmap_store(inputs_or_dir: Any = None) -> Optional[PubChemMmapStore]:
    """Opens PubChemMmapStore from Cell 2's resolved manifest['inputs'] dict (zero hardcoded paths, zero repeated globs)."""
    pc_tier_dir: Optional[str] = None
    pc_priors_dir: Optional[str] = None
    fp_index_dir: Optional[str] = None
    fp_index_mod: Optional[str] = None
    model_inputs: Optional[str] = None
    casmi_code_dir: Optional[str] = None

    if isinstance(inputs_or_dir, dict):
        inp = inputs_or_dir.get("inputs", inputs_or_dir)
        pc_tier_dir = inp.get("pc_tier_dir") or inp.get("pubchem_prior_dir")
        pc_priors_dir = inp.get("pc_priors_dir") or pc_tier_dir
        fp_index_dir = inp.get("fp_index_dir") or pc_tier_dir
        fp_index_mod = inp.get("fp_index_module")
        model_inputs = inp.get("model_inputs_json")
        casmi_code_dir = inp.get("casmi_code_dir")
    elif isinstance(inputs_or_dir, str) and os.path.isdir(inputs_or_dir):
        pc_tier_dir = inputs_or_dir
        pc_priors_dir = inputs_or_dir
        fp_index_dir = inputs_or_dir

    if not pc_tier_dir or not os.path.isfile(os.path.join(pc_tier_dir, "pc_mass.npy")):
        return None
    try:
        return PubChemMmapStore(
            pc_tier_dir=pc_tier_dir,
            pc_priors_dir=pc_priors_dir,
            fp_index_dir=fp_index_dir,
            fp_index_module_path=fp_index_mod,
            model_inputs_path=model_inputs,
            casmi_code_dir=casmi_code_dir,
        )
    except Exception as e:
        print(f"[GlobalDefines][PubChemMmap] Failed opening pc_tier={pc_tier_dir}, fp_index={fp_index_dir}: {e}")
        return None


# ==============================================================================
# 8. Native casmi.fpnet + casmi.chem Ensemble Inference (Zero Fallback!)
# ==============================================================================
def _fit_fpnet_output_width(
    zl_arr: np.ndarray, pr_arr: np.ndarray, target_bits: int
) -> Tuple[np.ndarray, np.ndarray]:
    if zl_arr.shape[1] != target_bits:
        if zl_arr.shape[1] > target_bits:
            zl_arr = zl_arr[:, :target_bits]
            pr_arr = pr_arr[:, :target_bits]
        else:
            pad_w = target_bits - zl_arr.shape[1]
            zl_arr = np.pad(zl_arr, ((0, 0), (0, pad_w)))
            pr_arr = np.pad(pr_arr, ((0, 0), (0, pad_w)))
    return zl_arr.astype(np.float32), pr_arr.astype(np.float32)


def build_casmi_fpnet_items(
    records: List[Dict[str, Any]],
    fpnet_mod: Any,
    chem_mod: Any,
) -> List[Dict[str, Any]]:
    """Builds exact dicts expected by casmi.fpnet.collate using chem.ADDUCT_LIST and fpnet.prep_peaks(mz, it, prec)."""
    adduct_list = list(chem_mod.ADDUCT_LIST)
    items: List[Dict[str, Any]] = []
    for r in records:
        mz_a = safe_array(r.get("mz")).astype(np.float32)
        it_a = safe_array(r.get("it")).astype(np.float32)
        npk = min(mz_a.size, it_a.size)
        mz_a, it_a = mz_a[:npk], it_a[:npk]
        prec = float(r.get("prec", 0.0) or 0.0)
        mode_s = normalize_ion_mode(r.get("mode", "positive"))
        mode_sign = 1.0 if mode_s == "positive" else -1.0
        raw_add = str(r.get("adduct") or "").strip()
        norm_add = normalize_adduct(raw_add, mode_s)
        if raw_add in adduct_list:
            adduct_ix = adduct_list.index(raw_add)
        elif norm_add in adduct_list:
            adduct_ix = adduct_list.index(norm_add)
        else:
            adduct_ix = 0
        pm, pi = fpnet_mod.prep_peaks(mz_a, it_a, prec)
        items.append(dict(
            mz=pm,
            it=pi,
            prec=float(prec),
            adduct_ix=int(adduct_ix),
            ce=float(r.get("ce", 0.0) or 0.0),
            ce_known=float(r.get("ce_known", 0.0) or 0.0),
            n_merged=int(max(1, round(float(r.get("n_merged", 1) or 1)))),
            mode=float(mode_sign),
        ))
    return items


def run_fpnet_ensemble(
    ckpt_paths: List[str],
    records: List[Dict[str, Any]],
    device: str = "cuda",
    batch_size: int = 64,
    target_bits: int = FPNET_NBITS,
    casmi_code_dir: Optional[str] = None,
    audit_tag: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Runs native casmi.fpnet + casmi.chem ensemble (ZERO fallback): load_model + prep_peaks + collate + averaged logits z."""
    import torch

    n = len(records)
    if n == 0 or not ckpt_paths:
        z_empty = np.zeros((n, target_bits), dtype=np.float32)
        return z_empty, z_empty.copy()

    fpnet_mod, chem_mod = import_casmi_modules(casmi_code_dir)
    dev_str = "cuda" if (str(device).startswith("cuda") and torch.cuda.is_available()) else "cpu"
    models = [fpnet_mod.load_model(p, dev_str) for p in ckpt_paths]
    for m in models:
        if hasattr(m, "eval"):
            m.eval()

    items = build_casmi_fpnet_items(records, fpnet_mod, chem_mod)
    z_chunks: List[np.ndarray] = []
    p_chunks: List[np.ndarray] = []
    bs = max(1, int(batch_size))
    with torch.inference_mode():
        for s in range(0, n, bs):
            inp = fpnet_mod.collate(items[s : s + bs], dev_str)
            z = torch.stack([m(*inp)[0].float() for m in models]).mean(0)
            z_chunks.append(z.detach().cpu().numpy())
            p_chunks.append(torch.sigmoid(z).detach().cpu().numpy())

    zl_arr, pr_arr = _fit_fpnet_output_width(np.vstack(z_chunks), np.vstack(p_chunks), target_bits)
    if audit_tag:
        print(
            f"[{audit_tag}][FPNet-Audit] loader={FPNET_LOADER_TAG} (native casmi.fpnet+chem, models={len(models)}, zero_fallback) | "
            f"device={dev_str} | logit_mean={float(zl_arr.mean()):.4f} | logit_std={float(zl_arr.std()):.4f} | "
            f"prob_mean={float(pr_arr.mean()):.4f} | prob_std={float(pr_arr.std()):.4f}"
        )
    return zl_arr, pr_arr


def run_fpnet_checkpoint(
    ckpt_path: str,
    records: List[Dict[str, Any]],
    device: str = "cuda",
    batch_size: int = 64,
    target_bits: int = FPNET_NBITS,
    model_inputs_path: Optional[str] = None,
    casmi_code_dir: Optional[str] = None,
    audit_tag: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Single-checkpoint wrapper around native zero-fallback run_fpnet_ensemble (used for leak-free per-fold OOF in Cell 7)."""
    _ = model_inputs_path
    return run_fpnet_ensemble(
        [ckpt_path],
        records,
        device=device,
        batch_size=batch_size,
        target_bits=target_bits,
        casmi_code_dir=casmi_code_dir,
        audit_tag=audit_tag,
    )
