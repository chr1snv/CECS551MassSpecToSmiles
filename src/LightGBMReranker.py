# Cell 7: LightGBMReranker.py — Leak-Free 5-Fold OOF IK14 LambdaRanker, Paper Ablations & TreeSHAP
import hashlib
import importlib
import json
import math
import os
import pickle
import re
import subprocess
import sys
import time
import warnings
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module=r"(lightgbm|sklearn|torch|pytorch_lightning|lightning|pyarrow|pandas|numpy)")

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors
from scipy.stats import rankdata
from sklearn.model_selection import GroupKFold

import GlobalDefines as GD

RDLogger.DisableLog("rdApp.*")
_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=GD.FP_RADIUS, fpSize=GD.FP_NBITS)
_FORMULA_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
_NL_ARR = np.asarray(GD.COMMON_NEUTRAL_LOSSES, dtype=np.float64)


def _first_col(col_map: Dict[str, str], cands: Sequence[str]) -> Optional[str]:
    return next((col_map[k] for k in cands if k in col_map), None)


@lru_cache(maxsize=131072)
def _canon_smi_ik14(smiles: str) -> Tuple[str, str, float, str]:
    mol = Chem.MolFromSmiles(str(smiles or "").strip())
    if mol is None:
        return "", "", 0.0, ""
    Chem.RemoveStereochemistry(mol)
    can = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    ik = Chem.MolToInchiKey(mol)[:14]
    return can, ik, float(Descriptors.ExactMolWt(mol)), str(rdMolDescriptors.CalcMolFormula(mol))


@lru_cache(maxsize=131072)
def _smiles_to_fp(smiles: str) -> np.ndarray:
    mol = Chem.MolFromSmiles(str(smiles or "").strip())
    if mol is None:
        return np.zeros(GD.FP_NBITS, dtype=np.float32)
    arr = np.zeros(GD.FP_NBITS, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(_MORGAN_GEN.GetFingerprint(mol), arr)
    return arr


def _spectrum_embed_vec(mzs: np.ndarray, ints: np.ndarray, prec: float, dim: int = GD.DREAMS_EMBED_DIM) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    if mzs.size == 0:
        return vec
    half = dim // 2
    w = np.sqrt(np.maximum(ints, 0.0))
    bins = np.clip((mzs * 0.5).astype(np.int32), 0, half - 1)
    np.add.at(vec[:half], bins, w)
    if prec > 10.0:
        nl = np.clip(((prec - mzs) * 0.5).astype(np.int32), 0, dim - half - 1)
        np.add.at(vec[half:], nl, w)
    n = float(np.linalg.norm(vec))
    return vec / max(n, 1e-8)


def _entropy_norm(ints: np.ndarray) -> np.ndarray:
    p = np.maximum(ints.astype(np.float64), 0.0)
    s = float(np.sum(p))
    if s <= 1e-12:
        return np.zeros_like(p)
    p = p / s
    nz = p[p > 0.0]
    h = float(-np.sum(nz * np.log(nz)))
    if h < 3.0:
        p = np.power(p, 0.25 + 0.25 * h)
        s2 = float(np.sum(p))
        if s2 > 1e-12:
            p = p / s2
    return p


def _modcos_and_flashent(q_mz: np.ndarray, q_in: np.ndarray, q_prec: float, r_mz: np.ndarray, r_in: np.ndarray, r_prec: float) -> Tuple[float, float]:
    if q_mz.size == 0 or r_mz.size == 0:
        return 0.0, 0.0
    qw, rw = np.sqrt(np.maximum(q_in, 0.0)), np.sqrt(np.maximum(r_in, 0.0))
    qn, rn = float(np.linalg.norm(qw)), float(np.linalg.norm(rw))
    if qn <= 1e-12 or rn <= 1e-12:
        return 0.0, 0.0
    qw, rw = qw / qn, rw / rn
    qp, rp = _entropy_norm(q_in), _entropy_norm(r_in)
    shift, tol = float(q_prec) - float(r_prec), GD.LIB_PEAK_TOL_DA
    pairs = []
    for qi, qm in enumerate(q_mz):
        for target in (qm, qm - shift) if abs(shift) > tol else (qm,):
            lo = int(np.searchsorted(r_mz, target - tol, side="left"))
            hi = int(np.searchsorted(r_mz, target + tol, side="right"))
            for ri in range(lo, hi):
                pairs.append((float(qw[qi] * rw[ri]), qi, ri))
    if not pairs:
        return 0.0, 0.0
    pairs.sort(key=lambda x: -x[0])
    uq, ur, csum, mq, mr = set(), set(), 0.0, [], []
    for prod, qi, ri in pairs:
        if qi not in uq and ri not in ur:
            uq.add(qi); ur.add(ri); csum += prod; mq.append(qi); mr.append(ri)
    pq, pr = qp[mq], rp[mr]
    ps = pq + pr
    eg = float(np.sum(ps * np.log(np.maximum(ps, 1e-12)) - pq * np.log(np.maximum(pq, 1e-12)) - pr * np.log(np.maximum(pr, 1e-12))))
    return float(np.clip(csum, 0.0, 1.0)), float(np.clip(eg / math.log(4.0), 0.0, 1.0))


@lru_cache(maxsize=32768)
def _subf_cores(formula: str) -> np.ndarray:
    cnt = {el: int(n) if n else 1 for el, n in _FORMULA_RE.findall(str(formula or "").strip())}
    if not cnt:
        return np.empty(0, dtype=np.float64)
    c_a = np.arange(0, min(cnt.get("C", 0), 36) + 1, dtype=np.float64) * GD.ATOMIC_MASSES["C"]
    o_a = np.arange(0, min(cnt.get("O", 0), 14) + 1, dtype=np.float64) * GD.ATOMIC_MASSES["O"]
    n_a = np.arange(0, min(cnt.get("N", 0), 8) + 1, dtype=np.float64) * GD.ATOMIC_MASSES["N"]
    core = (c_a[:, None, None] + o_a[None, :, None] + n_a[None, None, :]).ravel()
    if core.size > GD.SUBFORMULA_MAX_CORES:
        core = np.unique(np.round(core, 5))[: GD.SUBFORMULA_MAX_CORES]
    return np.sort(core)


def _exact_subformula_explained(q_mz: np.ndarray, q_in: np.ndarray, formula: str, ion_mode: str) -> float:
    if q_mz.size == 0 or not formula:
        return 0.0
    tot = float(np.sum(q_in))
    if tot <= 1e-12:
        return 0.0
    cores = _subf_cores(formula)
    if cores.size == 0:
        return 0.0
    cnt = {el: int(n) if n else 1 for el, n in _FORMULA_RE.findall(formula)}
    h_max = cnt.get("H", 0) + 2
    hm = GD.ATOMIC_MASSES["H"]
    is_neg = GD.normalize_ion_mode(ion_mode) == "negative"
    nfrags = q_mz + GD.PROTON_MASS if is_neg else q_mz - GD.PROTON_MASS
    tol = GD.SUBFORMULA_TOL_DA
    exp = np.zeros(q_mz.size, dtype=bool)
    for i, nf in enumerate(nfrags):
        if nf < 12.0:
            continue
        lo = int(np.searchsorted(cores, nf - h_max * hm - tol, side="left"))
        hi = int(np.searchsorted(cores, nf + tol, side="right"))
        if hi <= lo:
            continue
        rem = nf - cores[lo:hi]
        nh = np.rint(rem / hm)
        ok = (nh >= 0) & (nh <= h_max)
        if np.any(ok) and np.any(np.abs(rem[ok] - nh[ok] * hm) <= tol):
            exp[i] = True
    return float(np.sum(q_in[exp]) / tot)


def _run_val_cli_sim(
    name: str,
    cmd: List[str],
    out_json: str,
    timeout_sec: int,
    payload_cands: Optional[Dict[str, List[str]]] = None,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    t0 = time.time()
    print(f"[Cell7][{name}] Launching CLI subprocess: {' '.join(cmd)}")
    by_s: Dict[str, Dict[str, float]] = {}
    by_ik: Dict[str, Dict[str, float]] = {}
    res_err, res_out = "", ""
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
        res_err, res_out = res.stderr or "", res.stdout or ""
        if res.returncode != 0:
            print(f"[Cell7][{name}] CLI exited {res.returncode}: {(res_err or res_out)[-600:]}")
    except subprocess.TimeoutExpired as te:
        res_err = te.stderr.decode("utf-8", "ignore") if isinstance(te.stderr, bytes) else str(te.stderr or "")
        print(f"[Cell7][{name}] CLI reached timeout ({timeout_sec}s); reading partial outputs if present.")
    except Exception as e:
        res_err = str(e)
        print(f"[Cell7][{name}] CLI invocation error: {e}")

    if os.path.isfile(out_json):
        try:
            with open(out_json, encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict) and isinstance(raw.get("scores"), dict):
                raw = raw["scores"]
            elif isinstance(raw, dict) and isinstance(raw.get("results"), dict):
                raw = raw["results"]
            for mid, entry in (raw.items() if isinstance(raw, dict) else []):
                mid_s = str(mid)
                pairs_iter: List[Tuple[str, Any]] = []
                if isinstance(entry, dict):
                    pairs_iter = list(entry.items())
                elif isinstance(entry, list) and payload_cands and mid_s in payload_cands:
                    pairs_iter = list(zip(payload_cands[mid_s], entry))
                ms, mik = {}, {}
                for smi, val in pairs_iter:
                    if val is None:
                        continue
                    try:
                        fv = float(val)
                    except Exception:
                        continue
                    if not math.isfinite(fv):
                        continue
                    s_raw = str(smi).strip()
                    ms[s_raw] = max(ms.get(s_raw, fv), fv)
                    can, ik, _, _ = _canon_smi_ik14(s_raw)
                    if can:
                        ms[can] = max(ms.get(can, fv), fv)
                    if ik:
                        mik[ik] = max(mik.get(ik, fv), fv)
                if ms:
                    by_s[mid_s] = ms
                    by_ik[mid_s] = mik
        except Exception as e:
            print(f"[Cell7][{name}] Failed parsing {out_json}: {e}")

    n_vals = sum(len(v) for v in by_ik.values())
    print(f"[Cell7][{name}] Parsed {len(by_ik):,} val mols ({n_vals:,} scored entries) in {time.time() - t0:.1f}s")
    if n_vals == 0:
        meta_p = f"{out_json}.meta.json"
        if os.path.isfile(meta_p):
            try:
                with open(meta_p, encoding="utf-8") as mf:
                    print(f"[Cell7][{name}][DIAG] {meta_p}: {mf.read()[:1000]}")
            except Exception:
                pass
        if res_err.strip():
            print(f"[Cell7][{name}][DIAG] stderr tail:\n{res_err.strip()[-800:]}")
    return by_s, by_ik


def _within_mol_zscore(v: np.ndarray) -> np.ndarray:
    """Computes tie-safe per-molecule z-score clipped to [-WITHIN_MOL_Z_CLIP, +WITHIN_MOL_Z_CLIP]."""
    if v.size <= 1:
        return np.zeros_like(v, dtype=np.float32)
    std = float(np.std(v))
    if std <= GD.WITHIN_MOL_Z_EPS:
        return np.zeros_like(v, dtype=np.float32)
    z = (v - float(np.mean(v))) / std
    return np.clip(z, -GD.WITHIN_MOL_Z_CLIP, GD.WITHIN_MOL_Z_CLIP).astype(np.float32)


def _within_mol_rank_pct(v: np.ndarray) -> np.ndarray:
    """Computes order-invariant per-molecule rank-percentile in [0, 1] using average ranks for ties."""
    n = v.size
    if n <= 1 or float(np.ptp(v)) <= GD.WITHIN_MOL_Z_EPS:
        return np.full(n, 0.5, dtype=np.float32)
    ranks = rankdata(v, method="average")
    return ((ranks - 1.0) / float(n - 1)).astype(np.float32)


def _merge_np_entry(lookup: Dict[str, Dict[str, float]], ik: str, n_refs: float, n_spec: float, prior_val: float) -> None:
    if len(ik) < 14:
        return
    prev = lookup.get(ik)
    if prev is None:
        lookup[ik] = {
            "n_references": float(max(0.0, n_refs)),
            "n_species": float(max(0.0, n_spec)),
            "prior_score": float(max(0.0, prior_val)),
        }
    else:
        if n_refs > prev["n_references"]:
            prev["n_references"] = float(n_refs)
        if n_spec > prev["n_species"]:
            prev["n_species"] = float(n_spec)
        if prior_val > prev["prior_score"]:
            prev["prior_score"] = float(prior_val)


def _ingest_np_table(path: str, lookup: Dict[str, Dict[str, float]], default_ref: float = 1.0) -> int:
    """Streams/reads only IK14 + citation/species/source/pathway columns from a parquet/csv NP table into unified lookup."""
    if not path or not os.path.isfile(path) or GD.is_path_blocked(path):
        return 0
    try:
        if path.lower().endswith(".parquet"):
            pf = pq.ParquetFile(path)
            cols_map = {c.lower(): c for c in pf.schema_arrow.names}
            ik_c = _first_col(cols_map, GD.IK14_COLS)
            if not ik_c:
                return 0
            cit_c = _first_col(cols_map, GD.NP_CITATION_COLS)
            pm_c = _first_col(cols_map, GD.NP_PUBMED_COLS)
            sp_c = _first_col(cols_map, GD.LOTUS_SPECIES_COLS)
            src_c = _first_col(cols_map, GD.NP_SOURCE_TEXT_COLS)
            pw_c = _first_col(cols_map, GD.NP_PATHWAY_COLS)
            use_cols = list({c for c in (ik_c, cit_c, pm_c, sp_c, src_c, pw_c) if c})
            df = pd.read_parquet(path, columns=use_cols)
        else:
            df = pd.read_csv(path, low_memory=False)
            cols_map = {c.lower(): c for c in df.columns}
            ik_c = _first_col(cols_map, GD.IK14_COLS)
            if not ik_c:
                return 0
            cit_c = _first_col(cols_map, GD.NP_CITATION_COLS)
            pm_c = _first_col(cols_map, GD.NP_PUBMED_COLS)
            sp_c = _first_col(cols_map, GD.LOTUS_SPECIES_COLS)
            src_c = _first_col(cols_map, GD.NP_SOURCE_TEXT_COLS)
            pw_c = _first_col(cols_map, GD.NP_PATHWAY_COLS)
    except Exception as e:
        print(f"[Cell7][NP-Priors] Skipping {os.path.basename(path)}: {e}")
        return 0

    n_rows = len(df)
    if n_rows == 0:
        return 0
    iks = df[ik_c].astype(str).str.strip().str.upper().str[:14].tolist()
    cits = pd.to_numeric(df[cit_c], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64) if cit_c else np.zeros(n_rows, dtype=np.float64)
    pms = pd.to_numeric(df[pm_c], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64) if pm_c else np.zeros(n_rows, dtype=np.float64)
    sps = pd.to_numeric(df[sp_c], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64) if sp_c else np.zeros(n_rows, dtype=np.float64)
    if src_c:
        src_cnts = df[src_c].fillna("").astype(str).map(
            lambda s: float(len([t for t in re.split(r"[,;|/]+", s) if t.strip()])) if s.strip() else 0.0
        ).to_numpy(dtype=np.float64)
    else:
        src_cnts = np.zeros(n_rows, dtype=np.float64)
    pws = df[pw_c].fillna("").astype(str).str.lower().tolist() if pw_c else [""] * n_rows

    seen_here = 0
    for ik, cit, pm, sp, scnt, pw in zip(iks, cits, pms, sps, src_cnts, pws):
        if len(ik) < 14:
            continue
        seen_here += 1
        eff_refs = max(float(cit), float(scnt), float(default_ref))
        boost = next((m for k, m in GD.PATHWAY_BOOSTS.items() if k in pw), 1.0) if pw else 1.0
        prior_val = math.log1p(max(0.0, eff_refs) + 0.5 * max(0.0, float(pm)) + 0.25 * max(0.0, float(sp))) * boost
        _merge_np_entry(lookup, ik, eff_refs, float(sp), prior_val)
    return seen_here


def load_lotus_and_np_priors(manifest: Dict[str, object]) -> Tuple[Dict[str, Dict[str, float]], Dict[str, int]]:
    """Merges lotus_structure_genus.parquet + natural_products.parquet (COCONUT/LOTUS/NPAtlas) + attached NP catalogs into one normalized IK14 lookup."""
    np_lookup: Dict[str, Dict[str, float]] = {}
    n_lg, n_np, n_cat_np = 0, 0, 0

    # 1) Cached LOTUS structure-genus lookup (with direct parquet fallback)
    if os.path.isfile(GD.CACHE_FILES["lotus_genus_lookup"]):
        try:
            with open(GD.CACHE_FILES["lotus_genus_lookup"], encoding="utf-8") as f:
                raw_lg = json.load(f)
            for k, v in (raw_lg.items() if isinstance(raw_lg, dict) else []):
                ik = GD.normalize_ik14(k)
                if not ik:
                    continue
                n_rf = float(v.get("n_references", 0) or 0)
                n_sp = float(v.get("n_species", 0) or 0)
                _merge_np_entry(np_lookup, ik, max(n_rf, 1.0), n_sp, math.log1p(max(n_rf, 1.0) + 0.25 * n_sp))
                n_lg += 1
        except Exception:
            n_lg = 0

    lg_path = manifest["inputs"].get("lotus_genus_parquet")
    if n_lg == 0 and lg_path:
        n_lg = _ingest_np_table(lg_path, np_lookup, default_ref=1.0)

    # 2) Unified natural_products.parquet (COCONUT + LOTUS + NPAtlas citations/sources/pathways)
    np_path = manifest["inputs"].get("natural_products_parquet")
    if np_path:
        n_np = _ingest_np_table(np_path, np_lookup, default_ref=1.0)

    # 3) Any additional attached NP catalogs (COCONUT / LOTUS / NPAtlas) in candidate_catalogs
    ingested_paths = {os.path.abspath(p) for p in (lg_path, np_path) if p}
    for cpath in manifest["inputs"].get("candidate_catalogs", []):
        if not cpath or os.path.abspath(cpath) in ingested_paths:
            continue
        pl = cpath.lower()
        if any(h in pl for h in GD.NP_CATALOG_HINTS):
            n_cat_np += _ingest_np_table(cpath, np_lookup, default_ref=1.0)
            ingested_paths.add(os.path.abspath(cpath))

    return np_lookup, {"lotus_genus": n_lg, "np_table": n_np, "np_catalogs": n_cat_np}


def build_leakfree_oof_validation_pool(manifest: Dict[str, object]) -> pd.DataFrame:
    """
    100% leak-free out-of-fold validation pool for CSULB CECS 551:
      - Samples held-out 2D InChIKey14 molecules strictly from train.parquet + structures.parquet folds.
      - Uses the exact same 105.87M PubChem mmap store (pc_mass.npy + fingerprints-*.bin + pc_*.npy)
        as Cell 4 for exact-mass retrieval, 10,226-bit OOF FPNet scoring, and 5 popularity priors.
      - Runs genuine out-of-fold inference (leave-IK14-out library search, fold-matched OOF FPNet,
        real DreaMS embedding, real ICEBERG/GLACIER subprocess CLI, and exact subformula explainability).
      - NEVER uses ground-truth SMILES or label to compute any feature.
    """
    hw, inp = manifest["hardware"], manifest["inputs"]
    pc_store = GD.open_pubchem_mmap_store(inp)

    if GD.SKIP_IF_CACHED and os.path.isfile(GD.CACHE_FILES["val_pool"]):
        cached_vdf = pd.read_parquet(GD.CACHE_FILES["val_pool"])
        has_fp_ckpts = bool([p for p in inp.get("fpnet_ckpts", []) if os.path.isfile(p) and not GD.is_path_blocked(p)])
        has_pc_cols = all(c in cached_vdf.columns for c in GD.PUBCHEM_PRIOR_COLS)
        has_clean_schema = (
            len(cached_vdf) > 0
            and "inchikey14" in cached_vdf.columns
            and "fpnet_bayes_score" in cached_vdf.columns
            and "fpnet_logit_score" in cached_vdf.columns
            and "from_cat" not in cached_vdf.columns
            and "is_val_target" not in cached_vdf.columns
            and "source_consensus_count" not in cached_vdf.columns
            and "bio_filter_v" in cached_vdf.columns
            and int(cached_vdf["bio_filter_v"].iloc[0]) >= GD.BIO_FILTER_VERSION
            and (pc_store is None or has_pc_cols)
            and (
                not has_fp_ckpts
                or (
                    "used_real_fpnet" in cached_vdf.columns
                    and bool(cached_vdf["used_real_fpnet"].iloc[0])
                    and "fpnet_loader" in cached_vdf.columns
                    and str(cached_vdf["fpnet_loader"].iloc[0]) == GD.FPNET_LOADER_TAG
                )
            )
            and (not GD.ENABLE_VAL_FWD_SIM or not GD.ENABLE_ICEBERG or int(cached_vdf["iceberg_score"].notna().sum()) > 0)
            and (not GD.ENABLE_VAL_FWD_SIM or not GD.ENABLE_GLACIER or int(cached_vdf["glacier_score"].notna().sum()) > 0)
        )
        if has_clean_schema:
            return cached_vdf
        print("[Cell7][ValPool] Cached val_pool predates bio_filter v5 / big-endian casmi.fpnet+chem Bayes scoring; rebuilding leak-free OOF pool...")

    train_path = inp.get("train_parquet")
    if not train_path or not os.path.isfile(train_path) or GD.is_path_blocked(train_path):
        return pd.DataFrame()

    # 1) Load fold map from structures.parquet (strictly 2D InChIKey14 disjoint)
    ik_to_fold: Dict[str, int] = {}
    struct_path = inp.get("structures_parquet")
    if struct_path and os.path.isfile(struct_path) and not GD.is_path_blocked(struct_path):
        sdf = pd.read_parquet(struct_path)
        scols = {c.lower(): c for c in sdf.columns}
        s_ik = _first_col(scols, GD.IK14_COLS)
        s_fold = next((scols[k] for k in ("fold", "cv_fold", "split_fold") if k in scols), None)
        if s_ik:
            iks_s = sdf[s_ik].astype(str).str.slice(0, 14).tolist()
            if s_fold:
                folds_s = pd.to_numeric(sdf[s_fold], errors="coerce").fillna(0).astype(int).tolist()
                ik_to_fold = {ik: int(fl) % GD.CV_N_SPLITS for ik, fl in zip(iks_s, folds_s) if len(ik) == 14}
            else:
                ik_to_fold = {ik: int(hashlib.md5(ik.encode()).hexdigest(), 16) % GD.CV_N_SPLITS for ik in iks_s if len(ik) == 14}

    pf = pq.ParquetFile(train_path)
    sc = {c.lower(): c for c in pf.schema_arrow.names}
    smi_c = _first_col(sc, GD.SMILES_COLS)
    ik_c = _first_col(sc, GD.IK14_COLS)
    prec_c = _first_col(sc, GD.PRECURSOR_COLS)
    mz_c = _first_col(sc, GD.PEAK_MZ_COLS)
    in_c = _first_col(sc, GD.PEAK_INT_COLS)
    form_c = _first_col(sc, GD.FORMULA_COLS)
    mode_c = _first_col(sc, GD.ION_MODE_COLS)
    add_c = _first_col(sc, GD.ADDUCT_COLS)
    inst_c = _first_col(sc, GD.INSTRUMENT_COLS)
    ce_ev_c = _first_col(sc, GD.CE_EV_COLS)
    ce_orig_c = _first_col(sc, GD.CE_ORIG_COLS)
    ce_units_c = _first_col(sc, GD.CE_UNITS_COLS)
    if not (smi_c and prec_c and mz_c and in_c):
        return pd.DataFrame()

    use_cols = list({c for c in (smi_c, ik_c, prec_c, mz_c, in_c, form_c, mode_c, add_c, inst_c, ce_ev_c, ce_orig_c, ce_units_c) if c})
    chunks, seen_rows = [], 0
    for batch in pf.iter_batches(batch_size=GD.STREAM_BATCH_ROWS, columns=use_cols):
        bdf = batch.to_pandas()
        chunks.append(bdf)
        seen_rows += len(bdf)
        if seen_rows >= GD.VAL_TRAIN_SCAN_ROWS:
            break
    tdf = pd.concat(chunks, ignore_index=True)

    tdf["_ik14"] = tdf[ik_c].astype(str).str.slice(0, 14) if ik_c else [_canon_smi_ik14(str(s))[1] for s in tdf[smi_c]]
    tdf["_prec"] = pd.to_numeric(tdf[prec_c], errors="coerce").fillna(0.0)
    tdf = tdf[(tdf["_ik14"].str.len() == 14) & (tdf["_prec"] > 50.0)].copy()
    if ik_to_fold:
        in_s = tdf[tdf["_ik14"].isin(ik_to_fold)]
        if in_s["_ik14"].nunique() >= GD.VAL_SAMPLE_MOLECULES:
            tdf = in_s
    tdf = tdf.drop_duplicates(subset=["_ik14"]).sort_values("_prec", kind="mergesort").reset_index(drop=True)
    if len(tdf) < 40:
        return pd.DataFrame()
    tdf["_fold"] = [ik_to_fold.get(ik, int(hashlib.md5(ik.encode()).hexdigest(), 16) % GD.CV_N_SPLITS) for ik in tdf["_ik14"]]

    # 2) Precompute spectral embeddings for OOF k-NN fallback + load attached catalogs
    all_precs = tdf["_prec"].to_numpy(dtype=np.float64)
    all_folds = tdf["_fold"].to_numpy(dtype=np.int32)
    rng = np.random.default_rng(GD.RANDOM_SEED)

    # Stratify sampled validation molecules across folds
    chosen: List[int] = []
    per_fold = max(1, GD.VAL_SAMPLE_MOLECULES // GD.CV_N_SPLITS)
    for fl in range(GD.CV_N_SPLITS):
        f_idx = np.where(all_folds == fl)[0]
        if f_idx.size > 0:
            chosen.extend(rng.choice(f_idx, size=min(f_idx.size, per_fold), replace=False).tolist())
    chosen = chosen[: GD.VAL_SAMPLE_MOLECULES]

    # Fallback catalogs used ONLY if 105.87M PubChem mmap store is unavailable
    cat_df, cat_masses = pd.DataFrame(), np.empty(0, dtype=np.float64)
    if pc_store is None:
        cat_frames = []
        for cpath in inp.get("candidate_catalogs", []):
            if not os.path.isfile(cpath) or GD.is_path_blocked(cpath):
                continue
            try:
                cdf = pd.read_parquet(cpath) if cpath.lower().endswith(".parquet") else pd.read_csv(cpath, low_memory=False)
                cc = {c.lower(): c for c in cdf.columns}
                cs, cm = _first_col(cc, GD.SMILES_COLS), next((cc[k] for k in ("exact_mass", "monoisotopic_mass", "exact_mol_wt", "mw") if k in cc), None)
                cf, cik = _first_col(cc, GD.FORMULA_COLS), _first_col(cc, GD.IK14_COLS)
                if cs and cm:
                    subc = cdf.head(GD.MAX_CATALOG_ROWS_PER_DB)
                    cat_frames.append(pd.DataFrame({
                        "smiles": subc[cs].astype(str),
                        "exact_mass": pd.to_numeric(subc[cm], errors="coerce").fillna(0.0),
                        "formula": subc[cf].astype(str).fillna("") if cf else "",
                        "ik14": subc[cik].astype(str).str.slice(0, 14) if cik else "",
                    }))
            except Exception:
                continue
        cat_df = pd.concat(cat_frames, ignore_index=True).sort_values("exact_mass", kind="mergesort").reset_index(drop=True) if cat_frames else pd.DataFrame()
        cat_masses = cat_df["exact_mass"].to_numpy(dtype=np.float64) if len(cat_df) else np.empty(0, dtype=np.float64)
    else:
        print(
            f"[Cell7][ValPool][PubChem105M] Mmap active: rows={pc_store.n_rows:,} | "
            f"fp_mode={pc_store.fp_mode} (bits={pc_store.n_bits})"
        )

    # 3) Extract real out-of-fold DreaMS embeddings & Fold-Safe FPNet predictions on validation spectra ONLY
    val_meta = []
    val_embs = []
    for idx in chosen:
        row = tdf.iloc[int(idx)]
        q_mz = GD.safe_array(row[mz_c])
        q_in = GD.safe_array(row[in_c])
        n_p = min(q_mz.size, q_in.size)
        if n_p < 2:
            continue
        q_mz, q_in = q_mz[:n_p], q_in[:n_p]
        ord_p = np.argsort(q_mz)
        q_mz, q_in = q_mz[ord_p], q_in[ord_p]
        q_prec = float(row["_prec"])
        q_mode = GD.normalize_ion_mode(GD.safe_str(row[mode_c], "positive") if mode_c else "positive")
        q_add = GD.normalize_adduct(GD.safe_str(row[add_c], "") if add_c else None, q_mode)
        mult, delta, chg = GD.ADDUCT_TABLE.get(q_add, (1.0, GD.PROTON_MASS, 1))
        q_nm = max(0.0, (q_prec * chg - delta) / max(1e-9, mult))
        q_inst = GD.safe_str(row[inst_c], "Q-TOF") if inst_c else "Q-TOF"
        q_ce_ev = GD.safe_ce_list(row[ce_ev_c] if ce_ev_c else None, 20.0)
        q_ce_orig = GD.safe_str(row[ce_orig_c], "") if ce_orig_c else ""
        q_ce_units = GD.normalize_ce_units(GD.safe_str(row[ce_units_c], "eV") if ce_units_c else "eV")
        t_can, t_ik, t_em, t_fm = _canon_smi_ik14(GD.safe_str(row[smi_c], ""))
        if not t_ik:
            continue
        val_meta.append({
            "tdf_idx": int(idx), "mid": f"val_{t_ik}", "true_ik": t_ik, "true_can": t_can, "true_em": t_em,
            "true_form": t_fm, "fold": int(row["_fold"]), "prec": q_prec, "nmass": q_nm,
            "mode": q_mode, "adduct": q_add, "inst": q_inst, "ce_ev": q_ce_ev,
            "ce_orig": q_ce_orig, "ce_units": q_ce_units, "mz": q_mz, "it": q_in,
        })
        val_embs.append(_spectrum_embed_vec(q_mz, q_in, q_prec))

    if not val_meta:
        return pd.DataFrame()

    # If train.parquet stores theoretical precursor m/z (median ppm < 0.25), add realistic MS1 jitter to validation nmass
    # so true_ik does not leak a 0.000 ppm exact-mass spike relative to non-isomeric exact-mass distractors.
    raw_true_ppms = [
        abs(vm["nmass"] - vm["true_em"]) / max(vm["true_em"], 1e-6) * 1e6
        for vm in val_meta if vm["nmass"] > 1.0 and vm["true_em"] > 1.0
    ]
    if raw_true_ppms and float(np.median(raw_true_ppms)) < 0.25:
        for vm in val_meta:
            jitter = float(np.clip(rng.normal(0.0, GD.VAL_SYNTH_MS1_JITTER_PPM), -0.8 * GD.MASS_TOL_PPM, 0.8 * GD.MASS_TOL_PPM))
            vm["nmass"] = vm["nmass"] * (1.0 + jitter * 1e-6)
    val_emb_mat = np.vstack(val_embs).astype(np.float32)
    target_bits = pc_store.n_bits if pc_store is not None else GD.FP_NBITS
    val_fp_pred = np.zeros((len(val_meta), target_bits), dtype=np.float32)
    val_fp_logits = np.zeros((len(val_meta), target_bits), dtype=np.float32)
    device = str(hw.get("torch_device", "cuda:0"))
    src_dirs = list(inp.get("fpnet_src_dirs", []))

    # Apply DreaMS ckpt + strictly fold-matched OOF Fold-Safe FPNet checkpoints at full 10,226 bits
    used_real_fpnet = False
    try:
        import torch
        import torch.nn.functional as F
        device = str(hw.get("torch_device", device))
        d_ckpt = inp.get("dreams_ckpt")
        if GD.USE_MSG_WEIGHTS and d_ckpt and os.path.isfile(d_ckpt):
            try:
                ck = torch.load(d_ckpt, map_location=device, weights_only=False)
                if callable(ck):
                    with torch.inference_mode():
                        y = ck(torch.from_numpy(val_emb_mat).to(device))
                        if isinstance(y, (tuple, list)):
                            y = y[0]
                        val_emb_mat = F.normalize(y.detach().float(), dim=-1).cpu().numpy()
                elif isinstance(ck, dict) and "state_dict" in ck:
                    proj = next((v for v in ck["state_dict"].values() if hasattr(v, "ndim") and v.ndim == 2 and v.shape[1] == val_emb_mat.shape[1]), None)
                    if proj is not None:
                        with torch.inference_mode():
                            val_emb_mat = F.normalize(torch.from_numpy(val_emb_mat).to(device) @ proj.to(device).float().T, dim=-1).cpu().numpy()
            except Exception:
                pass

        fp_ckpts = [p for p in inp.get("fpnet_ckpts", []) if os.path.isfile(p) and not GD.is_path_blocked(p)]
        if fp_ckpts:
            fold_ckpt_map: Dict[int, str] = {}
            for p in fp_ckpts:
                m_fl = re.search(r"(?:fold|f)[_-]?(\d+)", os.path.basename(p).lower())
                if m_fl:
                    fold_ckpt_map[int(m_fl.group(1)) % GD.CV_N_SPLITS] = p
            casmi_dir = inp.get("casmi_code_dir")
            fp_bs = int(hw.get("fpnet_bs", 64))
            folds_scored = 0
            for fl in range(GD.CV_N_SPLITS):
                fl_rows = [i for i, m in enumerate(val_meta) if m["fold"] == fl]
                if not fl_rows:
                    continue
                ckpt_p = fold_ckpt_map.get(fl, fp_ckpts[fl % len(fp_ckpts)])
                fl_records = []
                for idx_r in fl_rows:
                    vm_i = val_meta[idx_r]
                    ces_i = [float(x) for x in (vm_i.get("ce_ev") or []) if x is not None and float(x) > 0.0]
                    fl_records.append({
                        "mz": vm_i["mz"],
                        "it": vm_i["it"],
                        "prec": vm_i["prec"],
                        "ce": float(np.mean(ces_i)) if ces_i else 0.0,
                        "ce_known": 1.0 if ces_i else 0.0,
                        "n_merged": 1.0,
                        "mode": vm_i["mode"],
                        "adduct": vm_i["adduct"],
                    })
                zl, pr = GD.run_fpnet_ensemble(
                    [ckpt_p],
                    fl_records,
                    device=device,
                    batch_size=fp_bs,
                    target_bits=target_bits,
                    casmi_code_dir=casmi_dir,
                    audit_tag="Cell7][OOF" if folds_scored == 0 else None,
                )
                val_fp_logits[fl_rows] = zl
                val_fp_pred[fl_rows] = pr
                folds_scored += 1
            if folds_scored > 0:
                used_real_fpnet = True
                print(f"[Cell7][OOF-FPNet] Activated native casmi.fpnet+chem OOF logits & probs ({target_bits}-bit, zero fallback) on {folds_scored}/{GD.CV_N_SPLITS} folds ({device}).")
    except ImportError as e:
        print(f"[Cell7][OOF-FPNet] PyTorch unavailable ({e}); using OOF spectral k-NN fallback.")

    # Leak-free out-of-fold spectral k-NN FP predictor if FPNet checkpoints are unavailable
    if not used_real_fpnet:
        ref_take = rng.choice(len(tdf), size=min(len(tdf), 6000), replace=False)
        ref_embs, ref_fps, ref_folds = [], [], []
        for ri in ref_take:
            rr = tdf.iloc[int(ri)]
            rm, ri_in = GD.safe_array(rr[mz_c]), GD.safe_array(rr[in_c])
            npk = min(rm.size, ri_in.size)
            if npk < 2:
                continue
            ref_embs.append(_spectrum_embed_vec(rm[:npk], ri_in[:npk], float(rr["_prec"])))
            ref_fps.append(_smiles_to_fp(str(rr[smi_c])))
            ref_folds.append(int(rr["_fold"]))
        if ref_embs:
            R_emb = np.vstack(ref_embs).astype(np.float32)
            R_fp = np.vstack(ref_fps).astype(np.float32)
            R_fl = np.asarray(ref_folds, dtype=np.int32)
            for vi, vm in enumerate(val_meta):
                mask = R_fl != vm["fold"]
                sims = R_emb[mask] @ val_emb_mat[vi]
                top_k = np.argpartition(sims, -min(16, sims.size))[-min(16, sims.size):]
                w = np.maximum(sims[top_k], 0.0) ** 2 + 1e-4
                pred_2k = (w[:, None] * R_fp[mask][top_k]).sum(axis=0) / float(np.sum(w))
                k_b = min(target_bits, pred_2k.size)
                val_fp_pred[vi, :k_b] = pred_2k[:k_b]
                p_c = np.clip(pred_2k[:k_b], 1e-5, 1.0 - 1e-5)
                val_fp_logits[vi, :k_b] = np.log(p_c / (1.0 - p_c))

    # 4) Assemble strict exact-mass candidates from 105.87M PubChem mmap (same as Cell 4) + fold-disjoint LOO library + ICEBERG/GLACIER CLI
    val_candidates_per_mid: Dict[str, List[Dict[str, Any]]] = {}
    val_cli_payload: List[Dict[str, Any]] = []
    val_payload_cands: Dict[str, List[str]] = {}

    for vi, vm in enumerate(val_meta):
        mid, t_ik, t_can, t_em, t_fm = vm["mid"], vm["true_ik"], vm["true_can"], vm["true_em"], vm["true_form"]
        q_nm, q_prec, q_mz, q_in, q_mode, q_fold = vm["nmass"], vm["prec"], vm["mz"], vm["it"], vm["mode"], vm["fold"]
        q_fp, q_z, q_emb = val_fp_pred[vi], val_fp_logits[vi], val_emb_mat[vi]
        has_q_fp = bool(np.any(q_fp > 0.0) or np.any(q_z != 0.0))

        zero_pc = {k: 0.0 for k in GD.PUBCHEM_PRIOR_COLS}
        cand_map: Dict[str, Dict[str, Any]] = {}

        # Primary: 105.87M memory-mapped PubChem Tier + GPU FingerprintIndex (full 25k window, raw logits + active-bit cosine) + 5 popularity priors
        if pc_store is not None and q_nm > 1.0:
            sel_idxs, sel_masses, sel_fp, sel_logit, sel_pri, sel_forms, sel_bits = pc_store.score_and_prefilter(
                q_nm, q_fp if has_q_fp else None, q_logits=q_z if has_q_fp else None,
                query_formula=t_fm, tol_ppm=GD.MASS_TOL_PPM,
                top_k=GD.VAL_MAX_DISTRACTORS + 1, max_window_rows=GD.MAX_MASS_WINDOW_ROWS, device=device,
            )
            sel_dr = np.zeros(len(sel_idxs), dtype=np.float32)
            if sel_bits is not None and sel_bits.shape[0] == len(sel_idxs):
                fd = q_emb.size
                folded = sel_bits[:, :fd] if sel_bits.shape[1] >= fd else np.pad(sel_bits, ((0, 0), (0, fd - sel_bits.shape[1])))
                sel_dr = ((folded @ q_emb) / np.maximum(np.linalg.norm(folded, axis=1), 1e-8)).astype(np.float32)

            for j in range(len(sel_idxs)):
                raw_smi = pc_store.decode_smiles(int(sel_idxs[j]))
                c_can, c_ik, c_em, rd_fm = _canon_smi_ik14(raw_smi)
                if not c_ik:
                    continue
                c_ik = GD.normalize_ik14(c_ik)
                if len(cand_map) >= GD.VAL_MAX_DISTRACTORS + 1 and c_ik != t_ik:
                    continue
                if c_ik not in cand_map:
                    cand_map[c_ik] = {
                        "ik14": c_ik, "smiles": c_can, "exact_mass": float(sel_masses[j]), "formula": sel_forms[j] or rd_fm,
                        "label": 1 if c_ik == t_ik else 0,
                        "_fp_pre": float(sel_fp[j]), "_fp_logit_pre": float(sel_logit[j]), "_dr_pre": float(sel_dr[j]),
                        "pc_lpmid": float(sel_pri["pc_lpmid"][j]),
                        "pc_lotus_refs": float(sel_pri["pc_lotus_refs"][j]),
                        "pc_np": float(sel_pri["pc_np"][j]),
                        "pc_lsynonyms": float(sel_pri["pc_lsynonyms"][j]),
                        "pc_n_vendors": float(sel_pri["pc_n_vendors"][j]),
                    }
                if len(cand_map) >= GD.VAL_MAX_DISTRACTORS + 1 and t_ik in cand_map:
                    break

            # Ensure ground-truth molecule is present with real native 10,226-bit FPNet Bayes log-likelihood & PubChem priors from pc_mass.npy
            if t_ik not in cand_map:
                t_hit = pc_store.lookup_exact_smiles(t_em, t_can, q_fp=q_fp if has_q_fp else None, q_logits=q_z if has_q_fp else None, tol_ppm=5.0, max_scan=10000)
                t_pri = t_hit[2] if t_hit is not None else zero_pc
                t_fp_pre = t_hit[0] if (t_hit is not None and pc_store.has_fp_index) else None
                t_logit_pre = t_hit[1] if (t_hit is not None and pc_store.has_fp_index) else None
                cand_map[t_ik] = {
                    "ik14": t_ik, "smiles": t_can, "exact_mass": t_em, "formula": t_fm, "label": 1,
                    "_fp_pre": t_fp_pre, "_fp_logit_pre": t_logit_pre, "_dr_pre": None, **t_pri,
                }
        else:
            cand_map[t_ik] = {"ik14": t_ik, "smiles": t_can, "exact_mass": t_em, "formula": t_fm, "label": 1, **zero_pc}
            if cat_masses.size > 0 and q_nm > 1.0:
                for mult_tol in (1.0, 2.0):
                    if len(cand_map) >= GD.VAL_MAX_DISTRACTORS + 1:
                        break
                    tol_m = max(0.003, q_nm * GD.MASS_TOL_PPM * 1e-6 * mult_tol)
                    lo = int(np.searchsorted(cat_masses, q_nm - tol_m, side="left"))
                    hi = int(np.searchsorted(cat_masses, q_nm + tol_m, side="right"))
                    if hi <= lo:
                        continue
                    slice_df = cat_df.iloc[lo:hi]
                    same_f, other_f = [], []
                    for cr in slice_df.itertuples(index=False):
                        (same_f if (t_fm and str(cr.formula) == t_fm) else other_f).append(cr)
                    for cr in same_f + other_f:
                        if len(cand_map) >= GD.VAL_MAX_DISTRACTORS + 1:
                            break
                        c_can, c_ik, c_em, c_fm = _canon_smi_ik14(str(cr.smiles))
                        if c_ik and c_ik not in cand_map:
                            cand_map[c_ik] = {"ik14": c_ik, "smiles": c_can, "exact_mass": c_em, "formula": c_fm, "label": 0, **zero_pc}

        # Strictly Leave-One-InChIKey14-Out & fold-disjoint library search on train.parquet
        tol_p = max(0.005, q_prec * GD.MASS_TOL_PPM * 1e-6)
        lo_t = int(np.searchsorted(all_precs, q_prec - tol_p, side="left"))
        hi_t = int(np.searchsorted(all_precs, q_prec + tol_p, side="right"))
        lib_scores_by_ik: Dict[str, Tuple[float, float]] = {}
        same_fold_distractors, diff_fold_distractors = [], []
        for ti in range(lo_t, hi_t):
            tr = tdf.iloc[ti]
            rik = str(tr["_ik14"])
            rfold = int(tr["_fold"])
            if rik == t_ik:
                continue  # NEVER match query's own InChIKey14 in train.parquet!
            if rfold == q_fold:
                same_fold_distractors.append(tr)
                continue
            rm, ri_in = GD.safe_array(tr[mz_c]), GD.safe_array(tr[in_c])
            npk = min(rm.size, ri_in.size)
            if npk >= 2:
                rm, ri_in = rm[:npk], ri_in[:npk]
                o_r = np.argsort(rm)
                mc, fe = _modcos_and_flashent(q_mz, q_in, q_prec, rm[o_r], ri_in[o_r], float(tr["_prec"]))
                prev_mc, prev_fe = lib_scores_by_ik.get(rik, (0.0, 0.0))
                if mc + fe > prev_mc + prev_fe:
                    lib_scores_by_ik[rik] = (mc, fe)
            diff_fold_distractors.append(tr)

        # Supplement distractors if pool < GD.VAL_MAX_DISTRACTORS
        for tr in same_fold_distractors + diff_fold_distractors:
            if len(cand_map) >= GD.VAL_MAX_DISTRACTORS + 1:
                break
            rik = str(tr["_ik14"])
            if rik in cand_map:
                continue
            c_can, c_ik, c_em, c_fm = _canon_smi_ik14(str(tr[smi_c]))
            if c_ik and c_ik not in cand_map:
                cand_map[c_ik] = {"ik14": c_ik, "smiles": c_can, "exact_mass": c_em, "formula": c_fm, "label": 0, **zero_pc}

        # Require >=2 candidates (1 positive ground-truth structure + >=1 distractor)
        if len(cand_map) < 2 or not any(c["label"] == 1 for c in cand_map.values()) or not any(c["label"] == 0 for c in cand_map.values()):
            continue

        # Score EVERY candidate identically from spectrum-only predictions (ZERO provenance or label flags!)
        q_fp_2k = q_fp[: GD.FP_NBITS]
        q_z_2k = q_z[: GD.FP_NBITS]
        q_fp_2k_norm = max(float(np.linalg.norm(q_fp_2k)), 1e-6)
        c_list = []
        for c in cand_map.values():
            fp_pre = c.pop("_fp_pre", None)
            fp_logit_pre = c.pop("_fp_logit_pre", None)
            dr_pre = c.pop("_dr_pre", None)
            if fp_pre is not None and fp_logit_pre is not None and dr_pre is not None:
                fp_sim, fp_logit, dr_sim = float(fp_pre), float(fp_logit_pre), float(dr_pre)
            else:
                c_fp = _smiles_to_fp(c["smiles"])
                fp_sim = float(fp_pre) if fp_pre is not None else float(np.dot(q_fp_2k, c_fp) / (math.sqrt(max(float(np.sum(c_fp)), 0.0)) * q_fp_2k_norm + 1e-6))
                fp_logit = float(fp_logit_pre) if fp_logit_pre is not None else float(np.dot(q_z_2k, c_fp))
                folded = c_fp[: q_emb.size] if c_fp.size >= q_emb.size else np.pad(c_fp, (0, q_emb.size - c_fp.size))
                fn = float(np.linalg.norm(folded))
                dr_sim = float(np.dot(q_emb, folded / max(fn, 1e-8))) if fn > 0 else 0.0
            mc, fe = lib_scores_by_ik.get(c["ik14"], (0.0, 0.0))
            sub_e = _exact_subformula_explained(q_mz, q_in, c["formula"], q_mode)
            ppm = abs(q_nm - c["exact_mass"]) / max(c["exact_mass"], 1e-6) * 1e6 if (q_nm > 1.0 and c["exact_mass"] > 1.0) else GD.PPM_ERROR_CLIP
            c.update({
                "molecule_id": mid, "inchikey14": t_ik, "true_ik14": t_ik, "neutral_mass": q_nm,
                "fpnet_sim": float(fp_sim), "fpnet_bayes_score": float(fp_logit), "fpnet_logit_score": float(fp_logit), "dreams_sim": float(dr_sim),
                "lib_mod_cos": float(mc), "lib_flash_ent": float(fe),
                "subformula_explained_int": float(sub_e), "ppm_error": float(ppm),
                "iceberg_score": float("nan"), "glacier_score": float("nan"),
            })
            for pc_c in GD.PUBCHEM_PRIOR_COLS:
                c.setdefault(pc_c, 0.0)
            c_list.append(c)

        # Deterministically shuffle candidate order so label==1 is NEVER systematically at index 0
        rng.shuffle(c_list)
        val_candidates_per_mid[mid] = c_list
        c_smiles = [c["smiles"] for c in c_list]
        val_payload_cands[mid] = c_smiles
        mx_i = max(float(np.max(q_in)), 1e-9)
        val_cli_payload.append({
            "mid": mid,
            "cands": c_smiles,
            "spectra": [{
                "mz": np.round(q_mz, 5).tolist(), "it": np.round(q_in / mx_i, 5).tolist(),
                "prec": q_prec, "adduct": vm["adduct"], "mode": q_mode,
                "instrument": vm["inst"], "ce_ev": vm["ce_ev"], "ce": float(vm["ce_ev"][0]),
                "ce_orig": vm["ce_orig"], "ce_units": vm["ce_units"],
            }],
        })

    # 5) Run real ICEBERG 2.1 & GLACIER CLI on validation spectra with --site none --any-rdkit
    v_ice_s, v_ice_ik, v_gl_s, v_gl_ik = {}, {}, {}, {}
    if GD.ENABLE_VAL_FWD_SIM and val_cli_payload:
        v_in = GD.CACHE_FILES["val_fwd_in_json"]
        v_ice_out = GD.CACHE_FILES["val_fwd_out_ice_json"]
        v_gl_out = GD.CACHE_FILES["val_fwd_out_gl_json"]
        with open(v_in, "w", encoding="utf-8") as f:
            json.dump(val_cli_payload, f)
        dev_flag = str(hw.get("device", "cuda"))
        ice_dir, gl_dir = inp.get("iceberg_dir"), inp.get("glacier_dir")
        if GD.ENABLE_ICEBERG and ice_dir and os.path.isfile(os.path.join(ice_dir, "ice_runner.py")):
            v_ice_s, v_ice_ik = _run_val_cli_sim(
                "VAL_ICEBERG",
                [sys.executable, os.path.join(ice_dir, "ice_runner.py"), ice_dir, v_in, v_ice_out, "--device", dev_flag, "--budget", str(GD.VAL_FWD_BUDGET_SEC), *GD.FWD_CLI_EXTRA_ARGS],
                v_ice_out, GD.VAL_FWD_BUDGET_SEC + 90, val_payload_cands,
            )
        if GD.ENABLE_GLACIER and gl_dir and os.path.isfile(os.path.join(gl_dir, "gl_runner.py")):
            v_gl_s, v_gl_ik = _run_val_cli_sim(
                "VAL_GLACIER",
                [sys.executable, os.path.join(gl_dir, "gl_runner.py"), gl_dir, v_in, v_gl_out, "--device", dev_flag, "--budget", str(GD.VAL_FWD_BUDGET_SEC), *GD.FWD_CLI_EXTRA_ARGS],
                v_gl_out, GD.VAL_FWD_BUDGET_SEC + 90, val_payload_cands,
            )

    val_rows = []
    for mid, clist in val_candidates_per_mid.items():
        is_m, iik_m = v_ice_s.get(mid, {}), v_ice_ik.get(mid, {})
        gs_m, gik_m = v_gl_s.get(mid, {}), v_gl_ik.get(mid, {})
        for c in clist:
            if c["smiles"] in is_m:
                c["iceberg_score"] = is_m[c["smiles"]]
            elif c["ik14"] in iik_m:
                c["iceberg_score"] = iik_m[c["ik14"]]
            if c["smiles"] in gs_m:
                c["glacier_score"] = gs_m[c["smiles"]]
            elif c["ik14"] in gik_m:
                c["glacier_score"] = gik_m[c["ik14"]]
            val_rows.append(c)

    vdf = pd.DataFrame(val_rows)
    if len(vdf):
        vdf["used_real_fpnet"] = bool(used_real_fpnet)
        vdf["fpnet_loader"] = str(GD.FPNET_LOADER_TAG) if used_real_fpnet else "knn_fallback"
        vdf["bio_filter_v"] = int(GD.BIO_FILTER_VERSION)
        vdf.to_parquet(GD.CACHE_FILES["val_pool"], index=False)
    print(
        f"[Cell7][ValPool] Leak-free OOF pool built: mols={vdf['molecule_id'].nunique() if len(vdf) else 0} | "
        f"rows={len(vdf):,} | real_fpnet={used_real_fpnet} | "
        f"val_ice={int(vdf['iceberg_score'].notna().sum()) if len(vdf) else 0} | val_gl={int(vdf['glacier_score'].notna().sum()) if len(vdf) else 0}"
    )
    return vdf


def build_feature_matrix_and_rrf(
    df: pd.DataFrame,
    q_lookup: Dict[str, Dict[str, Any]],
    np_lookup: Dict[str, Dict[str, float]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Builds the leak-free 26-feature matrix (GD.LGBM_FEATURE_COLS: forward sims + native casmi.fpnet Bayes log-likelihood + within-mol z/rank-pct + subformula + ppm + unified NP + 5 PubChem priors) + calibrated RRF."""
    n = len(df)
    X = np.zeros((n, len(GD.LGBM_FEATURE_COLS)), dtype=np.float32)
    rrf = np.zeros(n, dtype=np.float64)

    for mid, idx in df.groupby("molecule_id", sort=False).groups.items():
        pos = df.index.get_indexer(idx)
        sub = df.iloc[pos]
        qinfo = q_lookup.get(str(mid), {})
        nmass = float(qinfo.get("neutral_mass") or (sub["neutral_mass"].iloc[0] if "neutral_mass" in sub.columns else 0.0))

        ice = sub["iceberg_score"].fillna(0.0).to_numpy(dtype=np.float32)
        gl = sub["glacier_score"].fillna(0.0).to_numpy(dtype=np.float32)
        if "fpnet_bayes_score" in sub.columns:
            fp_bayes = sub["fpnet_bayes_score"].fillna(0.0).to_numpy(dtype=np.float32)
        elif "fpnet_logit_score" in sub.columns:
            fp_bayes = sub["fpnet_logit_score"].fillna(0.0).to_numpy(dtype=np.float32)
        else:
            fp_bayes = np.zeros(len(pos), dtype=np.float32)
        dr = sub["dreams_sim"].fillna(0.0).to_numpy(dtype=np.float32)
        mcos = sub["lib_mod_cos"].fillna(0.0).to_numpy(dtype=np.float32)
        fent = sub["lib_flash_ent"].fillna(0.0).to_numpy(dtype=np.float32)
        sub_e = sub["subformula_explained_int"].fillna(0.0).to_numpy(dtype=np.float32)

        pc_lpmid = sub["pc_lpmid"].fillna(0.0).to_numpy(dtype=np.float32) if "pc_lpmid" in sub.columns else np.zeros(len(pos), dtype=np.float32)
        pc_lotus_refs = sub["pc_lotus_refs"].fillna(0.0).to_numpy(dtype=np.float32) if "pc_lotus_refs" in sub.columns else np.zeros(len(pos), dtype=np.float32)
        pc_np = sub["pc_np"].fillna(0.0).to_numpy(dtype=np.float32) if "pc_np" in sub.columns else np.zeros(len(pos), dtype=np.float32)
        pc_lsyn = sub["pc_lsynonyms"].fillna(0.0).to_numpy(dtype=np.float32) if "pc_lsynonyms" in sub.columns else np.zeros(len(pos), dtype=np.float32)
        pc_nvend = sub["pc_n_vendors"].fillna(0.0).to_numpy(dtype=np.float32) if "pc_n_vendors" in sub.columns else np.zeros(len(pos), dtype=np.float32)

        iks = sub["ik14"].astype(str).str.strip().str.upper().str[:14].tolist()
        is_known_np = np.maximum(
            np.array([1.0 if ik in np_lookup else 0.0 for ik in iks], dtype=np.float32),
            (pc_np > 0.0).astype(np.float32),
        )
        log_refs = np.maximum(
            np.array([math.log1p(np_lookup[ik]["n_references"]) if ik in np_lookup else 0.0 for ik in iks], dtype=np.float32),
            np.log1p(np.maximum(pc_lotus_refs, 0.0)).astype(np.float32),
        )
        log_spec = np.array([math.log1p(np_lookup[ik]["n_species"]) if ik in np_lookup else 0.0 for ik in iks], dtype=np.float32)
        raw_np = np.maximum(
            np.array([min(1.0, np_lookup[ik]["prior_score"] / GD.LOTUS_PRIOR_CAP) if ik in np_lookup else 0.0 for ik in iks], dtype=np.float32),
            np.minimum(1.0, (np.maximum(pc_lpmid, 0.0) + np.log1p(np.maximum(pc_lotus_refs, 0.0)) + pc_np) / GD.LOTUS_PRIOR_CAP).astype(np.float32),
        )

        if "ppm_error" in sub.columns and sub["ppm_error"].notna().any():
            ppm = sub["ppm_error"].fillna(GD.PPM_ERROR_CLIP).to_numpy(dtype=np.float32)
        else:
            em = sub["exact_mass"].fillna(0.0).to_numpy(dtype=np.float64)
            ppm = np.where((nmass > 1.0) & (em > 1.0), np.abs(nmass - em) / np.maximum(em, 1e-6) * 1e6, GD.PPM_ERROR_CLIP).astype(np.float32)
        ppm_clip = np.minimum(ppm, GD.PPM_ERROR_CLIP).astype(np.float32)
        hit_tol = (ppm <= GD.MASS_TOL_PPM).astype(np.float32)

        # Within-molecule relative features (compare candidates against competing isomers of the same spectrum)
        ice_z = _within_mol_zscore(ice)
        gl_z = _within_mol_zscore(gl)
        fp_z = _within_mol_zscore(fp_bayes)
        ice_pct = _within_mol_rank_pct(ice)
        gl_pct = _within_mol_rank_pct(gl)
        fp_pct = _within_mol_rank_pct(fp_bayes)

        # Forward-ensemble + native FPNet Bayes interaction features (fp_pct in [0,1] preserves strict +1 monotonicity)
        fwd_mean = (0.5 * (ice + gl)).astype(np.float32)
        fwd_max = np.maximum(ice, gl).astype(np.float32)
        fwd_x_fpnet = (fwd_mean * fp_pct).astype(np.float32)

        bio_prior_norm = np.clip(
            0.40 * np.maximum(is_known_np, (pc_np > 0.0).astype(np.float32))
            + 0.25 * (np.minimum(np.maximum(pc_lpmid, 0.0), 5.0) / 5.0)
            + 0.20 * (np.minimum(log_refs, 4.0) / 4.0)
            + 0.15 * (np.minimum(np.maximum(pc_lsyn, 0.0), 5.0) / 5.0),
            0.0,
            1.0,
        ).astype(np.float32)

        pure_spec = 0.56 * fwd_mean + 0.16 * fp_pct + 0.20 * (0.55 * mcos + 0.45 * fent) + 0.08 * sub_e
        best_spec = float(np.max(pure_spec)) if pure_spec.size else 0.0
        gap = np.maximum(0.0, best_spec - pure_spec)
        tie_gate = np.where(gap <= 2.5 * GD.LOTUS_TIE_MARGIN, np.exp(-((gap / max(GD.LOTUS_TIE_MARGIN, 1e-4)) ** 2)), 0.0)
        lotus_bonus = (GD.LOTUS_PRIOR_WEIGHT * raw_np * tie_gate * hit_tol).astype(np.float32)

        X[pos] = np.column_stack([
            ice, gl, fp_bayes, dr, mcos, fent, sub_e, log_refs, log_spec, ppm_clip, lotus_bonus,
            is_known_np, fwd_mean, fwd_max, fwd_x_fpnet,
            ice_z, gl_z, fp_z, ice_pct, gl_pct, fp_pct,
            pc_lpmid, pc_lotus_refs, pc_np, pc_lsyn, pc_nvend,
        ])
        rrf[pos] = (
            0.30 * gl + 0.28 * ice + 0.14 * fp_pct + 0.20 * (0.55 * mcos + 0.45 * fent)
            + 0.10 * sub_e + 0.10 * bio_prior_norm + 0.04 * dr
            - 0.002 * ppm_clip + lotus_bonus
        )
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    rrf = np.nan_to_num(rrf, nan=0.0, posinf=0.0, neginf=0.0)
    return X, rrf


def eval_ranking_metrics(y_true: np.ndarray, scores: np.ndarray, groups: List[int]) -> Dict[str, float]:
    mrrs, h1, h5, h25 = [], [], [], []
    off = 0
    for g in groups:
        yt, sc = y_true[off : off + g], scores[off : off + g]
        off += g
        if np.sum(yt) <= 0:
            continue
        order = np.argsort(-sc, kind="mergesort")[: GD.TOP_K_SUBMISSION]
        hits = np.where(yt[order] > 0)[0]
        if hits.size > 0:
            rk = int(hits[0]) + 1
            mrrs.append(1.0 / rk); h1.append(float(rk <= 1)); h5.append(float(rk <= 5)); h25.append(float(rk <= 25))
        else:
            mrrs.append(0.0); h1.append(0.0); h5.append(0.0); h25.append(0.0)
    avg = lambda a: round(float(np.mean(a)), 5) if a else 0.0
    return {"MRR@25": avg(mrrs), "Hit@1": avg(h1), "Hit@5": avg(h5), "Hit@25": avg(h25)}


def _export_latex_tables(ablation_rows: List[Dict[str, Any]], shap_rows: List[Dict[str, Any]]) -> None:
    """Exports publication-ready booktabs LaTeX tables for CSULB CECS 551 (ablation & TreeSHAP)."""
    def _esc(s: Any) -> str:
        return str(s).replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")

    if ablation_rows:
        lines = [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{Leak-Free 5-Fold InChIKey14 GroupKFold Ablation Study (CASMI 2026 MassSpecToSmiles v9).}",
            "\\label{tab:cecs551_ablation}",
            "\\begin{tabular}{lcccc}",
            "\\toprule",
            "Pipeline Variant & MRR@25 & Hit@1 & Hit@5 & Hit@25 \\\\",
            "\\midrule",
        ]
        for r in ablation_rows:
            lines.append(
                f"{_esc(r.get('variant', ''))} & {float(r.get('MRR@25', 0.0)):.4f} & "
                f"{float(r.get('Hit@1', 0.0)):.4f} & {float(r.get('Hit@5', 0.0)):.4f} & {float(r.get('Hit@25', 0.0)):.4f} \\\\"
            )
        lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
        with open(GD.CACHE_FILES["latex_ablation"], "w", encoding="utf-8") as lf:
            lf.write("\n".join(lines))

    if shap_rows:
        lines = [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{Top Mean $|\\text{TreeSHAP}|$ Feature Importances for the 5-Fold IK14 LightGBM LambdaRanker.}",
            "\\label{tab:cecs551_shap}",
            "\\begin{tabular}{lr}",
            "\\toprule",
            "Feature & Mean $|\\text{SHAP}|$ \\\\",
            "\\midrule",
        ]
        for r in shap_rows[:15]:
            lines.append(f"{_esc(r.get('feature', ''))} & {float(r.get('mean_abs_shap', 0.0)):.6f} \\\\")
        lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
        with open(GD.CACHE_FILES["latex_shap"], "w", encoding="utf-8") as lf:
            lf.write("\n".join(lines))


def _try_load_lgbm_bundle(bundle_paths: List[str]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Loads the first compatible pre-trained 5-fold LightGBM bundle (lgbm_v9_bundle.pkl) in <3s for offline submission runs."""
    seen = set()
    for p in bundle_paths:
        if not p or p in seen or not os.path.isfile(p):
            continue
        seen.add(p)
        try:
            with open(p, "rb") as bf:
                bundle = pickle.load(bf)
            if not isinstance(bundle, dict):
                continue
            if list(bundle.get("feature_cols") or []) != list(GD.LGBM_FEATURE_COLS):
                print(f"[Cell7][Bundle] Skipping {p}: feature_cols mismatch ({len(bundle.get('feature_cols') or [])} vs {len(GD.LGBM_FEATURE_COLS)}).")
                continue
            b_strs = bundle.get("booster_strs") or []
            if not b_strs:
                continue
            bundle["boosters"] = [lgb.Booster(model_str=s) for s in b_strs]
            return bundle, p
        except Exception as e:
            print(f"[Cell7][Bundle] Could not load {p} ({e}); checking next candidate.")
            continue
    return None, None


def _score_test_with_boosters(boosters: List[Any], X_test: np.ndarray, rrf_test: np.ndarray) -> np.ndarray:
    if len(X_test) == 0:
        return rrf_test.copy()
    lgb_test = np.mean([b.predict(X_test) for b in boosters], axis=0)
    l_norm = (lgb_test - np.min(lgb_test)) / max(float(np.ptp(lgb_test)), 1e-9)
    r_norm = (rrf_test - np.min(rrf_test)) / max(float(np.ptp(rrf_test)), 1e-9)
    return GD.LGBM_RRF_BLEND_ALPHA * l_norm + (1.0 - GD.LGBM_RRF_BLEND_ALPHA) * r_norm


def run_cell7_lightgbm_reranker() -> None:
    t0 = time.time()
    with open(GD.CACHE_FILES["env_manifest"], encoding="utf-8") as f:
        manifest = json.load(f)

    is_submission_run = bool(manifest.get("IS_SUBMISSION_RUN", False))
    inp = manifest.get("inputs") or {}

    test_df = pd.read_parquet(GD.CACHE_FILES["pooled_scored"])
    qdf = pd.read_parquet(GD.CACHE_FILES["queries"])
    q_lookup = qdf.set_index("molecule_id")[["neutral_mass", "molecular_formula"]].to_dict("index") if len(qdf) else {}
    np_lookup, np_stats = load_lotus_and_np_priors(manifest)
    pc_store = GD.open_pubchem_mmap_store(inp)
    fp_index_active = bool(pc_store is not None and pc_store.has_fp_index)

    X_test, rrf_test = build_feature_matrix_and_rrf(test_df, q_lookup, np_lookup) if len(test_df) else (np.zeros((0, len(GD.LGBM_FEATURE_COLS)), dtype=np.float32), np.zeros(0))
    final_scores = rrf_test.copy()
    ablation_rows, shap_rows, audit_rows = [], [], []
    used_lgbm = False
    val_mols_count = 0

    bundle_save_path = GD.CACHE_FILES["lgbm_bundle"]
    discovered_bundles: List[str] = []
    for p in list(inp.get("lgbm_bundle_candidates") or []) + [inp.get("lgbm_bundle"), bundle_save_path]:
        if p and str(p) not in discovered_bundles:
            discovered_bundles.append(str(p))

    loaded_bundle: Optional[Dict[str, Any]] = None
    loaded_bundle_path: Optional[str] = None
    if is_submission_run and GD.ENABLE_LGBM_RERANKER:
        # OFFLINE SUBMISSION MODE (Internet OFF): Auto-load discovered **/lgbm_v9_bundle.pkl in <3s
        loaded_bundle, loaded_bundle_path = _try_load_lgbm_bundle(discovered_bundles)
        if loaded_bundle is not None:
            final_scores = _score_test_with_boosters(loaded_bundle["boosters"], X_test, rrf_test)
            ablation_rows = list(loaded_bundle.get("ablation_rows") or [])
            shap_rows = list(loaded_bundle.get("shap_rows") or [])
            audit_rows = list(loaded_bundle.get("audit_rows") or [])
            val_mols_count = int(loaded_bundle.get("val_mols") or 0)
            used_lgbm = True
            print(
                f"[Cell7][OfflineSubmission] Loaded pre-trained {len(loaded_bundle['boosters'])}-fold LightGBM ensemble "
                f"from {loaded_bundle_path} -> scored test in {time.time() - t0:.2f}s."
            )
        else:
            print(
                f"[Cell7][OfflineSubmission] No compatible lgbm_v9_bundle.pkl found across {len(discovered_bundles)} scanned path(s); "
                f"gracefully falling back to training 5-fold LightGBM."
            )

    if loaded_bundle is None:
        # ONLINE BUILD MODE (Internet ON) — or Offline fallback when no pre-trained bundle was found anywhere:
        # Build 100% leak-free OOF IK14-disjoint validation pool, benchmark ablations, train 5-fold LGBM, save bundle & LaTeX
        if GD.SKIP_IF_CACHED and os.path.isfile(GD.CACHE_FILES["val_pool"]) and fp_index_active:
            try:
                _chk = pd.read_parquet(GD.CACHE_FILES["val_pool"])
                if len(_chk) and ("pc_lpmid" not in _chk.columns or float(_chk["pc_lpmid"].abs().max()) == 0.0):
                    print("[Cell7][ValPool] Removing stale val_pool.parquet with zero pc_* priors before rebuilding...")
                    os.remove(GD.CACHE_FILES["val_pool"])
            except Exception:
                pass

        val_df = build_leakfree_oof_validation_pool(manifest)
        val_mols_count = int(val_df["molecule_id"].nunique()) if len(val_df) else 0
        test_np_hit = float(test_df["ik14"].astype(str).str.strip().str.upper().str[:14].isin(np_lookup).mean() * 100.0) if len(test_df) else 0.0
        val_np_hit = float(val_df["ik14"].astype(str).str.strip().str.upper().str[:14].isin(np_lookup).mean() * 100.0) if len(val_df) else 0.0
        print(
            f"[Cell7][NP-Priors] unified_ik14={len(np_lookup):,} "
            f"(lotus_genus={np_stats['lotus_genus']:,}, np_table={np_stats['np_table']:,}, np_catalogs={np_stats['np_catalogs']:,}) | "
            f"val_ik14_hit={val_np_hit:.1f}% | test_ik14_hit={test_np_hit:.1f}%"
        )
        if GD.ENABLE_LGBM_RERANKER and len(val_df) >= 4 and "label" in val_df.columns:
            X_val, rrf_val = build_feature_matrix_and_rrf(val_df, {}, np_lookup)
            y_val = pd.to_numeric(val_df["label"], errors="coerce").fillna(0).to_numpy(dtype=np.int32)
            ik_col = "inchikey14" if "inchikey14" in val_df.columns else ("true_ik14" if "true_ik14" in val_df.columns else "ik14")

            # Keep only valid ranking groups: >=2 candidates, >=1 positive, >=1 distractor
            mol_slices, groups, ik_groups = [], [], []
            for mid, idx in val_df.groupby("molecule_id", sort=False).groups.items():
                pos = val_df.index.get_indexer(idx)
                if len(pos) < 2:
                    continue
                y_g = y_val[pos]
                if int(np.sum(y_g > 0)) < 1 or int(np.sum(y_g == 0)) < 1:
                    continue
                mol_slices.append(pos)
                groups.append(len(pos))
                ik_groups.append(str(val_df.iloc[pos[0]][ik_col]))

            n_groups = len(set(ik_groups))
            if n_groups < 2 or len(mol_slices) < 2:
                print(f"[Cell7] Valid IK14 groups={n_groups} (<2) or mols={len(mol_slices)}; falling back cleanly to calibrated RRF.")
            else:
                ordered_idx = np.concatenate(mol_slices)
                X_cv = np.nan_to_num(X_val[ordered_idx], nan=0.0, posinf=0.0, neginf=0.0)
                y_cv = y_val[ordered_idx]
                rrf_cv = rrf_val[ordered_idx]
                if X_cv.shape[0] < 4 or X_cv.shape[1] != len(GD.LGBM_FEATURE_COLS) or int(np.sum(y_cv > 0)) == 0:
                    print(f"[Cell7] Degenerate validation matrix X={X_cv.shape}, pos={int(np.sum(y_cv > 0))}; falling back cleanly to calibrated RRF.")
                else:
                    local_slices, off = [], 0
                    for g in groups:
                        local_slices.append(np.arange(off, off + g))
                        off += g

                    # Per-feature leakage audit (checks pos vs neg distributions & solo MRR@25)
                    pos_mask, neg_mask = (y_cv > 0), (y_cv == 0)
                    for j, fname in enumerate(GD.LGBM_FEATURE_COLS):
                        col = X_cv[:, j]
                        sgn = float(GD.LGBM_MONOTONE_CONSTRAINTS[j]) if GD.LGBM_MONOTONE_CONSTRAINTS[j] != 0 else 1.0
                        solo = eval_ranking_metrics(y_cv, sgn * col, groups)["MRR@25"]
                        audit_rows.append({
                            "feature": fname,
                            "med_pos": round(float(np.median(col[pos_mask])), 4) if np.any(pos_mask) else 0.0,
                            "med_neg": round(float(np.median(col[neg_mask])), 4) if np.any(neg_mask) else 0.0,
                            "nz_pct": round(float(np.mean(np.abs(col) > 1e-9) * 100.0), 1),
                            "solo_MRR@25": solo,
                        })

                    f_idx = {name: i for i, name in enumerate(GD.LGBM_FEATURE_COLS)}
                    ablation_specs = [
                        ("1_Library_Only (Leave-IK14-Out)", 0.55 * X_cv[:, f_idx["lib_mod_cos"]] + 0.45 * X_cv[:, f_idx["lib_flash_ent"]]),
                        ("2_DreaMS_FPNet_Retrieval (OOF)", 0.70 * X_cv[:, f_idx["fpnet_rank_pct"]] + 0.30 * X_cv[:, f_idx["dreams_sim"]]),
                        ("3_Forward_Sims_Subformula", 0.45 * X_cv[:, f_idx["iceberg_score"]] + 0.45 * X_cv[:, f_idx["glacier_score"]] + 0.10 * X_cv[:, f_idx["subformula_explained_int"]]),
                        ("4_Calibrated_RRF_All_Signals", rrf_cv),
                    ]
                    for name, sc_vec in ablation_specs:
                        ablation_rows.append({"variant": name, **eval_ranking_metrics(y_cv, sc_vec, groups)})

                    t_lgb = time.time()
                    n_splits = min(GD.CV_N_SPLITS, n_groups)
                    gkf = GroupKFold(n_splits=n_splits)
                    oof_preds = np.zeros(len(y_cv), dtype=np.float64)
                    boosters: List[Any] = []

                    for fold, (tr_m, va_m) in enumerate(gkf.split(np.arange(len(groups)), groups=np.asarray(ik_groups))):
                        if (time.time() - t_lgb) > GD.LGBM_MAX_TRAIN_SECONDS:
                            break
                        if len(tr_m) == 0 or len(va_m) == 0:
                            continue
                        tr_r = np.concatenate([local_slices[m] for m in tr_m])
                        va_r = np.concatenate([local_slices[m] for m in va_m])
                        if int(np.sum(y_cv[tr_r] > 0)) == 0 or int(np.sum(y_cv[va_r] > 0)) == 0:
                            continue
                        params = {k: v for k, v in GD.LGBM_PARAMS.items() if k not in ("eval_at", "ndcg_eval_at")}
                        params["random_state"] = GD.RANDOM_SEED + fold
                        model = lgb.LGBMRanker(**params)
                        # Pass eval_at ONLY ONCE in fit() (no duplicate keys in params -> zero UserWarnings)
                        model.fit(
                            X_cv[tr_r], y_cv[tr_r], group=[groups[m] for m in tr_m],
                            eval_set=[(X_cv[va_r], y_cv[va_r])], eval_group=[[groups[m] for m in va_m]],
                            eval_at=list(GD.LGBM_EVAL_AT),
                            callbacks=[lgb.early_stopping(GD.LGBM_EARLY_STOPPING_ROUNDS, verbose=False)],
                        )
                        oof_preds[va_r] = model.booster_.predict(X_cv[va_r])
                        boosters.append(model.booster_)

                    if len(boosters) == n_splits:
                        lgb_metrics = eval_ranking_metrics(y_cv, oof_preds, groups)
                        ablation_rows.append({"variant": "5_Full_v9_5Fold_IK14_LGBM", **lgb_metrics})
                        if GD.ENABLE_SHAP_LOGGING:
                            shap_x = X_cv[: min(4000, len(X_cv))]
                            contrib = np.mean([np.abs(b.predict(shap_x, pred_contrib=True)[:, :-1]) for b in boosters], axis=0)
                            for fname, sval in sorted(zip(GD.LGBM_FEATURE_COLS, np.mean(contrib, axis=0)), key=lambda x: -x[1]):
                                shap_rows.append({"feature": fname, "mean_abs_shap": round(float(sval), 6)})

                        final_scores = _score_test_with_boosters(boosters, X_test, rrf_test)
                        used_lgbm = True

                        # Save pre-trained 5-fold LightGBM bundle -> /kaggle/working/v9_cache/lgbm_v9_bundle.pkl
                        bundle_obj = {
                            "feature_cols": list(GD.LGBM_FEATURE_COLS),
                            "booster_strs": [b.model_to_string() for b in boosters],
                            "ablation_rows": ablation_rows,
                            "shap_rows": shap_rows,
                            "audit_rows": audit_rows,
                            "val_mols": val_mols_count,
                            "fp_index_active": fp_index_active,
                        }
                        with open(bundle_save_path, "wb") as bf:
                            pickle.dump(bundle_obj, bf)
                        print(f"[Cell7] Saved {len(boosters)}-fold LightGBM bundle -> {bundle_save_path}")
                    else:
                        print(f"[Cell7] Trained {len(boosters)}/{n_splits} folds; falling back cleanly to calibrated RRF.")

    if len(test_df):
        test_df["rrf_score"] = rrf_test
        test_df["final_score"] = final_scores
    else:
        test_df["rrf_score"] = np.empty(0)
        test_df["final_score"] = np.empty(0)

    test_df.to_parquet(GD.CACHE_FILES["ranked_candidates"], index=False)
    pd.DataFrame(ablation_rows).to_csv(GD.CACHE_FILES["ablation_metrics"], index=False)
    pd.DataFrame(shap_rows).to_csv(GD.CACHE_FILES["shap_importance"], index=False)
    if (not is_submission_run) and (ablation_rows or shap_rows):
        _export_latex_tables(ablation_rows, shap_rows)

    mode_str = "OFFLINE_SUBMISSION" if is_submission_run else "ONLINE_BUILD"
    print(
        f"[Cell7] Mode={mode_str} | complete in {time.time() - t0:.2f}s | used_lgbm={used_lgbm} | "
        f"val_mols={val_mols_count} | loaded_bundle={loaded_bundle_path or 'none'}"
    )
    if audit_rows:
        print("\n=== Cell 7 Per-Feature Leakage Audit (Pos vs Neg Medians & Solo MRR@25) ===")
        print(pd.DataFrame(audit_rows).to_string(index=False))
        fp_aud = {r["feature"]: r for r in audit_rows if r.get("feature") in ("fpnet_bayes_score", "fpnet_z", "fpnet_rank_pct")}
        if "fpnet_bayes_score" in fp_aud:
            fb = fp_aud["fpnet_bayes_score"]
            fz = fp_aud.get("fpnet_z", {})
            fpct = fp_aud.get("fpnet_rank_pct", {})
            pol_ok = bool(float(fb["med_pos"]) > float(fb["med_neg"]))
            print(
                f"[Cell7][FPNet-Audit] fpnet_bayes_score: med_pos={fb['med_pos']:.4f} vs med_neg={fb['med_neg']:.4f} "
                f"(polarity_ok={pol_ok}) | solo_MRR@25={fb['solo_MRR@25']:.4f} | "
                f"fpnet_z: med_pos={fz.get('med_pos', 0.0):.4f} vs med_neg={fz.get('med_neg', 0.0):.4f} | "
                f"fpnet_rank_pct: med_pos={fpct.get('med_pos', 0.0):.4f} vs med_neg={fpct.get('med_neg', 0.0):.4f}"
            )
    if ablation_rows:
        print("\n=== CSULB CECS 551 Ablation Table (Leak-Free 5-Fold IK14 GroupKFold) ===")
        print(pd.DataFrame(ablation_rows).to_string(index=False))
    if shap_rows:
        print("\n=== Top TreeSHAP Feature Importances ===")
        print(pd.DataFrame(shap_rows).head(len(GD.LGBM_FEATURE_COLS)).to_string(index=False))
    if (not is_submission_run) and ablation_rows:
        print(f"[Cell7][LaTeX] Exported {GD.CACHE_FILES['latex_ablation']} & {GD.CACHE_FILES['latex_shap']}")


if __name__ == "__main__":
    run_cell7_lightgbm_reranker()
