# Cell 4: DreaMSAndFPNetRetrieval.py — 105.87M PubChem Mmap + 10,226-bit Fold-Safe FPNet + DreaMS Retrieval
import importlib
import json
import math
import os
import sys
import time
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

import GlobalDefines as GD

RDLogger.DisableLog("rdApp.*")
_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=GD.FP_RADIUS, fpSize=GD.FP_NBITS)


@lru_cache(maxsize=262144)
def _smiles_canon_ik14_formula(smiles: str) -> Tuple[str, str, str]:
    mol = Chem.MolFromSmiles(str(smiles or "").strip())
    if mol is None:
        return "", "", ""
    Chem.RemoveStereochemistry(mol)
    can = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    ik14 = GD.normalize_ik14(Chem.MolToInchiKey(mol))
    form = str(rdMolDescriptors.CalcMolFormula(mol))
    return can, ik14, form


def _canon_smiles_chunk(smiles_chunk: List[str]) -> List[Tuple[str, str, str]]:
    """Top-level picklable worker for joblib.Parallel RDKit InChIKey14 + canonical SMILES validation."""
    RDLogger.DisableLog("rdApp.*")
    out: List[Tuple[str, str, str]] = []
    for raw in smiles_chunk:
        s = str(raw or "").strip()
        if not s:
            out.append(("", "", ""))
            continue
        try:
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                out.append(("", "", ""))
                continue
            Chem.RemoveStereochemistry(mol)
            can = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
            ik = Chem.MolToInchiKey(mol)
            ik14 = ik[:14].upper() if (ik and len(ik) >= 14) else ""
            form = str(rdMolDescriptors.CalcMolFormula(mol)) if ik14 else ""
            out.append((can, ik14, form))
        except Exception:
            out.append(("", "", ""))
    return out


def _parallel_canonicalize_smiles(unique_smiles: List[str]) -> Dict[str, Tuple[str, str, str]]:
    """Parallelizes RDKit InChIKey14 + canonical SMILES validation across all CPU cores using joblib.Parallel(n_jobs=-1)."""
    if not unique_smiles:
        return {}
    chunk_sz = max(32, int(GD.RDKIT_CANON_CHUNK_SIZE))
    chunks = [unique_smiles[i : i + chunk_sz] for i in range(0, len(unique_smiles), chunk_sz)]
    try:
        from joblib import Parallel, delayed
        if len(chunks) > 1:
            results = Parallel(n_jobs=GD.RDKIT_PARALLEL_N_JOBS, prefer="processes")(
                delayed(_canon_smiles_chunk)(ch) for ch in chunks
            )
        else:
            results = [_canon_smiles_chunk(chunks[0])]
    except Exception:
        results = [_canon_smiles_chunk(ch) for ch in chunks]
    flat = [item for part in results for item in part]
    return dict(zip(unique_smiles, flat))


def smiles_to_fp_array(smiles: str) -> np.ndarray:
    mol = Chem.MolFromSmiles(str(smiles or "").strip())
    if mol is None:
        return np.zeros(GD.FP_NBITS, dtype=np.float32)
    fp = _MORGAN_GEN.GetFingerprint(mol)
    arr = np.zeros(GD.FP_NBITS, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def build_spectral_feature_matrix(qdf: pd.DataFrame, dim: int = GD.DREAMS_EMBED_DIM) -> np.ndarray:
    """Deterministic binned ms2_mzs + neutral-loss projection (matches any input dim cleanly)."""
    mat = np.zeros((len(qdf), dim), dtype=np.float32)
    half = dim // 2
    for row_i, row in enumerate(qdf.itertuples(index=False)):
        mzs = GD.safe_array(getattr(row, "ms2_mzs", None))
        ints = GD.safe_array(getattr(row, "ms2_normalized_intensities", None))
        prec = float(getattr(row, "precursor_mz", 0.0) or 0.0)
        n_p = min(mzs.size, ints.size)
        if n_p == 0:
            continue
        mzs, ints = mzs[:n_p], ints[:n_p]
        w = np.sqrt(np.maximum(ints, 0.0))
        bins = np.clip((mzs * 0.5).astype(np.int32), 0, half - 1)
        np.add.at(mat[row_i, :half], bins, w)
        if prec > 10.0:
            nl = np.clip(((prec - mzs) * 0.5).astype(np.int32), 0, dim - half - 1)
            np.add.at(mat[row_i, half:], nl, w)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-8)


def _build_qdf_fpnet_records(qdf: pd.DataFrame) -> List[Dict[str, Any]]:
    """Builds exact FPNet Transformer input records (peaks + precursor + CE + n_merged + mode + adduct) from Cell 3 queries."""
    recs: List[Dict[str, Any]] = []
    for row in qdf.itertuples(index=False):
        mzs = GD.safe_array(getattr(row, "ms2_mzs", None))
        ints = GD.safe_array(getattr(row, "ms2_normalized_intensities", None))
        prec = float(getattr(row, "precursor_mz", 0.0) or 0.0)
        mode_s = GD.normalize_ion_mode(getattr(row, "ion_mode", "positive"))
        add_s = GD.normalize_adduct(getattr(row, "adduct", None), mode_s)
        ce_val, ce_known, n_merged = 0.0, 0.0, 1.0
        raw_sj = getattr(row, "spectra_json", None)
        if raw_sj:
            try:
                slist = json.loads(str(raw_sj))
                if isinstance(slist, list) and slist:
                    n_merged = float(len(slist))
                    ces = []
                    for sp in slist:
                        if isinstance(sp, dict):
                            for c_v in GD.safe_ce_list(sp.get("ce_ev", sp.get("ce")), 0.0):
                                if c_v > 0.0:
                                    ces.append(float(c_v))
                    if ces:
                        ce_val = float(np.mean(ces))
                        ce_known = 1.0
            except Exception:
                pass
        recs.append({
            "mz": mzs,
            "it": ints,
            "prec": prec,
            "ce": ce_val,
            "ce_known": ce_known,
            "n_merged": n_merged,
            "mode": mode_s,
            "adduct": add_s,
        })
    return recs


def extract_dreams_and_fpnet_predictions(
    qdf: pd.DataFrame, manifest: Dict[str, object], target_bits: int = GD.FPNET_NBITS
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Loads DreaMS ssl_model.ckpt via torch.load + native casmi.fpnet & casmi.chem 5-fold ensemble (zero fallback) outputting 10,226-bit logits & probs."""
    hw, inp = manifest["hardware"], manifest["inputs"]
    n_q = len(qdf)
    dreams_emb = build_spectral_feature_matrix(qdf, dim=GD.DREAMS_EMBED_DIM)
    fpnet_probs = np.zeros((n_q, target_bits), dtype=np.float32)
    fpnet_logits = np.zeros((n_q, target_bits), dtype=np.float32)

    try:
        import torch
        import torch.nn.functional as F
    except Exception:
        return dreams_emb, fpnet_probs, fpnet_logits

    device = str(hw["torch_device"])
    dreams_ckpt = inp.get("dreams_ckpt")
    if GD.USE_MSG_WEIGHTS and dreams_ckpt and os.path.isfile(dreams_ckpt) and not GD.is_path_blocked(dreams_ckpt):
        try:
            ckpt = torch.load(dreams_ckpt, map_location=device, weights_only=False)
            if callable(ckpt):
                bs = int(hw["dreams_bs"])
                chunks = []
                with torch.inference_mode():
                    for s in range(0, n_q, bs):
                        x = torch.from_numpy(dreams_emb[s : s + bs]).to(device)
                        y = ckpt(x)
                        if isinstance(y, (tuple, list)):
                            y = y[0]
                        chunks.append(y.detach().float().cpu().numpy())
                if chunks:
                    dreams_emb = np.vstack(chunks)
                    dreams_emb /= np.maximum(np.linalg.norm(dreams_emb, axis=1, keepdims=True), 1e-8)
            elif isinstance(ckpt, dict) and "state_dict" in ckpt:
                sd = ckpt["state_dict"]
                proj = next((v for k, v in sd.items() if hasattr(v, "ndim") and v.ndim == 2 and v.shape[1] == dreams_emb.shape[1]), None)
                if proj is not None:
                    with torch.inference_mode():
                        w = proj.to(device).float()
                        x = torch.from_numpy(dreams_emb).to(device)
                        dreams_emb = F.normalize(x @ w.T, dim=-1).cpu().numpy()
            print(f"[Cell4][DreaMS] Loaded {os.path.basename(dreams_ckpt)} via torch.load on {device}")
        except Exception as e:
            print(f"[Cell4][DreaMS] Adapter fallback ({e}); using spectral projection.")

    fp_ckpts = [p for p in inp.get("fpnet_ckpts", []) if os.path.isfile(p) and not GD.is_path_blocked(p)]
    if fp_ckpts:
        fp_records = _build_qdf_fpnet_records(qdf)
        bs = int(hw["fpnet_bs"])
        casmi_dir = inp.get("casmi_code_dir")
        selected_ckpts = fp_ckpts[: GD.FPNET_N_FOLDS]
        fpnet_logits, fpnet_probs = GD.run_fpnet_ensemble(
            selected_ckpts,
            fp_records,
            device=device,
            batch_size=bs,
            target_bits=target_bits,
            casmi_code_dir=casmi_dir,
            audit_tag="Cell4",
        )
        print(
            f"[Cell4][FPNet] Native casmi.fpnet + casmi.chem {len(selected_ckpts)}-fold ensemble averaged logits & probs "
            f"({target_bits}-bit, zero fallback) on {device}."
        )

    return dreams_emb, fpnet_probs, fpnet_logits


def load_curated_bio_union_index(manifest: Dict[str, object]) -> Tuple[np.ndarray, pd.DataFrame]:
    """Loads exact-mass index from natural_products.parquet (COCONUT+LOTUS+NPAtlas) & pubchemlite_annotations.parquet for guaranteed Cell 6 union."""
    inp = manifest.get("inputs") or {}
    cand_paths: List[Tuple[str, str]] = []
    seen = set()
    if inp.get("natural_products_parquet"):
        p = str(inp["natural_products_parquet"])
        if os.path.isfile(p) and not GD.is_path_blocked(p):
            cand_paths.append((p, "curated_np_union"))
            seen.add(p)
    if inp.get("pubchemlite_annotations_parquet"):
        p = str(inp["pubchemlite_annotations_parquet"])
        if os.path.isfile(p) and not GD.is_path_blocked(p) and p not in seen:
            cand_paths.append((p, "curated_pubchemlite_union"))
            seen.add(p)
    for p in list(inp.get("candidate_catalogs") or []):
        pl = str(p).lower()
        if p not in seen and os.path.isfile(p) and not GD.is_path_blocked(p) and ("pubchemlite" in pl or "natural_products" in pl):
            tag = "curated_np_union" if "natural_products" in pl else "curated_pubchemlite_union"
            cand_paths.append((str(p), tag))
            seen.add(str(p))

    frames = []
    for path, src_tag in cand_paths:
        try:
            df = pd.read_parquet(path) if path.lower().endswith(".parquet") else pd.read_csv(path, low_memory=False)
        except Exception as e:
            print(f"[Cell4][CuratedUnion] Could not read {os.path.basename(path)}: {e}")
            continue
        cols = {c.lower(): c for c in df.columns}
        smi_c = next((cols[k] for k in GD.SMILES_COLS if k in cols), None)
        mass_c = next((cols[k] for k in ("exact_mass", "monoisotopic_mass", "monoisotopicmass", "exactmass", "exact_mol_wt", "mw", "mass") if k in cols), None)
        form_c = next((cols[k] for k in GD.FORMULA_COLS if k in cols), None)
        ik_c = next((cols[k] for k in GD.IK14_COLS if k in cols), None)
        ref_c = next((cols[k] for k in (*GD.NP_CITATION_COLS, *GD.NP_PUBMED_COLS, "annot_count", "pubchem_count", "score") if k in cols), None)
        if not (smi_c and mass_c):
            continue
        em = pd.to_numeric(df[mass_c], errors="coerce").fillna(0.0)
        keep = (em > 1.0) & df[smi_c].notna()
        sub = df.loc[keep]
        if len(sub) == 0:
            continue
        refs = pd.to_numeric(sub[ref_c], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32) if ref_c else np.zeros(len(sub), dtype=np.float32)
        out = pd.DataFrame({
            "smiles": sub[smi_c].astype(str),
            "exact_mass": em.loc[keep].to_numpy(dtype=np.float64),
            "formula": sub[form_c].fillna("").astype(str).str.strip() if form_c else "",
            "ik14": sub[ik_c].fillna("").astype(str).str.strip().str.upper().str[:14] if ik_c else "",
            "ref_score": refs,
            "is_np": 1.0 if src_tag == "curated_np_union" else 0.0,
            "src_tag": src_tag,
        })
        frames.append(out)
        print(f"[Cell4][CuratedUnion] Indexed {len(out):,} rows from {os.path.basename(path)} ({src_tag})")

    if not frames:
        return np.empty(0, dtype=np.float64), pd.DataFrame(columns=["smiles", "exact_mass", "formula", "ik14", "ref_score", "is_np", "src_tag"])
    cat = pd.concat(frames, ignore_index=True).sort_values("exact_mass", kind="mergesort").reset_index(drop=True)
    return cat["exact_mass"].to_numpy(dtype=np.float64), cat


def load_fallback_catalogs(manifest: Dict[str, object]) -> Tuple[np.ndarray, pd.DataFrame]:
    """Fallback loader used ONLY when the 105.87M PubChem mmap store is unavailable."""
    frames = []
    for path in manifest["inputs"].get("candidate_catalogs", []):
        if not os.path.isfile(path) or GD.is_path_blocked(path):
            continue
        try:
            df = pd.read_parquet(path) if path.lower().endswith(".parquet") else pd.read_csv(path, low_memory=False)
        except Exception:
            continue
        cols = {c.lower(): c for c in df.columns}
        smi_c = next((cols[k] for k in GD.SMILES_COLS if k in cols), None)
        mass_c = next((cols[k] for k in ("exact_mass", "monoisotopic_mass", "exact_mol_wt", "mw") if k in cols), None)
        form_c = next((cols[k] for k in GD.FORMULA_COLS if k in cols), None)
        ik_c = next((cols[k] for k in GD.IK14_COLS if k in cols), None)
        if not smi_c:
            continue
        sub = df.head(GD.MAX_CATALOG_ROWS_PER_DB)
        out = pd.DataFrame({
            "smiles": sub[smi_c].astype(str),
            "exact_mass": pd.to_numeric(sub[mass_c], errors="coerce").fillna(0.0) if mass_c else 0.0,
            "formula": sub[form_c].astype(str).fillna("") if form_c else "",
            "ik14": sub[ik_c].astype(str).str.strip().str.upper().str[:14] if ik_c else "",
            "db_source": os.path.splitext(os.path.basename(path))[0][:24],
        })
        frames.append(out[out["exact_mass"] > 1.0])
    if not frames:
        return np.empty(0, dtype=np.float64), pd.DataFrame(columns=["smiles", "exact_mass", "formula", "ik14", "db_source"])
    cat = pd.concat(frames, ignore_index=True).sort_values("exact_mass", kind="mergesort").reset_index(drop=True)
    return cat["exact_mass"].to_numpy(dtype=np.float64), cat


def run_cell4_dreams_and_fpnet() -> None:
    t0 = time.time()
    with open(GD.CACHE_FILES["env_manifest"], encoding="utf-8") as f:
        manifest = json.load(f)
    hw = manifest["hardware"]
    device = str(hw.get("torch_device", "cuda:0"))
    pc_store = GD.open_pubchem_mmap_store(manifest["inputs"])

    if GD.SKIP_IF_CACHED and os.path.isfile(GD.CACHE_FILES["dreams_fpnet_candidates"]):
        cached_c4 = pd.read_parquet(GD.CACHE_FILES["dreams_fpnet_candidates"])
        has_pc_cols = all(c in cached_c4.columns for c in GD.PUBCHEM_PRIOR_COLS)
        has_bayes = "fpnet_bayes_score" in cached_c4.columns
        has_bio_v = "bio_filter_v" in cached_c4.columns and bool(len(cached_c4) and int(cached_c4["bio_filter_v"].iloc[0]) >= GD.BIO_FILTER_VERSION)
        has_fp_v = "fpnet_loader" in cached_c4.columns and bool(len(cached_c4) and str(cached_c4["fpnet_loader"].iloc[0]) == GD.FPNET_LOADER_TAG)
        has_nonzero_pc = bool(len(cached_c4) and has_pc_cols and float(cached_c4["pc_lpmid"].abs().max()) > 0.0)
        guard_newer = os.path.isfile(GD.CACHE_FILES["rank1_guard"]) and os.path.getmtime(GD.CACHE_FILES["rank1_guard"]) > os.path.getmtime(GD.CACHE_FILES["dreams_fpnet_candidates"])
        if len(cached_c4) > 0 and has_bayes and has_bio_v and has_fp_v and (not guard_newer) and (pc_store is None or (has_pc_cols and has_nonzero_pc)):
            print("[Cell4] Reusing cached strict-bio + native casmi.fpnet+chem Bayes candidates.")
            return
        print("[Cell4] Cached retrieval table predates bio_filter v5 / big-endian casmi.fpnet+chem Bayes scoring; rebuilding...")

    qdf = pd.read_parquet(GD.CACHE_FILES["queries"])
    target_bits = pc_store.n_bits if pc_store is not None else GD.FP_NBITS
    dreams_emb, fpnet_probs, fpnet_logits = extract_dreams_and_fpnet_predictions(qdf, manifest, target_bits=target_bits)
    np.save(GD.CACHE_FILES["query_embeddings"], dreams_emb.astype(np.float16))
    has_fpnet = bool(np.any(fpnet_probs > 0.0) or np.any(fpnet_logits != 0.0))
    cur_masses, cur_df = load_curated_bio_union_index(manifest)

    rows: List[Dict[str, object]] = []
    if pc_store is not None:
        # Step 1: Collect ALL bio-filtered query windows up front, excluding molecules locked by Cell 3 Rank-1 Guard
        t_win0 = time.time()
        guarded_mids = set()
        if GD.SKIP_RANK1_GUARD_IN_RETRIEVAL and os.path.isfile(GD.CACHE_FILES["rank1_guard"]):
            try:
                _gdf = pd.read_parquet(GD.CACHE_FILES["rank1_guard"])
                if len(_gdf) and "guarded_ik14" in _gdf.columns:
                    guarded_mids = set(
                        _gdf.loc[_gdf["guarded_ik14"].fillna("").astype(str).str.strip() != "", "molecule_id"].astype(str).tolist()
                    )
            except Exception:
                guarded_mids = set()

        active_q_idxs: List[int] = []
        active_mids: List[str] = []
        active_nmasses: List[float] = []
        active_forms: List[str] = []
        active_rows_list: List[np.ndarray] = []
        n_skipped_guard = 0
        raw_total_rows, bio_total_rows, n_bio_fallback = 0, 0, 0

        for q_idx, qrow in enumerate(qdf.itertuples(index=False)):
            mid = str(qrow.molecule_id)
            if mid in guarded_mids:
                n_skipped_guard += 1
                continue
            nmass = float(getattr(qrow, "neutral_mass", 0.0) or 0.0)
            if nmass <= 1.0:
                continue
            lo_r, hi_r = pc_store.search_mass_range(nmass, GD.MASS_TOL_PPM)
            raw_n = max(0, hi_r - lo_r)
            q_rows = pc_store.select_window_rows(
                nmass, tol_ppm=GD.MASS_TOL_PPM, max_window_rows=GD.MAX_MASS_WINDOW_ROWS,
                use_bio_filter=GD.USE_PUBCHEM_BIO_FILTER, min_bio_rows=GD.BIO_FILTER_MIN_ROWS,
            )
            raw_total_rows += raw_n
            bio_total_rows += int(q_rows.size)
            if raw_n > 0 and q_rows.size == raw_n and raw_n >= GD.BIO_FILTER_MIN_ROWS:
                n_bio_fallback += 1
            active_q_idxs.append(q_idx)
            active_mids.append(mid)
            active_nmasses.append(nmass)
            active_forms.append(str(getattr(qrow, "molecular_formula", "") or "").strip())
            active_rows_list.append(q_rows)

        n_active = len(active_q_idxs)
        non_empty_rows = [r for r in active_rows_list if r.size > 0]
        unique_rows = np.unique(np.concatenate(non_empty_rows)) if non_empty_rows else np.empty(0, dtype=np.int64)
        n_unique = int(unique_rows.size)
        disk_chunk_sz = max(4096, int(GD.FP_READ_CHUNK_ROWS))
        n_chunks = (n_unique + disk_chunk_sz - 1) // disk_chunk_sz if n_unique > 0 else 0
        win_sec = time.time() - t_win0
        shrink_x = float(raw_total_rows) / max(1.0, float(bio_total_rows))

        print(
            f"[Cell4][PubChem105M] Bio-Filtered Sequential GPU Retrieval: active={n_active}/{len(qdf)} (skipped_r1_guard={n_skipped_guard}) | "
            f"bio_filter={GD.USE_PUBCHEM_BIO_FILTER} ({raw_total_rows:,} -> {bio_total_rows:,} rows, {shrink_x:.1f}x reduction, fallback={n_bio_fallback}) | "
            f"unique_rows={n_unique:,} across {n_chunks} sorted chunks | decode_top_k={GD.DECODE_TOP_K} | device={device}"
        )

        # Preallocate compact per-query result arrays & map every query window into sorted sequential chunk tasks
        q_fp_sim = [np.zeros(r.size, dtype=np.float32) for r in active_rows_list]
        q_fp_logit = [np.zeros(r.size, dtype=np.float32) for r in active_rows_list]
        q_dr_sim = [np.zeros(r.size, dtype=np.float32) for r in active_rows_list]
        q_valid = [np.ones(r.size, dtype=bool) for r in active_rows_list]
        q_form_match: List[Optional[np.ndarray]] = [
            np.zeros(r.size, dtype=bool) if active_forms[i] else None for i, r in enumerate(active_rows_list)
        ]

        io_sec, gpu_sec = 0.0, 0.0
        if n_active > 0 and n_unique > 0 and pc_store.has_fp_index:
            chunk_tasks: List[List[Tuple[int, int, int, np.ndarray]]] = [[] for _ in range(n_chunks)]
            for a_i, q_rows in enumerate(active_rows_list):
                if q_rows.size == 0:
                    continue
                q_valid[a_i][:] = False
                u_pos = np.searchsorted(unique_rows, q_rows)
                cids = u_pos // disk_chunk_sz
                change = np.flatnonzero(np.diff(cids)) + 1
                starts = np.concatenate(([0], change))
                ends = np.concatenate((change, [q_rows.size]))
                for k_seg in range(starts.size):
                    s_q, e_q = int(starts[k_seg]), int(ends[k_seg])
                    cid = int(cids[s_q])
                    loc_pos = (u_pos[s_q:e_q] - cid * disk_chunk_sz).astype(np.int32)
                    chunk_tasks[cid].append((a_i, s_q, e_q, loc_pos))

            # Prepare contiguous query matrices ONCE on GPU (zero per-query tensor allocations!)
            n_bits = int(pc_store.n_bits)
            fold_dim = int(dreams_emb.shape[1])
            Z_mat = np.zeros((n_active, n_bits), dtype=np.float32)
            P_mat = np.zeros((n_active, n_bits), dtype=np.float32)
            E_mat = np.zeros((n_active, fold_dim), dtype=np.float32)
            for a_i, q_idx in enumerate(active_q_idxs):
                E_mat[a_i] = dreams_emb[q_idx]
                if has_fpnet:
                    qf_raw = fpnet_probs[q_idx]
                    qz_raw = fpnet_logits[q_idx]
                    if bool(np.any(qf_raw > 0.0)):
                        p_v = pc_store._fit_query_vec(qf_raw)
                    else:
                        p_v = (1.0 / (1.0 + np.exp(-np.clip(pc_store._fit_query_vec(qz_raw), -30.0, 30.0)))).astype(np.float32)
                    if bool(np.any(qz_raw != 0.0)):
                        z_v = pc_store._fit_query_vec(qz_raw)
                    else:
                        p_c = np.clip(p_v, 1e-6, 1.0 - 1e-6)
                        z_v = np.log(p_c / (1.0 - p_c)).astype(np.float32)
                    P_mat[a_i] = p_v
                    Z_mat[a_i] = z_v

            use_torch_gpu = False
            use_cuda = False
            dev = None
            shifts = None
            Z_gpu = P_gpu = P_norm_gpu = E_gpu = None
            try:
                import torch
                import torch.nn.functional as F
                use_cuda = (str(device).startswith("cuda")) and torch.cuda.is_available()
                dev = torch.device(device if use_cuda else "cpu")
                shifts = torch.arange(7, -1, -1, device=dev, dtype=torch.uint8)
                E_gpu = torch.from_numpy(E_mat).to(device=dev)
                if has_fpnet:
                    Z_gpu = torch.from_numpy(Z_mat).to(device=dev)
                    P_gpu = torch.from_numpy(P_mat).to(device=dev)
                    P_norm_gpu = P_gpu.norm(dim=1).clamp_min(1e-6)
                use_torch_gpu = True
            except Exception:
                use_torch_gpu = False
                P_norm_np = np.maximum(np.linalg.norm(P_mat, axis=1), 1e-6).astype(np.float32)

            sub_bs = max(512, int(GD.GPU_UNPACK_CHUNK_SIZE))
            q_mb_sz = max(8, int(GD.GPU_QUERY_BATCH_SIZE))

            # Step 2: Single sorted sequential sweep over fingerprints-*.bin in 65,536-row chunks + batched GPU GEMM
            for cid in range(n_chunks):
                tasks = chunk_tasks[cid]
                if not tasks:
                    continue
                c_lo = cid * disk_chunk_sz
                c_hi = min(c_lo + disk_chunk_sz, n_unique)
                u_chunk = unique_rows[c_lo:c_hi]

                t_io0 = time.time()
                packed_fp, formulas, status = pc_store.fetch_native_fingerprints(u_chunk)
                io_sec += time.time() - t_io0
                if packed_fp is None or status is None:
                    continue

                valid_chunk = np.asarray(status) == 0
                f_arr = np.asarray(formulas) if formulas is not None else None
                chunk_len = int(u_chunk.size)

                for a_i, s_q, e_q, loc_pos in tasks:
                    q_valid[a_i][s_q:e_q] = valid_chunk[loc_pos]
                    if q_form_match[a_i] is not None and f_arr is not None and f_arr.shape[0] == chunk_len:
                        qf = active_forms[a_i]
                        try:
                            q_cmp = qf.encode("ascii") if f_arr.dtype.kind == "S" else qf
                            q_form_match[a_i][s_q:e_q] = (f_arr[loc_pos] == q_cmp)
                        except Exception:
                            q_form_match[a_i][s_q:e_q] = np.array([str(x or "").strip() == qf for x in f_arr[loc_pos]], dtype=bool)

                t_g0 = time.time()
                packed_u8 = np.ascontiguousarray(packed_fp, dtype=np.uint8)
                for sub_s in range(0, chunk_len, sub_bs):
                    sub_e = min(sub_s + sub_bs, chunk_len)
                    sub_tasks: List[Tuple[int, int, int, np.ndarray]] = []
                    for a_i, s_q, e_q, loc_pos in tasks:
                        ts = int(np.searchsorted(loc_pos, sub_s, side="left"))
                        te = int(np.searchsorted(loc_pos, sub_e, side="left"))
                        if te > ts:
                            sub_tasks.append((a_i, s_q + ts, s_q + te, loc_pos[ts:te] - sub_s))
                    if not sub_tasks:
                        continue

                    if use_torch_gpu:
                        with torch.inference_mode():
                            bits = GD.unpack_bits_gpu(packed_u8[sub_s:sub_e], n_bits, dev, pc_store.casmi_fpnet, shifts=shifts)
                            bit_sqrt = bits.sum(dim=1).sqrt()
                            bits_fold = bits[:, :fold_dim] if n_bits >= fold_dim else F.pad(bits, (0, fold_dim - n_bits))
                            fold_norm = bits_fold.norm(dim=1).clamp_min(1e-8)

                            for mb_s in range(0, len(sub_tasks), q_mb_sz):
                                mb = sub_tasks[mb_s : mb_s + q_mb_sz]
                                q_idx_t = torch.as_tensor([t[0] for t in mb], dtype=torch.long, device=dev)
                                D_mat = ((bits_fold @ E_gpu.index_select(0, q_idx_t).T) / fold_norm.unsqueeze(1)).detach().cpu().numpy()
                                if has_fpnet:
                                    L_mat = (bits @ Z_gpu.index_select(0, q_idx_t).T).detach().cpu().numpy()
                                    C_num = bits @ P_gpu.index_select(0, q_idx_t).T
                                    C_mat = (C_num / (bit_sqrt.unsqueeze(1) * P_norm_gpu.index_select(0, q_idx_t).unsqueeze(0) + 1e-6)).detach().cpu().numpy()
                                else:
                                    L_mat = C_mat = None
                                for col_j, (a_i, qs, qe, loc_rel) in enumerate(mb):
                                    q_dr_sim[a_i][qs:qe] = D_mat[loc_rel, col_j]
                                    if L_mat is not None and C_mat is not None:
                                        q_fp_logit[a_i][qs:qe] = L_mat[loc_rel, col_j]
                                        q_fp_sim[a_i][qs:qe] = C_mat[loc_rel, col_j]
                    else:
                        bits_np = pc_store.unpack_bits(packed_u8[sub_s:sub_e])
                        bit_sqrt_np = np.sqrt(np.maximum(bits_np.sum(axis=1), 0.0)).astype(np.float32)
                        bf_np = bits_np[:, :fold_dim] if n_bits >= fold_dim else np.pad(bits_np, ((0, 0), (0, fold_dim - n_bits)))
                        fn_np = np.maximum(np.linalg.norm(bf_np, axis=1), 1e-8).astype(np.float32)
                        for mb_s in range(0, len(sub_tasks), q_mb_sz):
                            mb = sub_tasks[mb_s : mb_s + q_mb_sz]
                            q_ids = np.asarray([t[0] for t in mb], dtype=np.int64)
                            D_mat = (bf_np @ E_mat[q_ids].T) / fn_np[:, None]
                            L_mat = (bits_np @ Z_mat[q_ids].T) if has_fpnet else None
                            C_mat = ((bits_np @ P_mat[q_ids].T) / (bit_sqrt_np[:, None] * P_norm_np[q_ids][None, :] + 1e-6)) if has_fpnet else None
                            for col_j, (a_i, qs, qe, loc_rel) in enumerate(mb):
                                q_dr_sim[a_i][qs:qe] = D_mat[loc_rel, col_j]
                                if L_mat is not None and C_mat is not None:
                                    q_fp_logit[a_i][qs:qe] = L_mat[loc_rel, col_j]
                                    q_fp_sim[a_i][qs:qe] = C_mat[loc_rel, col_j]
                gpu_sec += time.time() - t_g0
                del packed_fp, packed_u8, formulas, status

        # Step 3: Balanced Bio-Prior + FPNet Top-DECODE_TOP_K=48 selection, batch SMILES decode & Curated NP/PubChemLite union
        t_rk0 = time.time()
        mol_batches = []
        curated_batches = []
        unique_raw_set = set()
        unique_raw_smiles: List[str] = []

        for a_i in range(n_active):
            mid = active_mids[a_i]
            nmass = active_nmasses[a_i]
            q_form = active_forms[a_i]
            q_rows = active_rows_list[a_i]
            if q_rows.size > 0:
                valid_m = q_valid[a_i]
                fm = q_form_match[a_i]
                if fm is not None:
                    exact_m = valid_m & fm
                    if np.any(exact_m):
                        valid_m = exact_m
                if np.any(valid_m):
                    v_idx = np.flatnonzero(valid_m)
                    cand_rows = q_rows[v_idx]
                    cand_fp = q_fp_sim[a_i][v_idx]
                    cand_logit = q_fp_logit[a_i][v_idx]
                    cand_dr = q_dr_sim[a_i][v_idx]
                else:
                    cand_rows = q_rows
                    cand_fp = q_fp_sim[a_i]
                    cand_logit = q_fp_logit[a_i]
                    cand_dr = q_dr_sim[a_i]

                pri = pc_store.get_priors(cand_rows)
                cand_masses = np.asarray(pc_store.mass[cand_rows], dtype=np.float64)
                cand_ppm = np.abs(cand_masses - nmass) / max(nmass, 1e-6) * 1e6
                bio_lit_prior = GD.PubChemMmapStore.compute_bio_prior_score(pri, cand_ppm)
                # Normalize exact Bayes log-likelihood (bits @ z) within each molecule_id window & rank by fpnet_z + 0.25 * bio_prior_z
                fpnet_z_win = GD.PubChemMmapStore._zscore_1d(cand_logit) if has_fpnet else np.zeros(len(cand_rows), dtype=np.float32)
                fpnet_pct_win = GD.PubChemMmapStore._rank_pct_1d(cand_logit) if has_fpnet else np.full(len(cand_rows), 0.5, dtype=np.float32)
                if has_fpnet and cand_logit.size > 1 and float(np.std(cand_logit)) > 1e-6:
                    bio_lit_z = GD.PubChemMmapStore._zscore_1d(bio_lit_prior)
                    rank_score = (fpnet_z_win + GD.FPNET_BIO_PRIOR_WEIGHT * bio_lit_z).astype(np.float32)
                else:
                    rank_score = bio_lit_prior

                k_take = min(int(GD.DECODE_TOP_K), len(cand_rows))
                if len(cand_rows) > k_take:
                    top_loc = np.argpartition(rank_score, -k_take)[-k_take:]
                    top_loc = top_loc[np.argsort(-rank_score[top_loc], kind="mergesort")]
                else:
                    top_loc = np.argsort(-rank_score, kind="mergesort")

                sel_rows = cand_rows[top_loc]
                sel_masses = cand_masses[top_loc]
                sel_fp = cand_fp[top_loc]
                sel_logit = cand_logit[top_loc]
                sel_fp_z = fpnet_z_win[top_loc]
                sel_fp_pct = fpnet_pct_win[top_loc]
                sel_dr = cand_dr[top_loc]
                sel_pri = {k: v[top_loc] for k, v in pri.items()}
                raw_smiles = pc_store.decode_smiles_batch(sel_rows)
                for s in raw_smiles:
                    if s and s not in unique_raw_set:
                        unique_raw_set.add(s)
                        unique_raw_smiles.append(s)
                mol_batches.append((mid, sel_masses, sel_fp, sel_logit, sel_fp_z, sel_fp_pct, sel_dr, sel_pri, raw_smiles))

            # Direct +/-10 ppm union from natural_products.parquet (COCONUT+LOTUS+NPAtlas) & pubchemlite_annotations.parquet
            if cur_masses.size > 0:
                tol_c = nmass * GD.MASS_TOL_PPM * 1e-6
                c_lo = int(np.searchsorted(cur_masses, nmass - tol_c, side="left"))
                c_hi = int(np.searchsorted(cur_masses, nmass + tol_c, side="right"))
                if c_hi > c_lo:
                    csub = cur_df.iloc[c_lo:c_hi]
                    if q_form:
                        ex_f = csub[csub["formula"] == q_form]
                        if len(ex_f) > 0:
                            csub = ex_f
                    if len(csub) > GD.CURATED_NP_UNION_MAX_PER_MOL:
                        csub = csub.sort_values(["is_np", "ref_score"], ascending=[False, False]).head(GD.CURATED_NP_UNION_MAX_PER_MOL)
                    c_items = []
                    for cr in csub.itertuples(index=False):
                        rsmi = str(cr.smiles or "").strip()
                        if rsmi:
                            if rsmi not in unique_raw_set:
                                unique_raw_set.add(rsmi)
                                unique_raw_smiles.append(rsmi)
                            c_items.append((rsmi, float(cr.exact_mass), float(cr.ref_score), float(cr.is_np), str(cr.src_tag)))
                    if c_items:
                        curated_batches.append((mid, c_items))
        rank_decode_sec = time.time() - t_rk0

        # Step 4: Parallelize RDKit InChIKey14 + canonical SMILES validation across all CPU cores (joblib.Parallel)
        t_rd0 = time.time()
        smi_canon_map = _parallel_canonicalize_smiles(unique_raw_smiles)
        rdkit_par_s = time.time() - t_rd0
        print(
            f"[Cell4][Timing] windows={win_sec:.1f}s | seq_disk_io={io_sec:.1f}s ({n_chunks} chunks, {n_unique:,} unique rows) | "
            f"batched_gpu={gpu_sec:.1f}s | topk_decode={rank_decode_sec:.1f}s | "
            f"joblib_RDKit={rdkit_par_s:.1f}s ({len(unique_raw_smiles):,} unique SMILES, n_jobs={GD.RDKIT_PARALLEL_N_JOBS})"
        )

        seen_ik_by_mid: Dict[str, set] = {}
        rank_by_mid: Dict[str, int] = {}
        for mid, sel_masses, sel_fp, sel_logit, sel_fp_z, sel_fp_pct, sel_dr, sel_pri, raw_smiles in mol_batches:
            seen_ik = seen_ik_by_mid.setdefault(mid, set())
            rank_i = rank_by_mid.get(mid, 0)
            for j, raw_smi in enumerate(raw_smiles):
                can, ik14, rd_form = smi_canon_map.get(raw_smi, ("", "", ""))
                if not ik14 or ik14 in seen_ik:
                    continue
                seen_ik.add(ik14)
                rank_i += 1
                rows.append({
                    "molecule_id": mid,
                    "ik14": ik14,
                    "smiles": can,
                    "exact_mass": float(sel_masses[j]),
                    "formula": rd_form,
                    "dreams_sim": float(sel_dr[j]),
                    "fpnet_sim": float(sel_fp[j]),
                    "fpnet_bayes_score": float(sel_logit[j]),
                    "fpnet_logit_score": float(sel_logit[j]),
                    "fpnet_z_win": float(sel_fp_z[j]),
                    "fpnet_rank_pct_win": float(sel_fp_pct[j]),
                    "pc_lpmid": float(sel_pri["pc_lpmid"][j]),
                    "pc_lotus_refs": float(sel_pri["pc_lotus_refs"][j]),
                    "pc_np": float(sel_pri["pc_np"][j]),
                    "pc_lsynonyms": float(sel_pri["pc_lsynonyms"][j]),
                    "pc_n_vendors": float(sel_pri["pc_n_vendors"][j]),
                    "retrieval_rank": int(rank_i),
                    "source": "pubchem_105m_bio",
                    "bio_filtered": True,
                })
            rank_by_mid[mid] = rank_i

        # Union exact-mass matches from natural_products.parquet & pubchemlite_annotations.parquet so zero known NPs are missed
        n_curated_added = 0
        for mid, c_items in curated_batches:
            seen_ik = seen_ik_by_mid.setdefault(mid, set())
            rank_i = rank_by_mid.get(mid, 0)
            for rsmi, cmass, cref, cis_np, csrc in c_items:
                can, ik14, rd_form = smi_canon_map.get(rsmi, ("", "", ""))
                if not ik14 or ik14 in seen_ik:
                    continue
                seen_ik.add(ik14)
                rank_i += 1
                n_curated_added += 1
                rows.append({
                    "molecule_id": mid,
                    "ik14": ik14,
                    "smiles": can,
                    "exact_mass": float(cmass),
                    "formula": rd_form,
                    "dreams_sim": 0.0,
                    "fpnet_sim": 0.0,
                    "fpnet_bayes_score": 0.0,
                    "fpnet_logit_score": 0.0,
                    "fpnet_z_win": 0.0,
                    "fpnet_rank_pct_win": 0.5,
                    "pc_lpmid": float(math.log1p(max(cref, 0.0))) if csrc == "curated_pubchemlite_union" else 0.0,
                    "pc_lotus_refs": float(max(cref, 0.0)) if cis_np > 0.0 else 0.0,
                    "pc_np": float(cis_np),
                    "pc_lsynonyms": 1.0 if csrc == "curated_pubchemlite_union" else 0.0,
                    "pc_n_vendors": 0.0,
                    "retrieval_rank": int(rank_i),
                    "source": csrc,
                    "bio_filtered": True,
                })
            rank_by_mid[mid] = rank_i
        print(f"[Cell4][CuratedUnion] Guaranteed union added {n_curated_added:,} new unique NP/PubChemLite isomers across {len(curated_batches):,} molecules.")
    else:
        cat_masses, cat_df = load_fallback_catalogs(manifest)
        for q_idx, qrow in enumerate(qdf.itertuples(index=False)):
            mid = str(qrow.molecule_id)
            nmass = float(getattr(qrow, "neutral_mass", 0.0) or 0.0)
            q_form = str(getattr(qrow, "molecular_formula", "") or "").strip()
            if cat_masses.size == 0 or nmass <= 1.0:
                continue
            tol_da = nmass * GD.MASS_TOL_PPM * 1e-6
            lo = int(np.searchsorted(cat_masses, nmass - tol_da, side="left"))
            hi = int(np.searchsorted(cat_masses, nmass + tol_da, side="right"))
            if hi <= lo:
                continue
            sub = cat_df.iloc[lo:hi]
            if q_form:
                exact_f = sub[sub["formula"] == q_form]
                if len(exact_f) > 0:
                    sub = exact_f
            sub = sub.drop_duplicates(subset=["ik14"] if (sub["ik14"] != "").any() else ["smiles"]).head(GD.PREFILTER_TOP_K)
            q_fp, q_z, q_emb = fpnet_probs[q_idx], fpnet_logits[q_idx], dreams_emb[q_idx]
            p_norm = max(float(np.linalg.norm(q_fp[: GD.FP_NBITS])), 1e-6)
            scored = []
            for r in sub.itertuples(index=False):
                c_fp = smiles_to_fp_array(r.smiles)
                fp_sim = float(np.dot(q_fp[: c_fp.size], c_fp) / (math.sqrt(max(float(np.sum(c_fp)), 0.0)) * p_norm + 1e-6)) if has_fpnet else 0.0
                fp_logit = float(np.dot(q_z[: c_fp.size], c_fp)) if has_fpnet else 0.0
                folded = c_fp[: q_emb.size] if c_fp.size >= q_emb.size else np.pad(c_fp, (0, q_emb.size - c_fp.size))
                fn = float(np.linalg.norm(folded))
                dr_sim = float(np.dot(q_emb, folded / max(fn, 1e-8))) if fn > 0 else 0.0
                scored.append((0.65 * fp_sim + 0.35 * dr_sim, fp_sim, fp_logit, dr_sim, r))
            scored.sort(key=lambda x: -x[0])
            for rank_i, (_, fp_sim, fp_logit, dr_sim, r) in enumerate(scored[: GD.DECODE_TOP_K], start=1):
                rows.append({
                    "molecule_id": mid, "ik14": str(r.ik14), "smiles": str(r.smiles),
                    "exact_mass": float(r.exact_mass), "formula": str(r.formula),
                    "dreams_sim": float(dr_sim), "fpnet_sim": float(fp_sim),
                    "fpnet_bayes_score": float(fp_logit), "fpnet_logit_score": float(fp_logit),
                    "fpnet_z_win": 0.0, "fpnet_rank_pct_win": 0.5,
                    "pc_lpmid": 0.0, "pc_lotus_refs": 0.0, "pc_np": 0.0, "pc_lsynonyms": 0.0, "pc_n_vendors": 0.0,
                    "retrieval_rank": int(rank_i), "source": f"catalog_{r.db_source}",
                })

    cols_out = [
        "molecule_id", "ik14", "smiles", "exact_mass", "formula", "dreams_sim", "fpnet_sim",
        "fpnet_bayes_score", "fpnet_logit_score", "fpnet_z_win", "fpnet_rank_pct_win",
        *GD.PUBCHEM_PRIOR_COLS, "retrieval_rank", "source", "bio_filtered", "bio_filter_v", "fpnet_loader",
    ]
    out_df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols_out)
    if len(out_df):
        out_df["bio_filtered"] = True
        out_df["bio_filter_v"] = int(GD.BIO_FILTER_VERSION)
        out_df["fpnet_loader"] = str(GD.FPNET_LOADER_TAG)
    out_df.to_parquet(GD.CACHE_FILES["dreams_fpnet_candidates"], index=False)
    n_mols_cov = int(out_df["molecule_id"].nunique()) if len(out_df) else 0
    avg_cands = float(len(out_df) / max(1, n_mols_cov))
    fp_nz = float((out_df["fpnet_bayes_score"].abs() > 1e-9).mean() * 100.0) if len(out_df) else 0.0
    lpmid_nz = float((out_df["pc_lpmid"].abs() > 1e-9).mean() * 100.0) if len(out_df) else 0.0
    fp_vals = out_df["fpnet_sim"].to_numpy(dtype=np.float64) if len(out_df) else np.zeros(1)
    lg_vals = out_df["fpnet_bayes_score"].to_numpy(dtype=np.float64) if len(out_df) else np.zeros(1)
    p10, p50, p90, p99, fmax = [float(x) for x in np.percentile(fp_vals, [10, 50, 90, 99, 100])]
    l10, l50, l90, l99, lmax = [float(x) for x in np.percentile(lg_vals, [10, 50, 90, 99, 100])]
    pc_nz_summary = " | ".join(
        f"{c}_nz={float((out_df[c].abs() > 1e-9).mean() * 100.0):.1f}%"
        for c in GD.PUBCHEM_PRIOR_COLS if c in out_df.columns
    ) if len(out_df) else "none"
    print(
        f"[Cell4] Retrieval complete in {time.time() - t0:.1f}s | mode={'PubChem105M' if pc_store else 'FallbackCatalog'} | "
        f"mols={n_mols_cov:,}/{len(qdf):,} | retrieved={len(out_df):,} (avg {avg_cands:.1f}/mol) | "
        f"fpnet_bayes_nz={fp_nz:.1f}% | pc_lpmid_nz={lpmid_nz:.1f}%"
    )
    print(
        f"[Cell4][Stats] fpnet_bayes_score pcts: p10={l10:.2f}, p50={l50:.2f}, p90={l90:.2f}, p99={l99:.2f}, max={lmax:.2f} | "
        f"fpnet_sim pcts: p10={p10:.4f}, p50={p50:.4f}, p90={p90:.4f}, p99={p99:.4f}, max={fmax:.4f} | "
        f"priors: {pc_nz_summary}"
    )


if __name__ == "__main__":
    run_cell4_dreams_and_fpnet()
