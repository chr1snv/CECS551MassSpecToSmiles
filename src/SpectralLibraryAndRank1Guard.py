# Cell 3: SpectralLibraryAndRank1Guard.py — Streaming ±10 ppm Library Search, Rank-1 Guard & LOTUS Genus Lookup
import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

import GlobalDefines as GD

RDLogger.DisableLog("rdApp.*")


def _first_col(col_map: Dict[str, str], candidates: Sequence[str]) -> Optional[str]:
    return next((col_map[k] for k in candidates if k in col_map), None)


def normalize_adduct(adduct: Optional[str], ion_mode: Optional[str] = None) -> str:
    return GD.normalize_adduct(adduct, ion_mode)


def precursor_to_neutral_mass(precursor_mz: float, adduct: str) -> float:
    mult, delta, charge = GD.ADDUCT_TABLE.get(adduct, (1.0, GD.PROTON_MASS, 1))
    return max(0.0, (float(precursor_mz) * charge - delta) / max(1e-9, mult))


def ppm_error(obs: float, theo: float) -> float:
    return 1e6 if (obs <= 1e-6 or theo <= 1e-6) else abs(obs - theo) / theo * 1e6


def extract_peaks(row: Dict[str, Any], mz_col: Optional[str] = None, int_col: Optional[str] = None, max_peaks: int = GD.LIB_MAX_PEAKS) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extracts cleaned, sorted (m/z, intensity) arrays prioritizing CASMI 2026 competition
    columns (ms2_mzs, ms2_normalized_intensities) with fallback to mzs/intensities or peaks_mz/peaks_intensity.
    """
    mzs_raw = row.get(mz_col) if mz_col else None
    ins_raw = row.get(int_col) if int_col else None
    if mzs_raw is None:
        for k in GD.PEAK_MZ_COLS:
            if k in row and row[k] is not None:
                mzs_raw = row[k]
                break
    if ins_raw is None:
        for k in GD.PEAK_INT_COLS:
            if k in row and row[k] is not None:
                ins_raw = row[k]
                break
    m = GD.safe_array(mzs_raw)
    i = GD.safe_array(ins_raw)
    n = min(m.size, i.size)
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    m, i = m[:n], i[:n]
    mask = np.isfinite(m) & np.isfinite(i) & (m > 10.0) & (i > 0.0)
    m, i = m[mask], i[mask]
    if m.size > max_peaks:
        idx = np.argpartition(i, -max_peaks)[-max_peaks:]
        m, i = m[idx], i[idx]
    order = np.argsort(m)
    return m[order], i[order]


def _entropy_weight_normalize(ints: np.ndarray) -> np.ndarray:
    """Normalizes intensities to sum=1 and applies Li et al. (2021) FlashEntropy weighting when H(P) < 3."""
    p = np.maximum(ints.astype(np.float64), 0.0)
    s = float(np.sum(p))
    if s <= 1e-12:
        return np.zeros_like(p)
    p = p / s
    nz = p[p > 0.0]
    h = float(-np.sum(nz * np.log(nz)))
    if h < 3.0:
        w = 0.25 + 0.25 * h
        p = np.power(p, w)
        s2 = float(np.sum(p))
        if s2 > 1e-12:
            p = p / s2
    return p


def modified_cosine_and_flash_entropy(
    q_mz: np.ndarray, q_in: np.ndarray, q_prec: float,
    r_mz: np.ndarray, r_in: np.ndarray, r_prec: float,
) -> Tuple[float, float, int]:
    """Computes Modified Cosine and exact Li et al. (2021) FlashEntropy similarity in [0, 1]."""
    if q_mz.size == 0 or r_mz.size == 0:
        return 0.0, 0.0, 0
    qw, rw = np.sqrt(np.maximum(q_in, 0.0)), np.sqrt(np.maximum(r_in, 0.0))
    qn, rn = float(np.linalg.norm(qw)), float(np.linalg.norm(rw))
    if qn <= 1e-12 or rn <= 1e-12:
        return 0.0, 0.0, 0
    qw, rw = qw / qn, rw / rn
    qp = _entropy_weight_normalize(q_in)
    rp = _entropy_weight_normalize(r_in)
    shift = float(q_prec) - float(r_prec)
    tol = GD.LIB_PEAK_TOL_DA

    pairs = []
    for qi, qm in enumerate(q_mz):
        for target in (qm, qm - shift) if abs(shift) > tol else (qm,):
            lo = int(np.searchsorted(r_mz, target - tol, side="left"))
            hi = int(np.searchsorted(r_mz, target + tol, side="right"))
            for ri in range(lo, hi):
                pairs.append((float(qw[qi] * rw[ri]), qi, ri))
    if not pairs:
        return 0.0, 0.0, 0

    pairs.sort(key=lambda x: -x[0])
    used_q, used_r, cos_sum, mq_idx, mr_idx = set(), set(), 0.0, [], []
    for prod, qi, ri in pairs:
        if qi not in used_q and ri not in used_r:
            used_q.add(qi); used_r.add(ri)
            cos_sum += prod
            mq_idx.append(qi); mr_idx.append(ri)

    # Exact FlashEntropy similarity: (1/ln4) * sum_matched [ (p+q)ln(p+q) - p ln p - q ln q ]
    p_q = qp[mq_idx]
    p_r = rp[mr_idx]
    p_sum = p_q + p_r
    ent_gain = float(np.sum(
        p_sum * np.log(np.maximum(p_sum, 1e-12))
        - p_q * np.log(np.maximum(p_q, 1e-12))
        - p_r * np.log(np.maximum(p_r, 1e-12))
    ))
    flash_ent = float(np.clip(ent_gain / math.log(4.0), 0.0, 1.0))
    return float(np.clip(cos_sum, 0.0, 1.0)), flash_ent, len(mq_idx)


def _to_ce_ev_list(val: Any) -> List[float]:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return [20.0]
    if isinstance(val, (list, tuple, np.ndarray)):
        out = [float(x) for x in val if x is not None and math.isfinite(float(x))]
        return out or [20.0]
    try:
        return [float(val)]
    except Exception:
        return [20.0]


def load_queries_df(manifest: Dict[str, object]) -> pd.DataFrame:
    """Loads test.parquet using exact competition columns & preserves per-spectrum CLI payloads for Cell 6."""
    inp = manifest["inputs"]
    sub_path, test_path = inp["sample_submission"], inp["test_parquet"]
    ordered_ids = pd.read_csv(sub_path)["molecule_id"].astype(str).tolist() if sub_path and os.path.isfile(sub_path) else []
    if not test_path or not os.path.isfile(test_path):
        return pd.DataFrame({"molecule_id": ordered_ids})

    df = pd.read_parquet(test_path)
    cols = {c.lower(): c for c in df.columns}
    id_c = _first_col(cols, GD.MOL_ID_COLS) or df.columns[0]
    prec_c = _first_col(cols, GD.PRECURSOR_COLS)
    add_c = _first_col(cols, GD.ADDUCT_COLS)
    mode_c = _first_col(cols, GD.ION_MODE_COLS)
    inst_c = _first_col(cols, GD.INSTRUMENT_COLS)
    form_c = _first_col(cols, GD.FORMULA_COLS)
    mz_c = _first_col(cols, GD.PEAK_MZ_COLS)
    in_c = _first_col(cols, GD.PEAK_INT_COLS)
    ce_ev_c = _first_col(cols, GD.CE_EV_COLS)
    ce_orig_c = _first_col(cols, GD.CE_ORIG_COLS)
    ce_units_c = _first_col(cols, GD.CE_UNITS_COLS)

    grouped_rows = []
    for mid, grp in df.groupby(id_c, sort=False):
        r0 = grp.iloc[0]
        prec0 = float(r0[prec_c]) if prec_c and pd.notna(r0[prec_c]) else 0.0
        mode0 = GD.normalize_ion_mode(r0[mode_c] if mode_c and pd.notna(r0[mode_c]) else "positive")
        add0 = GD.normalize_adduct(r0[add_c] if add_c else None, mode0)
        form0 = str(r0[form_c]).strip() if form_c and pd.notna(r0[form_c]) else ""
        if form0.lower() in ("nan", "none"):
            form0 = ""

        all_m, all_i, spec_records = [], [], []
        for _, r in grp.iterrows():
            rd = r.to_dict()
            m, i = extract_peaks(rd, mz_c, in_c)
            p_mz = float(rd[prec_c]) if prec_c and pd.notna(rd.get(prec_c)) else prec0
            i_mode = GD.normalize_ion_mode(rd[mode_c] if mode_c and pd.notna(rd.get(mode_c)) else mode0)
            add = GD.normalize_adduct(rd.get(add_c) if add_c else None, i_mode)
            inst = GD.safe_str(rd.get(inst_c), "Q-TOF") if inst_c else "Q-TOF"
            ce_ev = GD.safe_ce_list(rd.get(ce_ev_c) if ce_ev_c else None, 20.0)
            ce_orig = GD.safe_str(rd.get(ce_orig_c), "") if ce_orig_c else ""
            ce_units = GD.normalize_ce_units(GD.safe_str(rd.get(ce_units_c), "eV") if ce_units_c else "eV")
            if m.size > 0:
                all_m.append(m)
                all_i.append(i / max(float(np.max(i)), 1e-9))
                spec_records.append({
                    "mz": np.round(m, 5).tolist(),
                    "it": np.round(i / max(float(np.max(i)), 1e-9), 5).tolist(),
                    "prec": float(p_mz),
                    "adduct": add,
                    "mode": i_mode,
                    "instrument": inst,
                    "ce_ev": ce_ev,
                    "ce": float(ce_ev[0]) if ce_ev else 20.0,
                    "ce_orig": ce_orig,
                    "ce_units": ce_units,
                })

        cm, ci = extract_peaks({"ms2_mzs": np.concatenate(all_m), "ms2_normalized_intensities": np.concatenate(all_i)}) if all_m else (np.empty(0), np.empty(0))
        grouped_rows.append({
            "molecule_id": str(mid),
            "precursor_mz": prec0,
            "neutral_mass": precursor_to_neutral_mass(prec0, add0),
            "adduct": add0,
            "ion_mode": mode0,
            "molecular_formula": form0,
            "ms2_mzs": cm.tolist(),
            "ms2_normalized_intensities": ci.tolist(),
            "spectra_json": json.dumps(spec_records),
        })

    qdf = pd.DataFrame(grouped_rows)
    if ordered_ids:
        qdf = pd.DataFrame({"molecule_id": ordered_ids}).merge(qdf, on="molecule_id", how="left")
    return qdf


def build_lotus_genus_lookup(lotus_genus_path: Optional[str]) -> int:
    """Loads lotus_structure_genus.parquet with normalized uppercase 14-char InChIKey14 keys into a fast JSON dict."""
    lookup: Dict[str, Dict[str, Any]] = {}
    if lotus_genus_path and os.path.isfile(lotus_genus_path) and not GD.is_path_blocked(lotus_genus_path):
        df = pd.read_parquet(lotus_genus_path)
        cols = {c.lower(): c for c in df.columns}
        ik_c = _first_col(cols, GD.IK14_COLS)
        if ik_c:
            n_sp_c = _first_col(cols, GD.LOTUS_SPECIES_COLS)
            n_rf_c = _first_col(cols, GD.LOTUS_REF_COLS)
            k_c = cols.get("kingdom")
            f_c = cols.get("family")
            iks = df[ik_c].astype(str).str.strip().str.upper().str[:14].tolist()
            n_sps = pd.to_numeric(df[n_sp_c], errors="coerce").fillna(0).astype(int).tolist() if n_sp_c else [0] * len(df)
            n_rfs = pd.to_numeric(df[n_rf_c], errors="coerce").fillna(0).astype(int).tolist() if n_rf_c else [0] * len(df)
            ks = df[k_c].fillna("").astype(str).tolist() if k_c else [""] * len(df)
            fs = df[f_c].fillna("").astype(str).tolist() if f_c else [""] * len(df)
            for ik, n_sp, n_rf, kg, fm in zip(iks, n_sps, n_rfs, ks, fs):
                if len(ik) < 14:
                    continue
                prev = lookup.get(ik)
                if prev is None or (n_rf, n_sp) > (prev["n_references"], prev["n_species"]):
                    lookup[ik] = {"n_species": int(n_sp), "n_references": int(n_rf), "kingdom": kg, "family": fm}
    with open(GD.CACHE_FILES["lotus_genus_lookup"], "w", encoding="utf-8") as f:
        json.dump(lookup, f)
    return len(lookup)


def stream_exact_mass_library_matches(qdf: pd.DataFrame, lib_paths: List[str]) -> Dict[str, Dict[str, dict]]:
    """
    Streams 2.54M-row train.parquet + cleared GNPS/MassBank in GD.STREAM_BATCH_ROWS chunks,
    filtering each chunk by exact precursor mass (+/- GD.MASS_TOL_PPM) in O(N log Q) with low RAM.
    """
    q_records = []
    for row in qdf.itertuples(index=False):
        q_prec = float(getattr(row, "precursor_mz", 0.0) or 0.0)
        q_nm = float(getattr(row, "neutral_mass", 0.0) or 0.0)
        q_mz = GD.safe_array(getattr(row, "ms2_mzs", None))
        q_in = GD.safe_array(getattr(row, "ms2_normalized_intensities", None))
        n_p = min(q_mz.size, q_in.size)
        q_mz, q_in = q_mz[:n_p], q_in[:n_p]
        if q_prec > 10.0 and q_mz.size >= 2:
            q_records.append((q_prec, q_nm, str(row.molecule_id), q_mz, q_in))
    q_records.sort(key=lambda x: x[0])
    q_precs = np.array([r[0] for r in q_records], dtype=np.float64)
    best_per_mol: Dict[str, Dict[str, dict]] = {str(m): {} for m in qdf["molecule_id"].tolist()}
    if q_precs.size == 0:
        return best_per_mol

    for path in lib_paths:
        if not path or not os.path.isfile(path) or GD.is_path_blocked(path) or not path.lower().endswith(".parquet"):
            continue
        pf = pq.ParquetFile(path)
        schema_cols = {c.lower(): c for c in pf.schema_arrow.names}
        smi_c = _first_col(schema_cols, GD.SMILES_COLS)
        mz_c = _first_col(schema_cols, GD.PEAK_MZ_COLS)
        in_c = _first_col(schema_cols, GD.PEAK_INT_COLS)
        prec_c = _first_col(schema_cols, GD.PRECURSOR_COLS)
        if not (smi_c and mz_c and in_c and prec_c):
            continue
        ik_c = _first_col(schema_cols, GD.IK14_COLS)
        form_c = _first_col(schema_cols, GD.FORMULA_COLS)
        lic_c = _first_col(schema_cols, GD.LICENSE_COLS)
        use_cols = list({c for c in (smi_c, mz_c, in_c, prec_c, ik_c, form_c, lic_c) if c})
        src_tag = "train_lib" if os.path.basename(path).lower() == "train.parquet" else f"ext_{os.path.splitext(os.path.basename(path))[0][:18]}"

        for batch in pf.iter_batches(batch_size=GD.STREAM_BATCH_ROWS, columns=use_cols):
            bdf = batch.to_pandas()
            if lic_c:
                bdf = bdf[bdf[lic_c].map(GD.is_license_allowed)]
            if len(bdf) == 0:
                continue
            r_precs = pd.to_numeric(bdf[prec_c], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            tol_da = np.maximum(0.005, r_precs * GD.MASS_TOL_PPM * 1e-6)
            lo_arr = np.searchsorted(q_precs, r_precs - tol_da, side="left")
            hi_arr = np.searchsorted(q_precs, r_precs + tol_da, side="right")
            hit_rows = np.where(hi_arr > lo_arr)[0]
            if hit_rows.size == 0:
                continue

            sub_df = bdf.iloc[hit_rows]
            for local_i, row_idx in enumerate(hit_rows):
                rd = sub_df.iloc[local_i].to_dict()
                smi = str(rd.get(smi_c) or "").strip()
                if not smi or smi.lower() == "nan":
                    continue
                r_mz, r_in = extract_peaks(rd, mz_c, in_c)
                if r_mz.size < 2:
                    continue
                r_prec = float(r_precs[row_idx])
                ik14 = str(rd.get(ik_c) or "").strip()[:14] if ik_c else ""
                form = str(rd.get(form_c) or "").strip() if form_c else ""
                emass = 0.0
                if len(ik14) < 14:
                    mol = Chem.MolFromSmiles(smi)
                    if mol is None:
                        continue
                    Chem.RemoveStereochemistry(mol)
                    smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
                    ik14 = Chem.MolToInchiKey(mol)[:14]
                    emass = float(Descriptors.ExactMolWt(mol))
                    form = form or str(rdMolDescriptors.CalcMolFormula(mol))

                for qi in range(int(lo_arr[row_idx]), int(hi_arr[row_idx])):
                    q_prec, q_nm, mid, q_mz, q_in = q_records[qi]
                    p_err = ppm_error(q_prec, r_prec)
                    if p_err > GD.MASS_TOL_PPM:
                        continue
                    mcos, fent, n_pk = modified_cosine_and_flash_entropy(q_mz, q_in, q_prec, r_mz, r_in, r_prec)
                    if max(mcos, fent) < GD.LIB_MIN_SIM_KEEP:
                        continue
                    comb = 0.55 * mcos + 0.45 * fent
                    prev = best_per_mol[mid].get(ik14)
                    if prev is None or comb > prev["comb"]:
                        best_per_mol[mid][ik14] = {
                            "molecule_id": mid, "ik14": ik14, "smiles": smi, "exact_mass": emass or q_nm,
                            "formula": form, "lib_mod_cos": mcos, "lib_flash_ent": fent,
                            "lib_matched_peaks": n_pk, "lib_is_direct_mass": 1, "ppm_error": p_err,
                            "comb": comb, "source": src_tag,
                        }
    return best_per_mol


def run_cell3_library_and_rank1_guard() -> None:
    if GD.SKIP_IF_CACHED and all(os.path.isfile(GD.CACHE_FILES[k]) for k in ("queries", "lib_candidates", "rank1_guard", "lotus_genus_lookup")):
        try:
            _gchk = pd.read_parquet(GD.CACHE_FILES["rank1_guard"])
            same_thr = (
                "guard_cos_min" in _gchk.columns
                and len(_gchk) > 0
                and abs(float(_gchk["guard_cos_min"].iloc[0]) - float(GD.RANK1_GUARD_COS_MIN)) < 1e-6
                and "guard_ppm_max" in _gchk.columns
                and abs(float(_gchk["guard_ppm_max"].iloc[0]) - float(GD.RANK1_GUARD_PPM_MAX)) < 1e-6
                and "guard_min_peaks" in _gchk.columns
                and int(_gchk["guard_min_peaks"].iloc[0]) == int(GD.RANK1_GUARD_MIN_PEAKS)
            )
            if same_thr:
                print("[Cell3] Reusing cached queries, library hits, Rank-1 Guard & LOTUS genus lookup.")
                return
            print("[Cell3] Rank-1 Guard thresholds changed; recomputing guard table...")
        except Exception:
            pass

    t0 = time.time()
    with open(GD.CACHE_FILES["env_manifest"], encoding="utf-8") as f:
        manifest = json.load(f)
    inp = manifest["inputs"]

    qdf = load_queries_df(manifest)
    qdf.to_parquet(GD.CACHE_FILES["queries"], index=False)
    n_lotus = build_lotus_genus_lookup(inp.get("lotus_genus_parquet"))

    lib_paths = ([inp["train_parquet"]] if inp.get("train_parquet") else []) + list(inp.get("cleared_gnps", [])) + list(inp.get("cleared_massbank", []))
    best_per_mol = stream_exact_mass_library_matches(qdf, lib_paths)

    cand_rows, guard_rows = [], []
    max_cos_list, max_ent_list = [], []
    n_pass_core = 0
    for mid in qdf["molecule_id"].astype(str).tolist():
        ranked = sorted(best_per_mol.get(mid, {}).values(), key=lambda d: -d["comb"])[: GD.LIB_TOP_K_PER_MOL]
        cand_rows.extend(ranked)
        guarded_ik, guarded_smi, guard_sc = "", "", 0.0
        if ranked:
            max_cos_list.append(max(d["lib_mod_cos"] for d in ranked))
            max_ent_list.append(max(d["lib_flash_ent"] for d in ranked))
        if GD.ENABLE_RANK1_GUARD and ranked:
            top1 = ranked[0]
            # Decoupled Rank-1 Guard: strict exact-mass high-cosine multi-peak gate (prevents stereoisomer/positional locks)
            if (
                top1["lib_mod_cos"] >= GD.RANK1_GUARD_COS_MIN
                and top1["ppm_error"] <= GD.RANK1_GUARD_PPM_MAX
                and top1["lib_matched_peaks"] >= GD.RANK1_GUARD_MIN_PEAKS
            ):
                n_pass_core += 1
                guarded_ik, guarded_smi, guard_sc = top1["ik14"], top1["smiles"], top1["comb"]
        guard_rows.append({
            "molecule_id": mid, "guarded_ik14": guarded_ik, "guarded_smiles": guarded_smi, "guard_score": guard_sc,
            "guard_cos_min": float(GD.RANK1_GUARD_COS_MIN), "guard_ppm_max": float(GD.RANK1_GUARD_PPM_MAX),
            "guard_min_peaks": int(GD.RANK1_GUARD_MIN_PEAKS),
        })

    lib_df = pd.DataFrame(cand_rows) if cand_rows else pd.DataFrame(columns=[
        "molecule_id", "ik14", "smiles", "exact_mass", "formula", "lib_mod_cos",
        "lib_flash_ent", "lib_matched_peaks", "lib_is_direct_mass", "ppm_error", "source"
    ])
    guard_df = pd.DataFrame(guard_rows)
    lib_df.to_parquet(GD.CACHE_FILES["lib_candidates"], index=False)
    guard_df.to_parquet(GD.CACHE_FILES["rank1_guard"], index=False)
    n_locked = int((guard_df["guarded_ik14"] != "").sum())
    print(
        f"[Cell3] Streaming library search done in {time.time() - t0:.1f}s | hits={len(lib_df):,} | "
        f"Rank-1 Guard={n_locked:,}/{len(guard_df):,} (core cos>={GD.RANK1_GUARD_COS_MIN:.2f}/ppm<={GD.RANK1_GUARD_PPM_MAX:.0f}/pk>={GD.RANK1_GUARD_MIN_PEAKS}: {n_pass_core:,}) | LOTUS_genus={n_lotus:,}"
    )
    if max_cos_list:
        pcts = [50, 75, 90, 95, 99, 100]
        c_p = np.percentile(max_cos_list, pcts)
        e_p = np.percentile(max_ent_list, pcts)
        print(
            "[Cell3] Max lib_mod_cos pcts (p50/p75/p90/p95/p99/max): "
            + " / ".join(f"{v:.3f}" for v in c_p)
        )
        print(
            "[Cell3] Max lib_flash_ent pcts (p50/p75/p90/p95/p99/max): "
            + " / ".join(f"{v:.3f}" for v in e_p)
        )


if __name__ == "__main__":
    run_cell3_library_and_rank1_guard()
