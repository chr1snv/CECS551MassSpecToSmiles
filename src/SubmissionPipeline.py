# Cell 8: SubmissionPipeline.py — Rank-1 Guard, Exact-Mass Backfill, RDKit Sanitize & submission.csv
import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

import GlobalDefines as GD

RDLogger.DisableLog("rdApp.*")
_LARGEST_FRAG = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)


def sanitize_concise_2d_smiles(smiles: str) -> Tuple[str, str]:
    """Guarantees valid single-component canonical 2D SMILES and 14-char InChIKey14."""
    s = str(smiles or "").strip()
    if not s:
        return "", ""
    try:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            return "", ""
        if "." in s:
            mol = _LARGEST_FRAG.choose(mol)
        Chem.RemoveStereochemistry(mol)
        can = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        ik = Chem.MolToInchiKey(mol)
        if not can or "." in can or not ik or len(ik) < 14:
            return "", ""
        return can, ik[:14]
    except Exception:
        return "", ""


def build_backfill_mass_index(manifest: Dict[str, object]) -> Tuple[np.ndarray, List[str]]:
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
        if not (smi_c and mass_c):
            continue
        sub = df.head(GD.MAX_CATALOG_ROWS_PER_DB)[[smi_c, mass_c]].copy()
        sub.columns = ["smiles", "exact_mass"]
        sub["exact_mass"] = pd.to_numeric(sub["exact_mass"], errors="coerce").fillna(0.0)
        frames.append(sub[sub["exact_mass"] > 1.0])
    if not frames:
        return np.empty(0, dtype=np.float64), []
    cat = pd.concat(frames, ignore_index=True).sort_values("exact_mass", kind="mergesort")
    return cat["exact_mass"].to_numpy(dtype=np.float64), cat["smiles"].astype(str).tolist()


def run_cell8_submission_pipeline() -> None:
    t0 = time.time()
    with open(GD.CACHE_FILES["env_manifest"], encoding="utf-8") as f:
        manifest = json.load(f)

    qdf = pd.read_parquet(GD.CACHE_FILES["queries"])
    rdf = pd.read_parquet(GD.CACHE_FILES["ranked_candidates"])
    gdf = pd.read_parquet(GD.CACHE_FILES["rank1_guard"]).set_index("molecule_id")
    pc_store = GD.open_pubchem_mmap_store(manifest["inputs"])
    bf_masses, bf_smiles = build_backfill_mass_index(manifest) if pc_store is None else (np.empty(0, dtype=np.float64), [])

    ranked_by_mol = {str(k): g.sort_values("final_score", ascending=False) for k, g in rdf.groupby("molecule_id")} if len(rdf) else {}
    out_rows, n_guard, n_backfilled, min_k = [], 0, 0, GD.TOP_K_SUBMISSION

    for qrow in qdf.itertuples(index=False):
        mid = str(qrow.molecule_id)
        nmass = float(getattr(qrow, "neutral_mass", 0.0) or 0.0)
        chosen: List[str] = []
        seen_ik = set()

        def _add(smi: str) -> None:
            if len(chosen) >= GD.TOP_K_SUBMISSION:
                return
            can, ik14 = sanitize_concise_2d_smiles(smi)
            if can and ik14 and ik14 not in seen_ik:
                seen_ik.add(ik14)
                chosen.append(can)

        if mid in gdf.index and str(gdf.loc[mid, "guarded_smiles"]):
            _add(str(gdf.loc[mid, "guarded_smiles"]))
            if chosen:
                n_guard += 1

        grp = ranked_by_mol.get(mid)
        if grp is not None:
            for smi in grp["smiles"].astype(str).tolist():
                _add(smi)
                if len(chosen) >= GD.TOP_K_SUBMISSION:
                    break

        if len(chosen) < GD.TOP_K_SUBMISSION:
            n_backfilled += 1
            if pc_store is not None and nmass > 1.0:
                for tol_ppm in GD.BACKFILL_WIDEN_PPMS:
                    if len(chosen) >= GD.TOP_K_SUBMISSION:
                        break
                    b_idxs, _, _, _, _, _, _ = pc_store.score_and_prefilter(nmass, None, tol_ppm=tol_ppm, top_k=80, max_window_rows=500)
                    for b_i in b_idxs:
                        _add(pc_store.decode_smiles(int(b_i)))
                        if len(chosen) >= GD.TOP_K_SUBMISSION:
                            break
            elif bf_masses.size > 0 and nmass > 1.0:
                for tol_ppm in GD.BACKFILL_WIDEN_PPMS:
                    if len(chosen) >= GD.TOP_K_SUBMISSION:
                        break
                    tol_da = nmass * tol_ppm * 1e-6
                    lo = int(np.searchsorted(bf_masses, nmass - tol_da, side="left"))
                    hi = int(np.searchsorted(bf_masses, nmass + tol_da, side="right"))
                    for smi in bf_smiles[lo : min(hi, lo + 80)]:
                        _add(smi)
                        if len(chosen) >= GD.TOP_K_SUBMISSION:
                            break

        for smi in GD.STATIC_FALLBACK_SMILES:
            if len(chosen) >= GD.TOP_K_SUBMISSION:
                break
            _add(smi)

        min_k = min(min_k, len(chosen))
        out_rows.append({"molecule_id": mid, "smiles": ";".join(chosen[: GD.TOP_K_SUBMISSION])})

    sub_df = pd.DataFrame(out_rows, columns=["molecule_id", "smiles"])
    sub_df.to_csv(GD.SUBMISSION_PATH, index=False)
    print(f"[Cell8] Wrote {len(sub_df):,} rows to {GD.SUBMISSION_PATH} in {time.time() - t0:.1f}s | "
          f"Rank-1 Guard={n_guard:,} | Backfilled={n_backfilled:,} | Min guesses/mol={min_k}")
    assert len(sub_df) == len(qdf), "Row count mismatch against test queries!"
    assert int(sub_df.isna().sum().sum()) == 0, "Null values detected in submission.csv!"
    print(sub_df.head(5).to_string(index=False))


if __name__ == "__main__":
    run_cell8_submission_pipeline()
