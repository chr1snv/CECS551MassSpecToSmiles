# Cell 6: ForwardSimulators.py — Tautomer IK14 Pool + Subprocess CLI ICEBERG 2.1 / GLACIER + Subformula Physics
import json
import math
import os
import re
import subprocess
import sys
import time
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

import GlobalDefines as GD

RDLogger.DisableLog("rdApp.*")
_FORMULA_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
_TAUT_ENUM = rdMolStandardize.TautomerEnumerator()
_TAUT_ENUM.SetMaxTautomers(GD.TAUTOMER_MAX_COUNT)
_TAUT_ENUM.SetMaxTransforms(GD.TAUTOMER_MAX_TRANSFORMS)
_LARGEST_FRAG = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
_NL_ARR = np.asarray(GD.COMMON_NEUTRAL_LOSSES, dtype=np.float64)


def parse_formula(formula: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for el, n in _FORMULA_RE.findall(str(formula or "").strip()):
        counts[el] = counts.get(el, 0) + (int(n) if n else 1)
    return counts


def compute_rdb(formula: str) -> float:
    c = parse_formula(formula)
    hal = c.get("F", 0) + c.get("Cl", 0) + c.get("Br", 0) + c.get("I", 0)
    return float(c.get("C", 0) + c.get("Si", 0)) - 0.5 * float(c.get("H", 0) + hal) + 0.5 * float(c.get("N", 0) + c.get("P", 0)) + 1.0


@lru_cache(maxsize=262144)
def canonicalize_tautomer_2d(smiles: str) -> Tuple[Optional[str], Optional[str], float, str, float]:
    s = str(smiles or "").strip()
    if not s:
        return None, None, 0.0, "", 0.0
    try:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            return None, None, 0.0, "", 0.0
        if "." in s:
            mol = _LARGEST_FRAG.choose(mol)
        Chem.RemoveStereochemistry(mol)
        if mol.GetNumHeavyAtoms() <= 90:
            try:
                tm = _TAUT_ENUM.Canonicalize(mol)
                if tm is not None:
                    mol = tm
            except Exception:
                pass
        Chem.RemoveStereochemistry(mol)
        can = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        ik = Chem.MolToInchiKey(mol)
        if not can or "." in can or not ik or len(ik) < 14:
            return None, None, 0.0, "", 0.0
        form = str(rdMolDescriptors.CalcMolFormula(mol))
        return can, ik[:14], float(Descriptors.ExactMolWt(mol)), form, compute_rdb(form)
    except Exception:
        return None, None, 0.0, "", 0.0


@lru_cache(maxsize=65536)
def _subformula_core_masses(formula: str) -> np.ndarray:
    cnt = parse_formula(formula)
    if not cnt:
        return np.empty(0, dtype=np.float64)
    c_arr = np.arange(0, min(cnt.get("C", 0), 36) + 1, dtype=np.float64) * GD.ATOMIC_MASSES["C"]
    o_arr = np.arange(0, min(cnt.get("O", 0), 14) + 1, dtype=np.float64) * GD.ATOMIC_MASSES["O"]
    n_arr = np.arange(0, min(cnt.get("N", 0), 8) + 1, dtype=np.float64) * GD.ATOMIC_MASSES["N"]
    core = (c_arr[:, None, None] + o_arr[None, :, None] + n_arr[None, None, :]).ravel()
    for el, cap in (("S", 3), ("P", 2), ("F", 2), ("Cl", 2), ("Br", 2)):
        m = min(cnt.get(el, 0), cap)
        if m > 0:
            core = (core[:, None] + (np.arange(0, m + 1, dtype=np.float64) * GD.ATOMIC_MASSES[el])[None, :]).ravel()
    if core.size > GD.SUBFORMULA_MAX_CORES:
        core = np.unique(np.round(core, 5))[: GD.SUBFORMULA_MAX_CORES]
    return np.sort(core)


def subformula_explainability(q_mz: np.ndarray, q_in: np.ndarray, q_prec: float, formula: str, ion_mode: str) -> Tuple[float, float, int]:
    if q_mz.size == 0 or not formula:
        return 0.0, 0.0, 0
    if q_mz.size > GD.SUBFORMULA_MAX_PEAKS:
        idx = np.argpartition(q_in, -GD.SUBFORMULA_MAX_PEAKS)[-GD.SUBFORMULA_MAX_PEAKS:]
        q_mz, q_in = q_mz[idx], q_in[idx]
    tot = float(np.sum(q_in))
    if tot <= 1e-12:
        return 0.0, 0.0, 0
    cores = _subformula_core_masses(formula)
    if cores.size == 0:
        return 0.0, 0.0, 0
    h_max = parse_formula(formula).get("H", 0) + 2
    h_mass = GD.ATOMIC_MASSES["H"]
    is_neg = "neg" in str(ion_mode or "pos").lower() or str(ion_mode).strip() == "-"
    neutral_frags = q_mz + GD.PROTON_MASS if is_neg else q_mz - GD.PROTON_MASS

    explained = np.zeros(q_mz.size, dtype=bool)
    tol = GD.SUBFORMULA_TOL_DA
    for i, nf in enumerate(neutral_frags):
        if nf < 12.0:
            continue
        lo = int(np.searchsorted(cores, nf - h_max * h_mass - tol, side="left"))
        hi = int(np.searchsorted(cores, nf + tol, side="right"))
        if hi <= lo:
            continue
        rem = nf - cores[lo:hi]
        nh = np.rint(rem / h_mass)
        ok = (nh >= 0) & (nh <= h_max)
        if np.any(ok) and np.any(np.abs(rem[ok] - nh[ok] * h_mass) <= tol):
            explained[i] = True

    nl_match = np.any(np.abs((q_prec - q_mz)[:, None] - _NL_ARR[None, :]) <= tol, axis=1)
    return float(np.sum(q_in[explained]) / tot), float(np.sum(q_in[nl_match]) / tot), int(np.sum(explained))


def _normalize_cli_spectrum(spec: Dict[str, Any], fallback_prec: float = 0.0, fallback_add: str = "[M+H]+", fallback_mode: str = "positive") -> Optional[Dict[str, Any]]:
    """Normalizes a single MS/MS spectrum dict to match ice_runner.py / gl_runner.py expectations."""
    mzs = GD.safe_array(spec.get("mz"))
    its = GD.safe_array(spec.get("it"))
    n_p = min(mzs.size, its.size)
    if n_p == 0:
        return None
    mzs, its = mzs[:n_p], its[:n_p]
    mx = float(np.max(its))
    if mx > 1e-9:
        its = its / mx
    mode = GD.normalize_ion_mode(spec.get("mode", fallback_mode))
    adduct = GD.normalize_adduct(spec.get("adduct", fallback_add), mode)
    prec = float(spec.get("prec", fallback_prec) or fallback_prec)
    ce_raw = spec.get("ce_ev", spec.get("ce", [20.0]))
    if isinstance(ce_raw, (list, tuple, np.ndarray)):
        ce_ev = [float(x) for x in ce_raw if x is not None and math.isfinite(float(x))] or [20.0]
    else:
        try:
            ce_ev = [float(ce_raw)] if math.isfinite(float(ce_raw)) else [20.0]
        except Exception:
            ce_ev = [20.0]
    ce_orig = "" if spec.get("ce_orig") is None else str(spec.get("ce_orig")).strip()
    ce_units = GD.normalize_ce_units(spec.get("ce_units"))
    inst = str(spec.get("instrument") or "Q-TOF").strip()
    return {
        "mz": np.round(mzs, 5).tolist(),
        "it": np.round(its, 5).tolist(),
        "prec": prec,
        "adduct": adduct,
        "mode": mode,
        "instrument": inst,
        "ce_ev": ce_ev,
        "ce": float(ce_ev[0]),
        "ce_orig": ce_orig,
        "ce_units": ce_units,
    }


def run_cli_forward_simulator(
    name: str,
    cmd: List[str],
    out_json_path: str,
    timeout_sec: int,
    payload_cands: Optional[Dict[str, List[str]]] = None,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    """
    Executes ice_runner.py or gl_runner.py in an isolated subprocess (passing GD.FWD_CLI_EXTRA_ARGS: --site none --any-rdkit).
    Returns (by_smiles, by_ik14): {mid: {canonical_smiles: score}} and {mid: {ik14: score}}.
    Reads and prints {out_json_path}.meta.json + stderr if 0 entries are scored.
    """
    t0 = time.time()
    print(f"[Cell6][{name}] Launching CLI subprocess: {' '.join(cmd)}")
    res_rc, res_err, res_out = 0, "", ""
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
        res_rc, res_err, res_out = res.returncode, res.stderr or "", res.stdout or ""
        if res_rc != 0:
            print(f"[Cell6][{name}] CLI exited {res_rc}: {(res_err or res_out)[-800:]}")
    except subprocess.TimeoutExpired as te:
        res_err = (te.stderr.decode("utf-8", "ignore") if isinstance(te.stderr, bytes) else str(te.stderr or ""))
        print(f"[Cell6][{name}] CLI reached timeout ({timeout_sec}s); reading partial outputs if present.")
    except Exception as e:
        res_err = str(e)
        print(f"[Cell6][{name}] CLI invocation error: {e}")

    by_smi: Dict[str, Dict[str, float]] = {}
    by_ik: Dict[str, Dict[str, float]] = {}
    if not os.path.isfile(out_json_path):
        print(f"[Cell6][{name}] Output JSON not found at {out_json_path}; skipping merge.")
    else:
        try:
            with open(out_json_path, encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict) and isinstance(raw.get("scores"), dict):
                raw = raw["scores"]
            elif isinstance(raw, dict) and isinstance(raw.get("results"), dict):
                raw = raw["results"]

            for mid, entry in (raw.items() if isinstance(raw, dict) else []):
                mid_s = str(mid)
                s_map: Dict[str, float] = {}
                ik_map: Dict[str, float] = {}
                pairs_iter: List[Tuple[str, Any]] = []
                if isinstance(entry, dict):
                    pairs_iter = list(entry.items())
                elif isinstance(entry, list) and payload_cands and mid_s in payload_cands:
                    pairs_iter = list(zip(payload_cands[mid_s], entry))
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
                    s_map[s_raw] = max(s_map.get(s_raw, fv), fv)
                    can, ik14, _, _, _ = canonicalize_tautomer_2d(s_raw)
                    if can:
                        s_map[can] = max(s_map.get(can, fv), fv)
                    if ik14:
                        ik_map[ik14] = max(ik_map.get(ik14, fv), fv)
                if s_map:
                    by_smi[mid_s] = s_map
                    by_ik[mid_s] = ik_map
        except Exception as e:
            print(f"[Cell6][{name}] Failed parsing {out_json_path}: {e}")

    n_vals = sum(len(v) for v in by_ik.values())
    print(f"[Cell6][{name}] Parsed {len(by_ik):,} molecules ({n_vals:,} scored entries) in {time.time() - t0:.1f}s")

    # Immediate diagnostics when 0 entries are scored so schema/adduct/runtime issues are visible
    if n_vals == 0:
        meta_path = f"{out_json_path}.meta.json"
        if os.path.isfile(meta_path):
            try:
                with open(meta_path, encoding="utf-8") as mf:
                    print(f"[Cell6][{name}][DIAG] {meta_path}: {mf.read()[:1200]}")
            except Exception as me:
                print(f"[Cell6][{name}][DIAG] Could not read {meta_path}: {me}")
        else:
            print(f"[Cell6][{name}][DIAG] No meta file at {meta_path}")
        if res_err.strip():
            print(f"[Cell6][{name}][DIAG] stderr tail:\n{res_err.strip()[-1000:]}")
        elif res_out.strip():
            print(f"[Cell6][{name}][DIAG] stdout tail:\n{res_out.strip()[-1000:]}")
    return by_smi, by_ik


def run_cell6_forward_simulators() -> None:
    t0 = time.time()
    with open(GD.CACHE_FILES["env_manifest"], encoding="utf-8") as f:
        manifest = json.load(f)
    hw, inp = manifest["hardware"], manifest["inputs"]
    ret_df = pd.read_parquet(GD.CACHE_FILES["dreams_fpnet_candidates"])
    ret_has_pc = all(c in ret_df.columns for c in GD.PUBCHEM_PRIOR_COLS)
    ret_has_nonzero_pc = bool(ret_has_pc and len(ret_df) and float(ret_df["pc_lpmid"].abs().max()) > 0.0)
    ret_has_logit = "fpnet_logit_score" in ret_df.columns
    ret_has_bayes = "fpnet_bayes_score" in ret_df.columns

    if GD.SKIP_IF_CACHED and os.path.isfile(GD.CACHE_FILES["pooled_scored"]):
        c6_mt = os.path.getmtime(GD.CACHE_FILES["pooled_scored"])
        c4_mt = os.path.getmtime(GD.CACHE_FILES["dreams_fpnet_candidates"]) if os.path.isfile(GD.CACHE_FILES["dreams_fpnet_candidates"]) else 0.0
        c3_mt = os.path.getmtime(GD.CACHE_FILES["rank1_guard"]) if os.path.isfile(GD.CACHE_FILES["rank1_guard"]) else 0.0
        is_fresh = c6_mt >= max(c4_mt, c3_mt)
        cached_c6 = pd.read_parquet(GD.CACHE_FILES["pooled_scored"]) if is_fresh else pd.DataFrame()
        has_ice = (not GD.ENABLE_ICEBERG) or (len(cached_c6) > 0 and int(cached_c6["iceberg_score"].notna().sum()) > 0)
        has_gl = (not GD.ENABLE_GLACIER) or (len(cached_c6) > 0 and int(cached_c6["glacier_score"].notna().sum()) > 0)
        has_logit = (not ret_has_logit) or ("fpnet_logit_score" in cached_c6.columns)
        has_bayes = (not ret_has_bayes) or ("fpnet_bayes_score" in cached_c6.columns)
        has_pc = (not ret_has_pc) or (
            all(c in cached_c6.columns for c in GD.PUBCHEM_PRIOR_COLS)
            and ((not ret_has_nonzero_pc) or float(cached_c6["pc_lpmid"].abs().max()) > 0.0)
        )
        if is_fresh and len(cached_c6) > 0 and has_ice and has_gl and has_pc and has_logit and has_bayes:
            print("[Cell6] Reusing cached forward-simulated candidate table.")
            return
        print("[Cell6] Cached pooled table is stale or missing forward scores/priors/fpnet_bayes_score; rebuilding...")

    device_flag = str(hw.get("device", "cuda"))
    qdf = pd.read_parquet(GD.CACHE_FILES["queries"])
    lib_df = pd.read_parquet(GD.CACHE_FILES["lib_candidates"])
    brc_df = pd.read_parquet(GD.CACHE_FILES["brics_candidates"])
    pc_store = GD.open_pubchem_mmap_store(inp)

    # Load Rank-1 Guard locked molecule_ids so GPU forward simulators skip already-locked molecules
    guarded_mids = set()
    if GD.SKIP_RANK1_GUARD_IN_FWD_SIM and os.path.isfile(GD.CACHE_FILES["rank1_guard"]):
        gdf = pd.read_parquet(GD.CACHE_FILES["rank1_guard"])
        if len(gdf) and "guarded_smiles" in gdf.columns:
            guarded_mids = set(
                gdf.loc[gdf["guarded_smiles"].fillna("").astype(str).str.strip() != "", "molecule_id"].astype(str).tolist()
            )

    # 1) Merge & deduplicate onto tautomer-canonical 2D InChIKey14 per molecule_id
    pools: Dict[str, Dict[str, dict]] = {str(m): {} for m in qdf["molecule_id"].tolist()}

    def _merge(mid: str, smi: str, src: str, updates: dict) -> None:
        if mid not in pools:
            return
        can, ik14, emass, form, rdb = canonicalize_tautomer_2d(smi)
        if not ik14:
            return
        ik14 = GD.normalize_ik14(ik14)
        rec = pools[mid].get(ik14)
        if rec is None:
            rec = {
                "molecule_id": mid, "ik14": ik14, "smiles": can, "exact_mass": emass, "formula": form, "rdb": rdb,
                "lib_mod_cos": 0.0, "lib_flash_ent": 0.0, "lib_matched_peaks": 0, "lib_is_direct_mass": 0,
                "dreams_sim": 0.0, "fpnet_sim": 0.0, "fpnet_bayes_score": 0.0, "fpnet_logit_score": 0.0, "retrieval_rank": 9999, "is_brics_or_np": 0,
                "pc_lpmid": 0.0, "pc_lotus_refs": 0.0, "pc_np": 0.0, "pc_lsynonyms": 0.0, "pc_n_vendors": 0.0,
                "sources": set(), "iceberg_score": float("nan"), "glacier_score": float("nan"),
                "subformula_explained_int": 0.0, "subformula_nl_ratio": 0.0, "subformula_peaks": 0,
            }
            pools[mid][ik14] = rec
        rec["sources"].add(src)
        for k, v in updates.items():
            if k == "retrieval_rank":
                rec[k] = min(rec[k], int(v))
            elif k in ("lib_is_direct_mass", "is_brics_or_np", "lib_matched_peaks"):
                rec[k] = max(rec[k], int(v))
            elif k in ("fpnet_logit_score", "fpnet_bayes_score"):
                fv = float(v)
                rec[k] = fv if rec[k] == 0.0 else max(float(rec[k]), fv)
            else:
                rec[k] = max(float(rec[k]), float(v))

    for r in lib_df.itertuples(index=False):
        _merge(str(r.molecule_id), str(r.smiles), str(r.source), {
            "lib_mod_cos": r.lib_mod_cos, "lib_flash_ent": r.lib_flash_ent,
            "lib_matched_peaks": r.lib_matched_peaks, "lib_is_direct_mass": int(bool(r.lib_is_direct_mass)),
        })
    for r in ret_df.itertuples(index=False):
        b_val = float(getattr(r, "fpnet_bayes_score", getattr(r, "fpnet_logit_score", 0.0)) or 0.0)
        upd = {
            "dreams_sim": r.dreams_sim, "fpnet_sim": r.fpnet_sim,
            "fpnet_bayes_score": b_val,
            "fpnet_logit_score": float(getattr(r, "fpnet_logit_score", b_val) or 0.0),
            "retrieval_rank": r.retrieval_rank,
        }
        for pc_c in GD.PUBCHEM_PRIOR_COLS:
            if hasattr(r, pc_c):
                upd[pc_c] = float(getattr(r, pc_c) or 0.0)
        _merge(str(r.molecule_id), str(r.smiles), str(r.source), upd)
    for r in brc_df.itertuples(index=False):
        _merge(str(r.molecule_id), str(r.smiles), str(r.source), {"is_brics_or_np": 1})

    # Attach PubChem 105.87M priors to library/BRICS-only candidates that were not already scored in Cell 4
    if pc_store is not None:
        for mid_pool in pools.values():
            for rec in mid_pool.values():
                if rec["pc_lpmid"] == 0.0 and rec["pc_lsynonyms"] == 0.0 and rec["pc_n_vendors"] == 0.0 and rec["exact_mass"] > 1.0:
                    hit = pc_store.lookup_exact_smiles(rec["exact_mass"], rec["smiles"], q_fp=None, tol_ppm=5.0, max_scan=1500)
                    if hit is not None:
                        for pc_c, pc_v in hit[2].items():
                            rec[pc_c] = max(float(rec[pc_c]), float(pc_v))

    # 2) Build strictly normalized CLI input payload (in.json) excluding Rank-1 Guard locked molecules
    in_payload: List[Dict[str, Any]] = []
    payload_cands: Dict[str, List[str]] = {}
    n_skipped_guard = 0
    for qrow in qdf.itertuples(index=False):
        mid = str(qrow.molecule_id)
        if mid in guarded_mids:
            n_skipped_guard += 1
            continue
        cands = list(pools[mid].values())
        if not cands:
            continue
        w = GD.FWD_SHORTLIST_WEIGHTS
        scored_b = sorted(float(c["fpnet_bayes_score"]) for c in cands if float(c["fpnet_bayes_score"]) != 0.0)
        b_lo = scored_b[0] if scored_b else 0.0
        b_span = max((scored_b[-1] - b_lo), 1e-6) if len(scored_b) > 1 else 1.0
        def _shortlist_key(c: dict) -> float:
            is_cur = 1.0 if any(str(s).startswith("curated_") for s in c["sources"]) else 0.0
            fb = float(c["fpnet_bayes_score"])
            fp_norm = ((fb - b_lo) / b_span) if (fb != 0.0 and len(scored_b) > 1) else (0.5 if fb != 0.0 else 0.0)
            return (
                w["lib"] * max(c["lib_mod_cos"], c["lib_flash_ent"])
                + w["curated"] * is_cur
                + w["pc_np"] * (1.0 if float(c["pc_np"]) > 0.0 else 0.0)
                + w["pc_lpmid"] * min(max(float(c["pc_lpmid"]), 0.0), 5.0) / 5.0
                + w["pc_lotus_refs"] * min(math.log1p(max(float(c["pc_lotus_refs"]), 0.0)), 4.0) / 4.0
                + w["pc_lsynonyms"] * min(max(float(c["pc_lsynonyms"]), 0.0), 5.0) / 5.0
                + w["fpnet"] * fp_norm
                + w["brics"] * float(c["is_brics_or_np"])
                + w["rank"] / (1.0 + float(c["retrieval_rank"]))
            )
        cands.sort(key=lambda c: -_shortlist_key(c))
        top_cands = cands[: GD.FWD_TOP_K]
        unique_smiles = list(dict.fromkeys(c["smiles"] for c in top_cands if c["smiles"]))
        if not unique_smiles:
            continue

        q_prec = float(getattr(qrow, "precursor_mz", 0.0) or 0.0)
        q_mode = GD.normalize_ion_mode(getattr(qrow, "ion_mode", "positive"))
        q_add = GD.normalize_adduct(getattr(qrow, "adduct", None), q_mode)
        raw_list = json.loads(str(getattr(qrow, "spectra_json", "[]") or "[]"))
        spectra_clean = []
        for s in (raw_list if isinstance(raw_list, list) else []):
            ns = _normalize_cli_spectrum(s, q_prec, q_add, q_mode)
            if ns is not None:
                spectra_clean.append(ns)
        if not spectra_clean:
            ns = _normalize_cli_spectrum({
                "mz": getattr(qrow, "ms2_mzs", None),
                "it": getattr(qrow, "ms2_normalized_intensities", None),
                "prec": q_prec, "adduct": q_add, "mode": q_mode,
                "instrument": "Q-TOF", "ce_ev": [20.0], "ce_orig": "", "ce_units": "eV",
            }, q_prec, q_add, q_mode)
            if ns is not None:
                spectra_clean.append(ns)
        if spectra_clean:
            in_payload.append({"mid": mid, "cands": unique_smiles, "spectra": spectra_clean})
            payload_cands[mid] = unique_smiles

    print(
        f"[Cell6] Forward CLI queue: {len(in_payload):,} uncertain mols "
        f"(skipped {n_skipped_guard:,} Rank-1 Guard locked mols -> ~{100.0 * n_skipped_guard / max(1, len(in_payload) + n_skipped_guard):.1f}% GPU savings)"
    )

    in_json = GD.CACHE_FILES["fwd_in_json"]
    out_ice_json = GD.CACHE_FILES["fwd_out_ice_json"]
    out_gl_json = GD.CACHE_FILES["fwd_out_gl_json"]
    if GD.SITE_DIR and str(GD.SITE_DIR).strip().lower() != "none":
        os.makedirs(GD.SITE_DIR, exist_ok=True)
    with open(in_json, "w", encoding="utf-8") as f:
        json.dump(in_payload, f)

    # 3) Run ICEBERG 2.1 & GLACIER subprocess CLIs with --site none --any-rdkit (use Kaggle Python 3.13 + RDKit 2026 directly)
    iceberg_dir = inp.get("iceberg_dir")
    glacier_dir = inp.get("glacier_dir")
    ice_smi, ice_ik = {}, {}
    gl_smi, gl_ik = {}, {}

    if GD.ENABLE_ICEBERG and iceberg_dir and os.path.isfile(os.path.join(iceberg_dir, "ice_runner.py")) and in_payload:
        ice_cmd = [
            sys.executable, os.path.join(iceberg_dir, "ice_runner.py"),
            iceberg_dir, in_json, out_ice_json,
            "--device", device_flag,
            "--budget", str(GD.ICE_BUDGET_SEC),
            *GD.FWD_CLI_EXTRA_ARGS,
        ]
        ice_smi, ice_ik = run_cli_forward_simulator("ICEBERG_2.1", ice_cmd, out_ice_json, GD.ICE_BUDGET_SEC + GD.FWD_SUBPROCESS_GRACE_SEC, payload_cands)

    if GD.ENABLE_GLACIER and glacier_dir and os.path.isfile(os.path.join(glacier_dir, "gl_runner.py")) and in_payload:
        gl_cmd = [
            sys.executable, os.path.join(glacier_dir, "gl_runner.py"),
            glacier_dir, in_json, out_gl_json,
            "--device", device_flag,
            "--budget", str(GD.GL_BUDGET_SEC),
            *GD.FWD_CLI_EXTRA_ARGS,
        ]
        gl_smi, gl_ik = run_cli_forward_simulator("GLACIER", gl_cmd, out_gl_json, GD.GL_BUDGET_SEC + GD.FWD_SUBPROCESS_GRACE_SEC, payload_cands)

    # 4) Merge CLI scores by canonical SMILES + InChIKey14 fallback + vectorized subformula physics
    flat_rows = []
    for qrow in qdf.itertuples(index=False):
        mid = str(qrow.molecule_id)
        q_mz = GD.safe_array(getattr(qrow, "ms2_mzs", None))
        q_in = GD.safe_array(getattr(qrow, "ms2_normalized_intensities", None))
        n_p = min(q_mz.size, q_in.size)
        q_mz, q_in = q_mz[:n_p], q_in[:n_p]
        q_prec = float(getattr(qrow, "precursor_mz", 0.0) or 0.0)
        ion_mode = GD.normalize_ion_mode(getattr(qrow, "ion_mode", "positive"))
        im_s, im_ik = ice_smi.get(mid, {}), ice_ik.get(mid, {})
        gm_s, gm_ik = gl_smi.get(mid, {}), gl_ik.get(mid, {})

        for c in pools[mid].values():
            smi, ik = c["smiles"], c["ik14"]
            if smi in im_s:
                c["iceberg_score"] = im_s[smi]
            elif ik in im_ik:
                c["iceberg_score"] = im_ik[ik]
            if smi in gm_s:
                c["glacier_score"] = gm_s[smi]
            elif ik in gm_ik:
                c["glacier_score"] = gm_ik[ik]
            if q_mz.size > 0 and c["formula"]:
                exp_r, nl_r, n_pk = subformula_explainability(q_mz, q_in, q_prec, c["formula"], ion_mode)
                c["subformula_explained_int"], c["subformula_nl_ratio"], c["subformula_peaks"] = exp_r, nl_r, n_pk
            c["source_consensus_count"] = len(c["sources"])
            c["sources_joined"] = "|".join(sorted(c["sources"]))
            del c["sources"]
            flat_rows.append(c)

    out_df = pd.DataFrame(flat_rows)
    out_df.to_parquet(GD.CACHE_FILES["pooled_scored"], index=False)
    n_ice = int(out_df["iceberg_score"].notna().sum()) if len(out_df) else 0
    n_gl = int(out_df["glacier_score"].notna().sum()) if len(out_df) else 0
    print(f"[Cell6] Forward CLI + subformula physics done in {time.time() - t0:.1f}s | rows={len(out_df):,} | ICEBERG_scored={n_ice:,} | GLACIER_scored={n_gl:,}")


if __name__ == "__main__":
    run_cell6_forward_simulators()
