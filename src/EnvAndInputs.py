# Cell 2: EnvAndInputs.py — Single-Pass Indexed Scanner, Auto Internet Detection & FingerprintIndex Verification
import fnmatch
import hashlib
import json
import os
import socket
import sys
import time
import urllib.request
import warnings
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module=r"(lightgbm|sklearn|torch|pytorch_lightning|lightning|pyarrow|pandas|numpy)")

from tqdm.auto import tqdm

import GlobalDefines as GD


def is_internet_enabled(timeout_s: float = GD.INTERNET_PROBE_TIMEOUT_S) -> bool:
    """Fast <=2s connectivity probe to auto-switch Online-Build (train+export) vs Offline-Submission (<3s cached LGBM)."""
    for host, port in GD.INTERNET_PROBE_TARGETS:
        try:
            with socket.create_connection((host, port), timeout=timeout_s):
                return True
        except OSError:
            continue
    try:
        req = urllib.request.Request(GD.INTERNET_PROBE_URL, headers={"User-Agent": "CASMI26-v9"})
        with urllib.request.urlopen(req, timeout=timeout_s):
            return True
    except Exception:
        return False


def build_single_pass_file_index(roots: List[str]) -> Tuple[List[str], Dict[str, List[str]]]:
    """Walks SCAN_ROOTS ([/kaggle/working, /kaggle/input]) ONCE (<0.2s), skipping GD.BLOCKED_DIR_TOKENS, returning (all_files, basename_lower -> [paths])."""
    all_files: List[str] = []
    by_name: Dict[str, List[str]] = {}
    visited = set()
    tmp_real = os.path.realpath(GD.TMP_ROOT)

    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        stack: List[Tuple[str, int]] = [(root, 0)]
        while stack:
            cur, depth = stack.pop()
            if depth > GD.MAX_WALK_DEPTH or GD.is_path_blocked(cur):
                continue
            try:
                rcur = os.path.realpath(cur)
            except OSError:
                continue
            if rcur in visited or rcur == tmp_real:
                continue
            visited.add(rcur)
            try:
                entries = sorted(os.scandir(cur), key=lambda e: e.name)
            except OSError:
                continue
            for entry in entries:
                if GD.is_path_blocked(entry.path):
                    continue
                try:
                    if entry.is_dir(follow_symlinks=True):
                        if not entry.name.startswith(".") and entry.name not in ("__pycache__", "node_modules"):
                            stack.append((entry.path, depth + 1))
                    elif entry.is_file(follow_symlinks=True):
                        all_files.append(entry.path)
                        by_name.setdefault(entry.name.lower(), []).append(entry.path)
                except OSError:
                    continue
    return all_files, by_name


def match_pattern_in_index(pattern: str, all_files: List[str], by_name: Dict[str, List[str]]) -> List[str]:
    """Resolves a GD.ASSET_PATTERNS glob pattern in O(1) for exact filenames, honoring multi-segment parent paths like **/casmi/fpnet.py."""
    norm_pat = str(pattern).replace("\\", "/").lower()
    rel_pat = norm_pat[3:] if norm_pat.startswith("**/") else norm_pat.lstrip("/")
    base_pat = os.path.basename(rel_pat)
    has_wild = any(ch in base_pat for ch in ("*", "?", "["))
    if not has_wild:
        cands = [p for p in by_name.get(base_pat, []) if not GD.is_path_blocked(p)]
    else:
        cands = [p for p in all_files if not GD.is_path_blocked(p) and fnmatch.fnmatch(os.path.basename(p).lower(), base_pat)]
    if "/" in rel_pat:
        suffix = "/" + rel_pat
        if any(ch in rel_pat for ch in ("*", "?", "[")):
            return [p for p in cands if fnmatch.fnmatch(p.replace("\\", "/").lower(), "*" + suffix)]
        return [p for p in cands if p.replace("\\", "/").lower().endswith(suffix)]
    return cands


def detect_hardware_profile() -> Dict[str, object]:
    vram_gb, gpu_name, num_gpus = 0.0, "CPU", 0
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = float(props.total_memory) / (1024 ** 3)
            gpu_name = str(props.name)
            num_gpus = int(torch.cuda.device_count())
    except Exception:
        pass
    return GD.resolve_vram_profile(vram_gb, gpu_name, num_gpus)


def _file_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(GD.DREAMS_DOWNLOAD_CHUNK_BYTES), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_dreams_checkpoint(dreams_hits: List[str], allow_download: bool = True) -> Optional[str]:
    """Offline-first DreaMS loader using single-pass index hits (/kaggle/working & /kaggle/input) -> Zenodo MD5 stream only when online."""
    blocked_names = {b.lower() for b in GD.DREAMS_BLOCKED_FILENAMES}
    for p in dreams_hits:
        bn = os.path.basename(p).lower()
        if bn not in blocked_names and not GD.is_path_blocked(p) and os.path.isfile(p):
            print(f"[Cell2][DreaMS] Found offline {GD.DREAMS_CKPT_FILENAME} (<1s): {p}")
            return p

    if not GD.USE_MSG_WEIGHTS or not allow_download:
        if not allow_download:
            print("[Cell2][DreaMS] Offline submission mode & no local ssl_model.ckpt; skipping Zenodo download.")
        return None

    tmp_out = GD.DREAMS_WORK_CKPT + ".part"
    try:
        req = urllib.request.Request(GD.DREAMS_ZENODO_URL, headers={"User-Agent": "CASMI26-v9"})
        with urllib.request.urlopen(req, timeout=GD.DREAMS_DOWNLOAD_TIMEOUT_SEC) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            with open(tmp_out, "wb") as out_f, tqdm(total=total, unit="B", unit_scale=True, desc="DreaMS ssl_model.ckpt") as pbar:
                while True:
                    buf = resp.read(GD.DREAMS_DOWNLOAD_CHUNK_BYTES)
                    if not buf:
                        break
                    out_f.write(buf)
                    pbar.update(len(buf))
        got_md5 = _file_md5(tmp_out)
        if got_md5 != GD.DREAMS_EXPECTED_MD5:
            print(f"[Cell2][DreaMS] MD5 mismatch (got {got_md5}, expected {GD.DREAMS_EXPECTED_MD5}); discarding partial file.")
            os.remove(tmp_out)
            return None
        os.replace(tmp_out, GD.DREAMS_WORK_CKPT)
        print(f"[Cell2][DreaMS] Downloaded & verified ssl_model.ckpt (MD5={got_md5})")
        return GD.DREAMS_WORK_CKPT
    except Exception as e:
        if os.path.isfile(tmp_out):
            os.remove(tmp_out)
        print(f"[Cell2][DreaMS] Offline or download unavailable ({e}); proceeding with fallback embeddings.")
        return None


def register_native_sys_paths(iceberg_dir: Optional[str], glacier_dir: Optional[str], extra_dirs: Optional[List[str]] = None) -> List[str]:
    """Adds ICEBERG 2.1, GLACIER shim/src, FingerprintIndex module dir, and casmi.fpnet source directories to sys.path."""
    added: List[str] = []
    for base in (iceberg_dir, glacier_dir):
        if not base or not os.path.isdir(base):
            continue
        for sub in ("shim", "src", ""):
            cand = os.path.join(base, sub) if sub else base
            if os.path.isdir(cand) and cand not in sys.path:
                sys.path.insert(0, cand)
                added.append(cand)
    for d in (extra_dirs or []):
        if d and os.path.isdir(d) and d not in sys.path:
            sys.path.insert(0, d)
            added.append(d)
    return added


def _pick_best_fp_index_json(candidates: List[str]) -> Optional[str]:
    """Selects the PubChem FingerprintIndex INDEX.json (preferring parent dirs with pubchem collection / fingerprints-*.bin)."""
    if not candidates:
        return None
    scored = []
    for p in candidates:
        d = os.path.dirname(p)
        sc = 0
        if "pubchem" in p.lower() or "tier" in p.lower():
            sc += 5
        if os.path.isfile(os.path.join(d, "fingerprints-000.bin")):
            sc += 10
        if os.path.isfile(os.path.join(d, GD.PUBCHEM_FP_INDEX_MODULE)):
            sc += 4
        try:
            with open(p, encoding="utf-8") as jf:
                txt = jf.read(4096).lower()
            if GD.PUBCHEM_FP_COLLECTION in txt or "fingerprints" in txt:
                sc += 8
        except Exception:
            pass
        scored.append((sc, -len(p), p))
    scored.sort(reverse=True)
    return scored[0][2]


def discover_inputs(all_files: List[str], by_name: Dict[str, List[str]], internet_enabled: bool = True) -> Dict[str, object]:
    """Resolves every asset & parent directory strictly from GD.ASSET_PATTERNS over the single-pass index (zero hardcoded dirs)."""
    def _hits(pat_key: str) -> List[str]:
        return match_pattern_in_index(GD.ASSET_PATTERNS[pat_key], all_files, by_name)

    cache_real = os.path.realpath(GD.CACHE_DIR)
    work_real = os.path.realpath(GD.WORKING_DIR)

    def _in_local_cache(path: str) -> bool:
        try:
            rp = os.path.realpath(path)
            return rp == cache_real or rp.startswith(cache_real + os.sep)
        except OSError:
            return False

    fp_index_json = _pick_best_fp_index_json(_hits("fp_index_json"))
    fp_index_dir = os.path.dirname(fp_index_json) if fp_index_json else None

    pc_mass_hits = _hits("pc_mass")
    pc_mass_hits.sort(key=lambda p: (-(int(os.path.isfile(os.path.join(os.path.dirname(p), "pc_off.npy"))) + int(os.path.isfile(os.path.join(os.path.dirname(p), "pc_smiles.npy")))), len(p)))
    pc_tier_dir = os.path.dirname(pc_mass_hits[0]) if pc_mass_hits else None

    pc_lpmid_hits = _hits("pc_lpmid")
    pc_priors_dir = os.path.dirname(pc_lpmid_hits[0]) if pc_lpmid_hits else pc_tier_dir

    fp_mod_hits = _hits("fp_index_module")
    fp_mod_hits.sort(key=lambda p: (0 if (fp_index_dir and os.path.dirname(p) == fp_index_dir) else 1, len(p)))
    fp_index_module = fp_mod_hits[0] if fp_mod_hits else None

    casmi_fpnet_hits = [p for p in _hits("casmi_fpnet") if not _in_local_cache(p)]
    casmi_fpnet_hits.sort(key=lambda p: (0 if "casmi26-v3-models" in p.lower() else 1, len(p)))
    casmi_fpnet_py = casmi_fpnet_hits[0] if casmi_fpnet_hits else None
    casmi_code_dir = os.path.dirname(os.path.dirname(casmi_fpnet_py)) if casmi_fpnet_py else None

    ice_hits = _hits("iceberg_runner")
    iceberg_runner = ice_hits[0] if ice_hits else None
    iceberg_dir = os.path.dirname(iceberg_runner) if iceberg_runner else None

    gl_hits = _hits("glacier_runner")
    glacier_runner = gl_hits[0] if gl_hits else None
    glacier_dir = os.path.dirname(glacier_runner) if glacier_runner else None

    mi_hits = _hits("model_inputs_json")
    model_inputs_json = mi_hits[0] if mi_hits else None

    # Auto-discover **/lgbm_v9_bundle.pkl across /kaggle/working and /kaggle/input (zero hardcoded paths)
    bundle_hits = [p for p in _hits("lgbm_bundle") if os.path.isfile(p) and os.path.getsize(p) > 0]
    bundle_hits.sort(key=lambda p: (0 if os.path.realpath(p).startswith(work_real + os.sep) else 1, -os.path.getmtime(p), len(p)))
    lgbm_bundle = bundle_hits[0] if bundle_hits else None

    lotus_hits = [p for p in _hits("lotus_genus") if not _in_local_cache(p)]
    np_hits = [p for p in _hits("np_table") if not _in_local_cache(p)]
    pclite_hits = [p for p in _hits("pubchemlite_annotations") if not _in_local_cache(p)]
    struct_hits = [p for p in _hits("structures_folds") if not _in_local_cache(p)]
    fpnet_ckpts = [p for p in _hits("fpnet_ckpts") if not _in_local_cache(p)]

    manifest: Dict[str, object] = {
        "comp_dir": None,
        "sample_submission": None,
        "test_parquet": None,
        "train_parquet": None,
        "structures_parquet": struct_hits[0] if struct_hits else None,
        "natural_products_parquet": np_hits[0] if np_hits else None,
        "pubchemlite_annotations_parquet": pclite_hits[0] if pclite_hits else None,
        "lotus_genus_parquet": lotus_hits[0] if lotus_hits else None,
        "fp_index_json": fp_index_json,
        "fp_index_dir": fp_index_dir,
        "fp_index_module": fp_index_module,
        "casmi_fpnet_py": casmi_fpnet_py,
        "casmi_code_dir": casmi_code_dir,
        "pc_tier_dir": pc_tier_dir,
        "pc_priors_dir": pc_priors_dir,
        "pubchem_prior_dir": pc_tier_dir,  # backward-compatible alias
        "model_inputs_json": model_inputs_json,
        "lgbm_bundle": lgbm_bundle,
        "lgbm_bundle_candidates": bundle_hits,
        "cleared_gnps": [],
        "cleared_massbank": [],
        "dreams_ckpt": resolve_dreams_checkpoint(_hits("dreams_ckpt"), allow_download=internet_enabled),
        "fpnet_ckpts": fpnet_ckpts,
        "fpnet_src_dirs": [casmi_code_dir] if casmi_code_dir else [],
        "candidate_catalogs": [],
        "iceberg_dir": iceberg_dir,
        "iceberg_runner": iceberg_runner,
        "iceberg_fuse": None,
        "glacier_dir": glacier_dir,
        "glacier_runner": glacier_runner,
        "glacier_fuse": None,
    }

    # 1) Competition directory anchored by sample_submission.csv + test.parquet
    comp_cands = []
    for p in by_name.get("sample_submission.csv", []):
        if _in_local_cache(p):
            continue
        d = os.path.dirname(p)
        sc = 1 + (10 if os.path.isfile(os.path.join(d, "test.parquet")) else 0) + (5 if os.path.isfile(os.path.join(d, "train.parquet")) else 0)
        comp_cands.append((sc, d))
    if comp_cands:
        comp_cands.sort(key=lambda x: (-x[0], len(x[1])))
        cdir = comp_cands[0][1]
        manifest["comp_dir"] = cdir
        manifest["sample_submission"] = os.path.join(cdir, "sample_submission.csv")
        for key, fn in (("test_parquet", "test.parquet"), ("train_parquet", "train.parquet"), ("structures_parquet", GD.STRUCTURES_FILENAME)):
            fp = os.path.join(cdir, fn)
            if os.path.isfile(fp):
                manifest[key] = fp

    if not manifest["test_parquet"]:
        t_hits = [p for p in by_name.get("test.parquet", []) if not _in_local_cache(p)]
        if t_hits:
            manifest["test_parquet"] = t_hits[0]
    if not manifest["train_parquet"]:
        tr_hits = [p for p in by_name.get("train.parquet", []) if not _in_local_cache(p)]
        if tr_hits:
            manifest["train_parquet"] = tr_hits[0]

    # 2) Auxiliary fuse hooks, FPNet fallback checkpoints/src, cleared GNPS/MassBank, and fallback catalogs
    for p in all_files:
        if GD.is_path_blocked(p) or _in_local_cache(p):
            continue
        bn = os.path.basename(p).lower()
        pl = p.lower()

        if bn == "fuse.py" and (iceberg_dir and p.startswith(iceberg_dir) or "iceberg" in pl):
            manifest["iceberg_fuse"] = p
        elif bn == "gl_fuse.py":
            manifest["glacier_fuse"] = p

        if not fpnet_ckpts and any(h in pl for h in GD.FPNET_DATASET_HINTS) and bn.endswith((".ckpt", ".pt", ".pth")):
            manifest["fpnet_ckpts"].append(p)
        if bn.endswith(".py") and ("casmi/fpnet" in pl.replace("\\", "/") or (any(h in pl for h in GD.FPNET_SRC_HINTS) and "fpnet" in bn)):
            norm_p = p.replace("\\", "/")
            manifest["fpnet_src_dirs"].append(norm_p.split("/casmi/")[0] if "/casmi/" in norm_p else os.path.dirname(p))

        if bn.endswith(".parquet") and p not in (manifest["test_parquet"], manifest["train_parquet"]):
            if any(h in pl for h in GD.CLEARED_GNPS_HINTS):
                manifest["cleared_gnps"].append(p)
            elif any(h in pl for h in GD.CLEARED_MASSBANK_HINTS):
                manifest["cleared_massbank"].append(p)

        if bn.endswith((".parquet", ".csv", ".tsv", ".feather")) and any(k in pl for k in GD.CANDIDATE_DB_KEYWORDS):
            if bn not in (GD.LOTUS_GENUS_FILENAME, GD.STRUCTURES_FILENAME) and p not in (manifest["test_parquet"], manifest["train_parquet"]):
                manifest["candidate_catalogs"].append(p)

    manifest["fpnet_ckpts"] = sorted(set(manifest["fpnet_ckpts"]))[: GD.FPNET_N_FOLDS]
    manifest["fpnet_src_dirs"] = sorted(set(manifest["fpnet_src_dirs"]))
    manifest["cleared_gnps"] = sorted(set(manifest["cleared_gnps"]))
    manifest["cleared_massbank"] = sorted(set(manifest["cleared_massbank"]))
    manifest["candidate_catalogs"] = sorted(set(manifest["candidate_catalogs"]))
    return manifest


def run_cell2_env_and_inputs() -> Dict[str, object]:
    t0 = time.time()
    roots = [r for r in GD.SCAN_ROOTS if os.path.isdir(r)]
    cwd_in = os.path.abspath("kaggle/input")
    if os.path.isdir(cwd_in) and os.path.realpath(cwd_in) not in {os.path.realpath(r) for r in roots}:
        roots.append(cwd_in)

    internet_enabled = is_internet_enabled(GD.INTERNET_PROBE_TIMEOUT_S)
    is_submission_run = not internet_enabled

    t_scan = time.time()
    all_files, by_name = build_single_pass_file_index(roots)
    scan_sec = round(time.time() - t_scan, 3)

    hw = detect_hardware_profile()
    inputs = discover_inputs(all_files, by_name, internet_enabled=internet_enabled)
    extra_sys = list(inputs.get("fpnet_src_dirs") or [])
    if inputs.get("casmi_code_dir"):
        extra_sys.insert(0, str(inputs["casmi_code_dir"]))
    if inputs.get("fp_index_module"):
        extra_sys.append(os.path.dirname(str(inputs["fp_index_module"])))
    sys_added = register_native_sys_paths(inputs.get("iceberg_dir"), inputs.get("glacier_dir"), extra_sys)

    # Verify FingerprintIndex(resolved["fp_index_dir"], collection="pubchem") & native casmi.fpnet right here!
    casmi_fpnet_verified = GD.import_casmi_fpnet(inputs.get("casmi_code_dir")) is not None
    fp_idx_verified, fp_idx_bits, fp_idx_err = False, 0, ""
    pc_store = GD.open_pubchem_mmap_store(inputs)
    if pc_store is not None:
        fp_idx_bits = int(pc_store.n_bits)
        if pc_store.has_fp_index:
            try:
                import numpy as _np
                p_fp, _, st = pc_store.fetch_native_fingerprints(_np.asarray([0], dtype=_np.int64))
                fp_idx_verified = bool(p_fp is not None and st is not None and p_fp.shape[0] == 1)
            except Exception as e:
                fp_idx_err = str(e)
        else:
            fp_idx_err = "FingerprintIndex not instantiated"

    import rdkit
    payload = {
        "version": GD.VERSION,
        "path_mode": GD.PATHS["mode"],
        "internet_enabled": bool(internet_enabled),
        "IS_SUBMISSION_RUN": bool(is_submission_run),
        "rdkit_version": str(getattr(rdkit, "__version__", "preinstalled")),
        "hardware": hw,
        "scan_files": len(all_files),
        "scan_sec": scan_sec,
        "fp_index_verified": fp_idx_verified,
        "casmi_fpnet_verified": casmi_fpnet_verified,
        "sys_paths_added": sys_added,
        "inputs": inputs,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(GD.CACHE_FILES["env_manifest"], "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    mode_lbl = "OFFLINE_SUBMISSION (cached <3s LGBM)" if is_submission_run else "ONLINE_BUILD (5-fold CV + train + LaTeX)"
    print(f"[Cell2] Mode={mode_lbl} | internet={internet_enabled} | IS_SUBMISSION_RUN={is_submission_run} | lgbm_bundle={inputs['lgbm_bundle']}")
    print(f"[Cell2] Single-pass scan: {len(all_files):,} files across {len(roots)} roots in {scan_sec:.3f}s | RDKit={payload['rdkit_version']} | HW={hw['gpu_name']} ({hw['tier']})")
    print(
        f"[Cell2] Resolved dirs -> fp_index_dir={inputs['fp_index_dir']} | pc_tier_dir={inputs['pc_tier_dir']} | "
        f"pc_priors_dir={inputs['pc_priors_dir']} | casmi_code_dir={inputs['casmi_code_dir']} (native_fpnet={casmi_fpnet_verified})"
    )
    print(
        f"[Cell2] FingerprintIndex(collection={GD.PUBCHEM_FP_COLLECTION}) verified={fp_idx_verified} (bits={fp_idx_bits}"
        f"{', err=' + fp_idx_err if fp_idx_err else ''})"
    )
    print(
        f"[Cell2] ICEBERG={bool(inputs['iceberg_runner'])} | GLACIER={bool(inputs['glacier_runner'])} | "
        f"DreaMS={bool(inputs['dreams_ckpt'])} | FPNet={len(inputs['fpnet_ckpts'])} (src={len(inputs['fpnet_src_dirs'])}) | "
        f"GNPS={len(inputs['cleared_gnps'])} | MassBank={len(inputs['cleared_massbank'])} | "
        f"LOTUS_genus={bool(inputs['lotus_genus_parquet'])} | NP_table={bool(inputs['natural_products_parquet'])}"
    )
    return payload


if __name__ == "__main__":
    run_cell2_env_and_inputs()
