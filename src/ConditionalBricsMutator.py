# Cell 5: ConditionalBricsMutator.py — Conditional CPU RDKit BRICS & NP Motif Generator
import os
import time
from typing import Dict, List, Tuple

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, BRICS, Descriptors, rdMolDescriptors

import GlobalDefines as GD

RDLogger.DisableLog("rdApp.*")

_NP_REACTIONS: List[Tuple[str, float, object]] = []
for _name, _dm, _smarts in GD.NP_SMARTS_RULES:
    _rxn = AllChem.ReactionFromSmarts(_smarts)
    if _rxn is not None:
        _NP_REACTIONS.append((_name, _dm, _rxn))


def passes_chemistry_validity(mol) -> bool:
    if mol is None:
        return False
    try:
        Chem.SanitizeMol(mol)
        if "." in Chem.MolToSmiles(mol):
            return False
        for atom in mol.GetAtoms():
            if atom.GetNumRadicalElectrons() > 0 or abs(atom.GetFormalCharge()) > 1:
                return False
        rings = mol.GetRingInfo().AtomRings()
        if sum(1 for r in rings if len(r) == 3) > 2:
            return False
        for bond in mol.GetBonds():
            if bond.GetBondTypeAsDouble() >= 3.0 and bond.IsInRing():
                if any(len(r) <= 7 and bond.GetBeginAtomIdx() in r and bond.GetEndAtomIdx() in r for r in rings):
                    return False
        return True
    except Exception:
        return False


def generate_for_molecule(seed_smiles: List[str], target_mass: float, target_formula: str, existing_ik14: set) -> List[Dict[str, object]]:
    deadline = time.perf_counter() + (GD.BRICS_TIME_BUDGET_MS / 1000.0)
    tol_da = max(0.015, target_mass * GD.MASS_TOL_PPM * 1e-6 * 2.0)
    seed_mols = []
    for smi in seed_smiles[: GD.BRICS_TOP_K_SEEDS]:
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            seed_mols.append((m, float(Descriptors.ExactMolWt(m))))
    if not seed_mols:
        return []

    raw_products: List[Tuple[object, str]] = []
    for m, smass in seed_mols:
        if time.perf_counter() >= deadline:
            break
        needed_dm = target_mass - smass
        for rname, dm, rxn in _NP_REACTIONS:
            if abs(needed_dm - dm) > tol_da:
                continue
            try:
                for pset in rxn.RunReactants((m,))[:6]:
                    if pset:
                        raw_products.append((pset[0], f"np_{rname}"))
            except Exception:
                continue

    if time.perf_counter() < deadline:
        frags = set()
        for m, _ in seed_mols:
            try:
                frags.update(BRICS.BRICSDecompose(m, minFragmentSize=2))
            except Exception:
                continue
        frag_mols = [fm for fs in sorted(frags) if (fm := Chem.MolFromSmiles(fs)) is not None and 14.0 <= float(Descriptors.ExactMolWt(fm)) <= target_mass + 18.0]
        if len(frag_mols) >= 2:
            try:
                for idx, prod in enumerate(BRICS.BRICSBuild(frag_mols[: GD.BRICS_MAX_FRAGS], onlyCompleteMols=True, maxDepth=GD.BRICS_MAX_DEPTH)):
                    if idx >= GD.BRICS_MAX_BUILD_ITER or time.perf_counter() >= deadline:
                        break
                    raw_products.append((prod, "brics_recombine"))
            except Exception:
                pass

    accepted = []
    for pmol, tag in raw_products:
        if len(accepted) >= GD.BRICS_MAX_CANDS_PER_MOL:
            break
        if not passes_chemistry_validity(pmol):
            continue
        pmass = float(Descriptors.ExactMolWt(pmol))
        if abs(pmass - target_mass) / max(target_mass, 1e-6) * 1e6 > GD.MASS_TOL_PPM:
            continue
        pform = str(rdMolDescriptors.CalcMolFormula(pmol))
        if target_formula and pform != target_formula:
            continue
        Chem.RemoveStereochemistry(pmol)
        can = Chem.MolToSmiles(pmol, canonical=True, isomericSmiles=False)
        ik14 = Chem.MolToInchiKey(pmol)[:14]
        if not ik14 or ik14 in existing_ik14:
            continue
        existing_ik14.add(ik14)
        accepted.append({"ik14": ik14, "smiles": can, "exact_mass": pmass, "formula": pform, "source": tag, "is_brics_or_np": 1})
    return accepted


def run_cell5_conditional_brics() -> None:
    if GD.SKIP_IF_CACHED and os.path.isfile(GD.CACHE_FILES["brics_candidates"]):
        c5_mt = os.path.getmtime(GD.CACHE_FILES["brics_candidates"])
        c4_mt = os.path.getmtime(GD.CACHE_FILES["dreams_fpnet_candidates"]) if os.path.isfile(GD.CACHE_FILES["dreams_fpnet_candidates"]) else 0.0
        c3_mt = os.path.getmtime(GD.CACHE_FILES["rank1_guard"]) if os.path.isfile(GD.CACHE_FILES["rank1_guard"]) else 0.0
        if c5_mt >= max(c4_mt, c3_mt):
            print("[Cell5] Reusing cached conditional BRICS/NP candidates.")
            return
        print("[Cell5] Cached BRICS table predates updated Cell 3/4 caches; rebuilding...")

    t0 = time.time()
    qdf = pd.read_parquet(GD.CACHE_FILES["queries"])
    lib_df = pd.read_parquet(GD.CACHE_FILES["lib_candidates"])
    ret_df = pd.read_parquet(GD.CACHE_FILES["dreams_fpnet_candidates"])
    guard_df = pd.read_parquet(GD.CACHE_FILES["rank1_guard"]).set_index("molecule_id")

    pubchem105m_active = bool(
        len(ret_df)
        and "source" in ret_df.columns
        and ret_df["source"].astype(str).str.startswith(("pubchem_105m", "curated_")).any()
    )
    lib_groups = {k: g for k, g in lib_df.groupby("molecule_id")} if len(lib_df) else {}
    ret_groups = {k: g for k, g in ret_df.groupby("molecule_id")} if len(ret_df) else {}

    out_rows, n_triggered, n_skipped_pubchem = [], 0, 0
    if GD.ENABLE_CONDITIONAL_BRICS:
        for qrow in qdf.itertuples(index=False):
            mid = str(qrow.molecule_id)
            nmass = float(getattr(qrow, "neutral_mass", 0.0) or 0.0)
            q_form = str(getattr(qrow, "molecular_formula", "") or "")
            if nmass <= 1.0 or (mid in guard_df.index and str(guard_df.loc[mid, "guarded_ik14"])):
                continue

            lg, rg = lib_groups.get(mid), ret_groups.get(mid)
            pc_hits = int(
                rg["source"].astype(str).str.startswith(("pubchem_105m", "curated_")).sum()
            ) if (rg is not None and len(rg) and "source" in rg.columns) else 0
            if pubchem105m_active and (not GD.ENABLE_BRICS_WHEN_PUBCHEM105M) and pc_hits >= GD.BRICS_PUBCHEM_MIN_HITS:
                n_skipped_pubchem += 1
                continue

            existing_ik, seeds, top_conf = set(), [], 0.0
            if lg is not None and len(lg):
                existing_ik.update(lg["ik14"].astype(str).tolist())
                seeds.extend(lg["smiles"].astype(str).tolist())
                top_conf = max(top_conf, float((0.55 * lg["lib_mod_cos"] + 0.45 * lg["lib_flash_ent"]).max()))
            if rg is not None and len(rg):
                existing_ik.update(rg["ik14"].astype(str).tolist())
                seeds.extend(rg["smiles"].astype(str).tolist())
                top_conf = max(top_conf, float(rg["fpnet_sim"].max()))

            if len(existing_ik) >= GD.TOP_K_SUBMISSION and top_conf >= GD.CONFIDENCE_TRIGGER:
                continue

            n_triggered += 1
            for item in generate_for_molecule(seeds, nmass, q_form, existing_ik):
                item["molecule_id"] = mid
                out_rows.append(item)

    out_df = pd.DataFrame(out_rows) if out_rows else pd.DataFrame(columns=[
        "molecule_id", "ik14", "smiles", "exact_mass", "formula", "source", "is_brics_or_np"
    ])
    out_df.to_parquet(GD.CACHE_FILES["brics_candidates"], index=False)
    print(
        f"[Cell5] Conditional BRICS/NP complete in {time.time() - t0:.1f}s | "
        f"pubchem105m_active={pubchem105m_active} (skipped_pc={n_skipped_pubchem}) | "
        f"triggered={n_triggered}/{len(qdf)} | generated={len(out_df):,}"
    )


if __name__ == "__main__":
    run_cell5_conditional_brics()
