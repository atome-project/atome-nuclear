#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Convert OpenMC HDF5 continuous-energy nuclide files into a SHA-256-sealed
Schema 3.0.0-ce bundle (bundle.h5 + bundle.sha256 + manifest.json) directly
loadable by `atome_continuous_mc::data::bundle::Hdf5BundleReader`.

Usage:
  python3 scripts/convert_openmc_h5_to_schema3ce.py \
      --openmc-dir /path/to/jeff33_h5 \
      --out-dir /path/to/schema3ce_bundle \
      [--nuclides Pu239,Pu240,U235,U238,O16,Na23,Fe56,B10,Li6,Li7,Pb208,W184,Be9,Cr52] \
      [--temps 293.6,600,900,1500,2500] \
      [--dry-run]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys
from typing import Dict, List, Optional, Tuple

SCHEMA_VERSION = "3.0.0-ce"
DOPPLER_MIN_K = 293.6
DOPPLER_MAX_K = 2500.0
KB_EV_PER_K = 8.617333262145e-5

ELEMENT_Z: Dict[str, int] = {
    "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8,
    "F": 9, "Ne": 10, "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15,
    "S": 16, "Cl": 17, "Ar": 18, "K": 19, "Ca": 20, "Sc": 21, "Ti": 22,
    "V": 23, "Cr": 24, "Mn": 25, "Fe": 26, "Co": 27, "Ni": 28, "Cu": 29,
    "Zn": 30, "Ga": 31, "Ge": 32, "As": 33, "Se": 34, "Br": 35, "Kr": 36,
    "Rb": 37, "Sr": 38, "Y": 39, "Zr": 40, "Nb": 41, "Mo": 42, "Tc": 43,
    "Ru": 44, "Rh": 45, "Pd": 46, "Ag": 47, "Cd": 48, "In": 49, "Sn": 50,
    "Sb": 51, "Te": 52, "I": 53, "Xe": 54, "Cs": 55, "Ba": 56, "La": 57,
    "Ce": 58, "Pr": 59, "Nd": 60, "Pm": 61, "Sm": 62, "Eu": 63, "Gd": 64,
    "Tb": 65, "Dy": 66, "Ho": 67, "Er": 68, "Tm": 69, "Yb": 70, "Lu": 71,
    "Hf": 72, "Ta": 73, "W": 74, "Re": 75, "Os": 76, "Ir": 77, "Pt": 78,
    "Au": 79, "Hg": 80, "Tl": 81, "Pb": 82, "Bi": 83, "Th": 90, "Pa": 91,
    "U": 92, "Np": 93, "Pu": 94, "Am": 95, "Cm": 96, "Bk": 97, "Cf": 98,
}

DEFAULT_NUCLIDES = [
    "Pu239", "Pu240", "Pu241", "U235", "U238", "O16", "Na23", "Fe56",
    "B10", "Cr52", "Li6", "Li7", "Pb208", "W184", "Be9",
]

NUC_RE = re.compile(r"^([A-Z][a-z]?)(\d{1,3})(?:_m(\d)|m(\d))?$")


def parse_nuclide_stem(stem: str) -> Tuple[int, int, int, str]:
    """Parse e.g. 'Pu239' or 'Am242_m1' into (Z, A, state, '94_239_0')."""
    clean = stem.replace("-", "")
    m = NUC_RE.match(clean)
    if not m:
        raise ValueError(f"cannot parse nuclide name '{stem}'")
    sym = m.group(1)
    if sym not in ELEMENT_Z:
        raise ValueError(f"unknown element symbol '{sym}' in '{stem}'")
    z = ELEMENT_Z[sym]
    a = int(m.group(2))
    state = int(m.group(3) or m.group(4) or 0)
    return z, a, state, f"{z}_{a}_{state}"


def find_openmc_h5(openmc_dir: pathlib.Path, nuc: str) -> Optional[pathlib.Path]:
    """Locate an OpenMC HDF5 file for `nuc` (supports common naming styles)."""
    candidates = [
        f"{nuc}.h5",
        f"{nuc.replace('-', '')}.h5",
        f"{nuc.replace('_', '')}.h5",
    ]
    for name in candidates:
        p = openmc_dir / name
        if p.is_file():
            return p
    for p in sorted(openmc_dir.rglob("*.h5")):
        if p.stem.replace("-", "").replace("_", "").lower() == nuc.replace("-", "").replace("_", "").lower():
            return p
    return None


def parse_temp_label(label: str) -> Optional[float]:
    m = re.match(r"^(\d+(?:\.\d+)?)K$", label)
    if not m:
        return None
    val = float(m.group(1))
    if DOPPLER_MIN_K <= val <= DOPPLER_MAX_K:
        return val
    return None


def select_temp_keys(available: List[str], targets: Optional[List[float]]) -> List[Tuple[str, float]]:
    parsed = []
    for k in available:
        tv = parse_temp_label(k)
        if tv is not None:
            parsed.append((k, tv))
    parsed.sort(key=lambda pair: pair[1])
    if not parsed or not targets:
        return parsed
    chosen: List[Tuple[str, float]] = []
    seen = set()
    for tgt in targets:
        best = min(parsed, key=lambda pair: abs(pair[1] - tgt))
        if best[0] not in seen:
            seen.add(best[0])
            chosen.append(best)
    chosen.sort(key=lambda pair: pair[1])
    return chosen


def write_sha256_and_manifest(out_dir: pathlib.Path, bundle_path: pathlib.Path, n_nuclides: int, n_grid: int) -> str:
    h = hashlib.sha256()
    with bundle_path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 16)
            if not chunk:
                break
            h.update(chunk)
    digest = h.hexdigest()
    (out_dir / "bundle.sha256").write_text(f"{digest}\n", encoding="utf-8")
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "bundle_file": bundle_path.name,
        "bundle_sha256": digest,
        "source": "openmc_h5_converter",
        "nuclide_count": n_nuclides,
        "union_grid_len": n_grid,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return digest


def convert_bundle(
    openmc_dir: pathlib.Path,
    out_dir: pathlib.Path,
    nuclides: List[str],
    targets: Optional[List[float]],
    dry_run: bool,
) -> int:
    found: List[Tuple[str, pathlib.Path, Tuple[int, int, int, str]]] = []
    missing: List[str] = []
    for nuc in nuclides:
        p = find_openmc_h5(openmc_dir, nuc)
        if p is None:
            missing.append(nuc)
            continue
        parsed = parse_nuclide_stem(nuc)
        found.append((nuc, p, parsed))

    if dry_run:
        print(f"=== DRY RUN: OpenMC HDF5 -> Schema {SCHEMA_VERSION} ===")
        print(f"openmc_dir={openmc_dir}")
        print(f"out_dir={out_dir}")
        print(f"matched_nuclides={len(found)} missing={len(missing)}")
        for nuc, p, (_, _, _, zai_key) in found:
            print(f"  OK   {nuc:8s} -> nuclides/{zai_key} ({p})")
        for nuc in missing:
            print(f"  MISS {nuc}")
        print("=== DRY RUN OK ===")
        return 0

    if not found:
        print(f"error: no matching OpenMC .h5 files in {openmc_dir}", file=sys.stderr)
        return 1

    try:
        import h5py  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]
    except ImportError as exc:
        print(f"error: required Python packages missing (pip install h5py numpy): {exc}", file=sys.stderr)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = out_dir / "bundle.h5"

    # Pass 1: collect union energy grid across all matched nuclides & selected temperatures.
    grid_parts: List["np.ndarray"] = []
    extracted: List[dict] = []
    for nuc, h5_path, (z, a, state, zai_key) in found:
        with h5py.File(h5_path, "r") as hf:
            roots = list(hf.keys())
            if not roots:
                continue
            ng = hf[roots[0]]
            awr = float(ng.attrs.get("atomic_weight_ratio", 0.0))
            if awr <= 0.0:
                raise ValueError(f"{h5_path}: invalid atomic_weight_ratio={awr}")
            energy_grp = ng["energy"]
            temp_pairs = select_temp_keys(list(energy_grp.keys()), targets)
            if not temp_pairs:
                raise ValueError(f"{h5_path}: no temperatures in [{DOPPLER_MIN_K}, {DOPPLER_MAX_K}] K")
            temps_data = {}
            reactions_grp = ng["reactions"]
            q_fis: Optional[float] = None
            nubar_xy: Optional[Tuple["np.ndarray", "np.ndarray"]] = None
            for t_key, t_val in temp_pairs:
                e_arr = np.asarray(energy_grp[t_key][:], dtype=np.float64)
                e_arr = np.unique(e_arr[np.isfinite(e_arr) & (e_arr > 0.0)])
                if e_arr.size < 2:
                    continue
                grid_parts.append(e_arr)
                mt_xs: Dict[int, "np.ndarray"] = {}
                for rname in reactions_grp.keys():
                    rg = reactions_grp[rname]
                    mt = int(rg.attrs.get("MT", -1))
                    if mt <= 0 or t_key not in rg:
                        continue
                    xs_ds = rg[t_key]["xs"]
                    raw_xs = np.asarray(xs_ds[:], dtype=np.float64)
                    threshold_idx = int(xs_ds.attrs.get("threshold_idx", 0))
                    full_xs = np.zeros(e_arr.size, dtype=np.float64)
                    end = min(threshold_idx + raw_xs.size, e_arr.size)
                    if end > threshold_idx:
                        full_xs[threshold_idx:end] = np.maximum(raw_xs[: end - threshold_idx], 0.0)
                    mt_xs[mt] = full_xs
                    if mt == 18:
                        if q_fis is None and "Q_value" in rg.attrs:
                            q_fis = max(0.0, float(rg.attrs["Q_value"]))
                        if nubar_xy is None and "products" in rg:
                            for pname in rg["products"].keys():
                                pg = rg["products"][pname]
                                if "yield" in pg:
                                    yg = pg["yield"]
                                    if "x" in yg and "y" in yg:
                                        xv = np.asarray(yg["x"][:], dtype=np.float64)
                                        yv = np.asarray(yg["y"][:], dtype=np.float64)
                                        if xv.size >= 1 and xv.size == yv.size and np.all(yv > 0.0):
                                            nubar_xy = (xv, yv)
                                            break
                # Synthesize MT=1 total XS if absent by summing non-total channels.
                if 1 not in mt_xs and mt_xs:
                    mt_xs[1] = np.sum(np.vstack(list(mt_xs.values())), axis=0)
                if 1 not in mt_xs:
                    continue
                temps_data[t_key] = (t_val, e_arr, mt_xs)
            if temps_data:
                extracted.append({
                    "nuc": nuc,
                    "z": z,
                    "a": a,
                    "state": state,
                    "zai_key": zai_key,
                    "zai": z * 10000 + a * 10 + state,
                    "awr": awr,
                    "q_fis": q_fis,
                    "nubar_xy": nubar_xy,
                    "temps": temps_data,
                })

    if not extracted or not grid_parts:
        print("error: no usable cross-section tables extracted", file=sys.stderr)
        return 1

    union_grid = np.unique(np.concatenate(grid_parts))
    if union_grid.size < 2:
        print("error: union energy grid has fewer than 2 points", file=sys.stderr)
        return 1

    # Pass 2: interpolate onto union grid and write Schema 3.0.0-ce HDF5.
    with h5py.File(bundle_path, "w") as out:
        meta = out.create_group("meta")
        schema_bytes = np.bytes_(SCHEMA_VERSION.encode("ascii") + b"\x00")
        meta.create_dataset("schema_version", data=schema_bytes, dtype=f"S{len(SCHEMA_VERSION) + 1}")
        meta.create_dataset("union_energy_grid_ev", data=union_grid, compression="gzip", compression_opts=4)

        nroot = out.create_group("nuclides")
        for rec in extracted:
            ng = nroot.create_group(rec["zai_key"])
            ng.create_dataset("zai", data=np.int32(rec["zai"]))
            ng.create_dataset("awr", data=np.float64(rec["awr"]))
            first_temp = next(iter(rec["temps"].values()))
            local_grid = first_temp[1]
            ng.create_dataset("energy_grid_ev", data=local_grid, compression="gzip", compression_opts=4)
            uidx = np.searchsorted(union_grid, local_grid, side="left").astype(np.int32)
            ng.create_dataset("union_grid_idx", data=uidx, compression="gzip", compression_opts=4)
            if rec["q_fis"] is not None:
                ng.create_dataset("q_fission_ev", data=np.float64(rec["q_fis"]))
            if rec["nubar_xy"] is not None:
                nb = ng.create_group("nubar").create_group("total")
                nb.create_dataset("x", data=rec["nubar_xy"][0])
                nb.create_dataset("y", data=rec["nubar_xy"][1])
            for t_key, (t_val, e_arr, mt_xs) in sorted(rec["temps"].items(), key=lambda kv: kv[1][0]):
                tg = ng.create_group(f"T_{t_val:g}")
                tg.create_dataset("temp_k", data=np.float64(t_val))
                mts = sorted(mt_xs.keys())
                tg.create_dataset("mt_list", data=np.asarray(mts, dtype=np.int32))
                xg = tg.create_group("xs")
                for mt in mts:
                    interp_xs = np.interp(union_grid, e_arr, mt_xs[mt], left=mt_xs[mt][0], right=mt_xs[mt][-1])
                    interp_xs = np.maximum(interp_xs, 0.0)
                    xg.create_dataset(str(mt), data=interp_xs, compression="gzip", compression_opts=4)

    digest = write_sha256_and_manifest(out_dir, bundle_path, len(extracted), int(union_grid.size))
    print(f"Wrote {bundle_path} ({len(extracted)} nuclides, {union_grid.size} grid pts, sha256={digest[:16]}...)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert OpenMC HDF5 files to Schema 3.0.0-ce bundle.")
    parser.add_argument("--openmc-dir", required=True, help="Directory containing OpenMC .h5 nuclide files")
    parser.add_argument("--out-dir", required=True, help="Output directory for bundle.h5/bundle.sha256/manifest.json")
    parser.add_argument("--nuclides", default=",".join(DEFAULT_NUCLIDES), help="Comma-separated nuclide list")
    parser.add_argument("--temps", default="", help="Optional comma-separated target temperatures (K)")
    parser.add_argument("--dry-run", action="store_true", help="Inspect matching files without writing HDF5")
    args = parser.parse_args()

    nuclides = [s.strip() for s in args.nuclides.split(",") if s.strip()]
    targets = [float(s.strip()) for s in args.temps.split(",") if s.strip()] or None
    return convert_bundle(
        pathlib.Path(args.openmc_dir),
        pathlib.Path(args.out_dir),
        nuclides,
        targets,
        args.dry_run,
    )


if __name__ == "__main__":
    raise SystemExit(main())
