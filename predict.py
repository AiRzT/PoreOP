"""Run PoreOP on a P-D case or a supplied log-conductivity field."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from poreop.model import load_model
from poreop.queries import evaluation_sites, physical_row, pressure_loads


ROOT = Path(__file__).resolve().parent
CONTROLS = ("period_s", "burial_bD", "beta_rad", "kwave_m_inv")


def case_input(case):
    with (ROOT / "data/pd_cases.csv").open(encoding="utf-8", newline="") as stream:
        cases = {row["case"]: row for row in csv.DictReader(stream)}
    if case not in cases:
        raise ValueError("Use one of the identifiers P-D1 through P-D16.")
    row = cases[case]
    with np.load(ROOT / "data/pd_fields.npz", allow_pickle=False) as fields:
        index = fields["case_ids"].tolist().index(row["case_id"])
        return fields["log10k"][index], {k: float(row[k]) for k in CONTROLS}


def evaluate(model, field, controls):
    field = np.asarray(field)
    if (
        field.shape != (16, 20, 32)
        or not np.isrealobj(field)
        or not np.isfinite(field).all()
    ):
        raise ValueError(
            "Expected a finite, real log10(K in m/s) array shaped (16,20,32) in z,y,x order."
        )
    if (
        not np.isfinite(list(controls.values())).all()
        or min(controls["period_s"], controls["kwave_m_inv"]) <= 0
    ):
        raise ValueError(
            "Provide finite controls with positive wave period and wavenumber."
        )
    if not 0.80 <= controls["burial_bD"] <= 1.45:
        raise ValueError("The frozen geometry table covers b/D from 0.80 to 1.45.")
    row = physical_row(field, controls)
    sites = evaluation_sites(row["burial_bD"])
    predicted = model(np.ascontiguousarray(field, dtype=np.float32), row, sites)
    loads = pressure_loads(predicted["wall_p"], sites["wall"], row["burial_bD"])
    return {
        "wall_xyz_m": sites["wall"],
        "soil_xyz_m": sites["staggered"],
        "wall_q": predicted["wall_p"],
        "soil_q": predicted["staggered_p"],
        **loads,
    }


def relative_error(predicted, reference):
    return 100 * np.linalg.norm(predicted - reference) / np.linalg.norm(reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--case", help="P-D1 to P-D16, default P-D1")
    source.add_argument(
        "--field", type=Path, help="Custom NumPy .npy array of log10(K in m/s)"
    )
    for key, flag in zip(
        CONTROLS, ("period-s", "burial-ratio", "beta-rad", "wavenumber")
    ):
        parser.add_argument("--" + flag, type=float, dest=key)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--output", required=True, type=Path, help="New .npz output path"
    )
    parser.add_argument(
        "--p0-pa",
        type=float,
        help="Incident pressure amplitude in Pa for dimensional outputs",
    )
    args = parser.parse_args()
    overrides = {k: getattr(args, k) for k in CONTROLS}
    if args.field:
        if None in overrides.values():
            parser.error(
                "--field requires --period-s, --burial-ratio, --beta-rad and --wavenumber"
            )
        field = np.load(args.field, allow_pickle=False)
        controls = overrides
    else:
        if any(v is not None for v in overrides.values()):
            parser.error(
                "Provide physical controls with --field. Named cases have fixed controls."
            )
        args.case = args.case or "P-D1"
        field, controls = case_input(args.case)
    if args.p0_pa is not None and (not np.isfinite(args.p0_pa) or args.p0_pa <= 0):
        parser.error("--p0-pa must be finite and positive")
    if args.output.exists() or args.output.suffix.lower() != ".npz":
        parser.error("--output must name a new .npz file")
    device = args.device
    if device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else "cpu"
        )
    out = evaluate(load_model(device), field, controls)
    if args.p0_pa is not None:
        for output, normalized in [
            ("wall_pressure_Pa", "wall_q"),
            ("soil_pressure_Pa", "soil_q"),
            ("section_load_N_per_m", "section_load_over_P0_m"),
            ("segment_force_N", "segment_force_over_P0_m2"),
            ("mean_load_N_per_m", "mean_load_over_P0_m"),
        ]:
            out[output] = args.p0_pa * out[normalized]
        out["P0_Pa"] = args.p0_pa
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as dest:
        np.savez_compressed(dest, **out)
    print(
        f"Saved {args.output} ({device}, {len(out['wall_q'])} wall sites, {len(out['soil_q'])} soil sites)"
    )
    if args.case == "P-D1":
        with np.load(
            ROOT / "data/references/pipe_pd_000.npz", allow_pickle=False
        ) as reference:
            reference_force = pressure_loads(
                reference["wall_q"], out["wall_xyz_m"], controls["burial_bD"]
            )
            print("P-D1 relative errors against heterogeneous coarse FE")
            for name, value, truth in [
                ("Wall pressure", out["wall_q"], reference["wall_q"]),
                (
                    "Whole-segment hydraulic resultant",
                    out["segment_force_over_P0_m2"],
                    reference_force["segment_force_over_P0_m2"],
                ),
                ("Off-grid soil pressure", out["soil_q"], reference["soil_q"]),
            ]:
                print(f"  {name}: {relative_error(value, truth):.6f}%")


if __name__ == "__main__":
    main()
