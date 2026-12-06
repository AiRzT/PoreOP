"""Reproduce the segment hydraulic-resultant errors for the 16 P-D cases.

sectional_loads.csv contains the authors' heterogeneous coarse-mesh FE results
and frozen PoreOP predictions. Each row is a midpoint along a pipe of radius
0.05 m and length 1.2 m. At each station the complex normalized wall pressure
q = p/P0 was integrated at 128 angular midpoints to give f_p(y)/P0 =
-R * sum(q * n * dtheta), in metres. The normal n points from the pipe into
the soil. The CSV stores real and imaginary parts of the transverse (x) and
vertical (z) components. The axial component is zero on the lateral surface.

Multiplication by the axial weight dy_m and summation give F_p/P0 in square
metres. Multiplication by P0 in pascals then gives F_p in newtons. The mean
line load is F_p/1.2 m. The data here reproduce the full-segment hydraulic
resultant; they do not contain the full pressure field or skeletal traction.

Run with Python 3: python force_check/check_resultants.py
"""

import csv
from collections import defaultdict
from math import hypot, isclose
from pathlib import Path
from statistics import mean


def segment_resultant(stations, source):
    """Integrate the complex line loads over the segment before taking a norm."""
    result = []
    for axis in ("x", "z"):
        stem = f"{source}_f{axis}_over_p0"
        total = 0j
        for row in stations:
            line_load = complex(float(row[f"{stem}_real_m"]), float(row[f"{stem}_imag_m"]))
            total += float(row["dy_m"]) * line_load
        result.append(total)
    return result


def main():
    by_case = defaultdict(list)
    with Path(__file__).with_name("sectional_loads.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            by_case[row["case"]].append(row)

    errors = []
    print("Case      Segment resultant error (%)")
    for number in range(1, 17):
        case = f"P-D{number}"
        rows = by_case[case]
        if len({row["y_m"] for row in rows}) != 32 or not isclose(sum(float(row["dy_m"]) for row in rows), 1.2):
            raise ValueError(f"Expected 32 axial midpoints spanning 1.2 m for {case}")
        fe_x, fe_z = segment_resultant(rows, "fe")
        pred_x, pred_z = segment_resultant(rows, "poreop")
        error = 100 * hypot(abs(pred_x - fe_x), abs(pred_z - fe_z)) / hypot(abs(fe_x), abs(fe_z))
        errors.append(error)
        print(f"{case:<9} {error:.6f}")
    print(f"Mean      {mean(errors):.6f}")
    print(f"Maximum   {max(errors):.6f}")


if __name__ == "__main__":
    main()
