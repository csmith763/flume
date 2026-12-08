"""
Compare the compliance-min. design with BLF-maximization results.

Each column shows a topology with its critical BLF relative to the first
(reference) case, lam_0, and its compliance relative to the reference, c0.
For every case, the critical BLF is read from the "eigenvalues" field data of
the VTK file and the compliance from the last column of flume.log. A VTK file
without eigenvalues (e.g. from compliance min.) can be given them with

    python buckling.py --evaluate output/<vtk dir>/design_<iteration>.vtk

Run with

    python compare_blf.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from topopt_figure import (
    STYLE,
    TEXT_WIDTH,
    FS_LABEL,
    load_mesh,
    panel_title,
    panel_topology,
)

OUT = Path(__file__).resolve().parent / "output"

# (title, design history dir, vtk dir, iteration); the first case is the reference
CASES = [
    ("Compliance min.", "comp_min_design_history_paper", "comp_min_vtk_paper", 200),
    (r"$\mathbf{c_s = 2}$", "BLF_max_design_history_cs2", "BLF_max_vtk_cs2", 500),
    (r"$\mathbf{c_s = 3}$", "BLF_max_design_history_cs3", "BLF_max_vtk_cs3", 500),
    (r"$\mathbf{c_s = 4}$", "BLF_max_design_history_cs4", "BLF_max_vtk_cs4", 500),
    (r"$\mathbf{c_s = 5}$", "BLF_max_design_history_cs5", "BLF_max_vtk_cs5", 500),
]


def row_at(path, iteration):
    """Values on the row of a log file that starts with ``iteration``."""
    for line in open(path):
        vals = line.split()
        if vals and vals[0] == str(iteration):
            return [float(v) for v in vals]
    raise ValueError(f"No iteration {iteration} in {path}")


def critical_blf(vtk_path):
    """Smallest positive eigenvalue stored in the VTK file."""
    field = pv.read(vtk_path).field_data
    if "eigenvalues" not in field:
        raise ValueError(
            f"{vtk_path} has no eigenvalues; run buckling.py --evaluate on it"
        )
    lam = np.asarray(field["eigenvalues"])
    return lam[lam > 0].min()


# Read the data for every case
data = []
for title, history, vtk, it in CASES:
    vtk_path = OUT / vtk / f"design_{it:04d}.vtk"
    comp = row_at(OUT / history / "flume.log", it)[-1]
    data.append((title, vtk_path, critical_blf(vtk_path), comp))
_, _, lam0, c0 = data[0]

plt.rcParams.update(STYLE)
fig, axs = plt.subplots(1, len(data), figsize=(TEXT_WIDTH, 2.4), layout="constrained")

for key, ax, (title, vtk_path, blf, comp) in zip("ABCDEFGH", axs, data):
    panel_topology(ax, load_mesh(vtk_path), "rho")
    panel_title(ax, key, title)
    ax.text(
        0.5,
        -0.04,
        rf"$\lambda_{{cr}} / \lambda_0 = {blf / lam0:.2f}$"
        + "\n"
        + rf"$c / c_0 = {comp / c0:.2f}$",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=FS_LABEL,
    )
    print(f"{vtk_path.parent.name}: lam_cr = {blf:.6g}, c = {comp:.6g}")

fig.savefig(OUT / "BLF_max_cs_comparison.png", dpi=300, facecolor="white")
print(f"Saved {OUT / 'BLF_max_cs_comparison.pdf'}")
