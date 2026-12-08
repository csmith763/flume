"""
Compare L-bracket designs: the optimized topologies on the top row and their
von Mises stress fields, on one shared color scale, on the bottom row.

For every case, the topology is read from design_XXXX.vtk and the stress from
stress_XXXX.vtk in the same directory. Each column is titled with its run's
frequency bound, taken from the end of the directory name.

Run with

    python compare_stress.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from topopt_figure import (
    CMAP,
    FS_LABEL,
    FS_TICK,
    RENDER_PAD,
    RHO_CUT,
    STYLE,
    TEXT_WIDTH,
    add_stress,
    domain_outline,
    load_mesh,
    panel_title,
    panel_topology,
    render_mesh,
    show_render,
)

OUT = Path(__file__).resolve().parent / "output" / "l_bracket_frequency"

# (results dir, iteration). Each directory name ends in the run's frequency
# bound, which is used for the column's title.
CASES = [
    ("lbracket_freq_results_0.325", 320),
    ("lbracket_freq_results_0.3375", 420),
    ("lbracket_freq_results_0.35", 310),
    ("lbracket_freq_results_0.3625", 420),
]

# Center of the L-bracket's cut-out, as a fraction of the domain's bounding box;
# the maximum stress is written there
CUTOUT_CENTER = (0.7, 0.7)


def check_stress(stress, path):
    """
    Reject a stress field that is not physical. Some stress_XXXX.vtk files hold
    the mesh's integer cell offsets read as doubles (values ~1e-319) instead of
    the stresses.
    """
    smax = np.abs(stress).max()
    if not np.isfinite(smax) or smax < 1e-100:
        raise ValueError(
            f"{path}: corrupt stress field (max |value| = {smax:.3g}); "
            "choose another iteration"
        )


def panel_stress(ax, mesh, clim):
    """von Mises stress on the solid (rho >= RHO_CUT), over the domain in gray."""
    solid = mesh.clip_scalar(scalars="rho", value=RHO_CUT, invert=False)
    layers = [
        (mesh, {"color": (0.93, 0.93, 0.93)}),
        (
            solid,
            {"scalars": "vonMises", "preference": "cell", "cmap": CMAP, "clim": clim},
        ),
        domain_outline(mesh),
    ]
    show_render(ax, render_mesh(layers, mesh.bounds), anchor="N")


# Read the data for every case
data = []
for results, it in CASES:
    bound = results.rsplit("_", 1)[-1]
    title = rf"$\omega(\mathbf{{x}}) \geq {bound}$"
    vtk_path = OUT / results / f"design_{it:04d}.vtk"
    mesh = load_mesh(vtk_path)
    stress_path = add_stress(mesh, vtk_path, "vonMises")
    check_stress(mesh.cell_data["vonMises"], stress_path)
    solid = mesh.clip_scalar(scalars="rho", value=RHO_CUT, invert=False)
    data.append((title, mesh, float(solid["vonMises"].max())))

# One color scale for all designs, so their stresses can be compared
clim = (0.0, max(d[2] for d in data))

plt.rcParams.update(STYLE)
# Rows: topologies, stress fields
fig, axs = plt.subplots(2, len(data), figsize=(TEXT_WIDTH, 3.9), layout="constrained")

for key, top, bottom, (title, mesh, smax) in zip("ABCDEFGH", axs[0], axs[1], data):
    panel_topology(top, mesh, "rho")
    panel_title(top, key, title)
    panel_stress(bottom, mesh, clim)
    # The render spans the bounding box enlarged by RENDER_PAD about its center
    bottom.text(
        *(0.5 + (f - 0.5) / RENDER_PAD for f in CUTOUT_CENTER),
        rf"$\sigma_{{\max}} = {smax:.3g}$",
        transform=bottom.transAxes,
        ha="center",
        va="center",
        fontsize=FS_LABEL,
    )
    print(f"{title}: sigma_max = {smax:.6g}")

cb = fig.colorbar(
    ScalarMappable(norm=Normalize(*clim), cmap=CMAP),
    ax=axs[1],
    orientation="horizontal",
    shrink=0.5,
    aspect=40,
)
cb.set_label(r"von Mises stress $\sigma_{\mathrm{VM}}$", fontsize=FS_LABEL)
cb.ax.tick_params(labelsize=FS_TICK)
cb.outline.set_linewidth(0.6)

fig.savefig(OUT / "lbracket_stress_comparison.png", dpi=300, facecolor="white")
print(f"Saved {OUT / 'lbracket_stress_comparison.png'}")
