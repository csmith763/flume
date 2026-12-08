"""
Derivative verification study for the compressed-column buckling problem.

For a sweep of finite-difference step sizes, this script performs
  * an ISOLATED adjoint test for every Analysis node in the BLF-max system, and
  * a COMBINED adjoint test for each quantity of interest (KS approximation,
    volume, compliance) back to the design variables (symmetry.x_half).

Every test uses random inputs, output seeds and perturbation directions. The
random seed is reset before each call, so all step sizes of a curve test the
same point and the same direction. The results are saved to
output/deriv_verification as an .npz file and a figure (left: isolated tests,
right: combined tests).

Usage (from this directory):
    python buckling_deriv_verification.py                   # coarse demo mesh
    python buckling_deriv_verification.py --mesh full       # column.inp (150 x 300)
"""

import os, sys, time

# Run from this directory so the mesh files and compiled Amigo modules are found
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)

import argparse
import numpy as np
import matplotlib.pyplot as plt

from buckling import build_system, regenerate_mesh

# ----- SETTINGS -----
parser = argparse.ArgumentParser()
parser.add_argument(
    "--mesh",
    choices=["coarse", "full"],
    default="coarse",
    help="'coarse' uses column_coarse.inp (generated with --nx if missing), 'full' uses column.inp.",
)
parser.add_argument(
    "--nx", type=int, default=30, help="Elements across the width of the coarse mesh."
)
parser.add_argument(
    "--regenerate-mesh",
    action="store_true",
    help="Regenerate the coarse mesh even if it exists.",
)
parser.add_argument("--build", action="store_true", help="Rebuild the Amigo modules.")
parser.add_argument("--seed", type=int, default=1234, help="Fixed random seed.")
parser.add_argument(
    "--h-min", type=float, default=1e-10, help="Smallest finite-difference step."
)
parser.add_argument(
    "--h-max", type=float, default=1e-2, help="Largest finite-difference step."
)
parser.add_argument(
    "--n-steps", type=int, default=13, help="Number of (log-spaced) step sizes."
)
parser.add_argument(
    "--plot-only",
    action="store_true",
    help="Re-plot the saved results without running the tests.",
)
args = parser.parse_args()

out_dir = os.path.join("output", "deriv_verification")
os.makedirs(out_dir, exist_ok=True)
data_file = os.path.join(out_dir, f"deriv_verification_{args.mesh}.npz")

# Display names for the curves (keyed by obj_name), matching the DAG labels
labels = {
    "symmetry": "Mirror Symmetry",
    "filter": "Density Filter",
    "elasticity": "Elasticity",
    "solution_path_tangent": "Solution Path Tangent",
    "linear_buckling": "Linearized Buckling",
    "invert_blf": "Inverse BLF",
    "aggregation": "KS Aggregation",
    "volume": "Volume",
    "compliance": "Compliance",
}


def run_tests():
    # ----- MESH + SYSTEM -----
    if args.mesh == "coarse":
        mesh_file = "column_coarse.inp"
        if args.regenerate_mesh or not os.path.exists(mesh_file):
            regenerate_mesh(nx=args.nx, filename=mesh_file)
    else:
        mesh_file = "column.inp"

    # Starting continuation values (beta0, p0) are the build_system defaults
    S = build_system(mesh_file, build=args.build)

    step_sizes = np.logspace(np.log10(args.h_max), np.log10(args.h_min), args.n_steps)

    # ----- ISOLATED ADJOINT TESTS -----
    # Node -> inputs perturbed in its isolated test (all of the node's variables)
    isolated = [
        (S.symmetry, ["x_half"]),
        (S.filter, ["data.xdv"]),
        (S.elasticity, ["data.rho"]),
        (S.tangent, ["data.rho", "data.u0", "data.v0"]),
        (
            S.buckling,
            ["data.rho", "data.u0", "data.v0", "data.upath", "data.vpath"],
        ),
        (S.inv_blf, ["lam"]),
        (S.ks_aggregate, ["mu"]),
        (S.volume, ["data.rho"]),
        (S.compliance, ["data.rho", "data.u0", "data.v0"]),
    ]

    iso_err = {}
    for node, var_names in isolated:
        node.design_vars_list = []
        node.declare_design_vars(var_names)

        iso_err[node.obj_name] = np.full(len(step_sizes), np.nan)
        t0 = time.perf_counter()
        for i, h in enumerate(step_sizes):
            # Same random point, seeds and direction for every step size
            np.random.seed(args.seed)
            try:
                err = node.test_isolated_adjoint(method="fd", dh_fd=h, print_res=False)
                iso_err[node.obj_name][i] = abs(err)
            except Exception as e:
                print(f"  [{node.obj_name}] h = {h:.1e} failed: {e!r}")
        print(
            f"ISOLATED  {node.obj_name:24s} "
            f"min |err| = {np.nanmin(iso_err[node.obj_name]):.3e}  "
            f"({time.perf_counter() - t0:.1f} s)"
        )

        # Remove the declarations so the combined tests only see x_half
        node.design_vars_list = []

    # ----- COMBINED ADJOINT TESTS (QOI -> x_half) -----
    S.symmetry.declare_design_vars(["x_half"])

    qois = {
        "aggregation": S.ks_aggregate,
        "volume": S.volume,
        "compliance": S.compliance,
    }

    comb_err = {}
    for name, node in qois.items():
        comb_err[name] = np.full(len(step_sizes), np.nan)
        t0 = time.perf_counter()
        for i, h in enumerate(step_sizes):
            np.random.seed(args.seed)
            try:
                err = node.test_combined_adjoint(method="fd", dh_fd=h, print_res=False)
                comb_err[name][i] = abs(err)
            except Exception as e:
                print(f"  [{name}] h = {h:.1e} failed: {e!r}")
        print(
            f"COMBINED  {name:24s} "
            f"min |err| = {np.nanmin(comb_err[name]):.3e}  "
            f"({time.perf_counter() - t0:.1f} s)"
        )

    # ----- SAVE -----
    np.savez(
        data_file,
        step_sizes=step_sizes,
        seed=args.seed,
        mesh=mesh_file,
        iso_names=list(iso_err.keys()),
        iso_err=np.array(list(iso_err.values())),
        comb_names=list(comb_err.keys()),
        comb_err=np.array(list(comb_err.values())),
    )
    print(f"Saved the results to {data_file}")

    return step_sizes, iso_err, comb_err


def load_results():
    d = np.load(data_file)
    iso_err = dict(zip(d["iso_names"], d["iso_err"]))
    comb_err = dict(zip(d["comb_names"], d["comb_err"]))
    return d["step_sizes"], iso_err, comb_err


# ----- PLOTTING -----
# Shared paper style (Arial, 7-9 pt, thin lines) from ../topopt_figure.py
# Append (not prepend): ../ holds compiled Amigo modules with the same names as
# this directory's (e.g. filter), which must not shadow them
sys.path.append(os.path.dirname(HERE))
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from topopt_figure import STYLE, TEXT_WIDTH, FS_TICK

# Colors of the DAG figure (palette in buckling.py): each curve takes the color
# of its node's inner box there. A Flume node's box is green for an analysis and
# blue for a top-level analysis; an Amigo node's box is colored by block type.
TYPE_COLORS = {
    "Flume": "#8CD17D",  # analysis
    "Flume top-level": "#5FB7EA",  # top-level analysis
    "Static": "#B07AA1",
    "Eigenvalue": "#E15759",
    "Function": "#F28E2B",
}

# Legend entries, worded as in the DAG legend: (text, node types shown)
LEGEND = [
    ("Flume", ["Flume", "Flume top-level"]),
    ("Static Block", ["Static"]),
    ("Eigenvalue Block", ["Eigenvalue"]),
    ("Function Block", ["Function"]),
]

# obj_name -> node type; the order fills the 3 x 3 grid of isolated tests row by
# row (Flume nodes, Amigo static solves, eigenvalue + output nodes)
NODE_TYPES = {
    "symmetry": "Flume",
    "invert_blf": "Flume",
    "aggregation": "Flume top-level",
    "filter": "Static",
    "elasticity": "Static",
    "solution_path_tangent": "Static",
    "linear_buckling": "Eigenvalue",
    "volume": "Function",
    "compliance": "Function",
}


CURVE_STYLE = dict(
    marker="o", ms=3, lw=1.0, markerfacecolor="None", markeredgewidth=0.8
)


# Marker for an error that is exactly zero (no log value), drawn on the bottom
# of the axes
ZERO_STYLE = dict(marker="v", ms=4, lw=0, markeredgewidth=0)


def plot_curve(ax, h, err, name, floor):
    """
    Error curve on log-log axes. An error of exactly zero is drawn at
    ``floor`` (the bottom of the axes) with a filled triangle, as it has no
    place on a log axis.
    """
    color = TYPE_COLORS[NODE_TYPES[name]]
    zero = err == 0
    ax.loglog(
        h,
        np.where(zero, floor, err),
        color=color,
        clip_on=False,
        zorder=3,
        markevery=list(~zero),  # circles only where the error is nonzero
        **CURVE_STYLE,
    )
    ax.loglog(
        h[zero], np.full(zero.sum(), floor), color=color, clip_on=False, zorder=4,
        **ZERO_STYLE,
    )


def plot_results(step_sizes, iso_err, comb_err):
    """
    One small panel per test: (a) a 3 x 3 grid of the isolated tests and (b) a
    column of the combined tests. All panels share the same axes.
    """
    plt.rcParams.update(STYLE)
    fig = plt.figure(figsize=(TEXT_WIDTH, 4.2), layout="constrained")
    # Panels on top, a thin strip for the color legend below
    fig_panels, fig_legend = fig.subfigures(2, 1, height_ratios=[1, 0.05])
    fig_iso, fig_comb = fig_panels.subfigures(1, 2, width_ratios=[3, 1.1], wspace=0.03)
    axs_iso = fig_iso.subplots(3, 3, sharex=True, sharey=True)
    axs_comb = fig_comb.subplots(3, 1, sharex=True, sharey=True)

    for sub, title in [
        (fig_iso, "(a) Isolated tests"),
        (fig_comb, "(b) Combined tests"),
    ]:
        sub.suptitle(
            title,
            fontweight="bold",
            fontsize=STYLE["axes.titlesize"],
            x=0.0,
            ha="left",
        )

    # Shared limits: y ticks at every fifth decade, x ticks every third decade
    all_err = np.concatenate([np.ravel(list(d.values())) for d in (iso_err, comb_err)])
    all_err = all_err[np.isfinite(all_err) & (all_err > 0)]
    ylo = np.floor(np.log10(all_err.min()))
    yhi = np.ceil(np.log10(all_err.max()))
    yticks = 10.0 ** np.arange(5 * np.ceil(ylo / 5), yhi + 1, 5)
    hlo = np.ceil(np.log10(step_sizes.min()) - 1e-9)
    hhi = np.floor(np.log10(step_sizes.max()) + 1e-9)
    xticks = 10.0 ** np.arange(hhi, hlo - 1, -3)[::-1]

    panels = [
        (ax, name, iso_err[name], labels[name])
        for ax, name in zip(axs_iso.flat, NODE_TYPES)
    ]
    panels += [
        (ax, name, comb_err[name], rf"{labels[name]} $\rightarrow \mathbf{{x}}$")
        for ax, name in zip(axs_comb, comb_err)
    ]
    for ax, name, err, title in panels:
        plot_curve(ax, step_sizes, err, name, 10.0**ylo)
        ax.set_title(title, fontsize=FS_TICK, loc="left", pad=2)
        ax.set_ylim(10.0**ylo, 10.0**yhi)
        ax.set_yticks(yticks)
        ax.set_xticks(xticks)
        ax.minorticks_off()
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    fig_iso.supylabel("Relative error", fontsize=STYLE["axes.labelsize"])
    fig_panels.supxlabel(
        "Finite-difference step size $h$", fontsize=STYLE["axes.labelsize"]
    )

    # Color legend below the panels, matching the DAG legend
    handles = [
        tuple(Line2D([], [], color=TYPE_COLORS[k], **CURVE_STYLE) for k in kinds)
        for _, kinds in LEGEND
    ]
    texts = [text for text, _ in LEGEND]
    all_raw = np.concatenate([np.ravel(list(d.values())) for d in (iso_err, comb_err)])
    if np.any(all_raw == 0):
        handles.append(Line2D([], [], color="0.3", **ZERO_STYLE))
        texts.append("Zero error")
    fig_legend.legend(
        handles,
        texts,
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)},
        loc="center",
        ncol=len(texts),
        frameon=False,
        handlelength=2.0,
        columnspacing=2.0,
    )

    for ext in ("pdf", "png"):
        path = os.path.join(out_dir, f"deriv_verification_{args.mesh}.{ext}")
        fig.savefig(path, dpi=300, facecolor="white")
        print(f"Saved the figure to {path}")
    plt.close(fig)


if __name__ == "__main__":
    if args.plot_only:
        results = load_results()
    else:
        results = run_tests()
    plot_results(*results)
