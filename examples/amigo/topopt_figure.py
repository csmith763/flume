r"""
Build a standard results figure for a topology optimization example.

Layout: a top row with (a) and (b), a bottom row with (c), (d) and (e).

    (a)  design domain (a TikZ diagram)
    (b)  directed acyclic graph of the Flume system
    (c)  optimized topology (density)
    (d)  optimized topology colored by a field of interest: a field in the
         design VTK, a buckling mode shape, or the von Mises stress (from the
         stress_XXXX.vtk file written alongside design_XXXX.vtk)
    (e)  convergence history of every QOI logged in flume.log

Panels (a) and (b) are read from a PDF or a standalone TikZ .tex file, which
is compiled with pdflatex and rasterized with Ghostscript on the fly (so the
figure always uses the current diagram).

The layout is fitted to the content: the bottom row is --bottom-height tall,
(c) and (d) are as wide as their images, (a) is drawn at 1:1, (b) fills the
rest of the top row, and the figure height follows. A TikZ design domain that
reads \unitcm (cm per model unit, via \providecommand) is drawn at the same
size as the topologies.

The style follows dissertation_work/to_overview/compare_designs.py (Arial,
bold left-aligned panel titles, PyVista-rendered topologies, colored twin-axis
history plot), and the figure is sized for a 6.5 in text width.

Example
-------
    python topopt_figure.py \\
        --vtk-dir buckling/output/comp_min_vtk_paper \\
        --history-dir buckling/output/comp_min_design_history_paper \\
        --domain-image buckling/column_domain.tex \\
        --dag-image buckling/output/comp_min_dag.pdf \\
        --out buckling/output/comp_min_summary.pdf
"""

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from flume.utils.read_flume_log import read_flume_log

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

TEXT_WIDTH = 6.5  # in

# Font sizes (pt) chosen for a figure printed at 6.5 in wide
FS_TITLE = 9
FS_LABEL = 8
FS_TICK = 7
FS_ANNOT = 7

# Fixed choices for every figure
DENSITY = "rho"  # density field shown in (c), and used to find the solid in (d)
RHO_CUT = 0.5  # density below which (d) shows no field
CMAP = "viridis"  # colormap of (d)
MODE_SCALE = (
    0.1  # largest displacement of a mode shape in (d), as a fraction of the domain size
)
DPI = 300  # for raster output and the rendered topologies in a PDF

OBJ_COLOR = "#007ce5"
CON_COLORS = ["#de4c4c", "#2ca02c", "#9467bd", "#ff7f0e"]

STYLE = {
    "font.family": "Arial",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.cal": "Arial:italic",
    "font.size": FS_LABEL,
    "axes.labelsize": FS_LABEL,
    "axes.titlesize": FS_TITLE,
    "xtick.labelsize": FS_TICK,
    "ytick.labelsize": FS_TICK,
    "legend.fontsize": FS_TICK,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "lines.linewidth": 1.2,
    "lines.markersize": 4,
    "pdf.fonttype": 42,  # embed TrueType so text stays editable
}

# Map raw flume.log column names / VTK field names to nicer labels.
LABELS = {
    "obj: outputs.compliance[0]": r"Compliance $c/c_0$",
    "con: outputs.compliance[0]": r"Compliance $c/c_0$",
    "con: outputs.volume[0]": r"Volume fraction $V/V_0$",
    "obj: ks_approx": r"Inverse BLF $\mu_{\mathrm{KS}}$",
    "rho": r"$\rho$",
    "rho_filtered": r"$\tilde{\rho}$",
    "rho_elem": r"$\rho_e$",
    "vonMises": r"von Mises stress $\sigma_{\mathrm{vM}}$",
}

# Objective label for a stress problem, where ks_approx aggregates the stress
KS_STRESS_LABEL = r"von Mises stress $\sigma_{\mathrm{KS}}$"

# Fields read from the stress_XXXX.vtk file of the same iteration ("stress" is
# shorthand for the von Mises stress)
STRESS_FIELDS = {"stress": "vonMises", "vonMises": "vonMises"}

# Symbols for the final (optimal) value in the objective's annotation; an
# objective not listed here (e.g. the KS aggregate) gets no final-point marker
# or annotation.
SYMBOLS = {
    "obj: outputs.compliance[0]": "c^{*}/c_0",
}

# Fixed lower axis limits, keyed by a substring of the log column name
# (compliance is plotted as c/c0); lowered if the data goes below them
LOWER_BOUNDS = {"volume": 0.0, "compliance": 1.0}


def pretty_label(name):
    """``"con: outputs.volume[0]"`` -> ``"volume"`` unless overridden in LABELS."""
    if name in LABELS:
        return LABELS[name]
    name = name.split(":", 1)[-1].strip().split(".")[-1]
    return name.removesuffix("[0]")


def panel_title(ax: Axes, key: str, text: str):
    return ax.set_title(f"({key.lower()}) {text}", fontweight="bold", loc="left")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def find_vtk(vtk_dir, iteration=None, vtk_start_name="design"):
    """Return the VTK file for ``iteration`` (default: the last one written)."""
    vtk_dir = Path(vtk_dir)
    if iteration is not None:
        path = vtk_dir / f"{vtk_start_name}_{iteration:04d}.vtk"
        if not path.exists():
            raise FileNotFoundError(path)
        return path
    files = sorted(vtk_dir.glob(f"{vtk_start_name}_*.vtk"))
    if not files:
        raise FileNotFoundError(f"No {vtk_start_name}_*.vtk files in {vtk_dir}")
    return files[-1]


# VTK cell types that are 2D faces (triangle, quad, polygon, quadratic tri/quad)
_FACE_TYPES = [5, 7, 9, 22, 23]


def load_mesh(vtk_path):
    """
    Read the VTK file and keep only the 2D face cells (the files also contain
    boundary line cells).
    """
    mesh = pv.read(vtk_path)
    return mesh.extract_cells(np.flatnonzero(np.isin(mesh.celltypes, _FACE_TYPES)))


def add_stress(mesh, vtk_path, field):
    """
    Copy the cell field ``field`` from the stress file of the same iteration
    (design_XXXX.vtk -> stress_XXXX.vtk) onto ``mesh``. The stress file is
    written on the same mesh, so its face cells match ``mesh``'s one to one.
    """
    path = Path(vtk_path)
    path = path.with_name(path.name.replace("design_", "stress_", 1))
    if not path.exists():
        raise FileNotFoundError(f"{path} (needed for the {field} field)")
    stress = load_mesh(path)
    if not np.array_equal(stress.cell_connectivity, mesh.cell_connectivity):
        raise ValueError(f"{path}: mesh does not match {vtk_path}")
    mesh.cell_data[field] = np.asarray(stress.cell_data[field])
    return path


def split_qois(data):
    """
    Split log columns into the objective and the remaining QOIs (constraints
    and ``other:`` columns), dropping any column that is an exact copy of the
    objective (e.g. when the same output is used for both).
    """
    obj = {k: np.asarray(v) for k, v in data.items() if k.startswith("obj")}
    rest = {}
    for k, v in data.items():
        if not k.startswith(("con", "other")):
            continue
        v = np.asarray(v)
        if any(np.array_equal(v, ov) for ov in obj.values()):
            continue
        rest[k] = v
    return obj, rest


# ---------------------------------------------------------------------------
# PyVista rendering (same approach as compare_designs.plot_topology_pyvista)
# ---------------------------------------------------------------------------


# Margin around rendered meshes, as a factor on the mesh extent
RENDER_PAD = 1.02


def render_mesh(layers, bounds, pixels=1600):
    """
    Render planar meshes off-screen with a parallel camera that fits ``bounds``
    (with a RENDER_PAD margin). ``layers`` is a list of (mesh, add_mesh
    keyword arguments), drawn in order. Returns an RGB image whose aspect
    matches the bounds.
    """
    x_min, x_max, y_min, y_max, _, _ = bounds
    x_span, y_span = x_max - x_min, y_max - y_min
    if y_span >= x_span:
        window = (max(1, round(pixels * x_span / y_span)), pixels)
    else:
        window = (pixels, max(1, round(pixels * y_span / x_span)))

    plotter = pv.Plotter(off_screen=True, window_size=window)
    try:
        plotter.set_background("white")
        for mesh, kwargs in layers:
            plotter.add_mesh(mesh, show_scalar_bar=False, lighting=False, **kwargs)
        plotter.view_xy()
        plotter.enable_parallel_projection()
        xc, yc = (x_min + x_max) / 2, (y_min + y_max) / 2
        plotter.camera.focal_point = (xc, yc, 0.0)
        plotter.camera.position = (xc, yc, 1.0)
        plotter.camera.up = (0.0, 1.0, 0.0)
        plotter.camera.parallel_scale = (
            max(y_span / 2, x_span / (2 * window[0] / window[1])) * RENDER_PAD
        )
        plotter.hide_axes()
        image = plotter.screenshot(return_img=True)
    finally:
        plotter.close()
    return image


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------


def _run(cmd, **kwargs):
    exe = shutil.which(cmd[0])
    if exe is None:
        raise RuntimeError(
            f"'{cmd[0]}' is needed to convert {cmd[-1]} but was not found"
        )
    result = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, **kwargs)
    if result.returncode != 0:
        raise RuntimeError(
            f"{' '.join(cmd)} failed:\n{result.stdout[-2000:]}{result.stderr}"
        )


def diagram_pdf(path, build_dir, tex_macros=None):
    """
    Path of the PDF for a diagram: ``path`` itself, or for a standalone TikZ
    ``.tex`` file, the PDF compiled with pdflatex into ``build_dir``.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return path
    if suffix != ".tex":
        raise ValueError(f"{path}: panel images must be .pdf or TikZ .tex files")
    # tex_macros ({name: value}) are defined before the file is read, for
    # files that use \providecommand defaults (e.g. \unitcm)
    defs = "".join(f"\\def\\{k}{{{v}}}" for k, v in (tex_macros or {}).items())
    _run(
        [
            "pdflatex",
            "-interaction=nonstopmode",
            "-halt-on-error",
            f"-output-directory={build_dir}",
            f"-jobname={path.stem}",
            f"{defs}\\input{{{path.name}}}",
        ],
        cwd=path.parent,  # so relative \input / \includegraphics resolve
    )
    return Path(build_dir) / f"{path.stem}.pdf"


def load_image(pdf, dpi=600):
    """
    Rasterize the first page of a PDF with Ghostscript. Returns an RGB array
    and the page's natural (width, height) in inches.
    """
    with tempfile.TemporaryDirectory() as tmp:
        png = Path(tmp) / "panel.png"
        _run(
            [
                "gs",
                "-q",
                "-dSAFER",
                "-dBATCH",
                "-dNOPAUSE",
                "-sDEVICE=png16m",
                f"-r{dpi}",
                "-dTextAlphaBits=4",
                "-dGraphicsAlphaBits=4",
                "-dFirstPage=1",
                "-dLastPage=1",
                f"-sOutputFile={png}",
                str(pdf),
            ]
        )
        image = plt.imread(png)
    h, w = image.shape[:2]
    return image, (w / dpi, h / dpi)


def panel_image(ax: Axes, path, build_dir, tex_macros=None):
    """
    Show a diagram (a PDF, or a TikZ .tex file compiled into ``build_dir``) at
    the top left of ``ax``, under its title. The raster shown here sets the
    layout; save_figure replaces it with the vector PDF in PDF output.
    Returns its natural (width, height) in inches.
    """
    pdf = diagram_pdf(path, build_dir, tex_macros=tex_macros)
    image, natural = load_image(pdf)
    show_render(ax, image, anchor="NW")
    ax.figure.diagrams[ax] = pdf
    return natural


def image_cell(fig, spec, rendered=False):
    """
    An invisible axes filling a layout cell, with an inset axes for the image.
    The title goes on the cell, so it sits at the cell's left edge however the
    image is sized or anchored within the cell.

    For a ``rendered`` mesh image the inset overhangs the cell by the render's
    RENDER_PAD margin, so the domain itself spans the cell's full height: the
    same height as a plot's axes box in the same row.

    The inset is left out of the layout: it is placed relative to the cell, so
    letting it push the cell's margins would shrink the cell on every pass.
    """
    cell = fig.add_subplot(spec)
    cell.axis("off")
    m = (RENDER_PAD - 1) / 2 if rendered else 0.0
    ax = cell.inset_axes([0, -m, 1, 1 + 2 * m])
    ax.set_in_layout(False)
    return cell, ax


def show_render(ax: Axes, image, anchor="W"):
    """
    Show a rendered image so the axes box has the image's aspect ratio. This
    keeps titles and colorbars attached to the image rather than to the empty
    space around it.
    """
    h, w = image.shape[:2]
    ax.imshow(image, aspect="auto")
    ax.set_box_aspect(h / w)
    ax.set_anchor(anchor)
    ax.axis("off")


def domain_outline(mesh, color=(0.55, 0.55, 0.55), width=6):
    """
    Render layer outlining the design domain (the mesh's boundary edges, so
    an L-shaped or holed domain is outlined as such), so void regions still
    show the domain's extent. ``width`` is in render pixels (about 0.4 pt at
    the default render size and bottom-row height).
    """
    edges = mesh.extract_feature_edges(
        boundary_edges=True,
        feature_edges=False,
        manifold_edges=False,
        non_manifold_edges=False,
    )
    return (edges, {"color": color, "line_width": width})


def panel_topology(ax: Axes, mesh, density, color="black"):
    """White-to-black density plot. Returns the image's aspect (height / width)."""
    layers = [
        (mesh, {"scalars": density, "cmap": ["white", color], "clim": (0.0, 1.0)}),
        domain_outline(mesh),
    ]
    image = render_mesh(layers, mesh.bounds)
    show_render(ax, image, anchor="N")
    return image.shape[0] / image.shape[1]


def panel_field(cell: Axes, ax: Axes, mesh, density, field, rho_cut, cmap, label):
    """
    Field of interest on the solid material (density >= rho_cut), with a
    colorbar below. A scalar field colors the solid, drawn over the domain in
    light gray. A vector field (e.g. a buckling mode, "mode_00") is drawn as a
    mode shape: the solid deformed by the field, scaled so its largest
    displacement is MODE_SCALE of the domain size and colored by the
    normalized magnitude ((c) shows the undeformed design). The sign of a mode
    is arbitrary. Returns the image's aspect (height / width).
    """
    # Cut the elements along the density = rho_cut contour (interpolated from
    # the nodal densities), so the solid has smooth edges like the density
    # plot in (c), rather than the element staircase that keeping or dropping
    # whole elements would give
    solid = mesh.clip_scalar(scalars=density, value=rho_cut, invert=False)
    values = np.asarray(solid[field])
    if values.ndim == 2:
        magnitude = np.linalg.norm(values, axis=1)
        shape = values / magnitude.max()
        x_min, x_max, y_min, y_max, _, _ = mesh.bounds
        deformed = solid.copy()
        deformed.points = (
            solid.points + MODE_SCALE * max(x_max - x_min, y_max - y_min) * shape
        )
        deformed["_magnitude"] = magnitude / magnitude.max()
        clim = (0.0, 1.0)
        layers = [(deformed, {"scalars": "_magnitude", "cmap": cmap, "clim": clim})]
    else:
        # A cell field (e.g. the element stresses) is drawn flat per element
        clim = (float(values.min()), float(values.max()))
        preference = "cell" if field in solid.cell_data else "point"
        layers = [
            (mesh, {"color": (0.93, 0.93, 0.93)}),
            (
                solid,
                {
                    "scalars": field,
                    "preference": preference,
                    "cmap": cmap,
                    "clim": clim,
                },
            ),
        ]
    image = render_mesh(layers, mesh.bounds)
    show_render(ax, image, anchor="N")

    bottom_colorbar(cell, ax, ScalarMappable(norm=Normalize(*clim), cmap=cmap), label)
    return image.shape[0] / image.shape[1]


def bottom_colorbar(cell: Axes, ax: Axes, mappable, label):
    """
    Horizontal colorbar below the cell, as wide as 80% of the image in ``ax``.
    It is placed on the cell (which is in the layout), so constrained layout
    leaves room for it below the row, alongside a neighbouring plot's x labels.
    """
    from matplotlib.transforms import blended_transform_factory

    cax = cell.inset_axes(
        [0.1, -0.09, 0.8, 0.035],
        transform=blended_transform_factory(ax.transAxes, cell.transAxes),
    )
    cb = cell.figure.colorbar(mappable, cax=cax, orientation="horizontal")
    cb.set_label(label, fontsize=FS_LABEL, labelpad=1)
    cb.ax.tick_params(labelsize=FS_TICK, width=0.6, length=2, pad=1)
    # Few ticks: the colorbar is only as wide as a narrow topology may be
    cb.locator = matplotlib.ticker.MaxNLocator(nbins=3)
    cb.update_ticks()
    cb.outline.set_linewidth(0.6)
    return cb


def _sci_tex(value):
    """1.23e-07 -> '1.23\\times 10^{-7}', 6442.1 -> '6442', 0.391 -> '0.391'"""
    exp = int(np.floor(np.log10(abs(value)))) if value != 0 else 0
    if -2 <= exp <= 4:
        return f"{value:.{max(0, 2 - exp)}f}"
    return rf"{value / 10**exp:.2f}\times 10^{{{exp}}}"


def lower_bound(name, lo, default):
    """Lower axis limit from LOWER_BOUNDS (never above the data minimum lo), else default."""
    bound = next((b for key, b in LOWER_BOUNDS.items() if key in name), None)
    return default if bound is None else min(bound, lo)


def scaled_history(name, values, c0, area=None):
    """
    The logged values as plotted: c/c0 for compliance, V/V0 for the volume
    (V0 = ``area``, the design domain's area); the rest as logged.
    """
    values = np.asarray(values, dtype=float)
    if "compliance" in name:
        return values / c0
    if "volume" in name and area:
        return values / area
    return values


def panel_convergence(ax: Axes, data, c0=None, area=None):
    """
    Objective on the left (log) axis with its final value annotated; each
    other QOI on its own right axis, in its own color. Compliance is shown as
    c/c0 (c0 defaults to the first logged compliance), and the volume as V/V0
    (V0 = ``area``, the design domain's area). Styled after
    compare_designs.plot_log_history.
    """
    obj, rest = split_qois(data)
    (obj_name, obj_vals), *_ = obj.items()
    if c0 is None:
        c0 = next((v[0] for k, v in data.items() if "compliance" in k), 1.0)
    obj_vals = scaled_history(obj_name, obj_vals, c0)
    it = np.arange(len(obj_vals))

    ax.plot(it, obj_vals, color=OBJ_COLOR)
    sym = SYMBOLS.get(obj_name)
    # Annotate below the final point if the objective ends near its maximum
    # (e.g. a maximized quantity), else well above it, clear of the other curves
    lo, hi = obj_vals.min(), obj_vals.max()
    log_scale = lo > 0 and hi / lo > 20
    ends_high = (
        obj_vals[-1] > np.sqrt(lo * hi) if lo > 0 else obj_vals[-1] > (lo + hi) / 2
    )
    if sym is not None:
        ax.plot(it[-1], obj_vals[-1], marker="o", color=OBJ_COLOR)
        ax.annotate(
            rf"${sym}={_sci_tex(obj_vals[-1])}$",
            xy=(it[-1], obj_vals[-1]),
            xytext=(-4, -22 if ends_high else 20),
            textcoords="offset points",
            ha="right",
            va="top" if ends_high else "bottom",
            color=OBJ_COLOR,
            fontsize=FS_ANNOT,
        )

    # Log scale only when the objective spans more than ~a decade and a half
    if log_scale:
        ax.set_yscale("log")
        if hi / lo < 1e3:
            # Under three decades a log axis shows only one or two labeled
            # ticks, so label 1, 2 and 5 of each decade
            ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
            ax.yaxis.set_major_formatter(
                matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
            )
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    elif lo > 0:
        ax.set_ylim(bottom=lower_bound(obj_name, lo, default=0.0))
    ax.set_xlim(-0.02 * it[-1], 1.03 * it[-1])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", colors=OBJ_COLOR, which="both")
    ax.set_ylabel(pretty_label(obj_name), color=OBJ_COLOR)
    ax.set_xlabel("Iteration")

    # One right axis per remaining QOI, each offset further to the right
    twins = []
    for i, (color, (name, vals)) in enumerate(zip(CON_COLORS, rest.items())):
        vals = scaled_history(name, vals, c0, area)
        twin = ax.twinx()
        if i:
            twin.spines["right"].set_position(("axes", 1.0 + 0.24 * i))
        twin.plot(it, vals, color=color)
        twin.set_ylabel(pretty_label(name), color=color, labelpad=2)
        twin.tick_params(axis="y", colors=color, which="both")
        twin.spines["right"].set_color(color)
        lo, hi = vals.min(), vals.max()
        lo = lower_bound(name, lo, default=lo - 0.05 * (hi - lo))
        twin.set_ylim(lo, hi + 0.05 * (hi - lo))
        for side in ("top", "left", "bottom"):
            twin.spines[side].set_visible(False)
        twins.append(twin)
    return twins


# ---------------------------------------------------------------------------
# Figure assembly
# ---------------------------------------------------------------------------


def make_figure(args):
    plt.rcParams.update(STYLE)

    vtk_path = find_vtk(args.vtk_dir, args.iteration)
    mesh = load_mesh(vtk_path)
    data = read_flume_log(args.history_dir)
    if args.field.startswith("mode_"):  # buckling mode k (mode_00 is the first)
        k = int(args.field.split("_")[1]) + 1
        field_label = rf"Normalized $|\phi_{{{k}}}|$"
        field_title = args.field_title or f"Buckling mode {k}"
        field = args.field
    elif args.field in STRESS_FIELDS:  # from stress_XXXX.vtk
        field = STRESS_FIELDS[args.field]
        stress_path = add_stress(mesh, vtk_path, field)
        print(f"Stress: {stress_path}")
        field_label = LABELS[field]
        field_title = args.field_title or "von Mises stress"
        # The KS aggregate in the log is then the aggregated stress
        LABELS["obj: ks_approx"] = KS_STRESS_LABEL
    else:
        field = args.field
        field_label = LABELS.get(field, field)
        field_title = args.field_title or "Field of interest"

    # Two rows, each with its own columns; the ratios are starting values for
    # the fit below. The figure height also follows from the fit.
    fig = plt.figure(figsize=(TEXT_WIDTH, 4.4), layout="constrained")
    # Diagram PDFs ({axes: pdf}), overlaid as vectors by save_figure, and the
    # directory compiled TikZ diagrams go to (removed with the figure)
    fig.diagrams = {}
    fig.build_dir = tempfile.TemporaryDirectory()
    build_dir = fig.build_dir.name
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.04, hspace=0.04)
    row_ratios, top_ratios, col_ratios = [1.0, 1.3], [1.0, 2.0], [1.0, 1.0, 1.25]
    rows = fig.add_gridspec(2, 1, height_ratios=row_ratios)
    top = rows[0].subgridspec(1, 2, width_ratios=top_ratios)
    bottom = rows[1].subgridspec(1, 3, width_ratios=col_ratios)

    cells, axs = {}, {}
    for key, spec in (("A", top[0]), ("B", top[1])):
        cells[key], axs[key] = image_cell(fig, spec)
    for key, spec in (("C", bottom[0]), ("D", bottom[1])):
        cells[key], axs[key] = image_cell(fig, spec, rendered=True)
    axs["E"] = cells["E"] = fig.add_subplot(bottom[2])

    # The bottom row's cells are args.bottom_height tall, and the topologies'
    # domain outline spans that height (as does (e)'s axes box). A TikZ design domain is compiled with
    # \unitcm (cm per model unit) set so its domain is drawn at that same
    # height, and placed at 1:1, so (a), (c) and (d) show the domain at one
    # scale and the diagram's text stays 8 pt.
    domain_macros = None
    if Path(args.domain_image).suffix.lower() == ".tex":
        outline_height = args.bottom_height  # in
        _, _, y_min, y_max, _, _ = mesh.bounds
        domain_macros = {"unitcm": f"{outline_height * 2.54 / (y_max - y_min):.5f}"}

    natural = {
        "A": panel_image(
            axs["A"], args.domain_image, build_dir, tex_macros=domain_macros
        ),
        "B": panel_image(axs["B"], args.dag_image, build_dir),
    }
    titles = {
        "A": panel_title(cells["A"], "A", "Design domain"),
        "B": panel_title(cells["B"], "B", "System graph"),
    }

    aspect = {"C": panel_topology(axs["C"], mesh, DENSITY)}
    titles["C"] = panel_title(cells["C"], "C", "Optimized topology")

    aspect["D"] = panel_field(
        cells["D"],
        axs["D"],
        mesh,
        DENSITY,
        field,
        rho_cut=RHO_CUT,
        cmap=CMAP,
        label=field_label,
    )
    titles["D"] = panel_title(cells["D"], "D", field_title)

    panel_convergence(axs["E"], data, c0=args.c0, area=mesh.area)
    panel_title(axs["E"], "E", "Convergence history")

    # Fit the layout to the content, with no empty space around the images:
    #   * the bottom row's height, to args.bottom_height
    #   * the widths of (c) and (d), so their images fill their cells at that
    #     height (but no narrower than their titles); (e) gets the rest
    #   * (a)'s width, so its diagram is shown at 1:1 (but no narrower than its
    #     title); (b) gets the rest
    #   * the top row's height, so (b) fills its cell's width and (a) fits
    # The figure height follows. The ratios set the cells only up to the
    # margins, so each pass corrects every cell by its own error until they
    # settle.
    def title_width(key):
        return titles[key].get_window_extent().width / fig.dpi

    def fit(spec, ratios, widths, targets):
        spec.set_width_ratios([r * t / w for r, t, w in zip(ratios, targets, widths)])
        return spec.get_width_ratios(), [t - w for t, w in zip(targets, widths)]

    for _ in range(30):
        fig.canvas.draw()
        width, height = fig.get_size_inches()
        box = {key: cells[key].get_position() for key in "ABCDE"}
        errors = []

        # Columns of the bottom row
        bottom_h = box["C"].height * height
        widths = [box[key].width * width for key in "CDE"]
        targets = [
            max(RENDER_PAD * bottom_h / aspect[key], title_width(key) + 0.1)
            for key in "CD"
        ]
        targets.append(sum(widths) - sum(targets))
        if targets[-1] > 0.5:  # leave (e) some room whatever the images ask for
            col_ratios, err = fit(bottom, col_ratios, widths, targets)
            errors += err

        # Columns of the top row
        widths = [box[key].width * width for key in "AB"]
        a_width = max(natural["A"][0], title_width("A") + 0.15)
        top_ratios, err = fit(top, top_ratios, widths, [a_width, sum(widths) - a_width])
        errors += err

        # Rows
        top_h = box["B"].height * height
        top_needed = max(
            natural["A"][1], box["B"].width * width * natural["B"][1] / natural["B"][0]
        )
        row_ratios = [
            row_ratios[0] * top_needed / top_h,
            row_ratios[1] * args.bottom_height / bottom_h,
        ]
        rows.set_height_ratios(row_ratios)
        errors += [top_needed - top_h, args.bottom_height - bottom_h]
        fig.set_size_inches(
            width, height + (top_needed - top_h) + (args.bottom_height - bottom_h)
        )

        if max(map(abs, errors)) < 0.002:
            break

    # Report how much the diagrams are scaled, so their fonts can be matched to
    # the figure's (1.0 keeps a \footnotesize diagram at the 8 pt label size)
    fig.canvas.draw()
    for key, (_, natural_height) in natural.items():
        shown = axs[key].get_window_extent().height / fig.dpi
        print(
            f"Panel ({key.lower()}): diagram drawn at {shown / natural_height:.2f}x its natural size"
        )
    print(f"Figure size: {TEXT_WIDTH:.2f} x {fig.get_size_inches()[1]:.2f} in")
    heights = {
        key: cells[key].get_position().height * fig.get_size_inches()[1]
        for key in "CDE"
    }
    print(
        "Bottom row heights (in): domain in (c) {C:.3f}, (d) {D:.3f}; axes box in (e) {E:.3f}".format(
            **heights
        )
    )
    n_iter = len(next(iter(data.values())))
    print(f"VTK: {vtk_path}  ({n_iter} logged iterations)")
    return fig


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--vtk-dir", required=True, help="Directory with design_XXXX.vtk files"
    )
    p.add_argument(
        "--history-dir", required=True, help="Directory containing flume.log"
    )
    p.add_argument(
        "--domain-image",
        required=True,
        help="Panel (a): design domain (.pdf or TikZ .tex)",
    )
    p.add_argument(
        "--dag-image", required=True, help="Panel (b): system graph (.pdf or TikZ .tex)"
    )
    p.add_argument(
        "--field",
        default="rho_filtered",
        help="Field for panel (d): a field in the design VTK, a buckling mode "
        "(mode_00 is the first) drawn as a mode shape, or 'stress' for the von "
        "Mises stress in stress_XXXX.vtk",
    )
    p.add_argument(
        "--field-title",
        default=None,
        help="Title for panel (d) (default: 'Buckling mode k', 'von Mises stress' or "
        "'Field of interest')",
    )
    p.add_argument(
        "--iteration",
        type=int,
        default=None,
        help="VTK iteration to plot (default: last)",
    )
    p.add_argument(
        "--c0",
        type=float,
        default=None,
        help="Reference compliance; compliance is plotted as c/c0 "
        "(default: the first logged compliance)",
    )
    p.add_argument(
        "--bottom-height",
        type=float,
        default=1.6,
        help="Height in inches of the bottom row's cells (sets the topologies' size; "
        "the TikZ design domain is drawn to match)",
    )
    p.add_argument(
        "--out",
        default=None,
        help="Output file (pdf/png/svg); shows the figure if omitted",
    )
    return p.parse_args()


def save_figure(fig, out):
    """
    Save the figure. In PDF output the diagram panels are vector graphics: the
    figure is saved without their rasters, and pdflatex places each diagram's
    PDF over its axes box. Other formats keep the rasters.
    """
    out = Path(out)
    # No bbox_inches="tight": keep the figure exactly TEXT_WIDTH wide
    if out.suffix.lower() != ".pdf" or not getattr(fig, "diagrams", None):
        fig.savefig(out, dpi=DPI, facecolor="white")
        return

    fig.canvas.draw()  # apply the axes' aspect, so their boxes are final
    width, height = fig.get_size_inches() * 72  # bp
    puts = []
    for ax, pdf in fig.diagrams.items():
        box = ax.get_position()
        puts.append(
            f"\\put({box.x0 * width:.3f},{box.y0 * height:.3f}){{\\includegraphics"
            f"[width={box.width * width:.3f}bp,height={box.height * height:.3f}bp]"
            f"{{{Path(pdf).resolve()}}}}}"
        )
        for image in ax.images:
            image.set_visible(False)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        fig.savefig(tmp / "base.pdf", dpi=DPI, facecolor="white")
        (tmp / "overlay.tex").write_text(
            "\\documentclass[border=0pt]{standalone}\n"
            "\\usepackage{graphicx}\n"
            "\\begin{document}\n"
            "\\setlength{\\unitlength}{1bp}\n"
            f"\\begin{{picture}}({width:.3f},{height:.3f})\n"
            "\\put(0,0){\\includegraphics{base.pdf}}\n"
            + "\n".join(puts)
            + "\n\\end{picture}\n\\end{document}\n"
        )
        _run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "overlay.tex"],
            cwd=tmp,
        )
        shutil.copyfile(tmp / "overlay.pdf", out)

    for ax in fig.diagrams:
        for image in ax.images:
            image.set_visible(True)


if __name__ == "__main__":
    args = parse_args()
    fig = make_figure(args)
    if args.out:
        save_figure(fig, args.out)
        print(f"Saved {args.out}")
    else:
        plt.show()
