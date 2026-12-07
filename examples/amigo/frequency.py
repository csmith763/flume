import os
import shutil
import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree
from amigo.fem import Problem, Mesh, basis, build_grid
import amigo as am
import argparse
from flume.interfaces.paropt_interface import FlumeParOptInterface
from flume.base_classes.system import System
from flume.base_classes.amigo import AmigoStatic, AmigoEigenvalue, AmigoOutput
from ks_aggregation import KSAggregation
from symmetry import data_dof_coordinates

from amigo_topology import (
    create_filter,
    create_plane_stress,
    create_plane_stress_mass,
    heaviside_projection,
    set_projection,
    set_simp,
    _density_data_space,
    _physical_density,
)


def create_beam_volume_model(
    mesh: Mesh,
    targets: list[str],
    bc_lines: list[str],
    build: bool = True,
    project: bool = False,
    beta: float = 1.0,
    eta: float = 0.5,
):
    # Initialize the filter spaces
    soln_space = basis.SolutionSpace({"soln": {("u", "v"): "H1"}})
    geo_space = basis.SolutionSpace({"geo": {("x", "y"): "H1"}})
    data_space = _density_data_space(project)

    def volume_output(soln, data=None, geo=None):
        outputs = {}
        outputs["volume"] = _physical_density(data, project)
        return outputs

    integrand_map = {
        "all": {"target": targets, "integrand": volume_output},
    }

    bc_map = {
        "bcs": {"type": "dirichlet", "target": bc_lines, "input": ["u", "v"]},
    }

    # Create an amigo model for each mesh
    problem = Problem(
        mesh,
        soln_space,
        geo_space,
        data_space,
        integrand_map={},
        bc_map=bc_map,
    )

    # Create the filter model
    model = problem.create_model("volume")

    if project:
        model.set_data("params.beta", beta)
        model.set_data("params.eta", eta)

    output_names = ["volume"]
    output_map = {
        "all": {
            "names": output_names,
            "target": targets,
            "function": volume_output,
        }
    }
    problem.add_integrated_output(model, output_map=output_map)

    # Build the model
    if build:
        model.build_module()

    model.initialize()

    return model, problem


class BetaContinuation:
    """
    ParOpt `update` hook for continuation of the Heaviside projection sharpness
    beta and, optionally, the SIMP exponent p.

    beta is held at beta0 until iteration `beta_start`, then multiplied by
    `factor` at `beta_start` and every `every` iterations after, up to `beta_max`:

        beta(it) = beta0                                              it <  beta_start
                 = min(beta0 * factor**((it - beta_start)//every + 1), beta_max)  otherwise

    If `simp_models` is given, p is held at p0 until iteration `p_start`, then
    increased by `p_step` at `p_start` and every `p_every` iterations after, up
    to `p_max`:

        p(it) = p0                                                    it <  p_start
              = min(p0 + p_step * ((it - p_start)//p_every + 1), p_max)       otherwise

    The new beta is written into every model in `models` and the new p into
    every model in `simp_models` (these must be created with simp=True), so the
    physics, the constraints and the plots stay consistent.

    If `eig_analysis` is given (an AmigoEigenvalue in buckling mode), the
    shift-invert parameter sigma is also updated before every evaluation:

        sigma = sigma_factor * (smallest positive load factor from the last solve)

    Shift-invert returns the eigenvalues closest to sigma, so keeping sigma
    below the critical load factor ensures the lowest buckling modes are found.

    If `log_file` is given, one line is written to it on every call (i.e.
    before every evaluation) with the iteration, beta, p and sigma that the
    evaluation will use, plus lam_min, the smallest positive load factor of the
    previous solve (the value sigma was based on). Unused quantities are
    written as nan. The file is overwritten when the object is created, and the
    column headers are repeated every `log_header_every` iterations.
    """

    def __init__(
        self,
        models,
        beta0=1.0,
        beta_max=16.0,
        factor=2.0,
        every=10,
        eta=0.5,
        beta_start=None,
        simp_models=None,
        p0=3.0,
        p_max=3.0,
        p_step=0.5,
        p_every=10,
        p_start=None,
        eig_analysis=None,
        sigma_factor=0.5,
        log_file=None,
        log_header_every=10,
    ):
        self.models = models
        self.beta0 = beta0
        self.beta_max = beta_max
        self.factor = factor
        self.every = every
        self.eta = eta
        # Default keeps the original schedule: first increase at iteration `every`
        self.beta_start = every if beta_start is None else beta_start
        self.beta = beta0

        self.simp_models = simp_models if simp_models is not None else []
        self.p0 = p0
        self.p_max = p_max
        self.p_step = p_step
        self.p_every = p_every
        self.p_start = p_every if p_start is None else p_start
        self.p = p0

        self.eig_analysis = eig_analysis
        self.sigma_factor = sigma_factor
        self.lam_min = np.nan  # smallest positive load factor of the last solve

        self.log_file = log_file
        if self.log_file is not None:
            log_dir = os.path.dirname(self.log_file)
            if log_dir:
                os.makedirs(log_dir, exist_ok=True)
            open(self.log_file, "w").close()
        self.log_header_every = log_header_every
        self._log_block = None  # iteration block of the last header written

    def beta_schedule(self, it_num):
        if it_num < self.beta_start:
            return self.beta0
        n = (it_num - self.beta_start) // self.every + 1
        return min(self.beta0 * self.factor**n, self.beta_max)

    def p_schedule(self, it_num):
        if it_num < self.p_start:
            return self.p0
        n = (it_num - self.p_start) // self.p_every + 1
        return min(self.p0 + self.p_step * n, self.p_max)

    def __call__(self, it_num):
        beta = self.beta_schedule(it_num)
        if beta != self.beta:
            print(f"[continuation] iter {it_num}: beta {self.beta:g} -> {beta:g}")
            self.beta = beta
            for model in self.models:
                set_projection(model, self.beta)

        if self.simp_models:
            p = self.p_schedule(it_num)
            if p != self.p:
                print(f"[continuation] iter {it_num}: SIMP p {self.p:g} -> {p:g}")
                self.p = p
                for model in self.simp_models:
                    set_simp(model, self.p)

        self._update_sigma(it_num)
        self._write_log(it_num)

    def _write_log(self, it_num):
        """Append the values used for the coming evaluation to the log file."""
        if self.log_file is None:
            return
        p = self.p if self.simp_models else np.nan
        sigma = (
            self.eig_analysis.parameters["sigma"]
            if self.eig_analysis is not None
            else np.nan
        )
        with open(self.log_file, "a") as f:
            # Header before the first row and at the start of every block of
            # log_header_every iterations (once per block, even if the hook is
            # called more than once in an iteration)
            block = it_num // self.log_header_every
            if block != self._log_block:
                if self._log_block is not None:
                    f.write("\n")
                f.write(
                    f"{'iter':>6} {'beta':>10} {'p':>8} {'sigma':>14} {'lam_min':>14}\n"
                )
                self._log_block = block
            f.write(
                f"{it_num:6d} {self.beta:10.4g} {p:8.4g} {sigma:14.6e} {self.lam_min:14.6e}\n"
            )

    def _update_sigma(self, it_num):
        """Place sigma below the smallest positive load factor of the last solve."""
        if self.eig_analysis is None or self.eig_analysis.lam is None:
            return

        lam = np.asarray(self.eig_analysis.lam).real
        lam_pos = lam[lam > 0.0]
        if lam_pos.size == 0:
            print(f"[continuation] iter {it_num}: no positive load factors, sigma unchanged")
            return

        self.lam_min = lam_pos.min()
        sigma_old = self.eig_analysis.parameters["sigma"]
        sigma = self.sigma_factor * lam_pos.min()
        self.eig_analysis.parameters["sigma"] = sigma
        print(
            f"[continuation] iter {it_num}: sigma {sigma_old:.4g} -> {sigma:.4g} "
            f"(lam_min = {lam_pos.min():.4g})"
        )

    def project(self, rho):
        """Numpy projection at the current beta (for plotting)."""
        return heaviside_projection(rho, self.beta, self.eta, tanh=np.tanh)


def build_edge_lines(mesh: Mesh, domains: list[str], z_offset: float = 1e-3):
    """
    Build a pyvista PolyData of line segments for the given edge domains of
    the mesh (e.g. the lines where boundary conditions are applied).

    The lines are lifted slightly out of the plane (z_offset) so they draw on
    top of the density field when viewed in the xy-plane.
    """
    block_ids = mesh.get_block_ids(domains)
    if len(block_ids) == 0:
        raise ValueError(f"No mesh blocks found for domain(s) {domains!r}")

    X = np.asarray(mesh.X, dtype=float)
    points = np.zeros((X.shape[0], 3))
    dim = min(X.shape[1], 3)
    points[:, :dim] = X[:, :dim]
    points[:, 2] += z_offset

    # Each edge element contributes a 2-point line between its end vertices
    conn = np.vstack([np.asarray(mesh.get_vertex_conn(b))[:, :2] for b in block_ids])
    lines = np.hstack([np.full((conn.shape[0], 1), 2), conn]).ravel()

    # Drop the unused mesh points
    return pv.PolyData(points, lines=lines).clean()


def add_edge_sets(plotter, edge_sets):
    """Draw labeled edge sets, as (label, PolyData, color) tuples, plus a legend."""
    if not edge_sets:
        return
    for label, edges, color in edge_sets:
        plotter.add_mesh(
            edges,
            color=color,
            line_width=6,
            render_lines_as_tubes=True,
            label=label,
        )
    plotter.add_legend(bcolor="white", face="line", size=(0.18, 0.08))


class DesignVisualizer:
    """
    Callback for FlumeParOptInterface that plots the filtered density field
    during the optimization.

    The pyvista grid is built once (on the first call) and only its "rho"
    point data is updated afterward, so the cost per iteration is small.

    Parameters
    ----------
    filter_problem, filter_model :
        The Amigo filter problem/model used to build the grid
    filter_analysis : AmigoStatic
        The Flume filter node whose "data.rho" output is plotted
    every : int
        Plot every `every` iterations
    live : bool
        Show an interactive window that updates during the optimization (default
        False: plots are rendered off-screen and only saved to save_dir)
    save_dir : str or None
        If given, save a PNG of the design to this directory at each plotted iteration
    project_fn : callable or None
        If given, applied to the filtered density before plotting (e.g. the
        Heaviside projection) so the plot shows the physical density
    edge_sets : list of (label, PolyData, color) or None
        Edges to overlay on the design (e.g. boundary-condition lines from
        build_edge_lines), shown with a legend
    clear_save_dir : bool
        If True (default) and save_dir/vtk_dir already exist, delete their
        contents first so the folders only hold files from the current run
    vtk_dir : str or None
        If given, write a legacy .vtk file (design_XXXX.vtk) to this directory at
        each plotted iteration. The file holds, on the filter mesh:
          point data "xdv"          design variables (full nodal field)
          point data "rho_filtered" filtered density
          point data "rho"          physical density (after project_fn, if any)
          cell data  "rho_elem"     elemental density: mean of the physical
                                    density over each element's nodes
          point data "mode_00", ... eigenvectors (u, v, 0) sorted by eigenvalue,
                                    if eig_analysis is given
          field data "eigenvalues"  the matching sorted eigenvalues
    eig_analysis : AmigoEigenvalue or None
        Eigenvalue node whose eigenvectors are written to the .vtk files
    eig_problem : amigo.fem.Problem or None
        FEM problem of eig_analysis.b_model, used to locate the eigenvector
        DOFs (required with eig_analysis)
    n_modes : int or None
        Number of (lowest) modes to write; None writes all of them
    """

    def __init__(
        self,
        filter_problem,
        filter_model,
        filter_analysis,
        every=1,
        live=False,
        save_dir=None,
        project_fn=None,
        edge_sets=None,
        clear_save_dir=True,
        vtk_dir=None,
        eig_analysis=None,
        eig_problem=None,
        n_modes=None,
    ):
        self.project_fn = project_fn
        self.edge_sets = edge_sets
        self.problem = filter_problem
        self.model = filter_model
        self.analysis = filter_analysis
        self.every = every
        self.live = live
        self.save_dir = save_dir
        self.grid = None
        self.plotter = None

        self.vtk_dir = vtk_dir
        self.eig_analysis = eig_analysis
        self.eig_problem = eig_problem
        self.n_modes = n_modes
        if eig_analysis is not None and eig_problem is None:
            raise ValueError("eig_problem is required when eig_analysis is given")
        self._xdv_map = None  # grid point -> xdv data DOF
        self._mode_map = None  # grid point -> (u index, v index) in the eigen model

        for d in {self.save_dir, self.vtk_dir} - {None}:
            if clear_save_dir and os.path.isdir(d):
                self._clear_dir(d)
            os.makedirs(d, exist_ok=True)

    @staticmethod
    def _clear_dir(path):
        """Delete everything inside `path`, keeping the directory itself."""
        target = os.path.realpath(path)
        protected = {
            os.path.realpath(os.getcwd()),
            os.path.realpath(os.path.expanduser("~")),
            os.path.realpath(os.sep),
        }
        if target in protected:
            raise ValueError(
                f"Refusing to clear save_dir={path!r}: it resolves to {target!r}"
            )

        for entry in os.listdir(target):
            entry_path = os.path.join(target, entry)
            if os.path.isdir(entry_path) and not os.path.islink(entry_path):
                shutil.rmtree(entry_path)
            else:
                os.remove(entry_path)

    def _current_rho(self):
        rho = np.asarray(self.analysis.outputs["data.rho"].value).reshape(-1)
        if self.project_fn is not None:
            rho = self.project_fn(rho)
        return rho

    @staticmethod
    def _match_points(points, coords, what):
        """Index into coords of the point matching each grid point."""
        dist, idx = cKDTree(np.asarray(coords)[:, :2]).query(np.asarray(points)[:, :2])
        if dist.max() > 1e-8:
            raise ValueError(
                f"Could not match the {what} DOFs to the filter grid points "
                f"(largest distance {dist.max():.3e})"
            )
        return idx

    def _setup_vtk_maps(self):
        """Map the xdv and eigenvector DOFs onto the filter grid points (once)."""
        pts = self.grid.points
        self._xdv_map = self._match_points(
            pts, data_dof_coordinates(self.problem, "xdv"), "xdv"
        )

        if self.eig_analysis is not None:
            model = self.eig_analysis.b_model
            problem = self.eig_problem
            iu = np.asarray(model.get_indices("soln.u")).reshape(-1)
            iv = np.asarray(model.get_indices("soln.v")).reshape(-1)
            # build_grid places one point per solution DOF, in DOF order
            u_pts = build_grid(problem, "u", model.create_vector()).points
            dof = self._match_points(pts, u_pts, "eigenvector")
            self._mode_map = (iu[dof], iv[dof])

    def _write_vtk(self, it_number):
        if self._xdv_map is None:
            self._setup_vtk_maps()

        grid = self.grid.copy(deep=True)
        grid.clear_data()

        xdv = np.asarray(self.analysis.variables["data.xdv"].value).reshape(-1)
        grid.point_data["xdv"] = xdv[self._xdv_map]
        grid.point_data["rho_filtered"] = np.asarray(
            self.analysis.outputs["data.rho"].value
        ).reshape(-1)
        rho = self._current_rho()
        grid.point_data["rho"] = rho

        # Elemental density: mean of the nodal physical density over each
        # cell's nodes (in the grid's own cell order)
        grid.cell_data["rho_elem"] = grid.point_data_to_cell_data(
            pass_point_data=False
        ).cell_data["rho"]

        eig = self.eig_analysis
        if eig is not None and eig.Q is not None:
            lam = np.asarray(eig.lam).real
            order = np.argsort(lam)
            if self.n_modes is not None:
                order = order[: self.n_modes]
            full = np.zeros(eig.b_model.create_vector()[:].shape)
            iu, iv = self._mode_map
            for k, i in enumerate(order):
                full[:] = 0.0
                full[eig.free_indices] = np.asarray(eig.Q[:, i]).real
                grid.point_data[f"mode_{k:02d}"] = np.column_stack(
                    [full[iu], full[iv], np.zeros(len(iu))]
                )
            grid.field_data["eigenvalues"] = lam[order]

        grid.field_data["iteration"] = np.array([it_number])
        grid.save(os.path.join(self.vtk_dir, f"design_{it_number:04d}.vtk"))

    def _setup(self):
        x = self.model.create_vector()
        x["soln.rho"] = self._current_rho()
        self.grid = build_grid(self.problem, "rho", x)

        self.plotter = pv.Plotter(off_screen=not self.live)
        self.plotter.add_mesh(
            self.grid,
            scalars="rho",
            cmap="coolwarm",
            clim=[0.0, 1.0],
            show_edges=False,
        )
        add_edge_sets(self.plotter, self.edge_sets)
        self.plotter.view_xy()
        if self.live:
            # Non-blocking window that we refresh each iteration
            self.plotter.show(interactive_update=True, auto_close=False)

    def __call__(self, x, it_number):
        if it_number % self.every != 0:
            return

        if self.grid is None:
            self._setup()
        else:
            self.grid.point_data["rho"] = self._current_rho()

        self.plotter.add_text(f"iter {it_number}", font_size=12, name="iter_label")
        self.plotter.render()
        if self.live:
            self.plotter.update()

        if self.save_dir is not None:
            self.plotter.screenshot(
                os.path.join(self.save_dir, f"design_{it_number:04d}.png")
            )

        if self.vtk_dir is not None:
            self._write_vtk(it_number)

    def close(self):
        if self.plotter is not None:
            self.plotter.close()


if __name__ == "__main__":
    # Set arguments
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--build",
        dest="build",
        action="store_true",
        default=False,
        help="Enable building",
    )
    parser.add_argument(
        "--plot-every",
        dest="plot_every",
        type=int,
        default=5,
        help="Save a design snapshot every N iterations (0 disables plotting)",
    )
    parser.add_argument(
        "--plot-dir",
        dest="plot_dir",
        default="design_history",
        help="Directory where design snapshots are saved",
    )
    args = parser.parse_args()

    mesh = Mesh("beam.inp")
    targets = ["SURFACE1"]
    bc_lines = ["LINE2", "LINE4"]
    traction_lines = []

    # Create the Amigo filter model
    filter_amigo_model, filter_problem = create_filter(
        mesh, targets, args.build, R=0.02
    )

    # Heaviside projection settings (beta is increased by continuation below)
    project = True
    beta0 = 1.0
    eta = 0.5

    # Create the Amigo plane stress model
    elasticity_amigo_model, elasticity_problem = create_plane_stress(
        mesh,
        targets,
        bc_lines,
        traction_lines,
        args.build,
        project=project,
        beta=beta0,
        eta=eta,
    )

    # Create the Amigo mass model
    mass_amigo_model, mass_problem = create_plane_stress_mass(
        mesh, targets, bc_lines, args.build, project=project, beta=beta0, eta=eta
    )

    # Construct the filter node
    filter_flume = AmigoStatic(
        filter_amigo_model,
        "filter",
        data_names=["data.xdv"],
        output_names={"soln.rho": "data.rho"},
    )

    # Set the initial variable values
    vec = filter_amigo_model.create_vector()
    x_init = 0.5 * np.ones(len(vec[:]))
    filter_flume.set_var_values({"data.xdv": x_init})

    # Construct the eigenvalue problem for the natural frequencies
    N = 10
    eigenvalue = AmigoEigenvalue(
        elasticity_amigo_model,
        mass_amigo_model,
        "eigenvalue",
        data_names=["data.rho"],
        output_names={"soln.u": "soln.u", "soln.v": "soln.v"},
        sub_analyses=[filter_flume],
        N=N,
        sigma=0.0,
    )

    # Construct the Flume node that computes the minimum frequency
    rho_ks = 100.0
    ks_mode = "min"

    min_eigenvalue = KSAggregation(
        obj_name="min_eig",
        sub_analyses=[eigenvalue],
        var_name="lam",
        rho_ks=rho_ks,
        N=N,
        ks_mode=ks_mode,
    )

    # Construct the AmigoOutput object that returns the volume of the structure
    volume_model, volume_problem = create_beam_volume_model(
        mesh=mesh,
        targets=targets,
        bc_lines=bc_lines,
        build=args.build,
        project=project,
        beta=beta0,
        eta=eta,
    )

    volume_output = AmigoOutput(
        model=volume_model,
        obj_name="volume",
        data_names=["data.rho"],
        input_names=[],
        output_names=["outputs.volume[0]"],
        sub_analyses=[filter_flume],
    )

    # Construct the system
    system = System("system", top_level_analysis_list=[min_eigenvalue, volume_output])

    # Graph the system network
    system.graph_network("fund_freq_max")

    # Test the adjoints
    filter_flume.declare_design_vars(["data.xdv"])

    # eigenvalue.declare_design_vars(variables=["data.rho"])
    # eigenvalue.test_combined_adjoint(method="fd")

    # min_eigenvalue.test_combined_adjoint(method="fd", debug_print=False)
    # volume_output.test_combined_adjoint(method="fd")

    # exit()

    # Declare the objective function
    objective_name = "min_eig.ks_approx"
    system.declare_objective(global_obj_name=objective_name, obj_scale=-0.01)

    # Declare the volume fraction constraint
    volume_name = "volume.outputs.volume[0]"
    system.declare_constraints(
        global_con_name={volume_name: {"direction": "leq", "rhs": 4.0}}
    )

    # Declare the design variables
    design_name = "filter.data.xdv"
    system.declare_design_vars(global_var_name={design_name: {"lb": 1e-6, "ub": 1.0}})

    # Projection continuation: beta = 1, 2, 4, 8, 16 every 10 iterations
    continuation = BetaContinuation(
        [elasticity_amigo_model, mass_amigo_model, volume_model],
        beta0=beta0,
        beta_max=16.0,
        factor=2.0,
        every=15,
        eta=eta,
    )

    # Edges to overlay on the design plots
    edge_sets = [("Fixed (u = v = 0)", build_edge_lines(mesh, bc_lines), "black")]
    if traction_lines:
        edge_sets.append(("Traction", build_edge_lines(mesh, traction_lines), "magenta"))

    # Construct the interface
    visualizer = None
    if args.plot_every > 0:
        visualizer = DesignVisualizer(
            filter_problem,
            filter_amigo_model,
            filter_flume,
            every=args.plot_every,
            live=False,
            save_dir=args.plot_dir,
            project_fn=continuation.project if project else None,
            edge_sets=edge_sets,
        )
    interface = FlumeParOptInterface(
        flume_sys=system,
        callback=visualizer,
        update=continuation if project else None,
    )
    options = interface.get_paropt_default_options(".")
    options["algorithm"] = "mma"
    options["mma_max_iterations"] = 100
    options["mma_move_limit"] = 1.0

    # Perform the optimization
    result = interface.optimize_system(options=options, check_gradients=False)
    if visualizer is not None:
        visualizer.close()

    x_flume = filter_amigo_model.create_vector()
    rho_final = np.asarray(filter_flume.outputs["data.rho"].value).reshape(-1)
    x_flume["soln.rho"] = continuation.project(rho_final) if project else rho_final

    grid = build_grid(filter_problem, "rho", x_flume)
    plotter = pv.Plotter()
    plotter.add_mesh(grid, scalars="rho", cmap="coolwarm", clim=[0.0, 1.0], show_edges=False)
    add_edge_sets(plotter, edge_sets)
    plotter.view_xy()
    plotter.show()
