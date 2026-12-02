import os
import numpy as np
import pyvista as pv
from amigo.fem import Problem, Mesh, basis, build_grid
import amigo as am
import argparse
from flume.interfaces.paropt_interface import FlumeParOptInterface
from flume.base_classes.system import System
from flume.base_classes.amigo import AmigoStatic, AmigoEigenvalue, AmigoOutput
from ks_aggregation import KSAggregation

from amigo_topology import (
    create_filter,
    create_plane_stress,
    create_plane_stress_mass,
    heaviside_projection,
    set_projection,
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
        model.set_data("proj.beta", beta)
        model.set_data("proj.eta", eta)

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
    ParOpt `update` hook that increases the projection sharpness beta during
    the optimization: beta = min(beta0 * factor**(it // every), beta_max).

    The new beta is written into every model that uses the projection, so the
    physics, the volume constraint and the plots stay consistent.
    """

    def __init__(self, models, beta0=1.0, beta_max=16.0, factor=2.0, every=10, eta=0.5):
        self.models = models
        self.beta0 = beta0
        self.beta_max = beta_max
        self.factor = factor
        self.every = every
        self.eta = eta
        self.beta = beta0

    def __call__(self, it_num):
        beta = min(self.beta0 * self.factor ** (it_num // self.every), self.beta_max)
        if beta != self.beta:
            print(f"[continuation] iter {it_num}: beta {self.beta:g} -> {beta:g}")
            self.beta = beta
            for model in self.models:
                set_projection(model, self.beta)

    def project(self, rho):
        """Numpy projection at the current beta (for plotting)."""
        return heaviside_projection(rho, self.beta, self.eta, tanh=np.tanh)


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
    ):
        self.project_fn = project_fn
        self.problem = filter_problem
        self.model = filter_model
        self.analysis = filter_analysis
        self.every = every
        self.live = live
        self.save_dir = save_dir
        self.grid = None
        self.plotter = None

        if self.save_dir is not None:
            os.makedirs(self.save_dir, exist_ok=True)

    def _current_rho(self):
        rho = np.asarray(self.analysis.outputs["data.rho"].value).reshape(-1)
        if self.project_fn is not None:
            rho = self.project_fn(rho)
        return rho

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
    grid.plot(scalars="rho", cmap="coolwarm", show_edges=False)
