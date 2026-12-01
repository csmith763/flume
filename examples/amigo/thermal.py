import numpy as np
from amigo.fem import Problem, Mesh, basis, build_grid
import amigo as am
import argparse
from flume.interfaces.paropt_interface import FlumeParOptInterface
from flume.base_classes.system import System
from flume.base_classes.amigo import AmigoStatic, AmigoOutput


def filter_potential(soln, data=None, geo=None):
    rho = soln["rho"].value
    rx, ry = soln["rho"].grad

    # Physical radius
    R = 0.01

    # Helmholtz filter parameter
    r0 = R / (2 * np.sqrt(3))

    x = data["xdv"].value
    return 0.5 * (rho**2 + r0**2 * (rx * rx + ry * ry)) - rho * x


def thermal_potential(soln, data=None, geo=None):
    t = soln["t"].value
    tx, ty = soln["t"].grad
    kappa0 = 1

    rho = data["rho"].value
    penalty = kappa0 * rho**3 + 1e-5

    return 0.5 * penalty * (tx * tx + ty * ty) - t


def thermal_output(soln, data=None, geo=None):
    outputs = {}
    outputs["volume"] = data["rho"].value
    outputs["strain_energy"] = soln["t"].value
    return outputs


def create_filter(mesh: Mesh, targets: list[str], build: bool = True):
    # Initialize the filter spaces
    soln_space = basis.SolutionSpace({"soln": {"rho": "H1"}})
    geo_space = basis.SolutionSpace({"geo": {("x", "y"): "H1"}})
    data_space = basis.SolutionSpace({"data": {"xdv": "H1"}})

    # Since target is Non
    integrand_map = {"all": {"target": targets, "integrand": filter_potential}}

    # Create an amigo model for each mesh
    problem = Problem(
        mesh,
        soln_space,
        geo_space,
        data_space,
        integrand_map=integrand_map,
    )

    # Create the filter model
    model = problem.create_model("filter")

    # Build the model
    if build:
        model.build_module()

    model.initialize()

    return model, problem


def create_thermal(
    mesh: Mesh, targets: list[str], lines: list[str], build: bool = True
):
    # Initialize the filter spaces
    soln_space = basis.SolutionSpace({"soln": {"t": "H1"}})
    geo_space = basis.SolutionSpace({"geo": {("x", "y"): "H1"}})
    data_space = basis.SolutionSpace({"data": {"rho": "H1"}})

    # Since target is Non
    integrand_map = {"all": {"target": targets, "integrand": thermal_potential}}

    bc_map = {
        "bcs": {"type": "dirichlet", "target": lines, "input": ["t"]},
    }

    # Create an amigo model for each mesh
    problem = Problem(
        mesh,
        soln_space,
        geo_space,
        data_space,
        integrand_map=integrand_map,
        bc_map=bc_map,
    )

    # Create the filter model
    model = problem.create_model("thermal")

    output_names = ["strain_energy", "volume"]
    output_map = {
        "all": {
            "names": output_names,
            "target": targets,
            "function": thermal_output,
        }
    }
    problem.add_integrated_output(model, output_map=output_map)

    # Build the model
    if build:
        model.build_module()

    model.initialize()

    return model, problem


# Set arguments
parser = argparse.ArgumentParser()
parser.add_argument(
    "--build", dest="build", action="store_true", default=False, help="Enable building"
)
args = parser.parse_args()

mesh = Mesh("plate.inp")
targets = ["SURFACE1"]
lines = ["LINE1"]

filter_amigo_model, filter_problem = create_filter(mesh, targets, args.build)
thermal_amigo_model, thermal_problem = create_thermal(mesh, targets, lines, args.build)

filter_flume = AmigoStatic(
    filter_amigo_model,
    "filter",
    data_names=["data.xdv"],
    output_names={"soln.rho": "data.rho"},
)
vec = filter_amigo_model.create_vector()
filter_flume.set_var_values({"data.xdv": 0.25 * np.ones(len(vec[:]))})

thermal_flume = AmigoStatic(
    thermal_amigo_model,
    "thermal",
    data_names=["data.rho"],
    output_names={"soln.t": "soln.t"},
    sub_analyses=[filter_flume],
)
output_flume = AmigoOutput(
    thermal_amigo_model,
    "output",
    data_names=["data.rho"],
    input_names=["soln.t"],
    output_names=["outputs.volume[0]", "outputs.strain_energy[0]"],
    sub_analyses=[thermal_flume, filter_flume],
)

system = System("system", top_level_analysis_list=[output_flume])
system.graph_network("thermal")

objective_name = "output.outputs.strain_energy[0]"
system.declare_objective(global_obj_name=objective_name)

volume_name = "output.outputs.volume[0]"
system.declare_constraints(
    global_con_name={volume_name: {"direction": "leq", "rhs": 0.25}}
)

design_name = "filter.data.xdv"
system.declare_design_vars(global_var_name={design_name: {"lb": 1e-6, "ub": 1.0}})

# Construct the interface
interface = FlumeParOptInterface(flume_sys=system)
options = interface.get_paropt_default_options(".")
options["algorithm"] = "mma"
options["mma_max_iterations"] = 50
options["mma_move_limit"] = 1.0

# Perform the optimization
result = interface.optimize_system(options=options)

x_flume = filter_amigo_model.create_vector()
x_flume["soln.rho"] = filter_flume.outputs["data.rho"].value

grid = build_grid(filter_problem, "rho", x_flume)
grid.plot(scalars="rho", cmap="coolwarm", show_edges=False)
