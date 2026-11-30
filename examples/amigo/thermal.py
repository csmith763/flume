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

    x = data["xdv"].value

    radius = 0.01
    return 0.5 * (rho**2 + radius**2 * (rx * rx + ry * ry)) - rho * x


def thermal_potential(soln, data=None, geo=None):
    t = soln["t"].value
    tx, ty = soln["t"].grad
    kappa0 = 1

    rho = data["rho"].value
    penalty = kappa0 * rho**3 + 1e-9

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

    return model


def create_thermal(mesh: Mesh, targets: list[str], build: bool = True):
    # Initialize the filter spaces
    soln_space = basis.SolutionSpace({"soln": {"t": "H1"}})
    geo_space = basis.SolutionSpace({"geo": {("x", "y"): "H1"}})
    data_space = basis.SolutionSpace({"data": {"rho": "H1"}})

    # Since target is Non
    integrand_map = {"all": {"target": targets, "integrand": thermal_potential}}

    # Create an amigo model for each mesh
    problem = Problem(
        mesh,
        soln_space,
        geo_space,
        data_space,
        integrand_map=integrand_map,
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

    return model


# Set arguments
parser = argparse.ArgumentParser()
parser.add_argument(
    "--build", dest="build", action="store_true", default=False, help="Enable building"
)
args = parser.parse_args()

mesh = Mesh("plate.inp")
targets = ["SURFACE1"]

filter_amigo_model = create_filter(mesh, targets, args.build)
thermal_amigo_model = create_thermal(mesh, targets, args.build)


filter_flume = AmigoStatic(
    filter_amigo_model, "filter", data_names=["data.xdv"], output_name="data.rho"
)
thermal_flume = AmigoStatic(
    thermal_amigo_model, "thermal", data_names=["data.rho"], sub_analyses=[filter_flume]
)
output_flume = AmigoOutput(
    thermal_amigo_model,
    "output",
    data_names=["data.rho"],
    output_names=["outputs.volume", "outputs.strain_energy"],
    sub_analyses=[thermal_flume, filter_flume],
)

system = System("system", top_level_analysis_list=[output_flume])
system.graph_network("thermal")

objective_name = "output.outputs.strain_energy"
system.declare_objective(global_obj_name=objective_name, obj_scale=1e-1)

volume_name = "output.outputs.volume"
system.declare_constraints(
    global_con_name={volume_name: {"direction": "leq", "rhs": 0.4}}
)

design_name = "filter.data.xdv"
system.declare_design_vars(global_var_name={design_name: {"lb": 1e-6, "ub": 1.0}})

# Construct the interface
interface = FlumeParOptInterface(flume_sys=system)

# Perform the optimization
result = interface.optimize_system(algorithm="mma")
