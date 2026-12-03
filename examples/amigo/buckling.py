import numpy as np
from amigo.fem import Problem, Mesh, basis, build_grid
import amigo as am
import argparse
from flume.interfaces.paropt_interface import FlumeParOptInterface
from flume.base_classes.system import System
from flume.base_classes.amigo import AmigoStatic, AmigoOutput
from ks_aggregation import KSAggregation
from frequency import DesignVisualizer

from amigo_topology import (
    create_filter,
    create_plane_stress,
    create_plane_stress_tangent,
    create_plane_stress_geometric,
)


def traction_potential(soln, data=None, geo=None):
    """External Work Line integral integrand"""
    u = soln["u"].value
    v = soln["v"].value
    # traction force for element
    # W = uT t
    tx = -1
    ty = 0

    W = u * tx + v * ty
    return -W


# Set arguments
parser = argparse.ArgumentParser()
parser.add_argument(
    "--build", dest="build", action="store_true", default=False, help="Enable building"
)
args = parser.parse_args()

# Load in the mesh
mesh = Mesh("plate.inp")
targets = ["SURFACE1"]
bc_lines = ["LINE1"]  # clamped along bottom edge
traction_lines = ["LINE2"]  # traction along right edge

# Construct the filter model
# filter_amigo_model, filter_problem = create_filter(mesh, targets, args.build, R=0.04)


# Create the plane elasticity problem
elasticity_amigo_model, elasticity_problem = create_plane_stress(
    mesh,
    targets,
    bc_lines,
    traction_lines,
    traction_potential,
    build=args.build,
    nonlinear_strain=True,
)

# Create the tangent stiffness matrix
tangent_amigo_model, tangent_problem = create_plane_stress_tangent(
    mesh, targets, bc_lines, traction_lines, traction_potential, build=args.build
)

# Greate the geometric stiffness matrix
geometric_amigo_model, geometric_problem = create_plane_stress_geometric(
    mesh, targets, bc_lines, build=args.build
)

data = elasticity_amigo_model.get_data_vector()
data["data.rho"] = 1.0

np.random.seed(0)

# The solution vector
u0 = elasticity_amigo_model.create_vector()
u0[:] = np.random.uniform(size=len(u0[:]))
elasticity_amigo_model.zero_fixed_entries(u0)

# Evaluate the tangent stiffness matrix from the full nonlinear model
kmat = elasticity_amigo_model.create_matrix()
elasticity_amigo_model.eval_hessian(u0, kmat)

# Evaluate the tangent stiffness matrix from the tangent stiffness matrix model
data = tangent_amigo_model.get_data_vector()
data["data.rho"] = 1.0
data["data.u0"] = u0["soln.u"]
data["data.v0"] = u0["soln.v"]

kmat0 = tangent_amigo_model.create_matrix()
u0_tangent = tangent_amigo_model.create_vector()
tangent_amigo_model.eval_hessian(u0_tangent, kmat0)

kmat = am.tocsr(kmat)
kmat0 = am.tocsr(kmat0)

from scipy.sparse.linalg import norm

diff = kmat - kmat0

error = norm(diff)
print("The error is ", error)
print(kmat.data[:16])
print(kmat0.data[:16])
print(kmat.data[:16] - kmat0.data[:16])


# Set a path
u_path = tangent_amigo_model.create_vector()
u_path[:] = np.random.uniform(size=len(u_path[:]))

gmat = geometric_amigo_model.create_matrix()

data = geometric_amigo_model.get_data_vector()
data["data.rho"] = 1.0
data["data.u0"] = u0["soln.u"]
data["data.v0"] = u0["soln.v"]
data["data.upath"] = u_path["soln.u"]
data["data.vpath"] = u_path["soln.v"]

u_geo = geometric_amigo_model.create_vector()
geometric_amigo_model.eval_hessian(u_geo, gmat)

dh = 1e-6
data = tangent_amigo_model.get_data_vector()
data["data.rho"] = 1.0
data["data.u0"] = u0["soln.u"] + dh * u_path["soln.u"]
data["data.v0"] = u0["soln.v"] + dh * u_path["soln.v"]

kmat1 = tangent_amigo_model.create_matrix()
u0_tangent = tangent_amigo_model.create_vector()
tangent_amigo_model.eval_hessian(u0_tangent, kmat1)

kmat1 = am.tocsr(kmat1)
gmat = am.tocsr(gmat)

gvals = (kmat1.data[:16] - kmat0.data[:16]) / dh
print(gvals)
print(gmat.data[:16])

diff = (gvals - gmat.data[:16]) / gmat.data[:16]
print(np.max(diff))

exit(0)

# # Construct the Flume node for the filter
# filter_flume = AmigoStatic(
#     filter_amigo_model,
#     "filter",
#     data_names=["data.xdv"],
#     output_names={"soln.rho": "data.rho"},
# )
# vec = filter_amigo_model.create_vector()
# filter_flume.set_var_values({"data.xdv": 0.25 * np.ones(len(vec[:]))})

# # Construct the Flume node that computes the displacement solution field
# elasticity_flume = AmigoStatic(
#     elasticity_amigo_model,
#     "elasticity",
#     data_names=["data.rho"],
#     output_names={"soln.u": "soln.u", "soln.v": "soln.v"},
#     sub_analyses=[filter_flume],
#     is_linear=False,
# )

# # Construct the Flume node that outputs the volume
# output_flume = AmigoOutput(
#     elasticity_amigo_model,
#     "output",
#     data_names=["data.rho"],
#     input_names=["soln.u", "soln.v"],
#     output_names=["outputs.volume[0]", "outputs.strain_energy[0]"],
#     sub_analyses=[elasticity_flume, filter_flume],
# )

# # Construct the Flume node that outputs the element-wise stress field
# output_stress = AmigoOutput(
#     stress_amigo_model,
#     "output_stress",
#     data_names=["data.rho"],
#     input_names=["soln.u", "soln.v"],
#     output_names=["output.vonMises"],
#     sub_analyses=[elasticity_flume, filter_flume],
# )

# # Construct the object that approximates the max elemental stress with KS aggregation
# aggregation = KSAggregation(
#     "aggregation",
#     sub_analyses=[output_stress],
#     var_name="output.vonMises",
#     rho_ks=100.0,
#     ks_mode="max",
# )


# # Construct the System for the stress minimization problem with a volume constraint
# system = System("system", top_level_analysis_list=[output_flume, aggregation])

# # Graph the networ,
# system.graph_network("plane_stress")

# # Set the objective as the maximum stress
# objective_name = "aggregation.ks_approx"
# system.declare_objective(global_obj_name=objective_name, obj_scale=1.0e-4)

# # Set the constraint on the volume
# volume_name = "output.outputs.volume[0]"
# system.declare_constraints(
#     global_con_name={volume_name: {"direction": "leq", "rhs": 0.25}}
# )

# # Declare the design variables
# design_name = "filter.data.xdv"
# system.declare_design_vars(global_var_name={design_name: {"lb": 1e-6, "ub": 1.0}})

# visualizer = DesignVisualizer(
#     filter_problem,
#     filter_amigo_model,
#     filter_flume,
#     every=2,
#     live=False,
#     save_dir="min_stress_designs",
#     project_fn=None,
# )

# # Construct the interface
# interface = FlumeParOptInterface(flume_sys=system, callback=visualizer)
# options = interface.get_paropt_default_options(".")
# options["algorithm"] = "mma"
# options["mma_max_iterations"] = 50
# options["mma_move_limit"] = 1.0

# # Perform the optimization
# result = interface.optimize_system(options=options, check_gradients=False)

# x_flume = filter_amigo_model.create_vector()
# x_flume["soln.rho"] = filter_flume.outputs["data.rho"].value

# grid = build_grid(filter_problem, "rho", x_flume)
# grid.plot(scalars="rho", cmap="coolwarm", show_edges=False)
