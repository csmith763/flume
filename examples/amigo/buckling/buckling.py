import os, sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from amigo.fem import Problem, Mesh, basis, build_grid
import amigo as am
import argparse
from types import SimpleNamespace
from flume.interfaces.paropt_interface import FlumeParOptInterface
from flume.base_classes.system import System
from flume.base_classes.analysis import Analysis
from flume.base_classes.state import State
from flume.base_classes.amigo import AmigoStatic, AmigoOutput, AmigoEigenvalue
from ks_aggregation import KSAggregation
from frequency import DesignVisualizer, create_beam_volume_model, BetaContinuation
from styled_dag import draw_dag
from symmetry import MirrorSymmetry, data_dof_coordinates, data_dofs_in_domains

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
    tx = 0.0
    ty = -1.0

    W = u * tx + v * ty
    return -W


def regenerate_mesh(nx: int = 150, filename: str = "column.inp"):
    """
    Writes the compressed-column mesh to 'filename'. nx (elements across the
    width) must be a multiple of 15 with (nx - nx // 15) even, so the load patch
    is resolved exactly and the mesh stays mirror-symmetric. The domain names are
    the same for every nx, so the compiled Amigo modules can be reused.
    """
    import gmsh

    if nx % 15 != 0 or (nx - nx // 15) % 2 != 0:
        raise ValueError(f"nx = {nx} must be a multiple of 15 with nx - nx/15 even")

    # Define the parameters for the mesh
    Lx = 1.0
    Ly = 2.0
    L = Lx / 15  # width of the traction patch (centered on the top edge)
    pad_frac = 0.05

    # Structured (transfinite) quad mesh, mirror-symmetric about x = Lx/2.
    ny = int(round(nx * Ly / Lx))
    n_load = nx // 15  # elements across the load patch / pad
    n_side = (nx - n_load) // 2  # elements on each side of the patch

    # Solid pad under the load: as wide as the traction patch, with a height of pad_frac * Ly rounded to a whole number of elements
    ny_pad = max(1, int(round(pad_frac * ny)))
    ny_low = ny - ny_pad
    y_pad = Ly * ny_low / ny  # bottom of the pad

    print(
        f"Pad: width {L:.4f} ({n_load} elements), height {Ly - y_pad:.4f} "
        f"({ny_pad} elements, {100 * ny_pad / ny:.2f}% of Ly)"
    )

    gmsh.initialize()
    gmsh.model.add("column")
    geo = gmsh.model.geo

    # 3 x 2 block layout: columns [0, xa], [xa, xb], [xb, Lx]; rows [0, y_pad], [y_pad, Ly].
    xs = [0.0, 0.5 * (Lx - L), 0.5 * (Lx + L), Lx]
    ys = [0.0, y_pad, Ly]
    nxs = [n_side, n_load, n_side]
    nys = [ny_low, ny_pad]

    # Points
    pt = {}
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            pt[i, j] = geo.addPoint(x, y, 0.0)

    # Horizontal lines h[i, j] from (i, j) to (i+1, j); vertical lines v[i, j] from (i, j) to (i, j+1)
    h, v = {}, {}
    for j in range(len(ys)):
        for i in range(len(xs) - 1):
            h[i, j] = geo.addLine(pt[i, j], pt[i + 1, j])
            geo.mesh.setTransfiniteCurve(h[i, j], nxs[i] + 1)
    for j in range(len(ys) - 1):
        for i in range(len(xs)):
            v[i, j] = geo.addLine(pt[i, j], pt[i, j + 1])
            geo.mesh.setTransfiniteCurve(v[i, j], nys[j] + 1)

    # One transfinite surface per block
    surf = {}
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            loop = geo.addCurveLoop([h[i, j], v[i + 1, j], -h[i, j + 1], -v[i, j]])
            surf[i, j] = geo.addPlaneSurface([loop])
            geo.mesh.setTransfiniteSurface(surf[i, j])
            geo.mesh.setRecombine(2, surf[i, j])

    geo.synchronize()

    # amigo's INP reader names domains after gmsh's element blocks, i.e. the entity
    # tags (SURFACE<tag>, LINE<tag>), and ignores the named *ELSET groups below. With
    # the creation order above the tags are fixed:
    #   design: SURFACE1, SURFACE2, SURFACE3, SURFACE4, SURFACE6
    #   pad:    SURFACE5
    #   clamp:  LINE1, LINE2, LINE3 (bottom edge)
    #   load:   LINE8 (traction patch, top edge)
    # The named groups are kept for viewing the mesh in other tools.
    pad_block = (1, 1)
    design = [s for key, s in surf.items() if key != pad_block]
    gmsh.model.addPhysicalGroup(2, design, name="DESIGN")
    gmsh.model.addPhysicalGroup(2, [surf[pad_block]], name="PAD")
    gmsh.model.addPhysicalGroup(
        1, [h[i, 0] for i in range(3)], name="CLAMP"
    )  # bottom edge
    gmsh.model.addPhysicalGroup(
        1, [h[1, 2]], name="LOAD"
    )  # traction patch on the top edge

    domains = {
        "design": [f"SURFACE{s}" for s in design],
        "pad": [f"SURFACE{surf[pad_block]}"],
        "clamp": [f"LINE{h[i, 0]}" for i in range(3)],
        "load": [f"LINE{h[1, 2]}"],
    }
    print("amigo domain names:", domains)

    gmsh.model.mesh.generate(2)
    gmsh.write(filename)

    # if not args.nopopup:
    #     gmsh.fltk.run()
    gmsh.finalize()

    return


class InverseEigenvalue(Analysis):
    """
    Computes mu = 1 / lam element-wise from an array of buckling load factors.

    Maximizing the smallest positive load factor is equivalent to minimizing the
    largest mu, so mu can be passed to a KS max aggregation. Negative load factors
    map to negative mu and therefore have little influence on the KS max.
    """

    def __init__(
        self,
        obj_name: str,
        sub_analyses: list = [],
        var_name: str = "lam",
        scale_input_vec: float = 1.0,
        **kwargs,
    ):
        # Set the default parameters
        self.default_parameters = {"N": 10}

        # Perform the base class object initialization
        super().__init__(obj_name=obj_name, sub_analyses=sub_analyses, **kwargs)

        # Store the variable name
        self.var_name = var_name

        # Store the scalar value
        self.scale_input_vec = scale_input_vec

        # Set the default states for the variables
        lam_var = State(
            value=np.ones(self.parameters["N"]),
            desc="Buckling load factors from the eigenvalue problem",
            source=self,
        )

        # Construct the variables dictionary
        self.variables = {var_name: lam_var}

        return

    def _analyze(self):
        """
        Computes the inverse of the buckling load factors.
        """
        lam = self.variables[self.var_name].value

        # Store the outputs
        self.outputs = {}
        self.outputs["mu"] = State(
            value=self.scale_input_vec / lam,
            desc=f"Inverse of the variables named '{self.var_name}'.",
            source=self,
        )

        return

    def _analyze_adjoint(self):
        """
        Propagates the derivative through mu = 1 / lam, i.e. dmu/dlam = -1 / lam**2.
        """
        lam = self.variables[self.var_name].value
        mub = self.outputs["mu"].deriv

        lamb = self.variables[self.var_name].deriv
        lamb += -mub * self.scale_input_vec / lam**2

        self.variables[self.var_name].set_deriv_value(deriv_val=lamb)

        return


# ----- MODEL PARAMETERS -----
R = 0.04  # filter radius
project = True
beta0 = 1.0
eta = 0.5
p0 = 3.0  # initial SIMP exponent (raised by the continuation below)

# Domain names follow the block layout in regenerate_mesh
targets = ["SURFACE1", "SURFACE2", "SURFACE3", "SURFACE4", "SURFACE6"]  # design region
pad_targets = ["SURFACE5"]  # solid non-design pad under the load
all_targets = targets + pad_targets

# Define the boundary condition and traction lines
bc_lines = ["LINE1", "LINE2", "LINE3"]  # clamped along bottom edge

traction_lines = [
    "LINE8"
]  # traction along the top surface of width L/15 centered about the middle of the column


def build_system(
    mesh_file: str = "column.inp",
    build: bool = False,
    beta: float = beta0,
    p: float = p0,
    N: int = 6,
    rho_ks: float = 60.0,
    symmetric: bool = True,
):
    """
    Builds the Amigo models and the Flume nodes for the compressed-column problem.

    Returns a SimpleNamespace with the mesh, the Amigo models/problems and every
    Flume node (symmetry, filter, elasticity, tangent, buckling, inv_blf,
    ks_aggregate, volume, compliance). The flume System is not created here, since
    its top-level analyses depend on the study (see main()).
    """
    mesh = Mesh(mesh_file)

    # ----- AMIGO MODELS CONSTRUCTION -----
    # Construct the filter model
    filter_amigo_model, filter_problem = create_filter(mesh, all_targets, build, R=R)

    # Create the volume model
    volume_model, volume_problem = create_beam_volume_model(
        mesh=mesh,
        targets=targets,
        bc_lines=bc_lines,
        build=build,
        project=project,
        beta=beta,
        eta=eta,
    )

    # Create the plane elasticity problem
    elasticity_amigo_model, elasticity_problem = create_plane_stress(
        mesh,
        targets,
        bc_lines,
        traction_lines,
        traction_potential,
        build=build,
        nonlinear_strain=True,
        project=project,
        beta=beta,
        eta=eta,
        simp=True,
        p=p,
        solid_targets=pad_targets,
    )

    # Create the tangent stiffness matrix
    tangent_amigo_model, tangent_problem = create_plane_stress_tangent(
        mesh,
        targets,
        bc_lines,
        traction_lines,
        traction_potential,
        build=build,
        project=project,
        beta=beta,
        eta=eta,
        simp=True,
        p=p,
        solid_targets=pad_targets,
    )

    # Create the geometric stiffness matrix
    geometric_amigo_model, geometric_problem = create_plane_stress_geometric(
        mesh,
        targets,
        bc_lines,
        build=build,
        project=project,
        beta=beta,
        eta=eta,
        simp=True,
        p=p,
        solid_targets=pad_targets,
    )

    # ----- FLUME OBJECT CONSTRUCTION -----
    # Mirror symmetry about x = 0.5: the design variables live on the left half
    # (including the centerline) and are mirrored to the full nodal field xdv
    symmetry_flume = None
    if symmetric:  # the pad's xdv = 1 is applied through the symmetry node
        symmetry_flume = MirrorSymmetry(
            "symmetry",
            coords=data_dof_coordinates(filter_problem, "xdv"),
            center=0.5,
            axis=0,
            output_name="data.xdv",
            var_name="x_half",
            # Hold xdv = 1 on the pad nodes (solid, not design variables)
            fixed_dofs=data_dofs_in_domains(filter_problem, "xdv", pad_targets),
            fixed_value=1.0,
        )
        symmetry_flume.set_var_values({"x_half": 0.5 * np.ones(symmetry_flume.n_half)})

    # Construct the Flume node for the filter
    filter_flume = AmigoStatic(
        filter_amigo_model,
        "filter",
        data_names=["data.xdv"],
        output_names={"soln.rho": "data.rho"},
        sub_analyses=[symmetry_flume] if symmetric else [],
    )
    vec = filter_amigo_model.create_vector()
    filter_flume.set_var_values({"data.xdv": 0.5 * np.ones(len(vec[:]))})

    # Construct the Flume node that computes the displacement solution field
    elasticity_flume = AmigoStatic(
        elasticity_amigo_model,
        "elasticity",
        data_names=["data.rho"],
        output_names={"soln.u": "data.u0", "soln.v": "data.v0"},
        sub_analyses=[filter_flume],
        is_linear=False,
        solver_type=am.SolverType.LDL,
    )

    # Create the Flume node that takes in the density field and outputs the volume of the design
    volume_output = AmigoOutput(
        model=volume_model,
        obj_name="volume",
        data_names=["data.rho"],
        input_names=[],
        output_names=["outputs.volume[0]"],
        sub_analyses=[filter_flume],
    )

    # Create the Flume node that outputs the compliance f^T u of the static solution
    compliance_output = AmigoOutput(
        model=elasticity_amigo_model,
        obj_name="compliance",
        data_names=["data.rho"],
        input_names={"soln.u": "data.u0", "soln.v": "data.v0"},
        output_names=["outputs.compliance[0]"],
        sub_analyses=[elasticity_flume, filter_flume],
    )

    # Create the Flume node that computes the solution path tangent
    tangent_flume = AmigoStatic(
        model=tangent_amigo_model,
        obj_name="solution_path_tangent",
        data_names=["data.rho", "data.u0", "data.v0"],
        output_names={"soln.u": "data.upath", "soln.v": "data.vpath"},
        sub_analyses=[elasticity_flume, filter_flume],
        solver_type=am.SolverType.LDL,
    )

    # Create the linearized buckling analysis object
    linearized_buckling = AmigoEigenvalue(
        a_model=geometric_amigo_model,
        b_model=tangent_amigo_model,
        obj_name="linear_buckling",
        a_data_names=["data.rho", "data.u0", "data.v0", "data.upath", "data.vpath"],
        b_data_names=["data.rho", "data.u0", "data.v0"],
        output_names={"soln.u": "soln.u", "soln.v": "soln.v"},
        sub_analyses=[filter_flume, elasticity_flume, tangent_flume],
        N=N,
        mode="buckling",
        sigma=1.0e3,
    )

    # Construct the node that computes the inverse of the buckling load factors
    inv_blf = InverseEigenvalue(
        obj_name="invert_blf",
        sub_analyses=[linearized_buckling],
        var_name="lam",
        N=N,
        scale_input_vec=1.0e4,
    )

    # Construct the Flume node that computes the minimum buckling load factor
    ks_aggregate = KSAggregation(
        obj_name="aggregation",
        sub_analyses=[inv_blf],
        var_name="mu",
        rho_ks=rho_ks,
        N=N,
        ks_mode="max",
    )

    return SimpleNamespace(
        mesh=mesh,
        symmetric=symmetric,
        # Amigo models and problems
        filter_amigo_model=filter_amigo_model,
        filter_problem=filter_problem,
        volume_model=volume_model,
        volume_problem=volume_problem,
        elasticity_amigo_model=elasticity_amigo_model,
        elasticity_problem=elasticity_problem,
        tangent_amigo_model=tangent_amigo_model,
        tangent_problem=tangent_problem,
        geometric_amigo_model=geometric_amigo_model,
        geometric_problem=geometric_problem,
        # Flume nodes
        symmetry=symmetry_flume,
        filter=filter_flume,
        elasticity=elasticity_flume,
        tangent=tangent_flume,
        buckling=linearized_buckling,
        inv_blf=inv_blf,
        ks_aggregate=ks_aggregate,
        volume=volume_output,
        compliance=compliance_output,
    )


def main():
    # ----- MESH INFORMATION CONSTRUCTION -----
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
        "--compliance-min",
        action="store_true",
        help="Triggers volume-constrained compliance minimization instead of BLF maximization.",
    )

    parser.add_argument(
        "--evaluate",
        metavar="VTK",
        default=None,
        help="Compute the buckling load factors of the design (xdv) in this VTK file, store them in its field data (eigenvalues), then exit.",
    )

    parser.add_argument(
        "--evaluate-p",
        type=float,
        default=5.0,
        help="SIMP exponent used with --evaluate (beta is set to 8).",
    )

    parser.add_argument(
        "--regenerate-mesh",
        "-mesh",
        action="store_true",
        help="Triggers the regeneration of the mesh.",
    )

    # Parse the args
    args = parser.parse_args()

    # Regenerate (if necessary) and load in the mesh
    if args.regenerate_mesh:
        regenerate_mesh()

    # Build the Amigo models and Flume nodes on the compressed column mesh
    S = build_system("column.inp", build=args.build)
    symmetric = S.symmetric
    symmetry_flume = S.symmetry
    filter_flume = S.filter
    filter_problem = S.filter_problem
    filter_amigo_model = S.filter_amigo_model
    elasticity_amigo_model = S.elasticity_amigo_model
    tangent_amigo_model = S.tangent_amigo_model
    geometric_amigo_model = S.geometric_amigo_model
    volume_model = S.volume_model
    tangent_problem = S.tangent_problem
    linearized_buckling = S.buckling
    ks_aggregate = S.ks_aggregate
    volume_output = S.volume
    compliance_output = S.compliance

    # if symmetric:
    #     symmetry_flume.declare_design_vars(variables=["x_half"])
    # else:
    #     filter_flume.declare_design_vars(variables=["data.xdv"])
    # ks_aggregate.test_combined_adjoint(method="fd")
    # exit(0)

    # ----- EVALUATE A SAVED DESIGN -----
    # Load xdv from a VTK file written by DesignVisualizer, set the final
    # continuation values (beta = 8, p = --evaluate-p) and solve the eigenproblem.
    if args.evaluate:
        import pyvista as pv
        from scipy.spatial import cKDTree
        from amigo_topology import set_projection, set_simp

        grid = pv.read(args.evaluate)
        dist, idx = cKDTree(grid.points[:, :2]).query(
            data_dof_coordinates(filter_problem, "xdv")[:, :2]
        )
        assert dist.max() < 1e-8, "VTK points do not match the mesh"
        xdv = np.asarray(grid.point_data["xdv"])[idx]
        symmetry_flume.set_var_values({"x_half": xdv[symmetry_flume.half_nodes]})

        for model in [
            elasticity_amigo_model,
            tangent_amigo_model,
            geometric_amigo_model,
        ]:
            set_projection(model, 8.0)
            set_simp(model, args.evaluate_p)

        # Solve twice: the second time with sigma = 0.5 * lam_min, as in the optimization
        for _ in range(2):
            linearized_buckling.analyzed = False
            linearized_buckling.analyze()
            lam = np.sort(np.asarray(linearized_buckling.lam).real)
            linearized_buckling.parameters["sigma"] = 0.5 * lam[lam > 0].min()
        print("Buckling load factors:", lam)
        print(f"lam_min = {lam[lam > 0].min():.6e}")

        # Store them in the VTK file, as DesignVisualizer does for BLF runs
        grid.field_data["eigenvalues"] = lam
        grid.save(args.evaluate)
        print(f"Saved the eigenvalues to {args.evaluate}")
        sys.exit(0)

    # ----- FLUME SYSTEM CONSTRUCTION -----
    # Set the information for compliance min./BLF max.
    if args.compliance_min:
        top_level_list = [volume_output, compliance_output]
        system_name = "comp_min"
        objective_name = "compliance.outputs.compliance[0]"
        obj_scale = 1e6
    else:
        top_level_list = [ks_aggregate, volume_output, compliance_output]
        system_name = "BLF_max"
        objective_name = "aggregation.ks_approx"
        obj_scale = 1.0

    # Construct the system
    system = System(
        sys_name=system_name,
        top_level_analysis_list=top_level_list,
        log_prefix=f"output/{system_name}_design_history",
    )

    # Graph the network
    palette = {
        "analysis": "#8CD17D",  # Flume green
        "top_level": "#5FB7EA",  # Flume blue
        # Block colors (Tableau 10, the same family as the Flume colors)
        "static": "#B07AA1",  # purple
        "eigenvalue": "#E15759",  # red
        "function": "#F28E2B",  # orange
    }

    # Block types: (legend text, color)
    amigo_blocks = {
        AmigoStatic: ("Static Block", palette["static"]),
        AmigoEigenvalue: ("Eigenvalue Block", palette["eigenvalue"]),
        AmigoOutput: ("Function Block", palette["function"]),
    }
    # Geometry: the TikZ diagram's dimensions (in pt) times 'scale'
    scale = 3
    dag_style = {
        "graph": {
            "rankdir": "LR",
            "ranksep": "1.4",
            "nodesep": "0.8",
            "concentrate": "true",
        },
        "node": {
            "shape": "box",
            "style": "rounded,filled",
            "fillcolor": palette["analysis"] + "80",
            "color": palette["analysis"],
            "penwidth": "5",  # frame line, TikZ 1.5 pt (5:4 keeps the 1.5:1.2 ratio)
            "fontname": "Helvetica",
            "fontsize": str(12 * scale),  # TikZ \large
        },
        "top_level_node": {
            "fillcolor": palette["top_level"] + "80",
            "color": palette["top_level"],
            "fontname": "Helvetica-Bold",
        },
        "edge": {
            "penwidth": str(1 * scale),
            "arrowsize": str(0.8 * scale),
        },  # 1 pt, 8 pt arrows
        "node_types": {
            cls: {"color": color} for cls, (_, color) in amigo_blocks.items()
        },
        # Display names (keyed by obj_name); "\n" starts a new line
        "node_labels": {
            "symmetry": "Mirror\nSymmetry",
            "filter": "Density\nFilter",
            "elasticity": "Elasticity",
            "solution_path_tangent": "Solution Path\nTangent",
            "linear_buckling": "Linearized\nBuckling",
            "invert_blf": "Inverse\nBLF",
            "aggregation": "KS\nAggregation",
            "volume": "Volume",
            "compliance": "Compliance",
        },
        # Legend below the graph, in the order given: block types (inner box), then
        # node types (frame)
        "legend": {
            "Flume": {"color": [palette["analysis"], palette["top_level"]]},
            # Block entries are shown only if the graph has a node of that class
            **{
                text: {"color": color, "node_type": cls}
                for cls, (text, color) in amigo_blocks.items()
            },
            # Node types on a second row, centered under the first
            "Analysis": {"color": palette["analysis"], "frame": True, "row": 1},
            "Top-level analysis": {
                "color": palette["top_level"],
                "frame": True,
                "row": 1,
            },
        },
        # Inner box: border color tinted to 25% for its fill, and its geometry
        "inner_tint": 0.25,
        "inner_box": {
            "penwidth": 4,  # TikZ 1.2 pt
            "gap": round(3.5 * scale),  # frame inner sep
            "padding": 4 * scale,  # node inner sep (~0.33 em)
            # TikZ minimum size 2.2 cm x 1.1 cm (62 x 31 pt), less the padding
            "min_width": (62 - 2 * 4) * scale,
            "min_height": (31 - 2 * 4) * scale,
        },
        "legend_gap": 0.75 * 12 * scale,  # space between the graph and the legend
    }
    draw_dag(system, dag_style, f"output/{system_name}_dag")

    # Set the objective as the minimum buckling load factor
    system.declare_objective(global_obj_name=objective_name, obj_scale=obj_scale)

    # Add the volume constraint
    volume_name = "volume.outputs.volume[0]"
    system.declare_constraints(
        global_con_name={
            volume_name: {"direction": "leq", "rhs": 0.5},
        }
    )

    # Add the compliance constraint, if necessary
    if not args.compliance_min:
        c0 = 5.4326465115e-07
        cs = 5.0
        compliance_max = c0 * cs  # compliance of the initial uniform design (xdv = 0.5)
        compliance_name = "compliance.outputs.compliance[0]"

        system.declare_constraints(
            global_con_name={
                compliance_name: {"direction": "leq", "rhs": compliance_max},
            }
        )

    # Declare the design variables
    design_name = "symmetry.x_half" if symmetric else "filter.data.xdv"
    system.declare_design_vars(global_var_name={design_name: {"lb": 1e-6, "ub": 1.0}})

    # Create the object for projection continuation
    continuation = BetaContinuation(
        [
            elasticity_amigo_model,
            tangent_amigo_model,
            geometric_amigo_model,
            volume_model,
        ],
        # Projection updates
        beta0=beta0,
        beta_max=8.0,
        factor=2.0,
        every=75,
        beta_start=50,
        eta=eta,
        # SIMP updates
        simp_models=[
            elasticity_amigo_model,
            tangent_amigo_model,
            geometric_amigo_model,
        ],
        p0=p0,
        p_max=5.0,
        p_step=0.20,
        p_every=10,
        p_start=50,
        # Shift-invert: sigma = 0.5 * lam_min of the previous solve
        eig_analysis=linearized_buckling,
        sigma_factor=0.5,
        # Record beta, p and sigma before every evaluation
        log_file=f"output/{system_name}_design_history/continuation.log",
    )

    # Construct the interface
    visualizer = DesignVisualizer(
        filter_problem,
        filter_amigo_model,
        filter_flume,
        every=5,
        live=False,
        save_dir=f"output/{system_name}_design_history",
        project_fn=continuation.project if project else None,
        vtk_dir=f"output/{system_name}_vtk",
        eig_analysis=linearized_buckling if not args.compliance_min else None,
        eig_problem=(
            tangent_problem if not args.compliance_min else None
        ),  # problem of the eigen node's b_model
        # edge_sets=edge_sets,
    )

    interface = FlumeParOptInterface(
        flume_sys=system,
        callback=visualizer,
        update=continuation if project else None,
    )
    options = interface.get_paropt_default_options(
        f"output/{system_name}_design_history"
    )
    options["algorithm"] = "mma"
    options["mma_max_iterations"] = 1
    options["mma_move_limit"] = 0.2
    options["mma_asymptote_relax"] = 1.4  # default is 1.2
    options["mma_asymptote_contract"] = 0.7  # default is 0.7

    # Perform the optimization
    result = interface.optimize_system(options=options, check_gradients=False)
    if visualizer is not None:
        visualizer.close()


if __name__ == "__main__":
    main()
