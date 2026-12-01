import numpy as np
from amigo.fem import Problem, Mesh, basis
import amigo as am


def create_filter(mesh: Mesh, targets: list[str], build: bool = True, R: float = 0.01):
    # Initialize the filter spaces
    soln_space = basis.SolutionSpace({"soln": {"rho": "H1"}})
    geo_space = basis.SolutionSpace({"geo": {("x", "y"): "H1"}})
    data_space = basis.SolutionSpace({"data": {"xdv": "H1"}, "consts": {"R": "const"}})

    def filter_potential(soln, data=None, geo=None):
        rho = soln["rho"].value
        rx, ry = soln["rho"].grad

        # Physical radius
        R = data["R"].value

        # Helmholtz filter parameter
        r0 = R / (2 * np.sqrt(3))

        x = data["xdv"].value
        return 0.5 * (rho**2 + r0**2 * (rx * rx + ry * ry)) - rho * x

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

    model.set_data("consts.R", R)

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


def create_plane_stress(
    mesh: Mesh,
    targets: list[str],
    bc_lines: list[str],
    traction_lines: list[str],
    build: bool = True,
):
    # Initialize the filter spaces
    soln_space = basis.SolutionSpace({"soln": {("u", "v"): "H1"}})
    geo_space = basis.SolutionSpace({"geo": {("x", "y"): "H1"}})
    data_space = basis.SolutionSpace({"data": {"rho": "H1"}})

    def plane_stress_potential(soln, data=None, geo=None):
        """Strain energy density (integrand of TPE equation)"""

        rho = data["rho"].value

        # Displacement gradients in physical space
        ux, uy = soln["u"].grad
        vx, vy = soln["v"].grad

        # Strain components
        exx = ux
        eyy = vy
        exy = uy + vx

        penalty = rho**3

        # Material properties (hardcoded or pull from data)
        E = 70e3 * penalty + 1e-3
        nu = 0.3
        c = E / (1.0 - nu**2)  # poisson's ratio

        # Constitutive matrix C acting on [e11, e22, e12]
        # W = 0.5 * eT C e
        W = 0.5 * c * (exx**2 + eyy**2 + 2.0 * nu * exx * eyy)
        W = W + 0.25 * c * (1.0 - nu) * exy**2

        return W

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

    def plane_stress_output(soln, data=None, geo=None):
        outputs = {}
        outputs["volume"] = data["rho"].value
        outputs["strain_energy"] = plane_stress_potential(soln, data=data, geo=geo)
        return outputs

    integrand_map = {
        "all": {"target": targets, "integrand": plane_stress_potential},
        "traction": {"target": traction_lines, "integrand": traction_potential},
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
        integrand_map=integrand_map,
        bc_map=bc_map,
    )

    # Create the filter model
    model = problem.create_model("plane_stress")

    output_names = ["strain_energy", "volume"]
    output_map = {
        "all": {
            "names": output_names,
            "target": targets,
            "function": plane_stress_output,
        }
    }
    problem.add_integrated_output(model, output_map=output_map)

    # Build the model
    if build:
        model.build_module()

    model.initialize()

    return model, problem


def create_plane_stress_mass(
    mesh: Mesh,
    targets: list[str],
    bc_lines: list[str],
    build: bool = True,
):
    # Initialize the filter spaces
    soln_space = basis.SolutionSpace({"soln": {("u", "v"): "H1"}})
    geo_space = basis.SolutionSpace({"geo": {("x", "y"): "H1"}})
    data_space = basis.SolutionSpace({"data": {"rho": "H1"}})

    def plane_stress_potential(soln, data=None, geo=None):
        """Strain energy density (integrand of TPE equation)"""

        rho = data["rho"].value
        u, v = soln["u"].value, soln["v"].value

        return 0.5 * rho * (u**2 + v**2)

    integrand_map = {
        "all": {"target": targets, "integrand": plane_stress_potential},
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
        integrand_map=integrand_map,
        bc_map=bc_map,
    )

    # Create the filter model
    model = problem.create_model("plane_stress_mass")

    # Build the model
    if build:
        model.build_module()

    model.initialize()

    return model, problem
