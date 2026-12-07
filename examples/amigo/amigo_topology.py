import numpy as np
from amigo.fem import Problem, Mesh, basis, Space, FunctionSpace, SolutionSpace
import amigo as am
from collections.abc import Callable


def heaviside_projection(rho, beta, eta, tanh=am.tanh):
    """
    Smooth Heaviside (tanh) projection of the filtered density.

        rho_bar = (tanh(beta*eta) + tanh(beta*(rho - eta)))
                  / (tanh(beta*eta) + tanh(beta*(1 - eta)))

    Works on Amigo expressions (default, tanh=am.tanh) and on numpy arrays
    (pass tanh=np.tanh), e.g. for post-processing/plotting.
    """
    num = tanh(beta * eta) + tanh(beta * (rho - eta))
    den = tanh(beta * eta) + tanh(beta * (1.0 - eta))
    return num / den


def _density_data_space(project: bool, spaces=None, simp: bool = False):
    """
    Data space with the density and, optionally, the projection constants and
    the SIMP exponent (so they can be changed without rebuilding the model).

    All constants go in one "params" component: amigo's SolutionSpace keys
    components by function space, so two separate "const" groups would collapse
    into one component carrying only the last group's name.
    """
    spaces = dict(spaces) if spaces else {"data": {"rho": "H1"}}
    const_names = []
    if project:
        const_names += ["beta", "eta"]
    if simp:
        const_names.append("p_simp")
    if const_names:
        spaces["params"] = {tuple(const_names): "const"}
    return SolutionSpace(spaces)


def _simp_penalty(rho, data, simp: bool):
    """
    SIMP stiffness interpolation rho**p.

    With simp=True the exponent is the data constant "p_simp". A2D has no
    pow(active, active), and p is active when the data derivatives are taken, so
    rho**p is written as exp(p*log(rho)). rho must stay strictly positive: the
    filtered density stays above the design lower bound, but the tanh projection
    evaluates to exactly 0 for beta >= ~32, where log(0) gives NaN derivatives.
    Otherwise the fixed exponent 3 is used.
    """
    if simp:
        return am.exp(data["p_simp"].value * am.log(rho))
    return rho**3


def set_simp(model, p: float):
    """Update the SIMP exponent of an already-initialized model."""
    model.set_data("params.p_simp", p)


def _physical_density(data, project: bool):
    """Return the (optionally projected) density used in the physics."""
    rho = data["rho"].value
    if project:
        rho = heaviside_projection(rho, data["beta"].value, data["eta"].value)
    return rho


def _add_solid_integrand(integrand_map, potential, solid_targets):
    """
    Add a non-design (fully solid) region: the same integrand evaluated with
    the material at full stiffness, independent of the density data.
    """
    if solid_targets:

        def solid_potential(soln, data=None, geo=None):
            return potential(soln, data=data, geo=geo, solid=True)

        integrand_map["solid"] = {"target": solid_targets, "integrand": solid_potential}
    return integrand_map


def set_projection(model, beta: float, eta: float | None = None):
    """Update the projection parameters of an already-initialized model."""
    model.set_data("params.beta", beta)
    if eta is not None:
        model.set_data("params.eta", eta)


def create_filter(mesh: Mesh, targets: list[str], build: bool = True, R: float = 0.01):
    # Initialize the filter spaces
    soln_space = SolutionSpace({"soln": {"rho": "H1"}})
    geo_space = SolutionSpace({"geo": {("x", "y"): "H1"}})
    data_space = SolutionSpace({"data": {"xdv": "H1"}, "consts": {"R": "const"}})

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
    soln_space = SolutionSpace({"soln": {"t": "H1"}})
    geo_space = SolutionSpace({"geo": {("x", "y"): "H1"}})
    data_space = SolutionSpace({"data": {"rho": "H1"}})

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
    traction_potential: Callable,
    build: bool = True,
    project: bool = False,
    beta: float = 1.0,
    eta: float = 0.5,
    nonlinear_strain: bool = False,
    simp: bool = False,
    p: float = 3.0,
    solid_targets: list[str] | None = None,
):
    # Initialize the filter spaces
    soln_space = SolutionSpace({"soln": {("u", "v"): "H1"}})
    geo_space = SolutionSpace({"geo": {("x", "y"): "H1"}})
    data_space = _density_data_space(project, simp=simp)

    def plane_stress_potential(soln, data=None, geo=None, solid=False):
        """Strain energy density (integrand of TPE equation)"""

        if solid:
            # Non-design region: full stiffness, independent of the density
            penalty = 1.0 + 1e-3
        else:
            rho = _physical_density(data, project)
            penalty = _simp_penalty(rho, data, simp) + 1e-3

        # Displacement gradients in physical space
        ux, uy = soln["u"].grad
        vx, vy = soln["v"].grad

        # Strain components
        if nonlinear_strain:
            exx = ux + 0.5 * (ux**2 + vx**2)
            eyy = vy + 0.5 * (uy**2 + vy**2)
            exy = uy + vx + (ux * uy + vx * vy)
        else:
            exx = ux
            eyy = vy
            exy = uy + vx

        # Material properties (hardcoded or pull from data)
        E = 70e3 * penalty  # + 1e-3
        nu = 0.3
        c = E / (1.0 - nu**2)  # poisson's ratio

        # Compute the linearized stress components
        sxx = c * (exx + nu * eyy)
        syy = c * (eyy + nu * exx)
        sxy = 0.5 * (1.0 - nu) * c * exy

        # Compute the strain energy from the linearized components
        W = 0.5 * (sxx * exx + syy * eyy + sxy * exy)

        return W

    def plane_stress_output(soln, data=None, geo=None):
        outputs = {}
        outputs["volume"] = _physical_density(data, project)
        outputs["strain_energy"] = plane_stress_potential(soln, data=data, geo=geo)
        return outputs

    def compliance_output(soln, data=None, geo=None):
        """Work done by the traction, t . u (traction_potential returns -t . u)"""
        return {"compliance": -traction_potential(soln, data=data, geo=geo)}

    integrand_map = {
        "all": {"target": targets, "integrand": plane_stress_potential},
        "traction": {"target": traction_lines, "integrand": traction_potential},
    }
    _add_solid_integrand(integrand_map, plane_stress_potential, solid_targets)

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

    if project:
        model.set_data("params.beta", beta)
        model.set_data("params.eta", eta)

    if simp:
        set_simp(model, p)

    output_names = ["strain_energy", "volume"]
    output_map = {
        "all": {
            "names": output_names,
            "target": targets,
            "function": plane_stress_output,
        }
    }

    # Compliance f^T u: integrate t . u over the loaded edges
    if traction_lines:
        output_map["load"] = {
            "names": ["compliance"],
            "target": traction_lines,
            "function": compliance_output,
        }

    problem.add_integrated_output(model, output_map=output_map)

    # Build the model
    if build:
        model.build_module()

    model.initialize()

    return model, problem


def create_plane_stress_von_mises(
    mesh: Mesh,
    targets: list[str] = [],
    build: bool = True,
    project: bool = False,
    beta: float = 1.0,
    eta: float = 0.5,
    nonlinear_strain: bool = False,
):
    # Initialize the filter spaces
    soln_space = SolutionSpace({"soln": {("u", "v"): "H1"}})
    geo_space = SolutionSpace({"geo": {("x", "y"): "H1"}})
    data_space = _density_data_space(project)

    def von_mises_output(soln, data=None, geo=None):
        rho = _physical_density(data, project)

        # Displacement gradients in physical space
        ux, uy = soln["u"].grad
        vx, vy = soln["v"].grad

        # Strain components
        if nonlinear_strain:
            exx = ux + 0.5 * (ux**2 + vx**2)
            eyy = vy + 0.5 * (uy**2 + vy**2)
            exy = uy + vx + (ux * uy + vx * vy)
        else:
            exx = ux
            eyy = vy
            exy = uy + vx

        # Material properties (hardcoded or pull from data)
        E = 70.0e3
        nu = 0.3
        c = E / (1.0 - nu**2)  # poisson's ratio

        sxx = c * (exx + nu * eyy)
        syy = c * (eyy + nu * exx)
        sxy = 0.5 * (1.0 - nu) * c * exy

        vm = am.sqrt(sxx**2 + syy**2 - sxx * syy + 3 * sxy**2)

        epsilon = 0.3
        factor = rho / (rho + epsilon * (1.0 - rho))

        outputs = {"vonMises": factor * vm}

        return outputs

    # Create an amigo model for each mesh
    problem = Problem(mesh, soln_space, geo_space, data_space)

    # Create the filter model
    model = problem.create_model("von_mises")

    if project:
        model.set_data("params.beta", beta)
        model.set_data("params.eta", eta)

    field_map = {"shell": {"names": ["vonMises"], "function": von_mises_output}}

    L2 = FunctionSpace(func_space=Space.L2, degree=0)
    output_space = SolutionSpace({"output": {"vonMises": L2}})
    problem.add_field_output(model, output_space, targets, field_map)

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
    project: bool = False,
    beta: float = 1.0,
    eta: float = 0.5,
):
    # Initialize the filter spaces
    soln_space = SolutionSpace({"soln": {("u", "v"): "H1"}})
    geo_space = SolutionSpace({"geo": {("x", "y"): "H1"}})
    data_space = _density_data_space(project)

    def plane_stress_potential(soln, data=None, geo=None):
        """Kinetic energy density (integrand of the mass matrix)"""

        rho = _physical_density(data, project)
        u, v = soln["u"].value, soln["v"].value

        return 0.5 * (rho + 1e-9) * (u**2 + v**2)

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

    if project:
        model.set_data("params.beta", beta)
        model.set_data("params.eta", eta)

    # Build the model
    if build:
        model.build_module()

    model.initialize()

    return model, problem


def create_plane_stress_tangent(
    mesh: Mesh,
    targets: list[str],
    bc_lines: list[str],
    traction_lines: list[str],
    traction_potential,
    build: bool = True,
    project: bool = False,
    beta: float = 1.0,
    eta: float = 0.5,
    simp: bool = False,
    p: float = 3.0,
    solid_targets: list[str] | None = None,
):
    # Initialize the filter spaces
    soln_space = SolutionSpace({"soln": {("u", "v"): "H1"}})
    geo_space = SolutionSpace({"geo": {("x", "y"): "H1"}})
    spaces = {"data": {("rho", "u0", "v0"): "H1"}}

    data_space = _density_data_space(project, spaces=spaces, simp=simp)

    def plane_stress_potential(soln, data=None, geo=None, solid=False):
        """Strain energy density (integrand of TPE equation)"""

        if solid:
            # Non-design region: full stiffness, independent of the density
            penalty = 1.0 + 1e-3
        else:
            rho = _physical_density(data, project)
            penalty = _simp_penalty(rho, data, simp) + 1e-3


        # Material properties (hardcoded or pull from data)
        E = 70e3 * penalty  # + 1e-3
        nu = 0.3
        c = E / (1.0 - nu**2)  # poisson's ratio

        # Displacement gradients in physical space
        ux, uy = soln["u"].grad
        vx, vy = soln["v"].grad

        # Get the equilibrium values of displacement gradients
        ux0, uy0 = data["u0"].grad
        vx0, vy0 = data["v0"].grad

        # Compute the equilibrium strain components
        exx0 = ux0 + 0.5 * (ux0**2 + vx0**2)
        eyy0 = vy0 + 0.5 * (uy0**2 + vy0**2)
        exy0 = uy0 + vx0 + (ux0 * uy0 + vx0 * vy0)

        # Compute the equilibrium stress components
        sxx0 = c * (exx0 + nu * eyy0)
        syy0 = c * (eyy0 + nu * exx0)
        sxy0 = 0.5 * (1.0 - nu) * c * exy0

        # Compute the linearized strain components
        exx = ux + ux * ux0 + vx * vx0
        eyy = vy + uy * uy0 + vy * vy0
        exy = uy + vx + (ux0 * uy + ux * uy0 + vx0 * vy + vx * vy0)

        # Compute the linearized stress components
        sxx = c * (exx + nu * eyy)
        syy = c * (eyy + nu * exx)
        sxy = 0.5 * (1.0 - nu) * c * exy

        # Compute the strain energy from the linearized components
        W = 0.5 * (sxx * exx + syy * eyy + sxy * exy)

        # Add the contributions from the nonlinear strain expressions
        W = W + (
            0.5 * sxx0 * (ux**2 + vx**2)
            + 0.5 * syy0 * (uy**2 + vy**2)
            + sxy0 * (ux * uy + vx * vy)
        )

        return W

    integrand_map = {
        "all": {"target": targets, "integrand": plane_stress_potential},
        "traction": {"target": traction_lines, "integrand": traction_potential},
    }
    _add_solid_integrand(integrand_map, plane_stress_potential, solid_targets)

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
    model = problem.create_model("plane_stress_tangent")

    if project:
        model.set_data("params.beta", beta)
        model.set_data("params.eta", eta)

    if simp:
        set_simp(model, p)

    # Build the model
    if build:
        model.build_module()

    model.initialize()

    return model, problem


def create_plane_stress_geometric(
    mesh: Mesh,
    targets: list[str],
    bc_lines: list[str],
    build: bool = True,
    project: bool = False,
    beta: float = 1.0,
    eta: float = 0.5,
    simp: bool = False,
    p: float = 3.0,
    solid_targets: list[str] | None = None,
):
    # Initialize the filter spaces
    soln_space = SolutionSpace({"soln": {("u", "v"): "H1"}})
    geo_space = SolutionSpace({"geo": {("x", "y"): "H1"}})
    spaces = {"data": {("rho", "u0", "v0", "upath", "vpath"): "H1"}}

    data_space = _density_data_space(project, spaces=spaces, simp=simp)

    def plane_stress_potential(soln, data=None, geo=None, solid=False):
        """Strain energy density (integrand of TPE equation)"""

        if solid:
            # Non-design region: full stiffness, independent of the density
            penalty = 1.0 + 1e-6
        else:
            rho = _physical_density(data, project)
            penalty = _simp_penalty(rho, data, simp) + 1e-6


        # Material properties (hardcoded or pull from data)
        E = 70e3 * penalty  # + 1e-3
        nu = 0.3
        c = E / (1.0 - nu**2)  # poisson's ratio

        # Displacement gradients in physical space
        ux, uy = soln["u"].grad
        vx, vy = soln["v"].grad

        # Get the equilibrium values of displacements gradients
        ux0, uy0 = data["u0"].grad
        vx0, vy0 = data["v0"].grad

        # Get the solution path displacement gradients
        uxp, uyp = data["upath"].grad
        vxp, vyp = data["vpath"].grad

        # Compute the linearized strain components
        exx = ux + ux * ux0 + vx * vx0
        eyy = vy + uy * uy0 + vy * vy0
        exy = uy + vx + (ux0 * uy + ux * uy0 + vx0 * vy + vx * vy0)

        # Find the directional derivative of the linearized strain
        exxd = uxp * ux + vxp * vx
        eyyd = uyp * uy + vyp * vy
        exyd = ux * uyp + uxp * uy + vx * vyp + vxp * vy

        # Find the stress of the directional linearized strain
        sxxd = c * (exxd + nu * eyyd)
        syyd = c * (eyyd + nu * exxd)
        sxyd = 0.5 * (1.0 - nu) * c * exyd

        # Compute the derivative of the strain along the solution path
        exxp = uxp + uxp * ux0 + vxp * vx0
        eyyp = vyp + uyp * uy0 + vyp * vy0
        exyp = uyp + vxp + (ux0 * uyp + uxp * uy0 + vx0 * vyp + vxp * vy0)

        # Compute the derivative of the stress along the solution path
        sxxp = c * (exxp + nu * eyyp)
        syyp = c * (eyyp + nu * exxp)
        sxyp = 0.5 * (1.0 - nu) * c * exyp

        # Sum up the contributions. Note that the directional derivative part gets
        # counted twice so there is no leading 1/2 term.
        W = sxxd * exx + syyd * eyy + sxyd * exy
        W = W + (
            0.5 * sxxp * (ux**2 + vx**2)
            + 0.5 * syyp * (uy**2 + vy**2)
            + sxyp * (ux * uy + vx * vy)
        )

        return W

    integrand_map = {
        "all": {"target": targets, "integrand": plane_stress_potential},
    }
    _add_solid_integrand(integrand_map, plane_stress_potential, solid_targets)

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
    model = problem.create_model("plane_stress_geometric")

    if project:
        model.set_data("params.beta", beta)
        model.set_data("params.eta", eta)

    if simp:
        set_simp(model, p)

    # Build the model
    if build:
        model.build_module()

    model.initialize()

    return model, problem
