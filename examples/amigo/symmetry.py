import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from flume.base_classes.analysis import Analysis
from flume.base_classes.state import State


def data_dof_coordinates(problem, name: str) -> np.ndarray:
    """
    Physical coordinates of each DOF of a degree-1 H1 data field, in the data
    DOF numbering (the ordering of model.get_data_vector()[f"{comp}.{name}"]).
    """
    space = problem.data_space.get_space(name)
    if space is None:
        raise ValueError(f"'{name}' is not a data field of the problem")

    handler = problem.data_dof.get_dof_handler()
    geo_space = problem.geo_space.get_spaces()[0]
    geo_handler = problem.geo_dof.get_dof_handler()
    Xgeo = np.asarray(problem.geo_dof.get_coordinates())

    X = np.full((handler.get_num_dof(space), Xgeo.shape[1]), np.nan)
    for block_id in problem.mesh.get_block_ids(None):
        data_conn = handler.get_dof_conn(space, block_id)
        geo_conn = geo_handler.get_dof_conn(geo_space, block_id)
        if data_conn.shape != geo_conn.shape:
            raise ValueError(
                "data_dof_coordinates requires a degree-1 H1 data field "
                "(one DOF per geometry vertex)"
            )
        X[data_conn] = Xgeo[geo_conn]

    if np.isnan(X).any():
        raise ValueError(f"Some DOFs of '{name}' are not attached to any element")

    return X


def data_dofs_in_domains(problem, name: str, domains: list[str]) -> np.ndarray:
    """DOF indices of a data field touched by the elements of the given domains."""
    space = problem.data_space.get_space(name)
    handler = problem.data_dof.get_dof_handler()
    block_ids = problem.mesh.get_block_ids(list(domains))
    if len(block_ids) == 0:
        raise ValueError(f"No mesh blocks found for domains {domains}")
    dofs = [np.asarray(handler.get_dof_conn(space, b)).ravel() for b in block_ids]
    return np.unique(np.concatenate(dofs))


class MirrorSymmetry(Analysis):
    """
    Maps a reduced design vector on one half of the domain to the full nodal
    design field, mirrored about the plane x[axis] = center.

        x_full = P @ x_half + x_fixed

    Each free row of P has a single 1: a node on the kept side (x <= center,
    which includes nodes on the symmetry line) maps to itself, a node on the
    other side maps to its mirror image. The adjoint is x_half_b = P^T @ x_full_b.

    The mesh must be mirror-symmetric (every node needs a mirror partner within
    tol); an error is raised otherwise.

    fixed_dofs (optional) are full-field DOFs held at fixed_value (e.g. a solid
    non-design region). They are removed from the reduced design vector and get
    no gradient; the set must itself be mirror-symmetric.
    """

    def __init__(
        self,
        obj_name: str,
        coords: np.ndarray,
        center: float,
        axis: int = 0,
        output_name: str = "data.xdv",
        var_name: str = "x_half",
        tol: float = 1e-8,
        fixed_dofs=None,
        fixed_value: float = 1.0,
        sub_analyses: list = [],
        **kwargs,
    ):
        self.default_parameters = {}
        super().__init__(obj_name=obj_name, sub_analyses=sub_analyses, **kwargs)

        self.var_name = var_name
        self.output_name = output_name

        coords = np.asarray(coords, dtype=float)
        n_full = coords.shape[0]

        # Find the mirror partner of every node
        mirrored = coords.copy()
        mirrored[:, axis] = 2.0 * center - mirrored[:, axis]
        dist, partner = cKDTree(coords).query(mirrored)
        if dist.max() > tol:
            raise ValueError(
                f"Mesh is not mirror-symmetric about x[{axis}] = {center}: "
                f"largest mirror mismatch is {dist.max():.3e} (tol = {tol:.1e})"
            )

        # Fixed (non-design) nodes, which must map onto themselves under the mirror
        fixed = np.zeros(n_full, dtype=bool)
        if fixed_dofs is not None:
            fixed[np.asarray(fixed_dofs, dtype=int)] = True
            if not np.array_equal(fixed, fixed[partner]):
                raise ValueError("fixed_dofs is not mirror-symmetric")
        self.fixed = fixed
        self.x_fixed = np.where(fixed, fixed_value, 0.0)

        # Independent nodes: the kept half (including the symmetry line), minus
        # the fixed nodes
        keep = coords[:, axis] <= center + tol
        self.half_nodes = np.flatnonzero(keep & ~fixed)
        half_index = -np.ones(n_full, dtype=int)
        half_index[self.half_nodes] = np.arange(len(self.half_nodes))

        # Source node in the kept half for every free full node
        free = np.flatnonzero(~fixed)
        source = np.where(keep, np.arange(n_full), partner)[free]
        cols = half_index[source]
        if (cols < 0).any():
            raise ValueError("Some mirror partners are not on the kept half")

        self.n_full = n_full
        self.n_half = len(self.half_nodes)
        self.P = sp.csr_matrix(
            (np.ones(len(free)), (free, cols)),
            shape=(n_full, self.n_half),
        )

        self.variables = {
            var_name: State(
                value=0.5 * np.ones(self.n_half),
                desc="Design variables on the kept half of the mirror-symmetric domain",
                source=self,
            )
        }

        return

    def full_to_half(self, x_full: np.ndarray) -> np.ndarray:
        """Restrict a full nodal field to the kept half (e.g. for initial values)"""
        return np.asarray(x_full)[self.half_nodes]

    def _analyze(self):
        x_half = self.variables[self.var_name].value
        self.outputs = {
            self.output_name: State(
                value=self.P @ x_half + self.x_fixed,
                desc="Mirror-symmetric full design field",
                source=self,
            )
        }
        return

    def _analyze_adjoint(self):
        x_full_b = self.outputs[self.output_name].deriv
        x_half_b = self.variables[self.var_name].deriv
        x_half_b += self.P.T @ x_full_b
        self.variables[self.var_name].set_deriv_value(deriv_val=x_half_b)
        return
