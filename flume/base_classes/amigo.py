import numpy as np
import amigo as am
from eigd import IRAM, BasicLanczos, make_operator

from flume.base_classes.analysis import Analysis
from flume.base_classes.state import State


class AmigoStatic(Analysis):

    def __init__(
        self,
        model: am.Model,
        obj_name: str,
        data_names: list[str],
        output_names: dict[str],
        is_linear: bool = True,
        sub_analyses: list = [],
        ustab: float = 1e-2,
        solver_type: am.SolverType = am.SolverType.CHOLESKY,
        **kwargs,
    ):
        self.default_parameters = {}

        # Perform the base class object initialization
        super().__init__(obj_name=obj_name, sub_analyses=sub_analyses, **kwargs)

        # Store the model and output names
        self.model = model
        self.data_names = data_names
        self.output_names = output_names
        self.is_linear = is_linear

        # Create the model
        self.state = self.model.create_vector()
        self.residual = self.model.create_vector()
        self.deriv = self.model.create_data_vector()

        if not self.is_linear:
            self.update = self.model.create_vector()

        # Create the Jacobian matrix
        self.mat = self.model.create_matrix()

        # Set the flume variables
        self.variables = {}
        data = self.model.get_data_vector()
        for name in self.data_names:
            self.variables[name] = State(
                value=data[name], desc="design variables", source=self
            )

        # Set up the LDL solver
        self.ldl = am.SparseLDL(self.mat, solver_type=solver_type, ustab=ustab)

        # Create the matrix to store dr/dx
        problem = self.model.get_problem()
        self.grad_wrt_data = problem.create_gradient_jacobian_wrt_data()

        return

    def _analyze(self):
        if not self.is_linear:
            raise NotImplementedError

        data = self.model.get_data_vector()
        for name in self.data_names:
            data[name] = self.variables[name].value

        if self.is_linear:
            # Evaluate the residual and the Jacobian
            self.state[:] = 0.0
            self.model.eval_gradient(self.state, self.residual)
            self.model.eval_hessian(self.state, self.mat)

            # Factor the matrix
            flag = self.ldl.factor()
            if flag != 0:
                raise RuntimeError("Factorization failure")

            # Solve the governing equations
            self.state[:] = -self.residual[:]
            self.ldl.solve(self.state.get_vector())
        else:
            # Zero the state
            max_newton_iterations = 20
            tolerance = 1e-10

            self.state[:] = 0.0
            for i in range(max_newton_iterations):
                self.model.eval_gradient(self.state, self.residual)
                self.model.eval_hessian(self.state, self.mat)

                # Always factor the matrix so that the factorization can
                # be reused at the final, converged state
                flag = self.ldl.factor()
                if flag != 0:
                    raise RuntimeError("Factorization failure")

                norm = np.linalg.norm(self.residual[:])
                if norm < tolerance:
                    break

                # Solve for the update
                self.update[:] = -self.residual[:]
                self.ldl.solve(self.update.get_vector())

                # Apply the update
                self.state[:] += self.update[:]

        self.outputs = {}
        for amigo_name in self.output_names:
            name = self.output_names[amigo_name]
            self.outputs[name] = State(
                value=self.state[amigo_name], desc=f"output {name}", source=self
            )

        return

    def _analyze_adjoint(self):
        # Compute dr/dx
        problem = self.model.get_problem()
        problem.gradient_jacobian_wrt_data(self.state.get_vector(), self.grad_wrt_data)
        grad_wrt_data = am.tocsr(self.grad_wrt_data)

        # Compute the right-hand-side of the adjoint equation
        for amigo_name in self.output_names:
            name = self.output_names[amigo_name]
            self.residual[amigo_name] = -self.outputs[name].deriv

        # Store the adjoint variables in psi = self.residual
        self.ldl.solve(self.residual.get_vector())

        # Compute dr/dx^{T} * psi
        self.deriv[:] = grad_wrt_data.T @ self.residual[:]
        for name in self.data_names:
            self.variables[name].deriv += self.deriv[name]

        return


class AmigoOutput(Analysis):
    def __init__(
        self,
        model: am.Model,
        obj_name: str,
        data_names: list[str],
        input_names: list[str],
        output_names: list[str],
        sub_analyses: list = [],
        **kwargs,
    ):
        self.default_parameters = {}

        # Perform the base class object initialization
        super().__init__(obj_name=obj_name, sub_analyses=sub_analyses, **kwargs)

        # Store the model and output names
        self.model = model
        self.data_names = data_names
        self.input_names = input_names
        self.output_names = output_names

        self.state = self.model.create_vector()
        self.output_vec = self.model.create_output_vector()
        self.state_deriv = self.model.create_vector()
        self.data_deriv = self.model.create_data_vector()

        # Set the state variable as the input
        self.variables = {}
        for name in self.input_names:
            self.variables[name] = State(
                value=self.state[name], desc="state variables", source=self
            )

        data = self.model.get_data_vector()
        for name in self.data_names:
            self.variables[name] = State(
                value=data[name], desc="design variables", source=self
            )

        # Create the output Jacobians
        problem = self.model.get_problem()
        self.out_wrt_input = problem.create_output_jacobian_wrt_input()
        self.out_wrt_data = problem.create_output_jacobian_wrt_data()

        return

    def _analyze(self):

        data = self.model.get_data_vector()
        for name in self.data_names:
            data[name] = self.variables[name].value

        for name in self.input_names:
            self.state[name] = self.variables[name].value

        self.model.compute_output(self.state, self.output_vec)

        self.outputs = {}
        for name in self.output_names:
            self.outputs[name] = State(
                value=self.output_vec[name], desc=f"output {name}", source=self
            )

        return

    def _analyze_adjoint(self):
        # Compute df/dx and df/du
        problem = self.model.get_problem()
        problem.output_jacobian_wrt_input(self.state.get_vector(), self.out_wrt_input)
        out_wrt_input = am.tocsr(self.out_wrt_input)

        problem.output_jacobian_wrt_data(self.state.get_vector(), self.out_wrt_data)
        out_wrt_data = am.tocsr(self.out_wrt_data)

        self.output_vec[:] = 0.0
        for name in self.output_names:
            self.output_vec[name] = self.outputs[name].deriv

        self.state_deriv[:] = out_wrt_input.T @ self.output_vec[:]
        for name in self.input_names:
            self.variables[name].deriv += self.state_deriv[name]

        self.data_deriv[:] = out_wrt_data.T @ self.output_vec[:]
        for name in self.data_names:
            self.variables[name].deriv += self.data_deriv[name]

        pass


class AmigoEigenvalue(Analysis):
    def __init__(
        self,
        mass_model: am.Model,
        stiff_model: am.Model,
        obj_name: str,
        data_names: list[str],
        output_names: dict[str],
        sub_analyses: list = [],
        **kwargs,
    ):
        self.default_parameters = {"N": 10, "eig_atol": 1e-10, "sigma": 0.0}

        # Perform the base class object initialization
        super().__init__(obj_name=obj_name, sub_analyses=sub_analyses, **kwargs)

        # Store the model and output names
        self.mass_model = mass_model
        self.stiff_model = stiff_model
        self.data_names = data_names
        self.output_names = output_names

        # Create the Jacobian matrix
        self.mass_state = self.mass_model.create_vector()
        self.mass_mat = self.mass_model.create_matrix()

        self.stiff_state = self.stiff_model.create_vector()
        self.stiff_mat = self.stiff_model.create_matrix()

        # Find the indices corresponding to fixed variables
        self.mass_state[:] = 1.0
        self.mass_model.zero_fixed_entries(self.mass_state)
        self.free_indices = np.where(self.mass_state[:] == 1.0)[0]

        # Reset the mass state to zero
        self.mass_state[:] = 0.0

        # Set the flume variables
        self.variables = {}
        data = self.model.get_data_vector()
        for name in self.data_names:
            self.variables[name] = State(
                value=data[name], desc="design variables", source=self
            )

        # Create the matrix to store dK/dx and dM/dx
        problem = self.mass_model.get_problem()
        self.mass_wrt_data = problem.create_gradient_jacobian_wrt_data()

        problem = self.stiff_model.get_problem()
        self.stiff_wrt_data = problem.create_gradient_jacobian_wrt_data()

        self.lam = None
        self.Q = None

        return

    def _analyze(self):
        data = self.model.get_data_vector()
        for name in self.data_names:
            data[name] = self.variables[name].value

        # Evaluate the mass and stiffness matrices
        self.mass_model.eval_hessian(self.mass_state, self.mass_mat)
        self.stiff_model.eval_hessian(self.stiff_state, self.stiff_mat)

        # Convert the matrices
        self.M = am.tocsr(self.mass_mat)[self.free_indices, :][:, self.free_indices]
        self.K = am.tocsr(self.stiff_mat)[self.free_indices, :][:, self.free_indices]

        sigma = self.parameters["sigma"]
        self.factor = make_operator(self.K - sigma * self.M)

        N = self.parameters["N"]
        if self.m is None:
            self.m = max(2 * N + 1, 60)
        self.eig_solver = IRAM(N=N, m=self.m, eig_atol=self.parameters["eig_atol"])

        lam, Q = self.eig_solver.solve(
            self.K, self.M, self.factor, self.parameters["sigma"]
        )

        # Ensure that the eigenvectors have consistent signs
        if self.Q is not None:
            for i in range(self.parameters["N"]):
                if np.dot(Q[:, i], self.Q[:, i]) < 0.0:
                    Q[:, i] *= -1.0

        # Store the eigenvectors as an attribute if they are not already stored
        self.Q = Q

        # Store the eigenvalues
        self.lam = lam

        # Store the outputs in the dictionary
        self.outputs = {}

        self.outputs["lam"] = State(
            value=lam,
            desc="Array of the eigenvalues for the topology object",
            source=self,
        )

        for amigo_name in self.output_names:
            name = self.output_names[amigo_name]

            value = np.zeros(self.stiff_state[amigo_name].shape + (N,))
            for k in range(N):
                self.stiff_state[self.free_indices] = self.Q[:, k]
                value[:, k] = self.stiff_state[amigo_name]

            self.outputs[name] = State(value=value, desc=f"output {name}", source=self)

        return
