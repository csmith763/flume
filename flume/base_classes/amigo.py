import numpy as np
import amigo as am
from eigd import IRAM, BasicLanczos, make_operator
from icecream import ic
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
        self.model.zero_fixed_entries(self.residual)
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
        input_names: list[str] | dict[str, str],
        output_names: list[str],
        sub_analyses: list = [],
        **kwargs,
    ):
        """
        input_names may be a list of Amigo state names (used as the Flume variable
        names as well) or a dict mapping Amigo state names to Flume variable names,
        e.g. {"soln.u": "data.u0"} to consume an output that another node renamed.
        """
        self.default_parameters = {}

        # Perform the base class object initialization
        super().__init__(obj_name=obj_name, sub_analyses=sub_analyses, **kwargs)

        # Store the model and output names
        self.model = model
        self.data_names = data_names
        if isinstance(input_names, dict):
            self.input_map = dict(input_names)
        else:
            self.input_map = {name: name for name in input_names}
        self.input_names = list(self.input_map.keys())
        self.output_names = output_names

        self.state = self.model.create_vector()
        self.output_vec = self.model.create_output_vector()
        self.state_deriv = self.model.create_vector()
        self.data_deriv = self.model.create_data_vector()

        # Set the state variable as the input
        self.variables = {}
        for amigo_name, name in self.input_map.items():
            self.variables[name] = State(
                value=self.state[amigo_name], desc="state variables", source=self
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

        for amigo_name, name in self.input_map.items():
            self.state[amigo_name] = self.variables[name].value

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
        for amigo_name, name in self.input_map.items():
            self.variables[name].deriv += self.state_deriv[amigo_name]

        self.data_deriv[:] = out_wrt_data.T @ self.output_vec[:]
        for name in self.data_names:
            self.variables[name].deriv += self.data_deriv[name]

        pass


class AmigoEigenvalue(Analysis):
    def __init__(
        self,
        a_model: am.Model,
        b_model: am.Model,
        obj_name: str,
        a_data_names: list[str],
        b_data_names: list[str],
        output_names: dict[str],
        sub_analyses: list = [],
        **kwargs,
    ):
        self.default_parameters = {
            "N": 10,
            "eig_atol": 1e-10,
            "sigma": 0.0,
            "mode": "normal",
        }

        # Perform the base class object initialization
        super().__init__(obj_name=obj_name, sub_analyses=sub_analyses, **kwargs)

        # Store the models and output names
        self.a_model = a_model
        self.b_model = b_model

        # Store the individual data names for each model
        self.a_data_names = a_data_names
        self.b_data_names = b_data_names

        # Create the unique set of data names
        data_names = list(set(a_data_names + b_data_names))

        self.data_names = data_names
        self.output_names = output_names

        # Create the matrices
        self.a_state = self.a_model.create_vector()
        self.a_state_temp = self.a_model.create_vector()
        self.a_data_vec = self.a_model.create_data_vector()
        self.a_mat = self.a_model.create_matrix()

        self.b_state = self.b_model.create_vector()
        self.b_state_temp = self.b_model.create_vector()
        self.b_data_vec = self.b_model.create_data_vector()
        self.b_mat = self.b_model.create_matrix()

        # Find the indices corresponding to fixed variables
        self.a_state[:] = 1.0
        self.a_model.zero_fixed_entries(self.a_state)
        self.free_indices = np.where(self.a_state[:] == 1.0)[0]

        # Reset the state to zero
        self.a_state[:] = 0.0

        # Set the flume variables
        self.variables = {}
        data = self.a_model.get_data_vector()
        for name in self.data_names:
            self.variables[name] = State(
                value=data[name], desc="design variables", source=self
            )

        self.m = None
        self.lam = None
        self.Q = None
        self.eig_solver = None
        self.lamb = None
        self.Qb = None

        return

    def _analyze(self):
        # Set the values into the A model
        a_data = self.a_model.get_data_vector()
        for name in self.a_data_names:
            a_data[name] = self.variables[name].value

        # Set the values into the B model
        b_data = self.b_model.get_data_vector()
        for name in self.b_data_names:
            b_data[name] = self.variables[name].value

        # Evaluate the mass and stiffness matrices
        self.a_state[:] = 0.0
        self.b_state[:] = 0.0
        self.a_model.eval_hessian(self.a_state, self.a_mat)
        self.b_model.eval_hessian(self.b_state, self.b_mat)

        # Convert the matrices
        self.A = am.tocsr(self.a_mat)[self.free_indices, :][:, self.free_indices]
        self.B = am.tocsr(self.b_mat)[self.free_indices, :][:, self.free_indices]

        sigma = self.parameters["sigma"]
        mode = self.parameters["mode"]

        if mode == "normal":
            self.factor = make_operator(self.A - sigma * self.B)
        elif mode == "buckling":
            self.factor = make_operator(self.B + sigma * self.A)
        else:
            raise ValueError(f"Unrecognized mode {mode}")

        N = self.parameters["N"]
        if self.m is None:
            self.m = max(2 * N + 1, 60)
        self.eig_solver = IRAM(
            N=N,
            m=self.m,
            eig_atol=self.parameters["eig_atol"],
            mode=self.parameters["mode"],
        )

        lam, Q = self.eig_solver.solve(
            self.A, self.B, self.factor, self.parameters["sigma"]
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

            value = np.zeros(self.a_state[amigo_name].shape + (N,))
            for k in range(N):
                self.a_state[self.free_indices] = self.Q[:, k]
                value[:, k] = self.a_state[amigo_name]

            self.outputs[name] = State(value=value, desc=f"output {name}", source=self)

        return

    def _add_a_model_deriv(self, alpha, w, v):
        self.a_state[:] = 0.0
        self.a_state_temp[:] = 0.0
        self.a_state[self.free_indices] = w
        self.a_state_temp[self.free_indices] = v

        problem = self.a_model.get_problem()

        problem.gradient_jacobian_tproduct_wrt_data(
            self.a_state.get_vector(),
            self.a_state_temp.get_vector(),
            self.a_data_vec.get_vector(),
        )

        for name in self.a_data_names:
            self.variables[name].deriv += alpha * self.a_data_vec[name]

        return

    def _add_b_model_deriv(self, alpha, w, v):
        self.b_state[:] = 0.0
        self.b_state_temp[:] = 0.0
        self.b_state[self.free_indices] = w
        self.b_state_temp[self.free_indices] = v

        problem = self.b_model.get_problem()

        problem.gradient_jacobian_tproduct_wrt_data(
            self.b_state.get_vector(),
            self.b_state_temp.get_vector(),
            self.b_data_vec.get_vector(),
        )

        for name in self.b_data_names:
            self.variables[name].deriv += alpha * self.b_data_vec[name]

        return

    def _analyze_adjoint(self):
        N = self.parameters["N"]
        self.Qb = np.zeros(self.Q.shape)

        for k in range(N):
            self.a_state[:] = 0.0
            for amigo_name in self.output_names:
                name = self.output_names[amigo_name]

                valueb = self.outputs[name].deriv

                self.a_state[amigo_name] = valueb[:, k]

            self.Qb[:, k] = self.a_state[self.free_indices]

        if np.linalg.norm(self.Qb) != 0.0:
            psi, adj_corr_data = self.eig_solver.solve_adjoint(self.Qb)
        else:
            psi = np.zeros_like(self.Q)
            adj_corr_data = {}

        # Get the mode
        mode = self.parameters["mode"]

        # Compute the total derivative
        self.lamb = self.outputs["lam"].deriv

        if mode == "normal":
            for i in range(N):
                # Add the derivative contributions from the stiffness matrix
                w = self.lamb[i] * self.Q[:, i] + psi[:, i]
                if i in adj_corr_data:
                    for j, xi, eta in adj_corr_data[i]:
                        w += xi * self.Q[:, j]

                # dfdx += dAdx(w, Phi[:, i])
                self._add_a_model_deriv(1.0, w, self.Q[:, i])

                # Compute beta
                beta = 0.5 * self.Q[:, i].dot(self.Qb[:, i])

                # Add the derivative contributions from the mass matrix
                w = (beta + self.lam[i] * self.lamb[i]) * self.Q[:, i]
                w += self.lam[i] * psi[:, i]
                if i in adj_corr_data:
                    for j, xi, eta in adj_corr_data[i]:
                        w += eta * self.Q[:, j]

                # dfdx -= dBdx(w, Phi[:, i])
                self._add_b_model_deriv(-1.0, w, self.Q[:, i])
        elif mode == "buckling":
            for i in range(N):
                # Add the derivative contributions from the mass matrix
                w = self.lam[i] * (
                    self.lam[i] * self.lamb[i] * self.Q[:, i] + psi[:, i]
                )
                if i in adj_corr_data:
                    for j, xi, eta in adj_corr_data[i]:
                        w += eta * self.Q[:, j]

                # dfdx += dAdx(w, Phi[:, i])
                self._add_a_model_deriv(1.0, w, self.Q[:, i])

                # Compute beta
                beta = 0.5 * self.Q[:, i].dot(self.Qb[:, i])

                w = (self.lam[i] * self.lamb[i] - beta) * self.Q[:, i] + psi[:, i]
                if i in adj_corr_data:
                    for j, xi, eta in adj_corr_data[i]:
                        w += xi * self.Q[:, j]

                # dfdx += dBdx(w, Phi[:, i])
                self._add_b_model_deriv(1.0, w, self.Q[:, i])

        return
