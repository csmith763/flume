import numpy as np
import amigo as am
from flume.base_classes.analysis import Analysis
from flume.base_classes.state import State


class AmigoStatic(Analysis):

    def __init__(
        self,
        model: am.Model,
        obj_name: str,
        data_names: list[str],
        output_name: str = "state",
        is_linear: bool = True,
        sub_analyses: list = [],
        ustab: float = 1e-2,
        **kwargs,
    ):
        self.default_parameters = {}

        # Perform the base class object initialization
        super().__init__(obj_name=obj_name, sub_analyses=sub_analyses, **kwargs)

        # Store the model and output names
        self.model = model
        self.data_names = data_names
        self.output_name = output_name
        self.is_linear = is_linear

        # Create the model
        self.state = self.model.create_vector()
        self.residual = self.model.create_vector()
        self.deriv = self.model.create_data_vector()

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
        self.ldl = am.SparseLDL(self.mat, solver_type=am.SolverType.LDL, ustab=ustab)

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

        self.outputs = {
            self.output_name: State(
                value=self.state[:], desc="state output", source=self
            )
        }

        return

    def _analyze_adjoint(self):
        # Compute dr/dx
        problem = self.model.get_problem()
        problem.gradient_jacobian_wrt_data(self.state, self.grad_wrt_data)
        grad_wrt_data = am.tocsr(self.grad_wrt_data)

        # Compute the right-hand-side of the adjoint equation
        self.residual[:] = -self.outputs[self.output_name].deriv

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
        self.output_names = output_names

        self.state = self.model.create_vector()
        self.output_vec = self.model.create_output_vector()
        self.data_deriv = self.model.create_data_vector()

        # Set the state variable as the input
        self.variables = {}
        self.variables["state"] = State(
            value=self.state[:], desc="state variables", source=self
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

        self.state[:] = self.variables["state"].value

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
        problem.output_jacobian_wrt_input(self.state, self.out_wrt_input)
        out_wrt_input = am.tocsr(self.out_wrt_input)

        problem.output_jacobian_wrt_data(self.state, self.out_wrt_data)
        out_wrt_data = am.tocsr(self.out_wrt_data)

        self.output_deriv[:] = 0.0
        for name in self.output_names:
            self.output_deriv[name] = self.outputs[name].deriv

        self.variables["state"].deriv += out_wrt_input.T @ self.output_deriv[:]

        self.data_deriv[:] = out_wrt_data.T @ self.output_deriv[:]
        for name in self.data_names:
            self.variables[name].deriv += self.data_deriv[name]

        pass
