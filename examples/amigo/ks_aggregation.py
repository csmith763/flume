from flume.base_classes.analysis import Analysis
from flume.base_classes.state import State
import numpy as np
from icecream import ic


class KSAggregation(Analysis):

    def __init__(
        self,
        obj_name: str,
        sub_analyses: list = [],
        var_name: str = "lam",
        **kwargs,
    ):

        # Set the default parameters
        self.default_parameters = {
            "rho_ks": 20.0,
            "N": 10,
            # "rigid_modes": False,
            "ks_mode": "min",
        }

        # Perform the base class object initialization
        super().__init__(obj_name=obj_name, sub_analyses=sub_analyses, **kwargs)

        # Store the variable name
        self.var_name = var_name

        # Set the default states for the variables
        lam_var = State(
            value=np.ones(self.parameters["N"]),
            desc="Eigenvalues for the object from solving the eigenvalue problem",
            source=self,
        )

        # Construct the variables dictionary
        self.variables = {var_name: lam_var}

        return

    def _analyze(self):
        """
        Evaluates the maximum natural frequency using a KS aggregation function.
        """

        # Extract the eigenvalues
        x = self.variables[self.var_name].value

        ic(np.max(x))

        # Compute the value of the KS approximation
        ks_approx = self.compute_ks_approx(
            x, rho_ks=self.parameters["rho_ks"], ks_mode=self.parameters["ks_mode"]
        )

        # Store the outputs
        self.outputs = {}

        self.outputs["ks_approx"] = State(
            value=ks_approx,
            desc=f"KS {self.parameters['ks_mode']} approximation for the variables named '{self.var_name}'.",
            source=self,
        )

        return

    def compute_ks_approx(self, x: np.ndarray, rho_ks: float, ks_mode: str = "min"):
        """
        Computes the value of the KS function for the input vector x. Returns the min or max, depending on the input mode.
        """

        if ks_mode == "min":
            # Compute the actual min from x
            self.c = np.min(x)

            # Compute the exponential terms
            self.eta = np.exp(-rho_ks * (x - self.c))

            # Compute the KS min
            ks_approx = self.c - np.log(np.sum(self.eta)) / rho_ks

        elif ks_mode == "max":
            # Compute the actual min from x
            self.c = np.max(x)

            # Compute the exponential terms
            self.eta = np.exp(rho_ks * (x - self.c))

            # Compute the KS max
            ks_approx = self.c + np.log(np.sum(self.eta)) / rho_ks

        else:
            raise ValueError(
                f"Input for mode of '{self.parameters['ks_mode']}' is unrecognized, should be 'min' or 'max'."
            )

        return ks_approx

    def _analyze_adjoint(self):
        """
        Performs the adjoint analysis to compute the derivative of the function of interest with respect to the eigenvalues.
        """

        # Extract the derivative of the output
        ksb = self.outputs["ks_approx"].deriv

        # Extract the value of xb
        xb = self.variables[self.var_name].deriv

        # Compute dks_dx
        dks_dx = self.compute_ks_approx_deriv()

        # Compute the derivative of the function wrt omega
        xb += ksb * dks_dx

        # Set the derivative value
        self.variables[self.var_name].set_deriv_value(deriv_val=xb)

        return

    def compute_ks_approx_deriv(self):
        """
        Computes the derivative of the KS function wrt the input variables x and considering the proper mode (i.e. min or max).
        """

        # # Compute the min natural frequency
        # c = np.min(x)

        # # Compute the exponential terms
        # eta = np.exp(-self.parameters["rho_ks"] * (x - c))

        # # Compute the denominator
        # denom = np.sum(eta)

        # # Compute the derivative of the KS function wrt omegas
        # ks_grad = eta / denom

        # Compute dKS_dx
        dks_dx = self.eta / np.sum(self.eta)

        return dks_dx


if __name__ == "__main__":
    # construct the KS object
    ks_func = KSAggregation(
        obj_name="ks_test", var_name="lam", rho_ks=100.0, N=20, ks_mode="min"
    )

    ks_func.declare_design_vars(variables=["lam"])
    ks_func.test_isolated_adjoint(method="cs")
