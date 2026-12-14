"""The solution of a differential equation with a Diffrax Runge-Kutta solver."""

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import oxijax as ojx


@pytest.mark.parametrize("adaptive", [False, True])
def test_solve_ode(adaptive: bool) -> None:
    """The `Tsit5` solver returns the same solution as with `jax.jit`."""
    controller = (
        diffrax.PIDController(rtol=1e-5, atol=1e-7) if adaptive else diffrax.ConstantStepSize()
    )

    def solve(y0: jax.Array) -> jax.Array:
        term = diffrax.ODETerm(lambda time, y, args: -y)
        solution = diffrax.diffeqsolve(
            term, diffrax.Tsit5(), 0.0, 1.0, 0.1, y0, stepsize_controller=controller
        )
        return solution.ys

    with jax.enable_x64():
        y0 = jnp.array([1.0, 2.0])
        reference = jax.jit(solve)(y0)
        solution = ojx.jit(solve)(y0)
    np.testing.assert_allclose(solution, reference, rtol=1e-8)
