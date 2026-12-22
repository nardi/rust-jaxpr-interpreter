"""Root finding, minimisation and least squares with Optimistix.

The root finding problem is from the Optimistix documentation.
Source: https://github.com/patrick-kidger/optimistix/blob/0fbf383cf14d246661ccd25df3c6b3b4aa005030/docs/examples/root_find.ipynb
"""

import jax
import jax.numpy as jnp
import numpy as np
import optimistix

import oxijax as ojx


def residuals(y: tuple[jax.Array, jax.Array], args: None) -> tuple[jax.Array, jax.Array]:
    """Return the residuals of the system of equations to solve."""
    a, b = y
    c = jnp.tanh(jnp.sum(b)) - a
    d = a**2 - jnp.sinh(b + 1)
    return c, d


def rosenbrock(y: jax.Array, args: None) -> jax.Array:
    """Return the Rosenbrock function, which has its minimum at `(1, 1)`."""
    return 100 * (y[1] - y[0] ** 2) ** 2 + (1 - y[0]) ** 2


def rosenbrock_residuals(y: jax.Array, args: None) -> jax.Array:
    """Return residuals whose sum of squares has its minimum at `(1, 1)`."""
    return jnp.stack([10 * (y[1] - y[0] ** 2), 1 - y[0]])


def test_root_find() -> None:
    """The Newton solver finds the same root as with `jax.jit`."""
    solver = optimistix.Newton(rtol=1e-8, atol=1e-8)
    with jax.enable_x64():
        y0 = (jnp.array(0.0), jnp.zeros((2, 2)))

        def find_root(y0: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
            return optimistix.root_find(residuals, solver, y0).value

        reference = jax.jit(find_root)(y0)
        solution = ojx.jit(find_root)(y0)
    for actual, expected in zip(solution, reference, strict=True):
        np.testing.assert_allclose(actual, expected)


def test_minimise() -> None:
    """The BFGS solver finds the same minimum as with `jax.jit`."""
    solver = optimistix.BFGS(rtol=1e-6, atol=1e-6)
    with jax.enable_x64():
        y0 = jnp.array([-1.0, 1.0])

        def minimise(y0: jax.Array) -> jax.Array:
            return optimistix.minimise(rosenbrock, solver, y0).value

        reference = jax.jit(minimise)(y0)
        solution = ojx.jit(minimise)(y0)
    np.testing.assert_allclose(solution, reference, rtol=1e-5)


def test_least_squares() -> None:
    """The Levenberg-Marquardt solver finds the same solution as with `jax.jit`."""
    solver = optimistix.LevenbergMarquardt(rtol=1e-6, atol=1e-6)
    with jax.enable_x64():
        y0 = jnp.array([-1.0, 1.0])

        def fit(y0: jax.Array) -> jax.Array:
            return optimistix.least_squares(rosenbrock_residuals, solver, y0).value

        reference = jax.jit(fit)(y0)
        solution = ojx.jit(fit)(y0)
    np.testing.assert_allclose(solution, reference, rtol=1e-5)
