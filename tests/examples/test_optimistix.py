"""Root finding with Optimistix, from the Optimistix documentation.

Source: https://github.com/patrick-kidger/optimistix/blob/0fbf383cf14d246661ccd25df3c6b3b4aa005030/docs/examples/root_find.ipynb
"""

import jax
import jax.numpy as jnp
import numpy as np
import optimistix
import pytest

import oxijax as ojx


def residuals(y: tuple[jax.Array, jax.Array], args: None) -> tuple[jax.Array, jax.Array]:
    """Return the residuals of the system of equations to solve."""
    a, b = y
    c = jnp.tanh(jnp.sum(b)) - a
    d = a**2 - jnp.sinh(b + 1)
    return c, d


@pytest.mark.xfail(
    raises=NotImplementedError,
    strict=True,
    reason="Optimistix uses primitives that oxijax does not support yet, such as `unvmap_any`.",
)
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
