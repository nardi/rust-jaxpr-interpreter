"""Performance targets for oxijax, measured against JAX and NumPy.

Run the script with `python benches/targets.py`. Each target times oxijax and a
reference implementation, and compares the ratio of the median times with a limit.
The script exits with status 1 if a target is not met.
"""

import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

import oxijax as ojx

RUN_COUNT = 21
"""The number of timed runs for each measurement. The median of the runs is used."""


@dataclass(frozen=True)
class Target:
    """A performance target that compares oxijax with a reference."""

    name: str
    """A short description of the measured case."""

    limit: float
    """The highest allowed ratio of the oxijax time to the reference time."""

    measure: Callable[[], tuple[float, float]]
    """A function that returns the median oxijax time and the median reference time."""

    enforced: bool = True
    """If `False`, the target is measured and printed, but it does not change the exit
    status."""


def measure_median(function: Callable[[], object], repeat_count: int) -> float:
    """Return the median time in seconds for one call of `function`.

    Each of the `RUN_COUNT` runs calls `function` `repeat_count` times, and the time of a
    run is divided by `repeat_count`.
    """
    function()
    run_times = []
    for _ in range(RUN_COUNT):
        start = time.perf_counter()
        for _ in range(repeat_count):
            function()
        run_times.append((time.perf_counter() - start) / repeat_count)
    return statistics.median(run_times)


def measure_call_overhead() -> tuple[float, float]:
    """Time a cached call of a function with one small input and one equation."""
    x = np.ones(4, dtype=np.float32)
    oxijax_function = ojx.jit(lambda x: x + 1.0)
    jax_function = jax.jit(lambda x: x + 1.0)

    def call_jax() -> None:
        """Call the JAX function and wait for its result."""
        jax_function(x).block_until_ready()

    return measure_median(lambda: oxijax_function(x), 1000), measure_median(call_jax, 1000)


def measure_equation_cost() -> tuple[float, float]:
    """Time one equation on a small input, compared with a fixed time of 1 us.

    The time of one equation is the difference between a function with 201 equations
    and a function with 1 equation, divided by 200.
    """

    def add_repeatedly(x: jax.Array, count: int) -> jax.Array:
        """Add 1 to `x` in `count` equations."""
        for _ in range(count):
            x = x + 1.0
        return x

    x = np.ones(4, dtype=np.float32)
    long_function = ojx.jit(lambda x: add_repeatedly(x, 201))
    short_function = ojx.jit(lambda x: add_repeatedly(x, 1))
    long_time = measure_median(lambda: long_function(x), 200)
    short_time = measure_median(lambda: short_function(x), 200)
    return (long_time - short_time) / 200, 1e-6


def measure_elementwise() -> tuple[float, float]:
    """Time a chain of elementwise operations on one million `float32` values."""
    x = np.linspace(0.1, 1.0, 1_000_000, dtype=np.float32)
    oxijax_function = ojx.jit(lambda x: jnp.sin(x) * jnp.exp(x) + jnp.sqrt(x))

    def evaluate_numpy() -> np.ndarray:
        """Evaluate the operations with NumPy."""
        return np.sin(x) * np.exp(x) + np.sqrt(x)

    return measure_median(lambda: oxijax_function(x), 5), measure_median(evaluate_numpy, 5)


def measure_shape_primitives() -> tuple[float, float]:
    """Time a transpose, a strided slice, a concatenation and a padding of a 1024 by 1024
    `float32` matrix."""
    x = np.random.default_rng(0).random((1024, 1024), dtype=np.float32)

    def reshape_with_jax(x: jax.Array) -> jax.Array:
        """Apply the shape operations with JAX."""
        y = jnp.transpose(x)[::2, 1:]
        return jnp.pad(jnp.concatenate([y, y], axis=0), ((1, 1), (2, 0)))

    def reshape_with_numpy() -> np.ndarray:
        """Apply the shape operations with NumPy."""
        # Each step creates a contiguous copy, as the primitives of oxijax do.
        y = np.ascontiguousarray(np.ascontiguousarray(x.T)[::2, 1:])
        return np.pad(np.concatenate([y, y], axis=0), ((1, 1), (2, 0)))

    oxijax_function = ojx.jit(reshape_with_jax)
    return measure_median(lambda: oxijax_function(x), 5), measure_median(reshape_with_numpy, 5)


def measure_reductions() -> tuple[float, float]:
    """Time sums, maxima and an `argmax` along both axes of a 1024 by 1024 `float32`
    matrix."""
    x = np.random.default_rng(0).random((1024, 1024), dtype=np.float32)

    def reduce_with_jax(x: jax.Array) -> tuple[jax.Array, ...]:
        """Apply the reductions with JAX."""
        return (
            jnp.sum(x, axis=0),
            jnp.sum(x, axis=1),
            jnp.max(x, axis=0),
            jnp.max(x, axis=1),
            jnp.argmax(x, axis=1),
        )

    def reduce_with_numpy() -> tuple[np.ndarray, ...]:
        """Apply the reductions with NumPy."""
        return (
            np.sum(x, axis=0),
            np.sum(x, axis=1),
            np.max(x, axis=0),
            np.max(x, axis=1),
            np.argmax(x, axis=1),
        )

    oxijax_function = ojx.jit(reduce_with_jax)
    return measure_median(lambda: oxijax_function(x), 5), measure_median(reduce_with_numpy, 5)


def measure_sorting() -> tuple[float, float]:
    """Time a sort of one million `float32` values and a sort along the last axis of a 1024
    by 1024 matrix."""
    rng = np.random.default_rng(0)
    vector = rng.random(1_000_000, dtype=np.float32)
    matrix = rng.random((1024, 1024), dtype=np.float32)
    oxijax_function = ojx.jit(lambda vector, matrix: (jnp.sort(vector), jnp.sort(matrix, axis=1)))

    def sort_with_numpy() -> tuple[np.ndarray, np.ndarray]:
        """Sort both arrays with NumPy."""
        return np.sort(vector), np.sort(matrix, axis=1)

    return (
        measure_median(lambda: oxijax_function(vector, matrix), 3),
        measure_median(sort_with_numpy, 3),
    )


def measure_indexing() -> tuple[float, float]:
    """Time a gather of rows, a gather of single elements and a scatter-add of rows on a
    `float32` matrix with 10^5 rows and 16 columns."""
    rng = np.random.default_rng(0)
    matrix = rng.random((100_000, 16), dtype=np.float32)
    rows = rng.integers(0, 100_000, size=100_000, dtype=np.int32)
    columns = rng.integers(0, 16, size=100_000, dtype=np.int32)
    updates = rng.random((100_000, 16), dtype=np.float32)

    def index_with_jax(
        matrix: jax.Array, rows: jax.Array, columns: jax.Array, updates: jax.Array
    ) -> tuple[jax.Array, ...]:
        """Apply the gathers and the scatter with JAX."""
        return (
            matrix[rows],
            matrix[rows, columns],
            matrix.at[rows].add(updates),
        )

    oxijax_function = ojx.jit(index_with_jax)
    jax_function = jax.jit(index_with_jax)
    arguments = (matrix, rows, columns, updates)
    return (
        measure_median(lambda: oxijax_function(*arguments), 5),
        measure_median(lambda: jax.block_until_ready(jax_function(*arguments)), 5),
    )


def measure_random_numbers() -> tuple[float, float]:
    """Time a draw of 10^6 uniform values, 10^5 normal values and a split of 1000 keys."""
    key = jax.random.key(0)

    def draw_with_jax(key: jax.Array) -> tuple[jax.Array, ...]:
        """Draw the values and split the key with JAX."""
        return (
            jax.random.uniform(key, (1_000_000,)),
            jax.random.normal(key, (100_000,)),
            jax.random.split(key, 1000),
        )

    oxijax_function = ojx.jit(draw_with_jax)
    jax_function = jax.jit(draw_with_jax)
    return (
        measure_median(lambda: oxijax_function(key), 3),
        measure_median(lambda: jax.block_until_ready(jax_function(key)), 3),
    )


def measure_special_functions() -> tuple[float, float]:
    """Time the incomplete gamma, Bessel and Hurwitz zeta functions on 10^5 values and 10^4
    gamma samples, in single precision."""
    rng = np.random.default_rng(0)
    shapes = np.exp(rng.uniform(-2, 3, 100_000)).astype(np.float32)
    arguments = np.exp(rng.uniform(-2, 3, 100_000)).astype(np.float32)
    key = jax.random.key(0)

    def evaluate(shapes, arguments, key):
        """Evaluate the special functions."""
        return (
            jax.lax.igamma(shapes, arguments),
            jax.lax.bessel_i1e(arguments),
            jax.lax.zeta(shapes + 1, arguments),
            jax.random.gamma(key, shapes[:10_000]),
        )

    oxijax_function = ojx.jit(evaluate)
    jax_function = jax.jit(evaluate)
    return (
        measure_median(lambda: oxijax_function(shapes, arguments, key), 3),
        measure_median(lambda: jax.block_until_ready(jax_function(shapes, arguments, key)), 3),
    )


def measure_fourier_transforms() -> tuple[float, float]:
    """Time three transforms in single precision. They are a complex and a real transform of 2^18
    values, and a two-dimensional transform of 512 by 512 values."""
    rng = np.random.default_rng(0)
    signal = rng.normal(size=(1 << 18,)).astype(np.float32)
    spectrum = signal.astype(np.complex64) * np.complex64(1 + 1j)
    image = rng.normal(size=(512, 512)).astype(np.float32)

    def transform(signal, spectrum, image):
        """Apply the three transforms."""
        return jnp.fft.rfft(signal), jnp.fft.ifft(spectrum), jnp.fft.fft2(image)

    arguments = (signal, spectrum, image)
    oxijax_function = ojx.jit(transform)
    jax_function = jax.jit(transform)
    return (
        measure_median(lambda: oxijax_function(*arguments), 5),
        measure_median(lambda: jax.block_until_ready(jax_function(*arguments)), 5),
    )


def measure_convolutional_network() -> tuple[float, float]:
    """Time the loss and the gradient of a small network on 8 images of 32 by 32 pixels, in single
    precision. The network has two convolutions, a maximum pooling and an average pooling."""
    rng = np.random.default_rng(0)
    images = rng.normal(size=(8, 3, 32, 32)).astype(np.float32)
    first_kernel = (0.1 * rng.normal(size=(16, 3, 3, 3))).astype(np.float32)
    second_kernel = (0.1 * rng.normal(size=(32, 16, 3, 3))).astype(np.float32)

    def loss(first_kernel, second_kernel, images):
        """Return the loss of the network."""
        dimension_numbers = ("NCHW", "OIHW", "NCHW")
        hidden = jax.lax.conv_general_dilated(
            images, first_kernel, (1, 1), "SAME", dimension_numbers=dimension_numbers
        )
        hidden = jax.lax.reduce_window(
            jax.nn.relu(hidden), -jnp.inf, jax.lax.max, (1, 1, 2, 2), (1, 1, 2, 2), "VALID"
        )
        hidden = jax.lax.conv_general_dilated(
            hidden, second_kernel, (1, 1), "SAME", dimension_numbers=dimension_numbers
        )
        hidden = jax.lax.reduce_window(
            jax.nn.relu(hidden), 0.0, jax.lax.add, (1, 1, 4, 4), (1, 1, 4, 4), "VALID"
        )
        return jnp.mean(hidden**2)

    value_and_gradient = jax.value_and_grad(loss, argnums=(0, 1))
    arguments = (first_kernel, second_kernel, images)
    oxijax_function = ojx.jit(value_and_gradient)
    jax_function = jax.jit(value_and_gradient)
    return (
        measure_median(lambda: oxijax_function(*arguments), 5),
        measure_median(lambda: jax.block_until_ready(jax_function(*arguments)), 5),
    )


def measure_matrix_product() -> tuple[float, float]:
    """Time the product of two 512 by 512 `float64` matrices."""
    rng = np.random.default_rng(0)
    left = rng.normal(size=(512, 512))
    right = rng.normal(size=(512, 512))
    with jax.enable_x64():
        oxijax_function = ojx.jit(jnp.matmul)
        jax_function = jax.jit(jnp.matmul)
        return (
            measure_median(lambda: oxijax_function(left, right), 5),
            measure_median(lambda: jax.block_until_ready(jax_function(left, right)), 5),
        )


def measure_decompositions() -> tuple[float, float]:
    """Time a Cholesky, LU, QR, eigenvalue and singular value decomposition and a triangular
    solve of 256 by 256 `float64` matrices."""
    rng = np.random.default_rng(0)
    matrix = rng.normal(size=(256, 256))
    positive_definite = matrix @ matrix.T + 256 * np.eye(256)
    lower = np.tril(matrix) + 256 * np.eye(256)

    def decompose(general, symmetric, triangular):
        """Compute the decompositions."""
        return (
            jnp.linalg.cholesky(symmetric),
            jax.lax.linalg.lu(general),
            jnp.linalg.qr(general),
            jnp.linalg.eigh(symmetric),
            jnp.linalg.svd(general),
            jax.lax.linalg.triangular_solve(triangular, general, left_side=True, lower=True),
        )

    arguments = (matrix, positive_definite, lower)
    with jax.enable_x64():
        oxijax_function = ojx.jit(decompose)
        jax_function = jax.jit(decompose)
        return (
            measure_median(lambda: oxijax_function(*arguments), 3),
            measure_median(lambda: jax.block_until_ready(jax_function(*arguments)), 3),
        )


def measure_general_decompositions() -> tuple[float, float]:
    """Time an eigendecomposition, a Schur decomposition, a Hessenberg reduction and a
    tridiagonal solve of 128 by 128 `float64` matrices."""
    rng = np.random.default_rng(0)
    matrix = rng.normal(size=(128, 128))
    diagonals = rng.normal(size=(3, 128))
    diagonals[1] += 8.0

    def decompose(general, lower, diagonal, upper):
        """Compute the decompositions."""
        return (
            jnp.linalg.eig(general),
            jax.scipy.linalg.schur(general),
            jax.lax.linalg.hessenberg(general),
            jax.lax.linalg.tridiagonal_solve(lower, diagonal, upper, general),
        )

    arguments = (matrix, *diagonals)
    with jax.enable_x64():
        oxijax_function = ojx.jit(decompose)
        jax_function = jax.jit(decompose)
        return (
            measure_median(lambda: oxijax_function(*arguments), 3),
            measure_median(lambda: jax.block_until_ready(jax_function(*arguments)), 3),
        )


FIRST_CALL_SCRIPT = """
import sys, time
import numpy as np
import jax, jax.numpy as jnp
import oxijax as ojx
jit = ojx.jit if sys.argv[1] == "oxijax" else jax.jit
def step(x, y):
    for _ in range(20):
        x = jnp.tanh(x * y + 1.0)
        y = jnp.where(x < 0.5, x, y)
    return x.sum(), y
x = np.linspace(0.0, 1.0, 64, dtype=np.float32)
start = time.perf_counter()
jax.block_until_ready(jit(step)(x, x))
print(time.perf_counter() - start)
"""
"""A script that prints the time of the first call of a jitted function. A new process
runs it for each measurement, so that no trace or compilation is cached."""


def measure_first_call() -> tuple[float, float]:
    """Time the first call of a function with 60 equations, including the trace."""

    def run_first_call(variant: str) -> float:
        """Return the time of the first call with oxijax or with JAX, in seconds."""
        output = subprocess.run(
            [sys.executable, "-c", FIRST_CALL_SCRIPT, variant],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        return float(output)

    oxijax_times = [run_first_call("oxijax") for _ in range(5)]
    jax_times = [run_first_call("jax") for _ in range(5)]
    return statistics.median(oxijax_times), statistics.median(jax_times)


SOLVER_SCRIPT = """
import sys, time
import jax, jax.numpy as jnp
import optimistix
import oxijax as ojx
jit = ojx.jit if sys.argv[1] == "oxijax" else jax.jit
def residuals(y, args):
    a, b = y
    return jnp.tanh(jnp.sum(b)) - a, a**2 - jnp.sinh(b + 1)
solver = optimistix.Newton(rtol=1e-8, atol=1e-8)
def find_root(y0):
    return optimistix.root_find(residuals, solver, y0).value
with jax.enable_x64():
    y0 = (jnp.array(0.0), jnp.zeros((2, 2)))
    function = jit(find_root)
    start = time.perf_counter()
    jax.block_until_ready(function(y0))
    first_call = time.perf_counter() - start
    runs = []
    for _ in range(21):
        start = time.perf_counter()
        for _ in range(20):
            jax.block_until_ready(function(y0))
        runs.append((time.perf_counter() - start) / 20)
print(first_call, sorted(runs)[len(runs) // 2])
"""
"""A script that prints the time of the first call and the median time of a cached call
of an Optimistix Newton solver. A new process runs it for each measurement, so that no
trace or compilation is cached."""


def run_solver_script(variant: str) -> tuple[float, float]:
    """Return the first call time and the cached call time of the solver for `variant`."""
    output = subprocess.run(
        [sys.executable, "-c", SOLVER_SCRIPT, variant],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    first_call, cached_call = output.split()
    return float(first_call), float(cached_call)


def measure_solver_first_call() -> tuple[float, float]:
    """Time the first call of an Optimistix Newton solver, including the trace."""
    oxijax_times = [run_solver_script("oxijax")[0] for _ in range(3)]
    jax_times = [run_solver_script("jax")[0] for _ in range(3)]
    return statistics.median(oxijax_times), statistics.median(jax_times)


def measure_solver_cached_call() -> tuple[float, float]:
    """Time a cached call of an Optimistix Newton solver."""
    oxijax_times = [run_solver_script("oxijax")[1] for _ in range(3)]
    jax_times = [run_solver_script("jax")[1] for _ in range(3)]
    return statistics.median(oxijax_times), statistics.median(jax_times)


TARGETS = (
    Target("Cached call overhead, compared with `jax.jit`", 1.25, measure_call_overhead),
    Target("Time per equation on 4 values, compared with 1 us", 1.0, measure_equation_cost),
    # NumPy overwrites temporary arrays in place, and oxijax allocates a new array for the
    # result of each equation.
    Target(
        "Elementwise chain on 10^6 values, compared with NumPy",
        1.5,
        measure_elementwise,
        enforced=False,
    ),
    Target(
        "Transpose, slice, concatenate and pad of 10^6 values, compared with NumPy",
        1.5,
        measure_shape_primitives,
    ),
    Target(
        "Sums, maxima and argmax along both axes of 10^6 values, compared with NumPy",
        3.5,
        measure_reductions,
    ),
    # NumPy sorts `float32` values with AVX-512 instructions where the processor has them. The
    # sort in oxijax is a scalar radix sort.
    Target(
        "Sorts of 2 * 10^6 values, compared with NumPy",
        6.0,
        measure_sorting,
    ),
    Target(
        "Gathers and a scatter-add on 10^5 rows, compared with `jax.jit`",
        10.0,
        measure_indexing,
    ),
    Target(
        "Product of two 512 by 512 `float64` matrices, compared with `jax.jit`",
        1.5,
        measure_matrix_product,
    ),
    Target(
        "Decompositions of 256 by 256 `float64` matrices, compared with `jax.jit`",
        1.5,
        measure_decompositions,
    ),
    Target(
        "Eigen, Schur and Hessenberg decompositions and a tridiagonal solve of 128 by 128 "
        "`float64` matrices, compared with `jax.jit`",
        1.5,
        measure_general_decompositions,
    ),
    Target(
        "Uniform and normal draws of 1.1 * 10^6 values and a key split, compared with `jax.jit`",
        3.5,
        measure_random_numbers,
    ),
    Target(
        "Special functions on 10^5 values and 10^4 gamma samples, compared with `jax.jit`",
        2.0,
        measure_special_functions,
    ),
    Target(
        "Complex, real and two-dimensional transforms, compared with `jax.jit`",
        2.0,
        measure_fourier_transforms,
    ),
    Target(
        "Loss and gradient of a small convolutional network, compared with `jax.jit`",
        4.0,
        measure_convolutional_network,
    ),
    Target("First call of 60 equations, compared with `jax.jit`", 0.2, measure_first_call),
    Target(
        "First call of an Optimistix Newton solver, compared with `jax.jit`",
        0.5,
        measure_solver_first_call,
    ),
    Target(
        "Cached call of an Optimistix Newton solver, compared with `jax.jit`",
        3.0,
        measure_solver_cached_call,
        enforced=False,
    ),
)
"""The targets that the script checks."""


def check_targets() -> bool:
    """Measure each target, print the results and return `True` if all targets are met."""
    are_all_met = True
    for target in TARGETS:
        oxijax_time, reference_time = target.measure()
        ratio = oxijax_time / reference_time
        is_met = ratio <= target.limit
        are_all_met = are_all_met and (is_met or not target.enforced)
        status = "met" if is_met else "NOT MET" if target.enforced else "not met, not enforced"
        print(
            f"{target.name}: oxijax {oxijax_time * 1e6:.1f} us, reference "
            f"{reference_time * 1e6:.1f} us, ratio {ratio:.2f} (limit {target.limit}) {status}"
        )
    return are_all_met


if __name__ == "__main__":
    sys.exit(0 if check_targets() else 1)
