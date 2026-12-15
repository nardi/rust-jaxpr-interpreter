# oxijax

oxijax evaluates JAX functions with a [Jaxpr](https://docs.jax.dev/en/latest/jaxpr.html)
interpreter written in Rust. It is an alternative implementation of
[`jax.core.eval_jaxpr`](https://github.com/jax-ml/jax/blob/8304fec218864ee24e5beae80cc5d095b5efad0a/jax/_src/core.py#L721),
which translates each equation to operations from the Rust
[`ndarray`](https://docs.rs/ndarray/latest/ndarray/) crate. `ojx.jit` and
`ojx.filter_jit` replace `jax.jit` and `equinox.filter_jit`. The goal is to evaluate
each Jaxpr that `jax.make_jaxpr` creates, if it contains no custom primitives.

oxijax runs a JAX function on the CPU without XLA compilation, which has limits and is
not transparent. On small arrays, oxijax is faster than the op-by-op evaluation in JAX.
On large arrays, an operation such as `sin` or `exp` takes more time than in NumPy,
because NumPy uses SIMD instructions for these functions. oxijax can be useful if you
need the transformations in JAX, such as automatic differentiation, but the time for
compilation is too high for your use.

The project started as an exercise in Rust and in the interface between Rust and Python.
oxijax supports only a part of the JAX primitives, so most programs do not run yet. The
[roadmap](#roadmap) lists the primitives that are supported.

## Installation

oxijax is not published on PyPI. To install it from source, you need a Rust toolchain.
Then install it with pip:

```bash
pip install "oxijax @ git+https://github.com/nardi/rust-jaxpr-interpreter"
```

For `ojx.filter_jit`, also install Equinox, for example with the `equinox` extra:

```bash
pip install "oxijax[equinox] @ git+https://github.com/nardi/rust-jaxpr-interpreter"
```

To run primitives that oxijax does not implement, also install `cyxla` and its CPU
plugin. The `cyxla` package declares `jax>=0.10`, so install it without its
dependencies:

```bash
pip install --no-deps cyxla cyxla-pjrt-cpu
```

oxijax needs JAX 0.9 and Python 3.11 or later.

## Usage

`ojx.jit` takes the same arguments as `jax.jit`:

```python
import jax
import jax.numpy as jnp
import numpy as np
import oxijax as ojx


@ojx.jit
def scaled_sine(x, factor):
    return jnp.sin(x) * factor


y = scaled_sine(np.linspace(0.0, 1.0, 5, dtype=np.float32), 2.0)
```

At the first call for each combination of dtypes, shapes and static arguments, JAX
traces the function. The Rust interpreter evaluates the trace at each call. The outputs
are NumPy arrays, not JAX arrays. Static arguments are declared as for `jax.jit`:

```python
def power(x, n):
    return x**n


cube = ojx.jit(power, static_argnames="n")
cube(np.arange(3.0), n=3)
```

Some arguments of `jax.jit` have no effect in oxijax, for example `donate_argnums` and
`in_shardings`. oxijax shows a warning for these arguments and ignores them. Inside a
JAX transformation such as `jax.grad`, a call goes to `jax.jit`, so the transformation
works as usual:

```python
jax.grad(lambda x: scaled_sine(x, 2.0).sum())(jnp.arange(3.0))
```

`ojx.filter_jit` takes the same arguments as `equinox.filter_jit`. Arrays are traced,
and all other arguments are static:

```python
import equinox as eqx


class Scale(eqx.Module):
    weight: jax.Array

    def __call__(self, x):
        return self.weight * x


model = ojx.filter_jit(Scale(np.ones(3, dtype=np.float32)))
model(np.arange(3.0, dtype=np.float32))
```

`ojx.eval_jaxpr` evaluates a single Jaxpr, with the same arguments as
`jax.core.eval_jaxpr`:

```python
x = np.ones(3, dtype=np.float32)
closed_jaxpr = jax.make_jaxpr(lambda x: jnp.tanh(x) + 1.0)(x)
ojx.eval_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.consts, x)
```

`ojx.eval_jaxpr` does not cast its arguments. If an argument has a different dtype than
the input variable in the Jaxpr, `ojx.eval_jaxpr` raises a `TypeError`. `ojx.jit` and
`ojx.filter_jit` cast each argument to the dtype in the trace. If a function contains a
primitive that oxijax does not support, oxijax raises a `NotImplementedError`.

To compare the results with JAX, set `ojx.config.reference_evaluation = True`. oxijax
then evaluates each Jaxpr with `jax.core.eval_jaxpr`, and the outputs are still NumPy
arrays.

## Roadmap

### Current support

- Arrays with the dtypes `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`,
  `uint32`, `uint64`, `float32` and `float64`. Integer overflow and integer division by
  zero have the same results as in XLA.
- Unary elementwise primitives: `integer_pow`, `sin`, `cos`, `tan`, `asin`, `acos`,
  `atan`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, `exp`, `exp2`, `expm1`,
  `log`, `log1p`, `logistic`, `sqrt`, `rsqrt`, `cbrt`, `square`, `abs`, `neg`, `sign`,
  `floor`, `ceil`, `round`, `copy`, `not`, `is_finite`, `population_count`, `clz`,
  `erf`, `erfc`, `erf_inv`, `lgamma` and `digamma`.
- Binary elementwise primitives: `add`, `add_any`, `sub`, `mul`, `div`, `rem`, `pow`,
  `max`, `min`, `atan2`, `nextafter`, `lt`, `le`, `gt`, `ge`, `eq`, `ne`, `and`, `or`,
  `xor`, `shift_left`, `shift_right_arithmetic` and `shift_right_logical`, with NumPy
  broadcasting rules.
- The `clamp` primitive, with scalar or array bounds.
- The `convert_element_type` primitive, for each pair of supported dtypes, and the
  `bitcast_convert_type` primitive, for each pair of numeric dtypes.
- Primitives that return their operands unchanged: `stop_gradient`,
  `optimization_barrier`, and the Equinox primitives `nonbatchable`,
  `nondifferentiable_backward` and `nontraceable`.
- Reductions: `reduce_sum`, `reduce_prod`, `reduce_max`, `reduce_min`, `reduce_and`,
  `reduce_or`, `reduce_xor`, `argmax` and `argmin`. The `argmax` and `argmin` primitives
  return the index of the first NaN if the operand contains a NaN. The `reduce_sum`
  primitive uses pairwise summation for floating point values.
- Cumulative primitives: `cumsum`, `cumprod`, `cummax`, `cummin` and `cumlogsumexp`,
  with the `reverse` parameter.
- Sorting primitives: `sort`, with several operands and several keys, and `top_k`. The
  `sort` primitive is stable and places NaN last. The `top_k` primitive orders values by
  the IEEE 754 total order.
- The `reduce_precision` primitive, for `float32` and `float64`.
- Shape primitives: `broadcast_in_dim`, `reshape`, `squeeze`, `transpose`, `rev`,
  `tile`, `concatenate` and `pad`, with negative and interior padding.
- Slicing primitives: `slice` with strides, `split`, `dynamic_slice` and
  `dynamic_update_slice`. The dynamic primitives clamp the start indices, so that the
  part is inside the operand. The `iota` primitive creates arrays of indices.
- Indexing primitives: `gather`, `scatter`, `scatter-add`, `scatter-sub`, `scatter-mul`,
  `scatter-min` and `scatter-max`, with batching dimensions. The modes `CLIP`,
  `FILL_OR_DROP` and `PROMISE_IN_BOUNDS` are supported, and `ONE_HOT` raises
  `NotImplementedError`. A `gather` with the mode `FILL_OR_DROP` fills a window outside
  the operand with NaN for floating point values, with the smallest value for signed
  integers and with the largest value for unsigned integers, unless `fill_value` is set.
- Selection and control flow: `select_n` with a boolean predicate and two cases or an
  integer predicate and any number of cases, `while`, `cond` and `scan`. The `cond`
  primitive supports any number of branches, and `scan` supports `reverse` and a length
  of zero.
- The `dot_general` primitive, for `float32`, `float64` and the integer dtypes, with the
  `preferred_element_type` parameter. The floating point products use
  [faer](https://github.com/sarah-quinones/faer-rs).
- Linear algebra primitives for `float32` and `float64`: `cholesky`, `triangular_solve`,
  `lu`, `lu_pivots_to_permutation`, `qr`, `householder_product`, `eigh`, `svd`, `eig`,
  `schur`, `hessenberg`, `tridiagonal` and `tridiagonal_solve`. They treat the last two
  dimensions as a matrix and the other dimensions as batch dimensions. The `eigh` and
  `svd` primitives do not support the parameters `subset_by_index` and `algorithm`. The
  `qr` primitive does not support pivoting. The `schur` primitive does not support the
  parameters `sort_eig_vals` and `select_callable`, and the `eig` primitive does not
  support the parameter `implementation`. The `eig` primitive returns complex dtypes.
- The `custom_linear_solve` primitive, which evaluates only its solver, and the
  `platform_index` primitive, which selects the branch for the CPU.
- Higher-order primitives that evaluate another Jaxpr: `jit`, `closed_call`, `remat2`,
  `composite`, `custom_jvp_call` and `custom_vjp_call`. The `custom_jvp_call` and
  `custom_vjp_call` primitives evaluate only the primal function.
- Callback primitives: `pure_callback`, `io_callback`, `debug_callback` and
  `debug_print`. The callback receives NumPy arrays. A `pure_callback` or
  `io_callback` that returns another shape or dtype than the one the equation declares
  raises a `ValueError`.
- Primitives without a native implementation, such as the primitives of Equinox, Lineax
  and `klujax`. When it parses a Jaxpr, oxijax traces the `impl` rule of each such primitive
  and evaluates the resulting Jaxpr instead. A primitive whose `impl` rule does not trace
  to JAX operations, for example because it reads concrete values, runs with the XLA
  fallback, or else raises `NotImplementedError`. The tests check the primitives of Equinox and Lineax (`linear_solve`,
  `vprim`, `unvmap_any`, `unvmap_all`, `unvmap_max`, `maybe_set`, `select_if_vmap`,
  `announce_jaxpr` and `noinline`) with `jax.vmap`, `jax.grad` and `jax.jvp` inside and
  outside of `ojx.jit`.
- The `ffi_call` primitive, which `jax.ffi.ffi_call` creates. oxijax calls the native
  handler that a library registered with `jax.ffi.register_ffi_target`, without XLA. The
  handler receives each array in the layout that the equation requests. An input that
  has this layout and an address aligned to 16 bytes is not copied. Each result is
  allocated with its layout, so it needs no copy. An input that is aliased to an output
  is always copied into the buffer of the output, because oxijax never changes an array
  of the caller. A primitive of another library is evaluated through `ffi_call` when its
  `impl` rule calls `jax.ffi.ffi_call`. The tests call the LAPACK handlers in `jaxlib`.
- The XLA fallback. A primitive without a native implementation, and without an `impl`
  rule that traces to supported primitives, runs as an XLA program if `cyxla` is
  installed. oxijax lowers the equation to StableHLO with `cyxla.lower`, compiles it
  when the equation is parsed and runs it from native code without the GIL. `cyxla`
  stores the compiled programs in `~/.cache/cyxla`, so a later process does not compile
  the same equation again. The tests check `bcoo_sort_indices`, `bcoo_transpose`, a QR
  decomposition with pivoting and a Schur decomposition with `select_callable`.
- Random numbers with the Threefry-2x32 generator, for typed keys from `jax.random.key`
  and legacy keys from `jax.random.PRNGKey`. The primitives are `random_seed`,
  `random_split`, `random_fold_in`, `random_bits`, `random_wrap`, `random_unwrap`,
  `random_clone`, `threefry2x32` and `iota_2x32_shape`. The bits and the keys are
  identical to the results from JAX for both settings of `jax_threefry_partitionable`.
  The draws that use `erf_inv`, such as `jax.random.normal`, can differ from JAX by a
  relative error of about 1e-6. A key array can be sliced, reshaped, transposed,
  broadcast, concatenated and selected. It can be a carry or an operand of `scan`,
  `while` and `cond`. A function returns a key array as a JAX key array and not as a
  NumPy array. A key with another implementation, such as `rbg`, raises
  `NotImplementedError`. The primitives `gather`, `eq`, `ne`, `pad` and `sort` also
  raise `NotImplementedError` for a key array.
- The dtypes `float16`, `bfloat16`, `complex64` and `complex128`. The `float16` and
  `bfloat16` dtypes are supported in all primitives except the linear algebra
  primitives. Complex arrays support arithmetic, `exp`, `log`, `sqrt`, the trigonometric
  and hyperbolic functions, `real`, `imag`, `conj`, `complex`, `abs`, `sign`, `pow`,
  `integer_pow`, sums, products, cumulative sums and products, `dot_general`, sorting
  and the data movement primitives. Sorting orders complex values by the real part and
  then by the imaginary part.
- The `fft` primitive for all four FFT types (`FFT`, `IFFT`, `RFFT` and `IRFFT`), over
  one or more trailing axes of any length, using
  [RustFFT](https://github.com/ejmahler/RustFFT).
- Windowed primitives: `reduce_window_sum`, `reduce_window_max`, `reduce_window_min`,
  `select_and_scatter_add` and `select_and_gather_add`, with padding, strides and
  dilations. They are the primitives of pooling layers and of their derivatives. The
  `select_and_scatter_add` and `select_and_gather_add` primitives support `float16`,
  `bfloat16`, `float32` and `float64`.
- The `conv_general_dilated` primitive for all dtypes except `bool`, with any dimension
  numbers, window strides, padding, `lhs_dilation`, `rhs_dilation`,
  `feature_group_count`, `batch_group_count` and `preferred_element_type`. The
  evaluation copies the input patches into a matrix and multiplies it with the kernel,
  so it uses the `dot_general` implementation. Equinox convolution and pooling layers
  run, also with `eqx.filter_value_and_grad`.
- The `reduce` and `reduce_window` primitives with a custom computation, for example
  from `jax.lax.reduce` with several operands. They evaluate the nested Jaxpr once for
  each element, so they are slower than the primitives with a fixed operation.
- Special functions: `igamma`, `igammac`, `igamma_grad_a`, `bessel_i0e`, `bessel_i1e`,
  `zeta`, `polygamma` and `regularized_incomplete_beta`, for `float16`, `bfloat16`,
  `float32` and `float64`. The gradients of `igamma` and `regularized_incomplete_beta`
  run.
- The `random_gamma` primitive, which `jax.random.gamma`, `jax.random.loggamma`,
  `jax.random.dirichlet` and `jax.random.beta` call. The samples are identical to the
  samples from JAX for both settings of `jax_threefry_partitionable`, up to the rounding
  of the transcendental functions. The gradient with respect to the shape runs.
- Libraries that run: the Optimistix solvers `Newton`, `BFGS` and
  `LevenbergMarquardt`, and the Diffrax solver `Tsit5` with a constant or an adaptive
  step size.

### Limits

- The linear algebra primitives, `argmax`, `argmin` and `bitcast_convert_type` raise
  `TypeError` for complex dtypes.
- The `float16` and `bfloat16` dtypes use the semantics of XLA. An elementwise
  operation, a reduction and a cumulative operation convert the operands to `float32`,
  compute the result and round it to the half dtype. The sums can differ from XLA by one
  unit in the last place.
- For `float32` inputs, `lgamma` and `digamma` can differ from the XLA results by up to
  1e-6 near their zeros. The oxijax results are closer to the exact values.
- The `exp`, `exp2`, `expm1`, `log`, `log1p`, `tanh`, `logistic`, `sin`, `cos` and
  `tan` primitives on `float32` and `float64` use vector kernels. The tests check that
  their results differ from the C library by at most 6 units in the last place. For
  `sin`, `cos` and `tan`, arguments with a magnitude above 8192 (`float32`) or 1048576
  (`float64`) use the C library. The kernels use the widest vector instruction set
  that the CPU supports, selected at run time.
- The `conv_general_dilated` primitive raises `ValueError` if `feature_group_count` and
  `batch_group_count` are both larger than 1. JAX also rejects this case. The loss and
  gradient of a small convolutional network take about 3 times as long as with
  `jax.jit`.
- The special functions compute in double precision and round the result to the dtype of
  the operands. In `float32`, the relative error of XLA is up to 1e-4 for `igamma`, 2e-3
  for `igammac` and 2e-2 for `regularized_incomplete_beta`. The oxijax results differ
  from the exact values by less than 1e-6. For a shape of zero, `igamma` returns 1 for a
  positive argument, and XLA returns NaN if the argument is at most 1.
- The signs of the vectors that `qr`, `eigh` and `svd` return can differ from the XLA
  results. The products `Q R`, `U S V^T` and `V diag(w) V^T` are equal up to rounding
  errors. The `cholesky` primitive returns NaN for a matrix that is not positive
  definite, like XLA does.
- The `eig` primitive computes the right eigenvectors with faer and the left
  eigenvectors by inverting the matrix of right eigenvectors. The `schur` primitive uses
  the double-shift QR algorithm. For both primitives, the order of the eigenvalues and
  the signs of the eigenvectors can differ from LAPACK. The `eig` and `schur` primitives
  return NaN for a matrix that contains a non-finite element or for which the iteration
  does not converge. The `hessenberg`, `tridiagonal` and `tridiagonal_solve` results
  equal the JAX results up to rounding errors.
- A cached call of an Optimistix `Newton` solver takes more than 20 times as long as a
  cached call of `jax.jit`, because the interpreter evaluates each equation of the
  solver loop. The first call is about three times faster than the first call of
  `jax.jit`, because oxijax does not compile.
- The `ffi_call` primitive supports the CPU platform and the custom call API version 4,
  which is the typed FFI. Another version raises `NotImplementedError`. oxijax calls
  only the `execute` stage of a handler. The functions of the C API for the state, the
  execution context, the stream, the futures and the registration of handlers return
  an error with the code `UNIMPLEMENTED`, so a handler that calls them raises
  `RuntimeError`. A handler is native code and can corrupt the memory of the process if
  it writes outside of its buffers.
- The XLA fallback needs `cyxla` and `cyxla-pjrt-cpu`. It supports the CPU, the dtypes
  of `cyxla` and at most 8 inputs and 8 outputs for each equation. A program is compiled
  for the shapes of the equation, so the first run of a new equation takes as long as an
  XLA compilation. Each run copies the inputs into buffers of the plugin and the outputs
  back. A primitive whose XLA lowering calls Python, such as `spsolve` in
  `jax.experimental.sparse.linalg`, is not supported. The fallback reads the address of
  the compiled program from the memory of the `cyxla` `Executable` object, which is
  checked against the `cyxla` ABI version 5. Another version raises
  `NotImplementedError`. A failed fallback adds a note to the `NotImplementedError` for
  the primitive.
- Programs that use other primitives do not run.

### Next steps

1. Collect more test cases, for example simple examples from libraries that use JAX,
   such as [Flax](https://flax.readthedocs.io/en/v0.8.1/examples/index.html).
2. Add the remaining primitives, until all test cases run.
3. Evaluate [shape-polymorphic
   traces](https://docs.jax.dev/en/latest/export/shape_poly.html). JAX compiles such a
   trace again for each concrete shape.
4. Evaluate traces on sparse arrays, without a change to the traced code.

## License

oxijax is licensed under the [Hippocratic License 3.0](LICENSE.md).
