# `rust-jaxpr-interpreter`

`rust-jaxpr-interpreter` is a package that provides an alternative implementation of JAX's [`jax.core.eval_jaxpr`](https://github.com/jax-ml/jax/blob/8304fec218864ee24e5beae80cc5d095b5efad0a/jax/_src/core.py#L721), which evaluates an arbitrary [Jaxpr](https://docs.jax.dev/en/latest/jaxpr.html) by translating to operations from the Rust [`ndarray`](https://docs.rs/ndarray/latest/ndarray/) crate. The goal is to be able to evaluate any arbitrary Jaxpr without custom primitives produced by `jax.make_jaxpr`.

I have mostly been developing this as a learning exercise on Rust and Rust/Python interfacing. Right now, it is not usable as only a few primitives have been implemented. When developed further, it could be useful to have a straightforward way to execute a JAX function on CPU (without the limitations and intransparency of XLA compilation) that is more performant than just executing op-by-op from Python. If you want to mostly make use of the tracing transformations provided by JAX, such as autodiff, but the overhead of compilation is not worth it, this mode of execution could be useful.

In the future, it would also be interesting to explore execution of [shape-polymorphic traces](https://docs.jax.dev/en/latest/export/shape_poly.html) (which JAX cannot do without recompilation for each concrete shape), or execution based on sparse arrays (without having to modify the traced code).

## Currently implemented

- The basic Jaxpr data model and parsing from Python data structures via PyO3.
- A basic interpreter in the vein of `jax.core.eval_jaxpr`.
- Native support for arrays with dtypes `bool`, `int32`, `int64`, `float32` and `float64`. Dtypes are checked strictly: passing an argument whose dtype differs from the corresponding input annotation of the Jaxpr raises a `TypeError` instead of casting.
- Unary elementwise primitives: `integer_pow`, `sin`, `tanh`, `sinh`, `exp`, `log`, `sqrt`, `abs`, `neg`, `copy`, `not` and `is_finite`.
- Binary elementwise primitives: `add`, `sub`, `mul`, `div`, `max`, `lt`, `eq`, `and` and `or`, with numpy-style broadcasting.
- The `convert_element_type` cast between any pair of supported dtypes.
- Reductions: `reduce_sum`, `reduce_max` and `reduce_and`.
- Shape manipulation: `broadcast_in_dim`.
- Selection and control flow: `select_n` (boolean predicate, two cases), `while` and `cond`.
- Higher-order primitives that evaluate another Jaxpr: `jit` and `custom_jvp_call`.

Not everything, but having the basic structure already gives a good starting point for further extension :)

Current limitations are:
- Dtypes other than the five listed above (unsigned integers, `float16`, complex numbers) are not supported.
- Only a subset of primitives is implemented. Programs that use others (for example the linear-algebra and indexing primitives needed by libraries like [Optimistix](https://github.com/patrick-kidger/optimistix)) will not run yet.

## To-do list (or roadmap if you want to be fancy)

1. Collect a few interesting test cases (maybe simple examples from higher level JAX-based libraries like [Flax](https://flax.readthedocs.io/en/v0.8.1/examples/index.html)).
2. ~~Implement all unary and binary primitives that have straightforward equivalents in `ndarray`.~~ Done for the common ones!
3. ~~Implement control logic primitives like `cond` and `select`.~~ Done!
4. Implement indexing primitives like `gather` (using the native integer arrays).
5. ~~Implement type-generic arrays and operations to natively support integer and boolean arrays (and possibly `f32`).~~ Done!
6. Keep going until all the test cases run!
