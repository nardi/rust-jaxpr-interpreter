# Contributing to oxijax

This document contains the rules for changes to `oxijax` and the steps for tests,
benchmarks and releases. [README.md](README.md) describes the package and its usage.

## Repository layout

| Path | Content |
| --- | --- |
| `src/` | The Rust crate, which contains the Jaxpr representation, the interpreter and the primitives. |
| `src/primitives/` | One module for each family of primitives, with the parameter parsing and the evaluation. |
| `oxijax/` | The Python package, which contains `jit`, `filter_jit` and the configuration. |
| `tests/` | The Python tests. Each module in `oxijax/` has a test file with the same name. |
| `tests/primitives/` | The tests for each primitive, which compare each result with `jax.jit`. |
| `tests/examples/` | Tests that run code from other libraries, such as Optimistix. |
| `scripts/coverage.sh` | The script that measures the line coverage for Rust and Python. |
| `benches/targets.py` | The benchmark for the performance targets. |
| `pyproject.toml` | The maturin configuration for the PyPI package. |
| `.github/workflows/` | The CI workflow, which runs the checks and builds the wheels. |

`rust-toolchain.toml` sets the Rust version, and rustup installs it on the first `cargo`
command. The allocator needs a C compiler. `uv sync` installs the Python dependencies,
and `uv run maturin develop --uv --release` builds the extension module into the
environment.

## Code guidelines

These guidelines apply to all Rust code in the crate:

- Performance is a requirement. The main purpose of `oxijax` is a short time to the
  first result, without XLA compilation. The section [Performance
  targets](#performance-targets) describes the measurement.
- The crate defines no trait objects. Alternatives are enums, and shared behavior is in
  generic functions. The only `dyn Trait` type is the transform from RustFFT.
- The interpreter does not copy array data when a view is enough. Arguments from Python
  are read as views of the NumPy arrays. An output that the interpreter computed becomes
  a NumPy array without a copy.
- When the absence of a value has a meaning, an enum names that meaning. `Option` is
  only for an absence without another meaning.
- Each type and variable has a noun phrase as its name, and each function has a verb
  phrase. Names are not abbreviated. Each function has a doc comment that says what it
  does.
- Each Rust module starts with a `//!` comment that says what the module contains and
  why it is a separate module. Each module except `lib.rs` has a `#[cfg(test)] mod
  tests` block for its own unit tests.
- An unsupported primitive or parameter raises `NotImplementedError` with the name of
  the primitive. The interpreter never panics on input from Python.

`cargo fmt` formats the code, and `cargo clippy --all-targets -- -D warnings` must pass.

`ruff format` formats the Python code, and `ruff check` must pass. The Rust and the
Python code comply with the [PresMod convention](https://github.com/nardi/presmod), and
`presmod check` must pass.

## Tests and coverage

`cargo test` runs the Rust unit tests. `uv run pytest` runs the Python tests, which
compare each result with `jax.jit`.

Each primitive has tests in `tests/primitives/` for each supported dtype. Each line in
the crate and the Python package must be executed by at least one test. This command
measures the Rust coverage for the Rust unit tests and the Python tests together:

```sh
scripts/coverage.sh
```

The script fails and lists each line that no test executes. A line that is difficult for
a test to reach is a reason to change the code. The script uses `coverage run` and not
`pytest-cov`, because the `pytest-cov` plugin stops the process when `jaxlib` is
imported.

If the environment variable `OXIJAX_PRINT_JAXPR` is set, the extension module prints
each Jaxpr that it parses to the standard output.

## Performance targets

`uv run python benches/targets.py` runs each benchmark case with a warm cache and prints
the median of 21 runs. It fails when a target is not met, unless the target has
`enforced=False`. Such a target depends on the hardware, and the script prints its
result only. The CI workflow runs it for each pull request and each push to `main`. The
`TARGETS` tuple in the script contains the targets and their limits.

## Commit messages

Use the Conventional Commits format with one of the types `feat`, `fix`, `refactor`,
`test`, `perf`, `ci`, `deps`, `docs` or `chore`, and no scope. Add `!` after the type of
a commit with a breaking change. Start the summary with a capital letter. Keep the body
to about 50 words. Each commit contains one change that can be reviewed on its own.

## New primitives

A primitive is a variant of the `Primitive` enum in `src/primitives/mod.rs`. To add a
primitive:

1. Add the parameter parsing and the evaluation to the module for its family in
   `src/primitives/`.
2. Add the name to the match in `parse_primitive`.
3. Add tests to `tests/primitives/` that compare the result with `jax.jit` for each
   supported dtype.
4. Update the list of primitives in the README.

## Release process

The crate and the PyPI package have one version. To release a version:

1. Set the version in `Cargo.toml`. Run `cargo check` to update `Cargo.lock`, and commit
   the change.
2. Push a tag `vX.Y.Z` for that commit.

The CI workflow builds a wheel for each platform and a source distribution, and
publishes them on PyPI when the tag is pushed.

The publication uses PyPI trusted publishing, which requires a trusted publisher for the
`CI.yml` workflow and the `pypi` environment on PyPI.
