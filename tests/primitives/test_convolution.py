"""Tests for the `conv_general_dilated` primitive, compared against `jax.core.eval_jaxpr`."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

import oxijax as ojx

TOLERANCES = {"absolute_tolerance": 1e-4, "relative_tolerance": 1e-4}
"""The keyword arguments with the tolerances for a comparison with `jax.jit`."""


def _array(shape, dtype=np.float32, seed=0):
    """Return a random array of `dtype`."""
    return np.random.default_rng(seed).normal(size=shape).astype(dtype)


@pytest.mark.parametrize("strides", [(1, 1), (2, 3)])
@pytest.mark.parametrize("padding", ["VALID", "SAME", [(1, 2), (-1, 0)]])
@pytest.mark.parametrize("kernel_dilation", [(1, 1), (1, 2)])
def test_strides_padding_and_kernel_dilation(strides, padding, kernel_dilation, assert_matches_jax):
    """The convolution matches JAX with strides, padding and a dilated kernel."""
    assert_matches_jax(
        lambda x, kernel: lax.conv_general_dilated(
            x, kernel, strides, padding, rhs_dilation=kernel_dilation
        ),
        _array((4, 6, 9, 8)),
        _array((5, 6, 3, 2), seed=1),
        **TOLERANCES,
    )


@pytest.mark.parametrize("strides", [(1, 1), (2, 1)])
def test_input_dilation(strides, assert_matches_jax):
    """The convolution matches JAX with a dilated input, which JAX uses for transposed
    convolutions."""
    assert_matches_jax(
        lambda x, kernel: lax.conv_general_dilated(
            x, kernel, strides, [(1, 1), (2, 0)], lhs_dilation=(2, 1)
        ),
        _array((2, 3, 5, 6)),
        _array((4, 3, 3, 2), seed=1),
        **TOLERANCES,
    )


@pytest.mark.parametrize("feature_groups", [1, 2, 3])
def test_feature_groups(feature_groups, assert_matches_jax):
    """The convolution matches JAX when groups of input features have their own kernels."""
    assert_matches_jax(
        lambda x, kernel: lax.conv_general_dilated(
            x, kernel, (1, 1), "SAME", feature_group_count=feature_groups
        ),
        _array((2, 6, 7, 7)),
        _array((6, 6 // feature_groups, 3, 3), seed=1),
        **TOLERANCES,
    )


@pytest.mark.parametrize("batch_groups", [2, 4])
def test_batch_groups(batch_groups, assert_matches_jax):
    """The convolution matches JAX when groups of batch entries have their own kernels."""
    assert_matches_jax(
        lambda x, kernel: lax.conv_general_dilated(
            x, kernel, (1, 1), "SAME", batch_group_count=batch_groups
        ),
        _array((4, 3, 6, 6)),
        _array((8, 3, 3, 3), seed=1),
        **TOLERANCES,
    )


@pytest.mark.parametrize(
    "dimension_numbers",
    [("NHWC", "HWIO", "NHWC"), ("NHWC", "HWIO", "NCHW"), ("NCHW", "OIHW", "NHWC")],
)
def test_layouts(dimension_numbers, assert_matches_jax):
    """The convolution matches JAX for operand and result layouts that are not `NCHW`."""
    x_shape = (3, 8, 7, 4) if dimension_numbers[0] == "NHWC" else (3, 4, 8, 7)
    kernel_shape = (3, 2, 4, 5) if dimension_numbers[1] == "HWIO" else (5, 4, 3, 2)
    assert_matches_jax(
        lambda x, kernel: lax.conv_general_dilated(
            x, kernel, (1, 1), "SAME", dimension_numbers=dimension_numbers
        ),
        _array(x_shape),
        _array(kernel_shape, seed=1),
        **TOLERANCES,
    )


def test_one_dimension(assert_matches_jax):
    """The convolution matches JAX with one spatial axis."""
    assert_matches_jax(
        lambda x, kernel: lax.conv_general_dilated(x, kernel, (2,), "SAME"),
        _array((3, 4, 10)),
        _array((5, 4, 3), seed=1),
        **TOLERANCES,
    )


def test_three_dimensions(assert_matches_jax):
    """The convolution matches JAX with three spatial axes."""
    assert_matches_jax(
        lambda x, kernel: lax.conv_general_dilated(x, kernel, (1, 1, 2), "SAME"),
        _array((2, 3, 5, 4, 6)),
        _array((4, 3, 3, 2, 3), seed=1),
        **TOLERANCES,
    )


def test_no_spatial_axes(assert_matches_jax):
    """A convolution without spatial axes is a matrix product over the features."""
    assert_matches_jax(
        lambda x, kernel: lax.conv_general_dilated(x, kernel, (), ()),
        _array((3, 4)),
        _array((5, 4), seed=1),
        **TOLERANCES,
    )


def test_empty_output(assert_matches_jax):
    """A kernel that is larger than the padded input has an empty result."""
    assert_matches_jax(
        lambda x, kernel: lax.conv_general_dilated(x, kernel, (1, 1), "VALID"),
        _array((2, 3, 2, 2)),
        _array((4, 3, 3, 3), seed=1),
    )


@pytest.mark.parametrize(
    "dtype",
    [
        np.float64,
        np.float16,
        jnp.bfloat16,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.complex64,
        np.complex128,
    ],
)
def test_dtypes(dtype, assert_matches_jax):
    """The convolution matches JAX for double, half-precision, integer and complex values."""
    assert_matches_jax(
        lambda x, kernel: lax.conv_general_dilated(x, kernel, (1, 1), "SAME"),
        (np.abs(_array((2, 3, 5, 5))) * 3).astype(dtype),
        (np.abs(_array((4, 3, 3, 3), seed=1)) * 3).astype(dtype),
        enable_x64=True,
        absolute_tolerance=2e-1 if dtype in (np.float16, jnp.bfloat16) else 1e-4,
        relative_tolerance=2e-2 if dtype in (np.float16, jnp.bfloat16) else 1e-4,
    )


def test_preferred_element_type(assert_matches_jax):
    """The convolution accumulates in the preferred element type."""
    assert_matches_jax(
        lambda x, kernel: lax.conv_general_dilated(
            x, kernel, (1, 1), "SAME", preferred_element_type=np.float32
        ),
        _array((2, 3, 5, 5), np.float16),
        _array((4, 3, 3, 3), np.float16, seed=1),
        absolute_tolerance=1e-2,
        relative_tolerance=1e-2,
    )


@pytest.mark.parametrize("argument_number", [0, 1])
def test_gradient(argument_number, assert_matches_jax):
    """The gradients of a convolution match JAX. They use dilations and groups."""

    def loss(x, kernel):
        return (lax.conv_general_dilated(x, kernel, (2, 2), "SAME") ** 2).sum()

    assert_matches_jax(
        jax.grad(loss, argnums=argument_number),
        _array((2, 3, 8, 7)),
        _array((4, 3, 3, 3), seed=1),
        absolute_tolerance=1e-3,
        relative_tolerance=1e-3,
    )


def test_grouped_gradient(assert_matches_jax):
    """The gradient of a convolution with feature groups uses batch groups and matches JAX."""

    def loss(x, kernel):
        return (
            lax.conv_general_dilated(x, kernel, (1, 1), "SAME", feature_group_count=2) ** 2
        ).sum()

    assert_matches_jax(
        jax.grad(loss, argnums=1),
        _array((2, 4, 6, 6)),
        _array((6, 2, 3, 3), seed=1),
        absolute_tolerance=1e-3,
        relative_tolerance=1e-3,
    )


def test_equinox_convolution_network():
    """A small Equinox network with convolutions and pooling has the same loss and gradient as
    `jax.jit`."""
    key = jax.random.PRNGKey(0)
    keys = jax.random.split(key, 3)
    network = eqx.nn.Sequential(
        [
            eqx.nn.Conv2d(1, 4, 3, padding=1, key=keys[0]),
            eqx.nn.Lambda(jax.nn.relu),
            eqx.nn.MaxPool2d(2, stride=2),
            eqx.nn.Conv2d(4, 6, 3, stride=2, groups=2, key=keys[1]),
            eqx.nn.AvgPool2d(2, stride=2),
            eqx.nn.Lambda(jnp.ravel),
            eqx.nn.Linear(6, 3, key=keys[2]),
        ]
    )
    images = jnp.asarray(_array((5, 1, 16, 16)))

    def loss(network, images):
        logits = jax.vmap(network)(images)
        return (jax.nn.log_softmax(logits)[:, 0]).mean()

    value_and_gradient = eqx.filter_value_and_grad(loss)
    reference_value, reference_gradient = eqx.filter_jit(value_and_gradient)(network, images)
    value, gradient = ojx.filter_jit(value_and_gradient)(network, images)
    np.testing.assert_allclose(value, reference_value, rtol=1e-4, atol=1e-5)
    for actual, expected in zip(
        jax.tree.leaves(gradient), jax.tree.leaves(reference_gradient), strict=True
    ):
        np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-5)
