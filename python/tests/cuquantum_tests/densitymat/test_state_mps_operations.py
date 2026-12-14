# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""The ``State`` methods of ``MPSPureState``, checked against the dense state vectors the MPS represent."""

from functools import reduce

import cupy as cp
import numpy as np
import pytest

from cuquantum.bindings import cudensitymat as cudm
from cuquantum.densitymat import ALSConfig, DensePureState, MPSPureState, WorkStream


DTYPES = ["complex128", "complex64", "float64", "float32"]
# (local Hilbert space dimensions, maximum bond dimensions); the bond dimensions represent every state exactly.
SHAPES = [((2, 2), (2,)), ((2, 3, 2), (2, 2)), ((2, 2, 2, 2), (2, 4, 2))]
SHAPE_IDS = ["2sites", "3sites", "4sites"]


def rtol(dtype):
    return 1e-4 if dtype in ("complex64", "float32") else 1e-10


@pytest.fixture
def ctx():
    np.random.seed(11)
    return WorkStream()


def site_shapes(dims, bond_dims):
    """Maximum (buffer) extents of every site tensor: (phys, right), (left, phys, right), (left, phys)."""
    if len(dims) == 1:
        return [(dims[0],)]
    bonds = (1, *bond_dims, 1)
    shapes = [(bonds[i], d, bonds[i + 1]) for i, d in enumerate(dims)]
    shapes[0], shapes[-1] = shapes[0][1:], shapes[-1][:2]
    return shapes


def make_mps(ctx, dims, bond_dims, dtype="complex128", current=None):
    """A random MPS; ``current`` truncates the current bond extents (the logical blocks are leading sub-blocks)."""
    psi = MPSPureState(ctx, dims, bond_dims, 1, dtype)
    psi.allocate_storage()
    for buf in psi.storage:
        data = np.random.rand(buf.size) - 0.5
        if dtype.startswith("complex"):
            data = data + 1j * (np.random.rand(buf.size) - 0.5)
        buf[:] = cp.asarray(data, dtype=dtype)
    if current is not None:
        psi.set_current_bond_extents(current)
    return psi


def to_vector(psi):
    """Contract the MPS into its dense state vector (mode 0 fastest, as in dense states)."""
    dims, current = psi.hilbert_space_dims, psi.current_bond_extents
    bonds = (1, *current, 1)
    tensors = []
    for site, (buf, shape) in enumerate(zip(psi.storage, site_shapes(dims, psi.bond_dims))):
        tensor = cp.asnumpy(buf).reshape(shape, order="F")
        if len(dims) > 1:
            if site == 0:
                tensor = tensor[None, :, : bonds[1]]
            elif site == len(dims) - 1:
                tensor = tensor[: bonds[site], :, None]
            else:
                tensor = tensor[: bonds[site], :, : bonds[site + 1]]
        tensors.append(tensor)

    def contract(vector, tensor):  # (phys, bond) x (bond, d, bond') -> (phys * d, bond')
        merged = np.einsum("pb,bdc->pdc", vector, tensor)
        return merged.reshape(merged.shape[0] * merged.shape[1], merged.shape[2], order="F")

    return reduce(contract, tensors[1:], tensors[0][0]).reshape(-1, order="F")


@pytest.mark.parametrize("dims,bond_dims", SHAPES, ids=SHAPE_IDS)
@pytest.mark.parametrize("dtype", DTYPES)
class TestAgainstDenseVectors:
    def test_norm(self, ctx, dims, bond_dims, dtype):
        psi = make_mps(ctx, dims, bond_dims, dtype)
        vector = to_vector(psi)
        result = psi.norm()
        assert result.dtype == np.finfo(dtype).dtype and result.shape == (1,)
        np.testing.assert_allclose(result.get(), [np.vdot(vector, vector).real], rtol=rtol(dtype))

    def test_trace(self, ctx, dims, bond_dims, dtype):
        psi = make_mps(ctx, dims, bond_dims, dtype)
        vector = to_vector(psi)
        np.testing.assert_allclose(psi.trace().get(), [np.vdot(vector, vector)], rtol=rtol(dtype))

    def test_inner_product(self, ctx, dims, bond_dims, dtype):
        left, right = make_mps(ctx, dims, bond_dims, dtype), make_mps(ctx, dims, bond_dims, dtype)
        expected = np.vdot(to_vector(left), to_vector(right))
        np.testing.assert_allclose(left.inner_product(right).get(), [expected], rtol=rtol(dtype))
        np.testing.assert_allclose(left.inner_product(left).get(), [np.vdot(to_vector(left), to_vector(left))],
                                   rtol=rtol(dtype))

    @pytest.mark.parametrize("factor", [0.5 - 0.25j, 0.0, -2.0])
    def test_inplace_scale(self, ctx, dims, bond_dims, dtype, factor):
        if not dtype.startswith("complex"):
            factor = factor.real if isinstance(factor, complex) else factor
        psi = make_mps(ctx, dims, bond_dims, dtype)
        expected = factor * to_vector(psi)
        psi.inplace_scale(factor)
        np.testing.assert_allclose(to_vector(psi), expected, rtol=rtol(dtype), atol=rtol(dtype))

    def test_inplace_accumulate(self, ctx, dims, bond_dims, dtype):
        psi, phi = make_mps(ctx, dims, bond_dims, dtype), make_mps(ctx, dims, bond_dims, dtype)
        expected = to_vector(psi) + 0.5 * to_vector(phi)
        psi.inplace_accumulate(phi, 0.5)
        np.testing.assert_allclose(to_vector(psi), expected, rtol=10 * rtol(dtype), atol=10 * rtol(dtype))


class TestBondExtents:
    def test_inner_product_with_different_maximum_bond_dimensions(self, ctx):
        left = make_mps(ctx, (2, 2, 2), (2, 2))
        right = make_mps(ctx, (2, 2, 2), (3, 4))
        expected = np.vdot(to_vector(left), to_vector(right))
        np.testing.assert_allclose(left.inner_product(right).get(), [expected], rtol=1e-10)

    def test_truncated_current_bond_extents(self, ctx):
        left = make_mps(ctx, (2, 2, 2, 2), (2, 4, 2), current=(2, 3, 1))
        right = make_mps(ctx, (2, 2, 2, 2), (2, 4, 2), current=(1, 2, 2))
        vector = to_vector(left)
        np.testing.assert_allclose(left.norm().get(), [np.vdot(vector, vector).real], rtol=1e-10)
        np.testing.assert_allclose(left.inner_product(right).get(), [np.vdot(vector, to_vector(right))], rtol=1e-10)
        left.inplace_scale(3.0)
        np.testing.assert_allclose(to_vector(left), 3.0 * vector, rtol=1e-10)


class TestAccumulationConfig:
    def test_scope_config_forms(self, ctx):
        psi, phi = make_mps(ctx, (2, 2, 2), (2, 2)), make_mps(ctx, (2, 2, 2), (2, 2))
        expected = to_vector(psi)
        for scope_config in (
            {"max_sweeps": 30, "tolerance": 1e-12},
            ALSConfig(max_sweeps=25),
            None,  # back to the defaults
        ):
            psi.inplace_accumulate(phi, 0.25, scope_config=scope_config)
            expected = expected + 0.25 * to_vector(phi)
            np.testing.assert_allclose(to_vector(psi), expected, rtol=1e-8, atol=1e-8)

    def test_unchanged_scope_config_is_not_reattached(self, ctx, monkeypatch):
        psi, phi = make_mps(ctx, (2, 2, 2), (2, 2)), make_mps(ctx, (2, 2, 2), (2, 2))
        calls = []
        configure = cudm.state_accumulation_configure
        monkeypatch.setattr(cudm, "state_accumulation_configure", lambda *args: calls.append(args) or configure(*args))
        psi.inplace_accumulate(phi, 0.0)
        assert len(calls) == 0  # the object starts with the default configuration
        scope_config = {"max_sweeps": 30}
        psi.inplace_accumulate(phi, 0.0, scope_config=scope_config)
        psi.inplace_accumulate(phi, 0.0, scope_config=ALSConfig(**scope_config))
        assert len(calls) == 1
        psi.inplace_accumulate(phi, 0.0)
        assert len(calls) == 2  # reset to the defaults

    @pytest.mark.parametrize("scope_config", [{"num_sites": 2}, {"tolerance": -1.0}, {"max_sweeps": 0}])
    def test_invalid_scope_config_raises_and_a_valid_call_follows(self, ctx, scope_config):
        psi, phi = make_mps(ctx, (2, 2, 2), (2, 2)), make_mps(ctx, (2, 2, 2), (2, 2))
        for _ in range(2):  # rejected by Configure, or attached by Configure and rejected by every Prepare
            with pytest.raises(cudm.cuDensityMatError):
                psi.inplace_accumulate(phi, 1.0, scope_config=scope_config)
        expected = to_vector(psi) + to_vector(phi)
        psi.inplace_accumulate(phi, 1.0)
        np.testing.assert_allclose(to_vector(psi), expected, rtol=1e-8, atol=1e-8)


class TestPrepareOnly:
    def test_no_change_and_real_call_follows(self, ctx):
        psi, phi = make_mps(ctx, (2, 2, 2), (2, 2)), make_mps(ctx, (2, 2, 2), (2, 2))
        before = to_vector(psi)
        assert psi.norm(prepare_only=True) is None
        assert psi.inner_product(phi, prepare_only=True) is None
        assert psi.inplace_scale(2.0, prepare_only=True) is None
        assert psi.inplace_accumulate(phi, 2.0, prepare_only=True) is None
        np.testing.assert_array_equal(to_vector(psi), before)
        np.testing.assert_allclose(psi.norm().get(), [np.vdot(before, before).real], rtol=1e-10)

    def test_prepare_only_sizes_the_workspace(self, ctx):
        psi = make_mps(ctx, (2, 2, 2, 2), (2, 4, 2))
        psi.norm(prepare_only=True)
        assert ctx._required_size_upper_bound > 0


class TestComputeTypes:
    @pytest.mark.parametrize(
        "compute_type,tolerance",
        [("complex128", 1e-12), (cudm.ComputeType.COMPUTE_64F, 1e-12), (cudm.ComputeType.COMPUTE_32F, 1e-5)],
    )
    def test_reductions(self, ctx, compute_type, tolerance):
        left, right = make_mps(ctx, (2, 2, 2, 2), (2, 4, 2)), make_mps(ctx, (2, 2, 2, 2), (2, 4, 2))
        vector = to_vector(left)
        np.testing.assert_allclose(
            left.norm(compute_type=compute_type).get(), [np.vdot(vector, vector).real], rtol=tolerance
        )
        np.testing.assert_allclose(
            left.inner_product(right, compute_type=compute_type).get(),
            [np.vdot(vector, to_vector(right))],
            rtol=tolerance,
        )

    def test_accumulation(self, ctx):
        psi, phi = make_mps(ctx, (2, 2, 2), (2, 2)), make_mps(ctx, (2, 2, 2), (2, 2))
        expected = to_vector(psi) + to_vector(phi)
        psi.inplace_accumulate(phi, 1.0, compute_type=cudm.ComputeType.COMPUTE_64F)
        np.testing.assert_allclose(to_vector(psi), expected, rtol=1e-8, atol=1e-8)


class TestErrors:
    def test_complex_factor_into_real_state_raises(self, ctx):
        psi = make_mps(ctx, (2, 2, 2), (2, 2), dtype="float64")
        with pytest.raises(TypeError):
            psi.inplace_scale(1.0 + 1.0j)

    def test_self_accumulation_raises(self, ctx):
        psi = make_mps(ctx, (2, 2, 2), (2, 2))
        with pytest.raises(ValueError, match="cannot be passed as `other`"):
            psi.inplace_accumulate(psi)

    def test_accumulation_requires_equal_maximum_bond_dimensions(self, ctx):
        psi, phi = make_mps(ctx, (2, 2, 2), (2, 2)), make_mps(ctx, (2, 2, 2), (2, 1))
        with pytest.raises(ValueError, match="maximum bond dimensions differ"):
            psi.inplace_accumulate(phi)

    def test_mps_with_dense_raises(self, ctx):
        psi = make_mps(ctx, (2, 2, 2), (2, 2))
        dense = DensePureState(ctx, (2, 2, 2), 1, "complex128")
        dense.allocate_storage()
        with pytest.raises(ValueError):
            psi.inner_product(dense)
        with pytest.raises(ValueError):
            dense.inplace_accumulate(psi)

    def test_insufficient_workspace(self):
        ctx = WorkStream(memory_limit=1)
        psi = make_mps(ctx, (2, 2, 2, 2), (2, 4, 2))
        with pytest.raises(cudm.cuDensityMatError):
            psi.norm()
