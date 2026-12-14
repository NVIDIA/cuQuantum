# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""The ``State`` methods computing through the prepared state-operation objects, for dense states."""

import gc
from itertools import product

import cupy as cp
import numpy as np
import pytest

import cuquantum
from cuquantum.bindings import cudensitymat as cudm
from cuquantum.densitymat import (
    ALSConfig,
    DenseMixedState,
    DensePureState,
    Operator,
    WorkStream,
    tensor_product,
)


DTYPES = ["float32", "float64", "complex64", "complex128"]
HILBERT_SPACE_DIMS = (2, 3)


@pytest.fixture
def ctx():
    np.random.seed(7)
    cp.random.seed(7)
    return WorkStream()


def make_state(ctx, mixed=False, batch_size=1, dtype="complex128", attach=True):
    state_class = DenseMixedState if mixed else DensePureState
    state = state_class(ctx, HILBERT_SPACE_DIMS, batch_size, dtype)
    if attach:
        shape, _ = state.local_info
        with cp.cuda.Device(ctx.device_id):
            data = cp.asarray(np.random.rand(*shape) - 0.5, dtype=dtype, order="F")
            if dtype.startswith("complex"):
                data += 1j * cp.asarray(np.random.rand(*shape) - 0.5, order="F")
        state.attach_storage(data)
    return state


def one_shot(function, ctx, *ptrs, dtype, batch_size):
    """Result of a workspace-free low-level function writing one value per instance of the batch."""
    out = cp.empty(batch_size, dtype=dtype)
    function(ctx._handle._validated_ptr, *ptrs, out.data.ptr, ctx._stream_holder.ptr)
    ctx._stream_holder.obj.synchronize()
    return out


def real_dtype(dtype):
    return np.finfo(dtype).dtype.name if dtype.startswith("complex") else dtype


CASES = list(product([False, True], [1, 2], DTYPES))
CASE_IDS = [f"{'mixed' if m else 'pure'}-b{b}-{d}" for m, b, d in CASES]


@pytest.mark.parametrize("mixed,batch_size,dtype", CASES, ids=CASE_IDS)
class TestParityWithOneShotFunctions:
    """Dense results equal those of the workspace-free functions bit for bit."""

    def test_norm(self, ctx, mixed, batch_size, dtype):
        state = make_state(ctx, mixed, batch_size, dtype)
        expected = one_shot(cudm.state_compute_norm, ctx, state._ptr, dtype=real_dtype(dtype), batch_size=batch_size)
        result = state.norm()
        assert result.dtype == real_dtype(dtype) and result.shape == (batch_size,)
        cp.testing.assert_array_equal(result, expected)

    def test_trace(self, ctx, mixed, batch_size, dtype):
        state = make_state(ctx, mixed, batch_size, dtype)
        expected = one_shot(cudm.state_compute_trace, ctx, state._ptr, dtype=dtype, batch_size=batch_size)
        cp.testing.assert_array_equal(state.trace(), expected)

    def test_inner_product(self, ctx, mixed, batch_size, dtype):
        left, right = make_state(ctx, mixed, batch_size, dtype), make_state(ctx, mixed, batch_size, dtype)
        expected = one_shot(
            cudm.state_compute_inner_product, ctx, left._ptr, right._ptr, dtype=dtype, batch_size=batch_size
        )
        cp.testing.assert_array_equal(left.inner_product(right), expected)

    def test_inner_product_with_itself(self, ctx, mixed, batch_size, dtype):
        state = make_state(ctx, mixed, batch_size, dtype)
        expected = one_shot(
            cudm.state_compute_inner_product, ctx, state._ptr, state._ptr, dtype=dtype, batch_size=batch_size
        )
        cp.testing.assert_array_equal(state.inner_product(state), expected)

    @pytest.mark.parametrize("factors_kind", ["number", "zero", "cupy"])
    def test_inplace_scale(self, ctx, mixed, batch_size, dtype, factors_kind):
        state = make_state(ctx, mixed, batch_size, dtype)
        reference = state.clone(state.storage.copy(order="F"))
        factors = {"number": 0.75, "zero": 0.0, "cupy": cp.arange(1, batch_size + 1, dtype=dtype) / 2}[factors_kind]
        device_factors = cp.asarray(np.broadcast_to(cp.asnumpy(cp.asarray(factors)), (batch_size,)), dtype=dtype)
        cudm.state_compute_scaling(
            ctx._handle._validated_ptr, reference._ptr, device_factors.data.ptr, ctx._stream_holder.ptr
        )
        state.inplace_scale(factors)
        ctx._stream_holder.obj.synchronize()
        cp.testing.assert_array_equal(state.storage, reference.storage)

    def test_inplace_accumulate(self, ctx, mixed, batch_size, dtype):
        state, other = make_state(ctx, mixed, batch_size, dtype), make_state(ctx, mixed, batch_size, dtype)
        reference = state.clone(state.storage.copy(order="F"))
        factors = cp.full(batch_size, 0.5, dtype=dtype)
        cudm.state_compute_accumulation(
            ctx._handle._validated_ptr, other._ptr, reference._ptr, factors.data.ptr, ctx._stream_holder.ptr
        )
        state.inplace_accumulate(other, 0.5)
        ctx._stream_holder.obj.synchronize()
        cp.testing.assert_array_equal(state.storage, reference.storage)


class TestArguments:
    def test_accumulation_scope_config_forms_on_dense_states(self, ctx):
        """The ALS configuration is validated and ignored for dense states."""
        state, other = make_state(ctx), make_state(ctx)
        for scope_config in (None, {}, {"max_sweeps": 3, "svd_config": {"max_extent": 4}}, ALSConfig(max_sweeps=3)):
            expected = state.storage + 0.5 * other.storage
            state.inplace_accumulate(other, 0.5, scope_config=scope_config)
            cp.testing.assert_allclose(state.storage, expected, rtol=1e-14, atol=1e-14)

    @pytest.mark.parametrize("scope_config", [3, "max_sweeps=3", {"max_sweep": 3}, {"svd_config": 4}])
    def test_invalid_scope_config_raises_before_any_change(self, ctx, scope_config):
        state, other = make_state(ctx), make_state(ctx)
        before = state.storage.copy()
        with pytest.raises(TypeError):
            state.inplace_accumulate(other, 1.0, scope_config=scope_config)
        cp.testing.assert_array_equal(state.storage, before)

    @pytest.mark.parametrize(
        "compute_type,expected",
        [
            (None, cudm.ComputeType.COMPUTE_64F),  # default of the data type (complex128)
            (cuquantum.ComputeType.COMPUTE_DEFAULT, cudm.ComputeType.COMPUTE_64F),
            ("complex64", cudm.ComputeType.COMPUTE_32F),
            (cudm.ComputeType.COMPUTE_TF32, cudm.ComputeType.COMPUTE_TF32),
            (cudm.ComputeType.COMPUTE_64F_FIXEDPOINT_EMULATED, cudm.ComputeType.COMPUTE_64F_FIXEDPOINT_EMULATED),
        ],
    )
    def test_compute_type_forwarded_to_prepare(self, monkeypatch, compute_type, expected):
        from cuquantum.densitymat._internal import state_operations

        received = []
        create, destroy, prepare, compute, num_states = state_operations._OPERATIONS["norm"]

        def recording_prepare(handle, ptr, state_ptr, compute_type, *args):
            received.append(compute_type)
            return prepare(handle, ptr, state_ptr, compute_type, *args)

        monkeypatch.setitem(
            state_operations._OPERATIONS, "norm", (create, destroy, recording_prepare, compute, num_states)
        )
        ctx = WorkStream()
        make_state(ctx).norm(compute_type=compute_type)
        assert received == [expected]

    def test_work_stream_compute_type_has_no_effect(self, monkeypatch):
        from cuquantum.densitymat._internal import state_operations

        received = []
        create, destroy, prepare, compute, num_states = state_operations._OPERATIONS["norm"]

        def recording_prepare(handle, ptr, state_ptr, compute_type, *args):
            received.append(compute_type)
            return prepare(handle, ptr, state_ptr, compute_type, *args)

        monkeypatch.setitem(
            state_operations._OPERATIONS, "norm", (create, destroy, recording_prepare, compute, num_states)
        )
        with pytest.warns(DeprecationWarning):
            ctx = WorkStream(compute_type=cudm.ComputeType.COMPUTE_TF32)
        make_state(ctx).norm()
        assert received == [cudm.ComputeType.COMPUTE_64F]

    @pytest.mark.parametrize("compute_type", list(cudm.ComputeType))
    def test_every_compute_type_gives_the_same_dense_result(self, ctx, compute_type):
        state, other = make_state(ctx), make_state(ctx)
        cp.testing.assert_array_equal(state.norm(compute_type=compute_type), state.norm())
        cp.testing.assert_array_equal(state.trace(compute_type=compute_type), state.trace())
        cp.testing.assert_array_equal(
            state.inner_product(other, compute_type=compute_type), state.inner_product(other)
        )

    def test_invalid_compute_type_raises_before_any_change(self, ctx):
        state = make_state(ctx)
        before = state.storage.copy()
        with pytest.raises((TypeError, ValueError)):
            state.inplace_scale(2.0, compute_type="not-a-compute-type")
        cp.testing.assert_array_equal(state.storage, before)

    def test_options_are_keyword_only(self, ctx):
        state, other = make_state(ctx), make_state(ctx)
        before = state.storage.copy()
        with pytest.raises(TypeError):
            state.norm("complex128")
        with pytest.raises(TypeError):
            state.trace(None, True)
        with pytest.raises(TypeError):
            state.inner_product(other, "complex128")
        with pytest.raises(TypeError):
            state.inplace_scale(2.0, None, True)
        with pytest.raises(TypeError):
            state.inplace_accumulate(other, 1.0, None, {"max_sweeps": 3}, True)
        cp.testing.assert_array_equal(state.storage, before)
        # The keyword forms of the same calls
        cp.testing.assert_array_equal(state.norm(compute_type="complex128"), state.norm())
        cp.testing.assert_array_equal(
            state.inner_product(other, compute_type="complex128"), state.inner_product(other)
        )
        assert state.trace(prepare_only=True) is None
        state.inplace_scale(2.0, prepare_only=True)
        state.inplace_accumulate(other, 1.0, scope_config={"max_sweeps": 3}, prepare_only=True)
        cp.testing.assert_array_equal(state.storage, before)

    def test_other_from_another_work_stream_raises(self, ctx):
        with pytest.raises(ValueError):
            make_state(ctx).inner_product(make_state(WorkStream()))

    def test_strided_cupy_factors(self, ctx):
        state = make_state(ctx, batch_size=2)
        expected = state.storage * cp.asarray([2.0, 5.0])
        state.inplace_scale(cp.asarray([2.0, 9.0, 5.0, 9.0], dtype="complex128")[::2])
        cp.testing.assert_allclose(state.storage, expected, rtol=1e-14)


class TestPrepareOnly:
    def test_returns_none_and_leaves_states_unchanged(self, ctx):
        state, other = make_state(ctx), make_state(ctx)
        before, other_before = state.storage.copy(), other.storage.copy()
        assert state.norm(prepare_only=True) is None
        assert state.trace(prepare_only=True) is None
        assert state.inner_product(other, prepare_only=True) is None
        assert state.inplace_scale(3.0, prepare_only=True) is None
        assert state.inplace_accumulate(other, 3.0, prepare_only=True) is None
        ctx._stream_holder.obj.synchronize()
        cp.testing.assert_array_equal(state.storage, before)
        cp.testing.assert_array_equal(other.storage, other_before)

    def test_real_call_follows(self, ctx):
        state = make_state(ctx)
        expected = state.norm()
        state.norm(prepare_only=True)
        cp.testing.assert_array_equal(state.norm(), expected)

    def test_validates_arguments(self, ctx):
        state = make_state(ctx)
        with pytest.raises(ValueError):
            state.inplace_scale([1.0, 2.0], prepare_only=True)
        with pytest.raises(ValueError):
            state.inner_product(make_state(ctx, mixed=True), prepare_only=True)

    def test_state_without_storage_raises(self, ctx):
        state = make_state(ctx, attach=False)
        with pytest.raises(cudm.cuDensityMatError):
            state.norm(prepare_only=True)
        with pytest.raises(cudm.cuDensityMatError):
            state.norm()


class TestStreamsAndWorkspace:
    def test_non_blocking_stream(self):
        stream = cp.cuda.Stream(non_blocking=True)
        ctx = WorkStream(stream=stream)
        # A non-blocking stream does not synchronize with the default stream of CuPy, so everything that touches the
        # state or its results runs on this stream, where the stream order sequences it with the library calls.
        with stream:
            state = make_state(ctx, batch_size=2)
            norm = state.norm()
            state.inplace_scale([2.0, 3.0])
            cp.testing.assert_allclose(state.norm(), norm * cp.asarray([4.0, 9.0]), rtol=1e-12)

    def test_release_workspace_between_calls(self, ctx):
        state, other = make_state(ctx), make_state(ctx)
        expected = state.inner_product(other)
        ctx.release_workspace()
        cp.testing.assert_array_equal(state.inner_product(other), expected)


class TestLifecycle:
    def test_object_is_reused_across_calls(self, ctx):
        state = make_state(ctx)
        state.norm()
        operation = state._state_ops["norm"]
        state.norm()
        state.norm(prepare_only=True)
        assert state._state_ops["norm"] is operation and operation._valid_state

    def test_objects_are_per_state_and_kind(self, ctx):
        first, second = make_state(ctx), make_state(ctx)
        first.norm(), second.norm(), first.trace()
        assert first._state_ops["norm"] is not second._state_ops["norm"]
        assert set(first._state_ops) == {"norm", "trace"}

    def test_freeing_other_destroys_the_object(self, ctx):
        state, other = make_state(ctx), make_state(ctx)
        state.inner_product(other)
        operation = state._state_ops["inner_product"]
        finalizer_key = operation._finalizer
        del other
        gc.collect()
        assert not operation._valid_state
        replacement_other = make_state(ctx)
        expected = one_shot(
            cudm.state_compute_inner_product, ctx, state._ptr, replacement_other._ptr, dtype=state.dtype, batch_size=1
        )
        cp.testing.assert_array_equal(state.inner_product(replacement_other), expected)
        replacement = state._state_ops["inner_product"]
        assert replacement is not operation and replacement._valid_state
        assert finalizer_key not in state._upstream_finalizers
        assert finalizer_key not in ctx._upstream_finalizers

    def test_switching_other(self, ctx):
        state, first, second = make_state(ctx), make_state(ctx), make_state(ctx)
        for other in (first, second, first):
            expected = one_shot(
                cudm.state_compute_inner_product, ctx, state._ptr, other._ptr, dtype=state.dtype, batch_size=1
            )
            cp.testing.assert_array_equal(state.inner_product(other), expected)
        # Only the quantum states of the last preparation keep the object alive.
        key = state._state_ops["inner_product"]._finalizer
        assert key in first._upstream_finalizers and key not in second._upstream_finalizers

    def test_freeing_other_after_accumulation(self, ctx):
        state, other = make_state(ctx), make_state(ctx)
        state.inplace_accumulate(other, 1.0)
        operation = state._state_ops["accumulation"]
        del other
        gc.collect()
        assert not operation._valid_state
        replacement_other = make_state(ctx)
        expected = state.storage + replacement_other.storage
        state.inplace_accumulate(replacement_other, 1.0)
        cp.testing.assert_allclose(state.storage, expected, rtol=1e-14, atol=1e-14)

    def test_clean_interpreter_exit_with_live_objects(self):
        import subprocess
        import sys

        script = (
            "import cupy as cp\n"
            "from cuquantum.densitymat import WorkStream, DensePureState\n"
            "ctx = WorkStream()\n"
            "psi = DensePureState(ctx, (2, 3), 2, 'complex128'); psi.allocate_storage()\n"
            "phi = DensePureState(ctx, (2, 3), 2, 'complex128'); phi.allocate_storage()\n"
            "psi.norm(); psi.inner_product(phi); phi.inplace_accumulate(psi, 1.0); psi.inplace_scale(2.0)\n"
            "print('done')\n"
        )
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=300)
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "done"

    def test_freeing_the_owner_destroys_its_objects_first(self, ctx):
        state, other = make_state(ctx), make_state(ctx)
        state.inplace_accumulate(other, 1.0)
        operation = state._state_ops["accumulation"]
        del state
        gc.collect()
        assert not operation._valid_state
        assert other.norm().shape == (1,)

    def test_interleaving_with_operator_computations(self, ctx):
        state = make_state(ctx)
        state_out = make_state(ctx)
        term = tensor_product((np.eye(2, dtype="complex128"), (0,)), dtype="complex128")
        operator = Operator(HILBERT_SPACE_DIMS, [term])
        operator.prepare_expectation(ctx, state)
        expectation = operator.compute_expectation(0.0, None, state)
        norm = state.norm()
        operator.prepare_action(ctx, state, state_out)
        trace = state.trace()
        operator.compute_action(0.0, None, state, state_out)
        cp.testing.assert_array_equal(operator.compute_expectation(0.0, None, state), expectation)
        cp.testing.assert_array_equal(state.norm(), norm)
        cp.testing.assert_array_equal(state.trace(), trace)
