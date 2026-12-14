# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import cupy as cp
import numpy as np
import pytest
from typing import Sequence
from numbers import Number
import math

from cuquantum.densitymat import DenseMixedState, DensePureState, WorkStream

from .distributed_utils import (
    mpi_comm as comm,
    CURRENT_DEVICE_ID,
    skip_if_provider_unavailable,
    set_communicator_for_provider,
)

# mark all tests in this file as mpi tests
pytestmark = pytest.mark.mpi

# TODO: Add tests for non-blocking execution, non-0 stream arg

# TEST_CORRECTNESS_EXPECTATION = True
TEST_FUNCTIONALITY_EXPECTATION_PURE = True
dtypes = {"float32", "float64", "complex64", "complex128"}
ATOLERANCES = dict(zip(dtypes, [np.finfo(np.dtype(_dtype)).eps * 1e2 for _dtype in dtypes]))

class DeviceArray:
    """Host description of a CuPy array, created on the GPU of the rank when the test runs.

    The parametrization is evaluated at collection time, when no device is bound to the process, so it must not
    create CuPy arrays itself: they would live on the default device (GPU 0) in every rank.
    """

    def __init__(self, values, dtype=None):
        self.values = np.asarray(values, dtype=dtype)

    def to_device(self, device_id):
        with cp.cuda.Device(device_id):
            return cp.asarray(self.values)

    def __repr__(self):
        return f"DeviceArray({self.values.tolist()}, {self.values.dtype})"


def materialize_factors(factors, device_id):
    """Create the CuPy array that a ``DeviceArray`` parameter describes on the given device; pass others through."""
    return factors.to_device(device_id) if isinstance(factors, DeviceArray) else factors


def skip_if_insufficient_volume(hilbert_space, batch_size, purity):
    """
    Skip test if state is too small to be distributed across all MPI processes.
    """
    num_processes = comm.Get_size()

    effective_volume = 1
    for dim in hilbert_space:
        effective_volume *= 2 ** math.floor(math.log2(dim))
    
    if purity == "MIXED":
        effective_volume **= 2
        
    effective_volume *= 2 ** math.floor(math.log2(batch_size))
    
    if effective_volume < num_processes:
        pytest.skip(
            f"State is too small to be distributed across {num_processes} processes."
        )

def get_state(ctx, hilbert_space_dims, batch_size, package, dtype, mixed, init="random", mpi_comm=None):
    assert package == cp
    assert init == "random"
    cp.random.seed(1234)
    global_state_shape = (hilbert_space_dims * (2 if mixed else 1)) + (batch_size,)

    # Use provided comm or fall back to global comm for MPI operations
    if mpi_comm is None:
        mpi_comm = comm
    global_state = np.zeros(global_state_shape, dtype=dtype)
    if mpi_comm.Get_rank() == 0:
        global_state += np.random.normal(0, 1, size=global_state_shape)
        if dtype in ("complex64", "complex128"):
            global_state += 1j * np.random.normal(0, 1, size=global_state_shape)
        norms = np.linalg.norm(global_state.reshape(-1, batch_size), axis=0)
        global_state /= np.linalg.norm(global_state.reshape(-1, batch_size), axis=0)
    mpi_comm.Bcast(global_state, root=0)
    with cp.cuda.Device(ctx.device_id):
        State = DensePureState if not mixed else DenseMixedState
        state = State(ctx, hilbert_space_dims, batch_size, dtype)
        size = state.storage_size
        state.attach_storage(cp.empty(size, dtype=dtype))
        state.view()[:] = cp.nan

        # print(state.local_info, hilbert_space_dims, batch_size)
        local_shape, offsets = state.local_info
        local_state = global_state.copy()
        for ind in range(len(local_shape)):
            local_state = np.take(
                local_state, np.arange(offsets[ind], offsets[ind] + local_shape[ind]), axis=ind
            )
        gpu_local_state = cp.asarray(local_state, order="F")
        state.view()[:] = gpu_local_state
    return state, global_state


class TestStateAPI:

    @pytest.mark.parametrize("hilbert_space", [(10,), (4, 6), (2, 3), (4,), (7,), (3, 3, 3)])
    @pytest.mark.parametrize("package", [cp])
    @pytest.mark.parametrize(
        "dtype,batch_size,factors",
        [
            ("float32", 1, 2.0),
            ("float64", 1, 2.0),
            ("complex64", 1, 2.0),
            ("complex128", 1, 2.0),
            ("complex128", 1, 2.0 + 0.5j),
            pytest.param(
                "float64",
                2,
                2.0,
            ),
            pytest.param(
                "float64",
                2,
                (2.0, 3.0),
            ),
            pytest.param(
                "float64",
                2,
                np.array([2.0, 3.0]),
            ),
            pytest.param(
                "float64",
                2,
                DeviceArray([2.0, 3.0]),
            ),
            pytest.param(
                "complex128",
                2,
                DeviceArray([2.0, 3.0], dtype="complex128"),
            ),
            pytest.param("float32", 2, DeviceArray([np.sqrt(2.0), np.sqrt(3.0)])),
            pytest.param("float64", 2, (2.0, 3.0, 4.0), marks=pytest.mark.xfail(raises=ValueError)),
            pytest.param(
                "float64",
                2,
                np.array([[1.0, 2.0], [3.0, 4.0]]),
                marks=pytest.mark.xfail(raises=ValueError),
            ),
            pytest.param("float64", 2, {1.0, 2.0}, marks=pytest.mark.xfail(raises=TypeError)),
            pytest.param("float64", 2, (1, 2 + 3j), marks=pytest.mark.xfail(raises=TypeError)),
            pytest.param(
                "float64",
                2,
                DeviceArray([1 + 2j, 3 + 4j]),
                marks=pytest.mark.xfail(raises=TypeError),
            ),
        ],
    )
    @pytest.mark.parametrize("purity", ["PURE", "MIXED"])
    @pytest.mark.parametrize("provider", ["MPI", "NCCL"])
    def test_state_inplace_scale(self, hilbert_space, package, dtype, batch_size, factors, purity, provider):
        skip_if_provider_unavailable(provider)
        skip_if_insufficient_volume(hilbert_space, batch_size, purity)
        
        try:
            device_id = CURRENT_DEVICE_ID
            factors = materialize_factors(factors, device_id)
            with cp.cuda.Device(device_id):
                ctx = WorkStream(device_id=device_id)
                set_communicator_for_provider(ctx, provider)
                psi, _ = get_state(
                    ctx,
                    hilbert_space,
                    batch_size,
                    package,
                    dtype,
                    init="random",
                    mixed=(purity == "MIXED"),
                    mpi_comm=comm,
                )
                shape, offsets = psi.local_info
                psi_arr = psi.view().get()
                assert not np.any(np.isnan(psi_arr))
                psi.inplace_scale(factors)
                scaled_psi_arr = psi.view().get()

                assert not np.any(np.isnan(scaled_psi_arr))

                if isinstance(factors, Sequence):
                    factors_np = np.array(factors, dtype=psi.dtype)
                elif isinstance(factors, cp.ndarray):
                    factors_np = factors.get()
                elif isinstance(factors, Number):  # single number or numpy array
                    factors_np = np.ones(batch_size) * factors
                else:
                    factors_np = factors
                ref = np.einsum(
                    "...i,i->...i",
                    psi_arr,
                    factors_np[np.array(range(offsets[-1], offsets[-1] + shape[-1]))],
                )
                np.testing.assert_allclose(scaled_psi_arr, ref, rtol=1e-4, atol=ATOLERANCES[dtype])
        finally:
            psi = None
            ctx = None



    @pytest.mark.parametrize("hilbert_space", [(10,), (4, 6), (3, 7)])
    @pytest.mark.parametrize("package", [cp])
    @pytest.mark.parametrize(
        "dtype,batch_size,factors",
        [
            # ("float32", 1, 2.0),
            ("float64", 1, 2.0),
            ("complex64", 1, 2.0 + 3.0j),
            ("complex128", 1, 2.0 + 3.0j),
            (
                "float64",
                2,
                2.0,
            ),
            (
                "float64",
                2,
                (2.0, 3.0),
            ),
            (
                "float64",
                2,
                np.array([2.0, 3.0]),
            ),
            (
                "float64",
                2,
                DeviceArray([2.0, 3.0]),
            ),
            (
                "float32",
                2,
                DeviceArray([np.sqrt(2.0), np.sqrt(3.0)]),
            ),
            pytest.param("float64", 2, (2.0, 3.0, 4.0), marks=pytest.mark.xfail(raises=ValueError)),
            pytest.param(
                "float64",
                2,
                np.array([[1.0, 2.0], [3.0, 4.0]]),
                marks=pytest.mark.xfail(raises=ValueError),
            ),
            pytest.param("float64", 2, {1.0, 2.0}, marks=pytest.mark.xfail(raises=TypeError)),
            pytest.param("float64", 2, (1, 2 + 3j), marks=pytest.mark.xfail(raises=TypeError)),
            # ("float32", 2, np.array([1.0, 2.0])),
            pytest.param(
                "float64",
                2,
                DeviceArray([1 + 2j, 3 + 4j]),
                marks=pytest.mark.xfail(raises=TypeError),
            ),
        ],
    )
    @pytest.mark.parametrize("purity", ["PURE", "MIXED"])
    @pytest.mark.parametrize("provider", ["MPI", "NCCL"])
    def test_state_inplace_accumulate(
        self, hilbert_space, package, dtype, batch_size, factors, purity, provider
    ):
        skip_if_provider_unavailable(provider)
        skip_if_insufficient_volume(hilbert_space, batch_size, purity)
        
        try:
            device_id = CURRENT_DEVICE_ID
            factors = materialize_factors(factors, device_id)
            with cp.cuda.Device(device_id):
                ctx = WorkStream(device_id=device_id)
                set_communicator_for_provider(ctx, provider)
                psi1, _ = get_state(
                    ctx,
                    hilbert_space,
                    batch_size,
                    package,
                    dtype,
                    init="random",
                    mixed=(purity == "MIXED"),
                    mpi_comm=comm,
                )
                shape, offsets = psi1.local_info
                psi2, _ = get_state(
                    ctx,
                    hilbert_space,
                    batch_size,
                    package,
                    dtype,
                    init="random",
                    mixed=(purity == "MIXED"),
                    mpi_comm=comm,
                )
                psi1_arr = psi1.view().get()
                psi2_arr = psi2.view().get()
                assert not np.any(np.isnan(psi1_arr))
                assert not np.any(np.isnan(psi2_arr))
                psi1.inplace_accumulate(psi2, factors)
                accumulated_psi_arr = psi1.view().get()

                if isinstance(factors, Sequence):
                    factors_np = np.array(factors, dtype=psi1.dtype)
                elif isinstance(factors, cp.ndarray):
                    factors_np = factors.get()
                elif isinstance(factors, Number):  # single number or numpy array
                    factors_np = np.ones(batch_size) * factors
                else:
                    factors_np = factors
                ref = (
                    np.einsum(
                        "...i,i->...i",
                        psi2_arr,
                        factors_np[np.array(range(offsets[-1], offsets[-1] + shape[-1]))],
                    )
                    + psi1_arr
                )
                # np.testing.assert_allclose(np.unique(accumulated_psi_arr), np.unique(ref), rtol=1e-5, atol=1e-8)
                # print(accumulated_psi_arr / ref)
                np.testing.assert_allclose(accumulated_psi_arr, ref, rtol=1e-4, atol=ATOLERANCES[dtype])
        finally:
            psi1 = None
            psi2 = None
            ctx = None


    @pytest.mark.parametrize("hilbert_space", ((10,), (10, 2, 4), (3, 3, 3)))
    @pytest.mark.parametrize("package", (cp,))
    @pytest.mark.parametrize("dtype", ("float32", "float64", "complex64", "complex128"))
    @pytest.mark.parametrize("batch_size", [1, 2])
    @pytest.mark.parametrize("purity", ["PURE", "MIXED"])
    @pytest.mark.parametrize("provider", ["MPI", "NCCL"])
    def test_state_inner_product(self, hilbert_space, package, dtype, batch_size, purity, provider):
        skip_if_provider_unavailable(provider)
        skip_if_insufficient_volume(hilbert_space, batch_size, purity)
        
        try:
            device_id = CURRENT_DEVICE_ID
            with cp.cuda.Device(device_id):
                ctx = WorkStream(device_id=device_id)
                set_communicator_for_provider(ctx, provider)
                psi1, _ = get_state(
                    ctx,
                    hilbert_space,
                    batch_size,
                    package,
                    dtype,
                    init="random",
                    mixed=(purity == "MIXED"),
                    mpi_comm=comm,
                )
                psi2, _ = get_state(
                    ctx,
                    hilbert_space,
                    batch_size,
                    package,
                    dtype,
                    init="random",
                    mixed=(purity == "MIXED"),
                    mpi_comm=comm,
                )
                psi1_arr = psi1.view().get()
                psi2_arr = psi2.view().get()
                slice_shape, offsets = psi1.local_info

                inner_prod = psi1.inner_product(psi2)
                inner_prod_arr = inner_prod.get()

                psi1_arr = psi1_arr.reshape((-1, psi1_arr.shape[-1]), order="F")
                psi2_arr = psi2_arr.reshape((-1, psi2_arr.shape[-1]), order="F")
                ref = np.zeros((batch_size,), dtype=inner_prod.dtype)
                reduced_ref = np.zeros((batch_size,), dtype=inner_prod.dtype)
                local_batch_size = psi1.view().shape[-1]
                for i in range(local_batch_size):
                    ref[offsets[-1] + i] = np.vdot(psi1_arr[:, i], psi2_arr[:, i])
                # Use test comm for MPI operations
                comm.Allreduce(ref, reduced_ref)
                np.testing.assert_allclose(inner_prod_arr, reduced_ref, rtol=1e-4, atol=ATOLERANCES[dtype])
        finally:
            psi1 = None
            psi2 = None
            ctx = None

    @pytest.mark.parametrize(
        "hilbert_space",
        (
            #(10,),
            (10, 2, 4),
            (3, 3, 3),
        ),
    )
    @pytest.mark.parametrize("package", (cp,))
    @pytest.mark.parametrize("dtype", ("float32", "float64", "complex64", "complex128"))
    @pytest.mark.parametrize("batch_size", [1, 2])
    @pytest.mark.parametrize("purity", ("PURE", "MIXED"))
    @pytest.mark.parametrize("provider", ["MPI", "NCCL"])
    def test_state_norm(self, hilbert_space, package, dtype, batch_size, purity, provider):
        skip_if_provider_unavailable(provider)
        skip_if_insufficient_volume(hilbert_space, batch_size, purity)
        
        try:
            device_id = CURRENT_DEVICE_ID
            with cp.cuda.Device(device_id):
                ctx = WorkStream(device_id=device_id)
                set_communicator_for_provider(ctx, provider)
                psi, global_state = get_state(
                    ctx,
                    hilbert_space,
                    batch_size,
                    package,
                    dtype,
                    mixed=(purity == "MIXED"),
                    init="random",
                    mpi_comm=comm,
                )
                psi_arr = psi.view().get()
                norm = psi.norm().get()
                shape, offsets = psi.local_info
                # psi_arr = psi_arr.reshape((-1, psi_arr.shape[-1]), order="F")
                ref = np.zeros((batch_size,), dtype=psi.storage.real.dtype)
                reduced_ref = np.zeros((batch_size,), dtype=norm.dtype)
                local_batch_size = psi.view().shape[-1]
                for i in range(local_batch_size):
                    ref[offsets[-1] + i] = np.vdot(psi_arr[..., i], psi_arr[..., i]).real
                global_ref = np.zeros((batch_size,), dtype=norm.dtype)
                for i in range(batch_size):
                    global_ref[i] = np.vdot(global_state[..., i], global_state[..., i]).real
                global_state = None
                # Use test comm for MPI operations
                comm.Allreduce(ref, reduced_ref)
                
                np.testing.assert_allclose(norm, global_ref, rtol=1e-4, atol=ATOLERANCES[dtype])
        finally:
            psi = None
            ctx = None

    @pytest.mark.parametrize(
        "hilbert_space",
        (   #(10,), #mark as expected fail in anticipation of rotation
            (10, 2, 4),
            (3, 3, 3),
            (4, 2),
        ),
    )
    @pytest.mark.parametrize("package", (cp,))
    @pytest.mark.parametrize("dtype", ("float32","float64", "complex64", "complex128"))
    @pytest.mark.parametrize("batch_size", [1, 2, 3])
    @pytest.mark.parametrize("purity", ("PURE","MIXED"))
    @pytest.mark.parametrize("provider", ["MPI", "NCCL"])
    def test_state_trace(self, hilbert_space, package, dtype, batch_size, purity, provider):
        skip_if_provider_unavailable(provider)
        skip_if_insufficient_volume(hilbert_space, batch_size, purity)
        
        try:
            device_id = CURRENT_DEVICE_ID
            with cp.cuda.Device(device_id):
                ctx = WorkStream(device_id=device_id)
                set_communicator_for_provider(ctx, provider)
                psi, global_state = get_state(
                    ctx,
                    hilbert_space,
                    batch_size,
                    package,
                    dtype,
                    mixed=(purity == "MIXED"),
                    init="random",
                    mpi_comm=comm,
                )
                psi_arr = psi.view().get()
                gpu_trace = psi.trace()
                cp.cuda.Device().synchronize()
                cpu_trace = gpu_trace.get()
                trace = cpu_trace
                shape, offsets = psi.local_info
                # psi_arr = psi_arr.reshape((-1, psi_arr.shape[-1]), order="F")
                local_batch_size = psi.view().shape[-1]
                global_ref = np.zeros((batch_size,), dtype=trace.dtype)
                matdim=np.prod(hilbert_space)
                if purity=="MIXED":
                    for i in range(batch_size):
                        global_ref[i] = np.trace(global_state[..., i].reshape(matdim,matdim))
                else:
                    for i in range(batch_size):
                        global_ref[i] = np.vdot(global_state[..., i], global_state[..., i]).real
                global_state = None
                if comm.Get_rank() == 0:
                    print(trace.dtype, trace, global_ref)
                np.testing.assert_allclose(trace, global_ref, rtol=1e-4, atol=ATOLERANCES[dtype])
        finally:
            psi = None
            ctx = None

    @pytest.mark.parametrize("purity", ("PURE", "MIXED"))
    @pytest.mark.parametrize("provider", ["MPI", "NCCL"])
    def test_state_operations_arguments_and_prepare_only(self, purity, provider):
        skip_if_provider_unavailable(provider)
        hilbert_space, batch_size, dtype = (10, 2, 4), 2, "complex128"
        skip_if_insufficient_volume(hilbert_space, batch_size, purity)
        try:
            device_id = CURRENT_DEVICE_ID
            with cp.cuda.Device(device_id):
                ctx = WorkStream(device_id=device_id)
                set_communicator_for_provider(ctx, provider)
                mixed = purity == "MIXED"
                psi, _ = get_state(ctx, hilbert_space, batch_size, cp, dtype, mixed=mixed, mpi_comm=comm)
                phi, _ = get_state(ctx, hilbert_space, batch_size, cp, dtype, mixed=mixed, mpi_comm=comm)
                before = psi.view().copy()
                # prepare_only prepares every operation without changing the states.
                assert psi.norm(prepare_only=True) is None
                assert psi.trace(prepare_only=True) is None
                assert psi.inner_product(phi, prepare_only=True) is None
                assert psi.inplace_scale(2.0, prepare_only=True) is None
                assert psi.inplace_accumulate(phi, 2.0, prepare_only=True) is None
                cp.testing.assert_array_equal(psi.view(), before)
                # An explicit compute type gives the results of the default one (up to the reduction order of
                # distributed reductions, which may differ between calls).
                compute_type = "complex128"
                cp.testing.assert_allclose(psi.norm(compute_type=compute_type), psi.norm(), rtol=1e-13)
                cp.testing.assert_allclose(
                    psi.inner_product(phi, compute_type=compute_type), psi.inner_product(phi), rtol=1e-13
                )
                expected = before + 0.5 * phi.view()
                psi.inplace_accumulate(phi, 0.5, compute_type=None, scope_config={"max_sweeps": 3})
                cp.testing.assert_allclose(psi.view(), expected, rtol=1e-12, atol=1e-12)
        finally:
            psi = phi = None
            ctx = None

    @pytest.mark.parametrize("provider", ["MPI", "NCCL"])
    def test_mps_operations_on_distributed_context_are_not_supported(self, provider):
        skip_if_provider_unavailable(provider)
        if comm.Get_size() < 2:
            # A communicator of a single process does not make the context distributed, so MPS operations are supported.
            pytest.skip("Test requires at least two processes")
        from cuquantum.bindings.cudensitymat import cuDensityMatError
        from cuquantum.densitymat import MPSPureState

        try:
            device_id = CURRENT_DEVICE_ID
            with cp.cuda.Device(device_id):
                ctx = WorkStream(device_id=device_id)
                set_communicator_for_provider(ctx, provider)
                psi = MPSPureState(ctx, (2, 2, 2), (2, 2), 1, "complex128")
                psi.allocate_storage()
                # Prepare does not synchronize the processes: every rank raises without waiting for the others.
                with pytest.raises(cuDensityMatError, match="NOT_SUPPORTED"):
                    psi.norm()
                with pytest.raises(cuDensityMatError, match="NOT_SUPPORTED"):
                    psi.inplace_scale(2.0)
        finally:
            psi = None
            ctx = None