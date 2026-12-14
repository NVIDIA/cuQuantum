# Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES
#
# SPDX-License-Identifier: BSD-3-Clause

"""Resource helpers for the cuPauliProp binding tests.

The binding tests mostly check that Python arguments reach the C API (correctness
is covered by the pythonic-API tests, except for the bindings-only fused API), so
these helpers do little more than create C descriptors with valid device buffers,
destroy them deterministically, and pack, write and read back the few terms the
kernel tests check.
"""

import contextlib

import cupy as cp
import numpy as np
from nvmath.internal.typemaps import NAME_TO_DATA_TYPE

from cuquantum.bindings import cupauliprop as cupp

# The workspace budget (max_workspace_device_size) the binding tests pass to prepare calls; it is not an allocation.
# attach_scratch allocates only the scratch a prepare call requests, which is far smaller at these test sizes. The
# budget is large so that it never constrains prepare, which could otherwise fail or pick a lower-workspace strategy.
MAX_WORKSPACE_BYTES = 1 << 30


def data_type(dtype):
    """The ``cudaDataType`` of a numpy dtype."""
    return NAME_TO_DATA_TYPE[np.dtype(dtype).name]


def zeroed_device_memory(size):
    """Zeroed device memory; all-zero packed words are the identity string in every Pauli encoding."""
    memory = cp.cuda.alloc(size)
    cp.cuda.runtime.memset(memory.ptr, 0, size)
    return memory


class DeviceExpansion:
    """Device buffers for ``capacity`` terms plus a ``cupaulipropPauliExpansion_t`` descriptor (``ptr``).

    ``encoding`` is required, as in the C API.
    """

    def __init__(self, handle, num_qubits, num_terms, dtype=np.complex128, *, encoding, capacity=None,
                 sort_order=cupp.SortOrder.NONE, has_duplicates=True):
        capacity = max(num_terms if capacity is None else capacity, 1)
        self.num_qubits, self.num_terms, self.dtype, self.encoding = num_qubits, num_terms, np.dtype(dtype), encoding
        words_per_term = cupp.get_num_packed_integers_per_pauli_string(num_qubits)
        self.pauli_bytes = capacity * words_per_term * np.dtype(np.uint64).itemsize
        self.coef_bytes = capacity * self.dtype.itemsize
        self.paulis_mem = zeroed_device_memory(self.pauli_bytes)
        self.coefs_mem = cp.cuda.alloc(self.coef_bytes)
        self.ptr = cupp.create_pauli_expansion(
            handle, num_qubits, int(encoding), self.paulis_mem.ptr, self.pauli_bytes,
            self.coefs_mem.ptr, self.coef_bytes, data_type(dtype), num_terms, int(sort_order), int(has_duplicates))

    def destroy(self):
        cupp.destroy_pauli_expansion(self.ptr)


@contextlib.contextmanager
def expansion(handle, num_qubits, num_terms, dtype=np.complex128, *, encoding, **kwargs):
    """A :class:`DeviceExpansion` that is destroyed on exit."""
    device_expansion = DeviceExpansion(handle, num_qubits, num_terms, dtype, encoding=encoding, **kwargs)
    try:
        yield device_expansion
    finally:
        device_expansion.destroy()


def packed_paulis(num_qubits, paulis, encoding):
    """The ``uint64`` words of the string with ``paulis[q]`` ("X", "Y" or "Z") on each qubit ``q`` and I elsewhere.

    CRUMB_I_X_Y_Z puts qubit ``q``'s code (I=0, X=1, Y=2, Z=3) at shift ``2 * (q % 32)`` of word ``q // 32``.
    PLANE_I_X_Z_Y holds the X plane in the first half of the words and the Z plane in the second, qubit ``q``
    at bit ``q % 64`` of word ``q // 64`` of each.
    """
    packed = np.zeros(cupp.get_num_packed_integers_per_pauli_string(num_qubits), dtype=np.uint64)
    for qubit, pauli in paulis.items():

        if encoding == cupp.PauliEncoding.CRUMB_I_X_Y_Z:
            packed[qubit // 32] |= np.uint64("IXYZ".index(pauli)) << np.uint64(2 * (qubit % 32))

        elif encoding == cupp.PauliEncoding.PLANE_I_X_Z_Y:
            word, bit = divmod(qubit, 64)
            if pauli in "XY":
                packed[word] |= np.uint64(1) << np.uint64(bit)
            if pauli in "YZ":
                packed[packed.size // 2 + word] |= np.uint64(1) << np.uint64(bit)
        
        else:
            raise ValueError(f"unknown Pauli encoding {encoding!r}")
            
    return packed


def write_device(ptr, host):
    """Copy the host array ``host`` (made C-contiguous) to the device address ``ptr``."""
    host = np.ascontiguousarray(host)
    cp.cuda.runtime.memcpy(ptr, host.ctypes.data, host.nbytes, cp.cuda.runtime.memcpyHostToDevice)


def read_device(ptr, count, dtype):
    """``count`` elements of ``dtype`` copied from the device address ``ptr`` to a new host array."""
    host = np.empty(count, dtype=dtype)
    cp.cuda.runtime.memcpy(host.ctypes.data, ptr, host.nbytes, cp.cuda.runtime.memcpyDeviceToHost)
    return host


@contextlib.contextmanager
def view(handle, expansion_ptr, start=0, end=None):
    """A contiguous-range view descriptor over ``[start, end)`` (default: all valid terms)."""
    if end is None:
        end = cupp.pauli_expansion_get_num_terms(handle, expansion_ptr)
    view_ptr = cupp.pauli_expansion_create_contiguous_view(handle, expansion_ptr, start, end)
    try:
        yield view_ptr
    finally:
        cupp.destroy_pauli_expansion_view(view_ptr)


@contextlib.contextmanager
def workspace_descriptors(handle, count):
    """``count`` distinct (bufferless) workspace descriptors, destroyed on exit."""
    descriptors = [cupp.create_workspace_descriptor(handle) for _ in range(count)]
    try:
        yield descriptors
    finally:
        for descriptor in descriptors:
            cupp.destroy_workspace_descriptor(descriptor)


def _create_operator(handle, spec):
    """Create a C operator from a compact spec.

    Specs: ``("clifford", gate_kind, qubits)``, ``("rotation", angle, qubits, paulis)``,
    ``("noise", qubits, probabilities)`` or ``("damping", qubit, damping, excitation)``.
    """
    kind, *args = spec
    if kind == "clifford":
        gate_kind, qubits = args
        return cupp.create_clifford_gate_operator(handle, gate_kind, qubits)
    if kind == "rotation":
        angle, qubits, paulis = args
        return cupp.create_pauli_rotation_gate_operator(handle, angle, len(paulis), qubits, paulis)
    if kind == "noise":
        qubits, probabilities = args
        return cupp.create_pauli_noise_channel_operator(handle, len(qubits), qubits, probabilities)
    if kind == "damping":
        qubit, damping, excitation = args
        return cupp.create_amplitude_damping_channel_operator(handle, qubit, damping, excitation)
    raise ValueError(f"unknown operator spec {spec!r}")


@contextlib.contextmanager
def operators(handle, *specs):
    """C operators created from ``specs``, destroyed on exit."""
    pointers = [_create_operator(handle, spec) for spec in specs]
    try:
        yield pointers
    finally:
        for pointer in pointers:
            cupp.destroy_operator(pointer)


def attach_scratch(handle, workspace):
    """Allocate and attach the device scratch a prepare call requested; the caller must keep the result alive."""
    size = int(scratch_size(handle, workspace))
    memory = cp.cuda.alloc(size)
    cupp.workspace_set_memory(handle, workspace, cupp.Memspace.DEVICE, cupp.WorkspaceKind.WORKSPACE_SCRATCH, memory.ptr, size)
    return memory


def scratch_size(handle, workspace):
    """The device scratch size a prepare call requested in ``workspace``."""
    return cupp.workspace_get_memory_size(handle, workspace, cupp.Memspace.DEVICE, cupp.WorkspaceKind.WORKSPACE_SCRATCH)
