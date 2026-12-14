# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# TODO / BEWARE: argument validation in this module is rank-local. In multi-process execution, a check that fails on
# one rank only raises there, while the other ranks enter the next collective C call and wait. For example,
# PauliExpansionView.apply_operator checks a caller-provided expansion_out against the rehearsed capacity between the
# collective prepare and compute calls. Such checks should agree across ranks, or be left to the C API once its
# validation is collective.

from typing import Sequence, Literal, Optional
from collections.abc import Iterable, Mapping
import math
from dataclasses import dataclass
import numpy as np

from nvmath.internal import tensor_wrapper
from nvmath.internal.tensor_wrapper import wrap_operand, TensorHolder, maybe_register_package
from nvmath.internal.tensor_ifc_numpy import NumpyTensor
import nvmath.memory as nvmath_memory
import nvmath.internal.utils as nvmath_utils
from nvmath.internal.mem_limit import check_memory_str

import cuquantum.bindings.cupauliprop as cupp
from cuquantum.bindings.cupauliprop import PauliEncoding, SortOrder
from ._internal import typemaps
from ._internal.utils import (
    is_c_contiguous, create_truncation_strategies, convert_truncation_strategies,
    register_finalizer, SortOrderLiteral, sort_order_to_cupp, sort_order_from_cupp,
    PauliEncodingLiteral, pauli_encoding_to_cupp
)
from ._internal.work import Workspace
from .handles import LibraryHandle
from .operators import QuantumOperator, _normalize_qubit_indices
from .truncation import Truncation

__all__ = [
    "PauliExpansion", "PauliExpansionView", "PauliExpansionOptions",
    "RehearsalInfo", "OperatorApplicationRehearsalInfo",
    "TraceBackwardRehearsalInfo", "ProductTraceBackwardRehearsalInfo",
    "PauliEncoding", "SortOrder",
]


@dataclass
class PauliExpansionOptions:
    """
    Options controlling Pauli expansion construction and execution.

    In multi-process execution, ``memory_limit`` and allocations made by
    ``allocator`` apply independently to the calling process.

    Args:
        allocator: The memory manager for workspace allocations. If ``None``, one is
            created for the array package of the expansion's buffers (CUDA for NumPy buffers).
        memory_limit: The maximum workspace size: a number of bytes, a string such as
            ``"2 GiB"``, or a share of the device memory such as ``"80%"`` (the default).
        blocking: Whether operations wait for their GPU work to finish before returning.
            ``True`` blocks, and ``False`` returns once the work is enqueued. ``None`` (the
            default) means not set: a :class:`PauliExpansion` is then non-blocking, and a
            :class:`PauliExpansionView` uses its expansion's mode.
    """
    allocator: nvmath_memory.BaseCUDAMemoryManagerAsync | None = None
    memory_limit: int | str = "80%"
    blocking: bool | None = None

    def __post_init__(self):
        check_memory_str(self.memory_limit, "memory limit")
        # check_memory_str skips int/float values, so a negative numeric memory_limit
        # would otherwise pass validation here and only fail deep inside Workspace
        # construction -- after C descriptors have already been created. Reject it up front.
        if (isinstance(self.memory_limit, (int, float)) and not isinstance(self.memory_limit, bool)
                and self.memory_limit < 0):
            raise ValueError("memory_limit must be non-negative.")
        if self.allocator is not None and not isinstance(self.allocator, nvmath_memory.BaseCUDAMemoryManagerAsync):
            raise TypeError("allocator must fulfill the BaseCUDAMemoryManagerAsync protocol.")
        # ``None`` means "not set": expansions default to non-blocking, and a view
        # inherits its base (see the class docstring).
        if self.blocking is not None and not isinstance(self.blocking, bool):
            raise TypeError("blocking must be a boolean value.")

@dataclass
class RehearsalInfo:
    """
    Information about the required resources for a rehearsed operation.

    In multi-process execution, workspace requirements are process-local and
    may differ between processes.
    """
    device_scratch_workspace_required: int
    host_scratch_workspace_required: int

    def __or__(self, other: "RehearsalInfo") -> "RehearsalInfo":
        """Combine two RehearsalInfo by taking the max of each field.

        When the two operands are the same concrete subclass, the result
        preserves that subclass (merging all its fields).  When one
        operand is the exact base class, the subclass is preserved
        (the base has no extra fields to lose).  When both are
        *different* subclasses, the result decays to the base
        :class:`RehearsalInfo`, retaining only the workspace fields
        that are common to every subclass.
        """
        if not isinstance(other, RehearsalInfo):
            raise TypeError("other must be a RehearsalInfo or subclass thereof")
        # If self is the exact base and other is a subclass, let the
        # subclass handle it so it can preserve its extra fields.
        if type(self) is RehearsalInfo and type(other) is not RehearsalInfo:
            return other | self
        return RehearsalInfo(
            device_scratch_workspace_required=max(self.device_scratch_workspace_required, other.device_scratch_workspace_required),
            host_scratch_workspace_required=max(self.host_scratch_workspace_required, other.host_scratch_workspace_required),
        )

    @staticmethod
    def _format_bytes(num_bytes: int) -> str:
        """Format bytes in human-readable form."""
        for unit in ("B", "KB", "MB", "GB", "TB"):
            if abs(num_bytes) < 1024:
                return f"{num_bytes:.1f} {unit}" if unit != "B" else f"{num_bytes} {unit}"
            num_bytes /= 1024
        return f"{num_bytes:.1f} PB"

    def __str__(self) -> str:
        return (
            f"RehearsalInfo(\n"
            f"  device_scratch_workspace_required: {self._format_bytes(self.device_scratch_workspace_required)}\n"
            f"  host_scratch_workspace_required:   {self._format_bytes(self.host_scratch_workspace_required)}\n"
            f")"
        )

@dataclass
class TraceBackwardRehearsalInfo(RehearsalInfo):
    """
    Rehearsal information for backward differentiation of a trace operation.

    Includes the required number of terms for the cotangent expansion output(s).

    Backward differentiation does not presently support multi-process
    execution.
    """
    cotangent_num_terms: int

    def __str__(self) -> str:
        return (
            f"TraceBackwardRehearsalInfo(\n"
            f"  cotangent_num_terms:               {self.cotangent_num_terms:,}\n"
            f"  device_scratch_workspace_required: {self._format_bytes(self.device_scratch_workspace_required)}\n"
            f"  host_scratch_workspace_required:   {self._format_bytes(self.host_scratch_workspace_required)}\n"
            f")"
        )

    def __or__(self, other: "RehearsalInfo") -> "TraceBackwardRehearsalInfo | RehearsalInfo":
        if not isinstance(other, RehearsalInfo):
            raise TypeError("other must be a RehearsalInfo or subclass thereof")
        if isinstance(other, TraceBackwardRehearsalInfo):
            return TraceBackwardRehearsalInfo(
                cotangent_num_terms=max(self.cotangent_num_terms, other.cotangent_num_terms),
                device_scratch_workspace_required=max(self.device_scratch_workspace_required, other.device_scratch_workspace_required),
                host_scratch_workspace_required=max(self.host_scratch_workspace_required, other.host_scratch_workspace_required),
            )
        if type(other) is RehearsalInfo:
            return TraceBackwardRehearsalInfo(
                cotangent_num_terms=self.cotangent_num_terms,
                device_scratch_workspace_required=max(self.device_scratch_workspace_required, other.device_scratch_workspace_required),
                host_scratch_workspace_required=max(self.host_scratch_workspace_required, other.host_scratch_workspace_required),
            )
        return super().__or__(other)

@dataclass
class ProductTraceBackwardRehearsalInfo(RehearsalInfo):
    """
    Rehearsal information for backward differentiation of a product trace operation.

    Includes the required number of terms for both cotangent expansion outputs.

    Backward differentiation does not presently support multi-process
    execution.
    """
    cotangent_num_terms1: int
    cotangent_num_terms2: int

    def __str__(self) -> str:
        return (
            f"ProductTraceBackwardRehearsalInfo(\n"
            f"  cotangent_num_terms1:              {self.cotangent_num_terms1:,}\n"
            f"  cotangent_num_terms2:              {self.cotangent_num_terms2:,}\n"
            f"  device_scratch_workspace_required: {self._format_bytes(self.device_scratch_workspace_required)}\n"
            f"  host_scratch_workspace_required:   {self._format_bytes(self.host_scratch_workspace_required)}\n"
            f")"
        )

    def __or__(self, other: "RehearsalInfo") -> "ProductTraceBackwardRehearsalInfo | RehearsalInfo":
        if not isinstance(other, RehearsalInfo):
            raise TypeError("other must be a RehearsalInfo or subclass thereof")
        if isinstance(other, ProductTraceBackwardRehearsalInfo):
            return ProductTraceBackwardRehearsalInfo(
                cotangent_num_terms1=max(self.cotangent_num_terms1, other.cotangent_num_terms1),
                cotangent_num_terms2=max(self.cotangent_num_terms2, other.cotangent_num_terms2),
                device_scratch_workspace_required=max(self.device_scratch_workspace_required, other.device_scratch_workspace_required),
                host_scratch_workspace_required=max(self.host_scratch_workspace_required, other.host_scratch_workspace_required),
            )
        if type(other) is RehearsalInfo:
            return ProductTraceBackwardRehearsalInfo(
                cotangent_num_terms1=self.cotangent_num_terms1,
                cotangent_num_terms2=self.cotangent_num_terms2,
                device_scratch_workspace_required=max(self.device_scratch_workspace_required, other.device_scratch_workspace_required),
                host_scratch_workspace_required=max(self.host_scratch_workspace_required, other.host_scratch_workspace_required),
            )
        return super().__or__(other)

@dataclass
class OperatorApplicationRehearsalInfo(RehearsalInfo):
    """
    Information about the required resources for an operator application rehearsal.

    In multi-process execution, ``num_terms_required`` and the workspace
    requirements apply to the calling process. For operations that redistribute
    terms, very unlikely inter-process imbalances can require more capacity or
    workspace at compute time than rehearsal reports.
    """
    num_terms_required: int
    
    def __str__(self) -> str:
        return (
            f"OperatorApplicationRehearsalInfo(\n"
            f"  num_terms_required:                {self.num_terms_required:,}\n"
            f"  device_scratch_workspace_required: {self._format_bytes(self.device_scratch_workspace_required)}\n"
            f"  host_scratch_workspace_required:   {self._format_bytes(self.host_scratch_workspace_required)}\n"
            f")"
        )
    
    def __or__(self, other: "RehearsalInfo") -> "OperatorApplicationRehearsalInfo | RehearsalInfo":
        """Combine two RehearsalInfo instances.

        Same-type merges preserve :class:`OperatorApplicationRehearsalInfo`.
        Merging with the exact base :class:`RehearsalInfo` also preserves
        the subclass (the base has no extra fields to lose).  Mixed
        subclass merges decay to the base :class:`RehearsalInfo`.
        """
        if not isinstance(other, RehearsalInfo):
            raise TypeError("other must be a RehearsalInfo or subclass thereof")
        if isinstance(other, OperatorApplicationRehearsalInfo):
            return OperatorApplicationRehearsalInfo(
                num_terms_required=max(self.num_terms_required, other.num_terms_required),
                device_scratch_workspace_required=max(self.device_scratch_workspace_required, other.device_scratch_workspace_required),
                host_scratch_workspace_required=max(self.host_scratch_workspace_required, other.host_scratch_workspace_required),
            )
        if type(other) is RehearsalInfo:
            return OperatorApplicationRehearsalInfo(
                num_terms_required=self.num_terms_required,
                device_scratch_workspace_required=max(self.device_scratch_workspace_required, other.device_scratch_workspace_required),
                host_scratch_workspace_required=max(self.host_scratch_workspace_required, other.host_scratch_workspace_required),
            )
        return super().__or__(other)


class PauliExpansion:
    """
    A Pauli operator expansion.
    
    This is a container for a set of Pauli strings and their coefficients, to which quantum operators can be applied.

    When the library handle is configured for multi-process execution, this
    object represents a distributed expansion. Its buffers and ``num_terms``
    describe only the calling process's local segment.

    Args:
        library_handle: The library handle.
        num_qubits: The number of qubits.
        num_terms: The number of valid local terms. In multi-process execution,
            this is the calling process's share of the full expansion.
        paulis: The process-local packed Pauli buffer, contiguous in row-major (C)
            order. Each term occupies :func:`get_num_packed_integers_per_pauli_string`
            ``uint64`` packed integers, interpreted according to ``pauli_encoding``. For the
            ``CRUMB_I_X_Y_Z`` encoding, the leading ``ceil(num_qubits / 32)`` packed
            integers are data integers; when that count is odd, the final
            packed integer is an all-zero padding integer, and unused high
            crumbs of the last data integer must be zero. For the ``PLANE_I_X_Z_Y``
            encoding, the first half of the packed integers is the X-bit plane
            and the second half is the Z-bit plane; bits beyond the last qubit
            in the final packed integer of each plane must be zero.
        coeffs: The process-local coefficients buffer, holding one coefficient per
            term. It must be contiguous in row-major (C) order.
        sort_order: The local sort order of the expansion (``None``,
            ``"internal"``, or ``"little_endian_ascending"``). In multi-process
            execution, every process must pass the same value; local sorting
            does not establish a global sort order.
        has_duplicates: Whether duplicate Pauli strings may exist globally.
            In multi-process execution, ``False`` guarantees uniqueness both
            within and across processes, and every process must pass the same
            value.
        pauli_encoding: Packed Pauli encoding, either a :class:`PauliEncoding`
            value or one of ``"crumb_i_x_y_z"`` and ``"plane_i_x_z_y"``. There is no
            default: :attr:`PauliEncoding.CRUMB_I_X_Y_Z` is recommended for new code,
            while :attr:`PauliEncoding.PLANE_I_X_Z_Y` matches the layout used by
            earlier releases. Expansions combined in one operation must use the
            same encoding. In multi-process execution, every process must
            specify the same value.
        options: Either a :class:`PauliExpansionOptions` object or a ``dict`` with
            matching keywords (``allocator``, ``memory_limit``, ``blocking``).
    """
    def __init__(
        self,
        library_handle: LibraryHandle,
        num_qubits: int,
        num_terms: int,
        paulis,
        coeffs,
        sort_order: SortOrder | SortOrderLiteral = None,
        has_duplicates: bool = True,
        *,
        pauli_encoding: PauliEncoding | PauliEncodingLiteral,
        options: PauliExpansionOptions | dict | None = None,
    ) -> None:
        self._ptr : int | None = None
        self._pauli_encoding = pauli_encoding_to_cupp(pauli_encoding)
        self._packed_paulis = paulis if isinstance(paulis, TensorHolder) else wrap_operand(paulis)
        self._coefs = coeffs if isinstance(coeffs, TensorHolder) else wrap_operand(coeffs)
        
        # C reads each buffer in memory order, so a column-major one would have its terms scrambled.
        if not is_c_contiguous(self._packed_paulis.shape, self._packed_paulis.strides):
            raise ValueError("paulis buffer must be contiguous in row-major (C) order")
        if not is_c_contiguous(self._coefs.shape, self._coefs.strides):
            raise ValueError("coeffs buffer must be contiguous in row-major (C) order")
        
        if self._packed_paulis.name != self._coefs.name:
            raise TypeError(
                f"paulis and coeffs must have the same package, got {self._packed_paulis.name} and {self._coefs.name}")
        # C sees only the byte size, so a buffer of another dtype would be reinterpreted as packed bits.
        if self._packed_paulis.dtype != "uint64":
            raise TypeError(f"paulis buffer must have dtype uint64, got {self._packed_paulis.dtype}")
        
        # Infer array package from tensor type
        # Map "nvmath" to "cuda" (nvmath wraps cuda.ndarray internally)
        detected_package = self._packed_paulis.name
        self._package: str = "cuda" if detected_package == "nvmath" else detected_package
        self._library_handle = library_handle
        options = nvmath_utils.check_or_create_options(PauliExpansionOptions, options, "pauli expansion options")
        self._ptr : int | None= cupp.create_pauli_expansion(
            int(self._library_handle),
            num_qubits,
            self._pauli_encoding,
            self._packed_paulis.data_ptr,
            self._packed_paulis.size * self._packed_paulis.itemsize,
            self._coefs.data_ptr,
            self._coefs.size * self._coefs.itemsize,
            typemaps.NAME_TO_DATA_TYPE[self._coefs.dtype],
            num_terms,
            sort_order_to_cupp(sort_order),
            int(has_duplicates))

        try:
            self._logger.debug(f"C API cupaulipropCreatePauliExpansion returned ptr={self._ptr}")
            self._update_stamp: int = 0
            self._is_rehearsal: bool = False
            # Create allocator based on array package (use "cuda" as fallback for CPU tensors)
            allocator_package = self._package if self._package != "numpy" else "cuda"
            if options.allocator is not None:
                allocator = options.allocator
            else:
                maybe_register_package(allocator_package)
                allocator = nvmath_memory._MEMORY_MANAGER[allocator_package](self._library_handle.device_id, self._library_handle._logger)
            self._workspace = Workspace(self._library_handle, allocator, options.memory_limit)
            self._blocking = False if options.blocking is None else options.blocking
            # Register cleanup finalizer for safe resource release
            self._finalizer = register_finalizer(self, cupp.destroy_pauli_expansion, self._ptr, self._logger, "PauliExpansion")
        except Exception:
            cupp.destroy_pauli_expansion(self._ptr)
            self._ptr = None
            raise
        self._logger.info(
            f"PauliExpansion created: {num_qubits} qubits, {num_terms} terms, dtype={self._coefs.dtype}, "
            f"sort_order={sort_order}")

    @classmethod
    def empty(
        cls,
        library_handle: LibraryHandle,
        num_qubits: int,
        num_terms: int,
        dtype: str = "complex128",
        sort_order: SortOrder | SortOrderLiteral = None,
        has_duplicates: bool = True,
        *,
        pauli_encoding: PauliEncoding | PauliEncodingLiteral,
        options: "PauliExpansionOptions | dict | None" = None
    ) -> "PauliExpansion":
        """
        Create a rehearsal-only expansion for determining resource requirements.
        
        This expansion cannot be used for actual computation. All compute methods will
        raise an error if ``rehearse=False``. To execute operations, create a normal
        (non-rehearsal) expansion using :meth:`from_empty` on the rehearsal object.
        
        Args:
            library_handle: The library handle.
            num_qubits: The number of qubits.
            num_terms: The process-local number of terms used for rehearsal
                calculations.
            dtype: The data type for coefficients (defaults to "complex128").
            sort_order: The local sort order of the expansion (defaults to
                ``None``). Every process must use the same value.
            has_duplicates: Whether the expansion may contain duplicate Pauli
                strings globally (defaults to True). Every process must use the
                same value.
            pauli_encoding: Packed Pauli encoding, either a
                :class:`PauliEncoding` value or one of ``"crumb_i_x_y_z"`` and
                ``"plane_i_x_z_y"``. There is no default. Every process must use
                the same value.
            options: Either a :class:`PauliExpansionOptions` object or a ``dict`` with
                matching keywords.
        
        Returns:
            A rehearsal-only PauliExpansion instance.
        """
        pauli_encoding = pauli_encoding_to_cupp(pauli_encoding)

        # Create minimal 1-element dummy buffers (smallest valid allocation on CPU)
        packed_ints_per_term = cupp.get_num_packed_integers_per_pauli_string(num_qubits)
        dummy_packed_paulis = np.zeros((1, packed_ints_per_term), dtype=np.uint64)
        dummy_coefs = np.zeros(1, dtype=dtype)
        
        # We need to bypass the normal constructor to pass fake buffer sizes to the C API
        # Create the expansion object without calling __init__
        expansion = object.__new__(cls)
        expansion._ptr = None
        expansion._packed_paulis = wrap_operand(dummy_packed_paulis)
        expansion._coefs = wrap_operand(dummy_coefs)
        expansion._package = "numpy"
        expansion._library_handle = library_handle
        expansion._pauli_encoding = pauli_encoding
        
        # Compute fake buffer sizes that would be required for num_terms
        fake_pauli_bytes = num_terms * packed_ints_per_term * 8  # 8 bytes per uint64
        fake_coef_size = num_terms * np.dtype(dtype).itemsize
        
        # Store original options before defaulting (for from_empty propagation)
        expansion._original_options = options
        options = nvmath_utils.check_or_create_options(PauliExpansionOptions, options, "pauli expansion options")
        expansion._ptr = cupp.create_pauli_expansion(
            int(library_handle),
            num_qubits,
            expansion._pauli_encoding,
            expansion._packed_paulis.data_ptr,
            fake_pauli_bytes,
            expansion._coefs.data_ptr,
            fake_coef_size,
            typemaps.NAME_TO_DATA_TYPE[expansion._coefs.dtype],
            num_terms,
            sort_order_to_cupp(sort_order),
            int(has_duplicates)
        )

        try:
            library_handle.logger.debug(f"C API cupaulipropCreatePauliExpansion (rehearsal) returned ptr={expansion._ptr}")
            expansion._update_stamp = 0
            expansion._is_rehearsal = True

            if options.allocator is not None:
                allocator = options.allocator
            else:
                allocator = nvmath_memory._MEMORY_MANAGER["cuda"](library_handle.device_id, library_handle._logger)
            expansion._workspace = Workspace(library_handle, allocator, options.memory_limit)
            expansion._blocking = False if options.blocking is None else options.blocking
            expansion._finalizer = register_finalizer(expansion, cupp.destroy_pauli_expansion, expansion._ptr, expansion._logger, "PauliExpansion")
        except Exception:
            cupp.destroy_pauli_expansion(expansion._ptr)
            expansion._ptr = None
            raise
        expansion._logger.info(f"PauliExpansion (rehearsal) created: {num_qubits} qubits, {num_terms} terms")
        
        return expansion

    def from_empty(
        self,
        paulis,
        coefs,
        num_terms: int = 0,
        sort_order: SortOrder | SortOrderLiteral = None,
        has_duplicates: bool | None = None,
        *,
        options: "PauliExpansionOptions | dict | None" = None,
    ) -> "PauliExpansion":
        """
        Create a PauliExpansion backed by user-provided (preallocated) buffers.

        This is an out-of-place conversion from a rehearsal-only expansion to a normal
        (non-rehearsal) expansion backed by real buffers.

        Args:
            paulis: The process-local packed Pauli buffer. Each term occupies
                the even storage width returned by
                :func:`get_num_packed_integers_per_pauli_string`; it must use the
                rehearsal expansion's ``pauli_encoding`` and satisfy that
                encoding's zero-padding requirements.
            coefs: The process-local coefficient buffer.
            num_terms: The initial number of valid local terms (defaults to 0).
            sort_order: The local sort order of the expansion. ``None`` (the
                default) keeps the rehearsal expansion's sort_order; pass
                :attr:`SortOrder.NONE` to declare the buffers unsorted.
            has_duplicates: Whether duplicate Pauli strings may exist globally
                (defaults to the rehearsal expansion's value).
            options: Either a :class:`PauliExpansionOptions` object or a ``dict`` with
                matching keywords. If not provided, uses the original options passed
                to :meth:`empty` (which may be ``None`` or partial). The constructor
                then derives any unset defaults (e.g., allocator) from the provided buffers.

        Returns:
            A non-rehearsal PauliExpansion instance.
        """
        if not self._is_rehearsal:
            raise RuntimeError("from_empty() can only be called on rehearsal expansions")
        if sort_order is None:
            sort_order = self.sort_order
        if has_duplicates is None:
            has_duplicates = self.has_duplicates
        # If user didn't provide options to from_empty, use the original options from empty().
        # This preserves user-specified fields while letting the constructor derive defaults
        # (like allocator) from the actual buffers provided.
        if options is None:
            options = self._original_options
        self._logger.info(f"Creating expansion from rehearsal: {self.num_qubits} qubits, {num_terms} terms")
        return PauliExpansion(
            self._library_handle,
            self.num_qubits,
            num_terms,
            paulis,
            coefs,
            sort_order=sort_order,
            has_duplicates=has_duplicates,
            pauli_encoding=self.pauli_encoding,
            options=options,
        )

    @property
    def is_rehearsal(self) -> bool:
        """
        Whether this is a rehearsal-only expansion (created via :meth:`empty`).
        
        A rehearsal expansion can only be used with ``rehearse=True``. To execute
        operations, create a normal (non-rehearsal) expansion using :meth:`from_empty`.
        """
        return self._is_rehearsal

    @property
    def _logger(self):
        """Internal logger accessor, delegates to the library handle's logger."""
        return self._library_handle.logger

    def _get_num_terms(self):
        return cupp.pauli_expansion_get_num_terms(int(self._library_handle), int(self))
    
    def _get_num_qubits(self):
        return cupp.pauli_expansion_get_num_qubits(int(self._library_handle), int(self))
    
    def _get_data_type(self):
        return cupp.pauli_expansion_get_data_type(int(self._library_handle), int(self))
    
    def _get_sort_order(self):
        return cupp.pauli_expansion_get_sort_order(int(self._library_handle), int(self))
    
    def _get_is_deduplicated(self):
        return cupp.pauli_expansion_is_deduplicated(int(self._library_handle), int(self))

    @property
    def paulis(self):
        """
        The process-local packed Pauli buffer.
        """
        if self.package == "cuda":
            raise RuntimeError(
                "Cannot access packed Pauli buffer on GPU for \"cuda\" package. "
                "Transfer to CPU first using .to(device, package=...)")
        return self._packed_paulis.tensor

    @property
    def valid_paulis(self):
        """
        A view on the process-local packed Pauli buffer containing only the valid local terms:
        the first :attr:`num_terms` rows of a buffer with one row per term, otherwise the first
        ``num_terms * get_num_packed_integers_per_pauli_string(num_qubits)`` integers of the
        flattened buffer.
        """
        self._check_has_term_buffers()
        paulis = self.paulis
        ints_per_term = cupp.get_num_packed_integers_per_pauli_string(self.num_qubits)
        shape = self._packed_paulis.shape
        if len(shape) >= 2 and math.prod(shape[1:]) == ints_per_term:
            return paulis[:self.num_terms]
        return paulis.reshape(-1)[:self.num_terms * ints_per_term]

    @property
    def capacity(self) -> int:
        """
        The maximum number of terms the calling process's local segment can accommodate.
        """
        # Packed Pauli integers may be stored as 1D or 2D.
        packed_ints = self._packed_paulis.size
        ints_per_term = cupp.get_num_packed_integers_per_pauli_string(self.num_qubits)
        pauli_capacity = packed_ints // ints_per_term

        cap_coef = self._coefs.size  # number of coefficient elements
        return min(pauli_capacity, cap_coef)
    
    @property
    def coeffs(self):
        """
        The process-local coefficient buffer.
        """
        if self.package == "cuda":
            raise RuntimeError(
                "Cannot access coefficient buffer on GPU for \"cuda\" package. "
                "Transfer to CPU first using .to(device, package=...)")
        return self._coefs.tensor

    @property
    def valid_coeffs(self):
        """
        A view on the process-local coefficients buffer containing only the valid local terms:
        the first :attr:`num_terms` rows of a buffer with one row per term, otherwise the first
        :attr:`num_terms` coefficients of the flattened buffer.
        """
        self._check_has_term_buffers()
        coeffs = self.coeffs
        shape = self._coefs.shape
        if len(shape) >= 2 and math.prod(shape[1:]) == 1:
            return coeffs[:self.num_terms]
        return coeffs.reshape(-1)[:self.num_terms]

    def _check_has_term_buffers(self) -> None:
        if self._is_rehearsal:
            raise RuntimeError(
                "A rehearsal expansion has placeholder buffers that hold no terms. "
                "Create a non-rehearsal expansion using rehearsal_expansion.from_empty(...)."
            )

    @property
    def num_qubits(self) -> int:
        """
        The number of qubits for this Pauli expansion.
        """
        #may consider storing this value since it's const and doesn't need to be queried
        return self._get_num_qubits()

    @property
    def num_terms(self) -> int:
        """
        The current number of valid local terms.

        In multi-process execution, this is the number on the calling process,
        not the total across all processes.
        """
        return self._get_num_terms()

    @property
    def dtype(self) -> str:
        """
        Returns the data type of the coefficients.
        """
        return typemaps.DATA_TYPE_TO_NAME[self._get_data_type()]

    @property
    def pauli_encoding(self) -> PauliEncoding:
        """
        The packed Pauli encoding selected when this expansion was created.

        Returns:
            A :class:`PauliEncoding` value, even if the encoding was given as
            a string.
        """
        return self._pauli_encoding
    
    @property
    def is_sorted(self) -> bool:
        """
        Returns whether the Pauli expansion has a global sort order.

        In multi-process execution, rank-local sorting alone returns ``False``.
        """
        return self._get_sort_order() != cupp.SortOrder.NONE
    
    @property
    def sort_order(self) -> SortOrderLiteral:
        """
        Returns the global sort order of the Pauli expansion.

        In multi-process execution, rank-local sorting alone is reported as
        ``None``.
        
        Returns:
            ``None``, ``"internal"``, or ``"little_endian_ascending"``.
        """
        return sort_order_from_cupp(self._get_sort_order())
    
    @property
    def has_duplicates(self) -> bool:
        """
        Returns whether the Pauli expansion may contain duplicate Pauli strings globally.

        In multi-process execution, ``False`` guarantees that no Pauli string
        is duplicated either within or across processes.
        
        After calling :meth:`deduplicate`, this will return ``False``.
        """
        # _get_is_deduplicated returns True if there are NO duplicates, so we negate
        return not self._get_is_deduplicated()

    @property
    def package(self) -> str:
        """
        The backend package for this Pauli expansion, inferred from the expansion's tensor type, e.g. ``"numpy"``,
        ``"cupy"``, ``"torch"``, or ``"cuda"``.
        """
        return self._package

    def __int__(self) -> int:
        """
        Returns the pointer to the Pauli expansion.
        """
        if self._ptr is None:
            return 0
        else:
            return self._ptr

    def to(
        self,
        device: Literal["cpu"] | Literal["gpu"],
        package: Literal["cupy", "torch", "cuda"],
        stream=None,
        *,
        options: PauliExpansionOptions | dict | None = None,
    ) -> "PauliExpansion":
        """
        Copy the Pauli expansion to the specified device.

        In multi-process execution, each process copies only its local segment.
        Call this method on every process to transfer the full distributed
        expansion while preserving its global properties.

        Args:
            device: Target device. Use ``"cpu"`` for host memory, or the library handle's
                current GPU (``"gpu"``).
            package: Array package to use for the target tensors.
                Must be one of ``"cupy"``, ``"torch"``, ``"numpy"`` or ``"cuda"``.
                Note that ``"cuda"`` and ``"cupy"`` are only valid for transfers to GPU, while ``"numpy"`` is only
                valid for transfers to CPU.
            stream: Optional stream (package stream object or pointer) to use for the transfer
                when copying from host to device. Ignored for host-to-host copies.

        Returns:
            A PauliExpansion on the requested location. If already on that location,
            the current object is returned; otherwise a new PauliExpansion is created
            on host or on the handle's device. Transfers between different GPU devices
            are not supported.

        Raises:
            RuntimeError: If this is a rehearsal expansion and ``device`` is ``"gpu"``.
        """
        
        # Normalize device selector
        self._logger.info(f"Starting transfer: device={device}, package={package}")
        options = nvmath_utils.check_or_create_options(PauliExpansionOptions, options, "pauli expansion options")
        if device not in {"cpu", "gpu"}:
            raise TypeError('device must be "cpu" or "gpu"')
        if package not in {"cupy", "torch", "cuda", "numpy"}:
            raise ValueError(f"package must be 'cupy', 'torch', 'cuda', or 'numpy', got '{package}'")
        if device == "gpu":
            device = self._library_handle.device_id
        transfer_from_device: bool = self.storage_location == "gpu"
        transfer_to_device: bool = device != "cpu"
        if transfer_to_device and package not in {"cupy", "torch", "cuda"}:
            raise ValueError(f"package must be 'cupy', 'torch', or 'cuda', got '{package}'")
        if not transfer_to_device and package not in {"numpy", "torch"}:
            raise ValueError(f"package must be 'numpy' or 'torch', got '{package}'")
        if self._is_rehearsal and transfer_to_device:
            # Its host placeholder is one zeroed row, not num_terms terms: a copy would fail C's buffer-size
            # check or, for num_terms == 1, pass the placeholder off as a term.
            raise RuntimeError(
                "Cannot transfer a rehearsal expansion, which holds no terms, to the GPU. "
                "Create a non-rehearsal expansion using rehearsal_expansion.from_empty(...)."
            )
        
        # Use the provided package for GPU operations
        array_package = package
        gpu_array_package = package if package in {"cupy", "torch", "cuda"} else "cuda"
        
        maybe_register_package(gpu_array_package)
        stream_holder = nvmath_utils.get_or_create_stream(
            self._library_handle.device_id, stream, gpu_array_package)
        
        with nvmath_utils.device_ctx(self._library_handle.device_id):
            if transfer_to_device:
                if device != self._library_handle.device_id:
                    raise ValueError("Transfers between different GPU devices are not supported")
                if transfer_from_device:
                    out = self
                else:
                    tensor_wrapper_type = tensor_wrapper._TENSOR_TYPES[array_package]
                    if array_package != "torch":
                        packed_paulis_wrapper = tensor_wrapper_type.create_from_host(
                            self._packed_paulis, self._library_handle.device_id, stream_holder
                        )
                        coefs_wrapper = tensor_wrapper_type.create_from_host(
                            self._coefs, self._library_handle.device_id, stream_holder
                        )
                    else:
                        if isinstance(self._packed_paulis, NumpyTensor):
                            packed_paulis_wrapper = wrap_operand(tensor_wrapper_type.module.from_numpy(self._packed_paulis.tensor))
                            coefs_wrapper = wrap_operand(tensor_wrapper_type.module.from_numpy(self._coefs.tensor))
                        else:
                            packed_paulis_wrapper = self._packed_paulis
                            coefs_wrapper = self._coefs
                        packed_paulis_wrapper = packed_paulis_wrapper.to(device, stream_holder)
                        coefs_wrapper = coefs_wrapper.to(device, stream_holder)
                    out = PauliExpansion(
                        self._library_handle,
                        self.num_qubits,
                        self.num_terms,
                        packed_paulis_wrapper,
                        coefs_wrapper,
                        sort_order=self.sort_order,
                        has_duplicates=self.has_duplicates,
                        pauli_encoding=self.pauli_encoding,
                        options=options,
                    )
            else:
                if not transfer_from_device:
                    out = self
                else:
                    if self._package != "torch":
                        packed_paulis_wrapper = NumpyTensor.create_host_from(self._packed_paulis.to("cpu", stream_holder), stream_holder)
                        coefs_wrapper = NumpyTensor.create_host_from(self._coefs.to("cpu", stream_holder), stream_holder)
                    else:
                        packed_paulis_wrapper = self._packed_paulis.to("cpu", stream_holder)
                        coefs_wrapper = self._coefs.to("cpu", stream_holder)
                    out = PauliExpansion(
                        self._library_handle,
                        self.num_qubits,
                        self.num_terms,
                        packed_paulis_wrapper,
                        coefs_wrapper,
                        sort_order=self.sort_order,
                        has_duplicates=self.has_duplicates,
                        pauli_encoding=self.pauli_encoding,
                        options=options,
                    )
        self._logger.info(f"Transfer completed: {self.num_terms} terms to {device}")
        return out

    def populate_from(
            self,
            other: "PauliExpansion | PauliExpansionView | Iterable[tuple[str | Sequence[str], Sequence[int], complex]]",
            stream=None) -> None:
        """
        Overwrite the terms of this Pauli expansion with those of another Pauli expansion or Pauli expansion view, or
        with Pauli strings and coefficients given as ``(pauli_string, qubit_indices, coeff)`` tuples.

        An expansion or view must share this expansion's library handle and have the same number of qubits, Pauli
        encoding and coefficient data type, and a view must still be valid (see :attr:`PauliExpansionView.is_valid`).
        Its packed Pauli integers and coefficients are copied as they are, and its sortedness and deduplication
        properties carry over.

        Tuples are instead packed in this expansion's :attr:`pauli_encoding`, so the caller needs no knowledge of the
        packed integer format. Each tuple ``(pauli_string, qubit_indices, coeff)`` is one term, with coefficient
        ``coeff`` and Pauli ``pauli_string[j]`` upon qubit ``qubit_indices[j]`` for every ``j``, and the identity upon
        all qubits it does not list. For example,

        .. code-block:: python

            expansion.populate_from([
                ("XZ", [0, 5], 0.5),
                ("Y", [3], -1.0),
                ("", [], 0.25),
            ])

        sets three terms: ``X`` on qubit 0 with ``Z`` on qubit 5, ``Y`` on qubit 3, and the identity. Any iterable of
        terms is accepted, such as a list or a generator, and a term may also be a list, such as one read from JSON.
        Each ``pauli_string`` is a ``str`` or a sequence of single-character Pauli labels, which are case-insensitive
        and may include ``"I"``. The order of a term's (Pauli, qubit) pairs does not matter, but its qubit indices must
        be unique and within ``[0, num_qubits)``. Each ``coeff`` is a number in host memory, not a boolean. It is
        converted to :attr:`dtype`, possibly reducing its precision, and values beyond the range of a single-precision
        :attr:`dtype` become infinite. Integer and real coefficients suit any expansion, while complex coefficients,
        even with a zero imaginary part, require a complex :attr:`dtype`.

        Uniqueness is not checked, so repeated Pauli strings remain separate terms and :attr:`has_duplicates` becomes
        ``True``. Operations requiring duplicate-free input, such as :meth:`product_trace`, therefore need such terms
        to be deduplicated first with :meth:`deduplicate`. :attr:`sort_order` becomes ``"little_endian_ascending"``
        if the terms happen to be in that order (which depends on the encoding) and ``None`` otherwise.

        Either way, :attr:`num_terms` becomes the number of terms in ``other``, and existing
        :class:`PauliExpansionView` objects of this expansion are invalidated. The number of qubits, Pauli encoding,
        coefficient data type, storage location and capacity of this expansion are unchanged.

        Population from tuples blocks regardless of the ``blocking`` option: it waits for the preceding work on
        ``stream`` before overwriting the expansion (``other`` may be read before then), and returns once the
        expansion holds the new terms.

        In multi-process execution, call this method on every process. When copying, each process copies its local
        input view to its local output segment; local sortedness and deduplication properties must be identical on
        every process, and global properties inherited from the source are preserved. A process whose copy is rejected
        (e.g. for lack of capacity) raises and keeps its terms, while the other processes complete their copies.
        Population from tuples is collective, and each process gives its own local terms, whose number may differ
        between processes. Global sortedness is then not inferred, so :attr:`sort_order` is ``None`` afterwards. If
        any process gives more terms than its :attr:`capacity`, every process raises before any process writes.
        Invalid tuples, however, raise only on the process that gives them, while the other processes hang, so every
        process must give valid tuples.

        Args:
            other: The Pauli expansion or Pauli expansion view whose terms populate this expansion, or an iterable of
                ``(pauli_string, qubit_indices, coeff)`` tuples, one per term.
            stream: A stream object from the array package, a stream pointer (int), or None
                to use the package's current stream.

        Raises:
            RuntimeError: If this expansion or ``other`` belongs to a rehearsal expansion.
            TypeError: If ``other`` is not an expansion, a view or an iterable of tuples, if a term or its Pauli string,
                qubit indices or coefficient has the wrong type (e.g. a boolean or device-array coefficient), or if
                :attr:`dtype` cannot hold the kind of the coefficients (e.g. complex coefficients for a real expansion).
            ValueError: If ``other`` is this expansion or a view of it, is a stale view, or differs in library handle,
                number of qubits, Pauli encoding or data type, if a term is invalid (e.g. a label other than ``I``,
                ``X``, ``Y`` and ``Z``, or a qubit index out of range or repeated), or if the terms exceed
                :attr:`capacity`. The expansion is then left unchanged.
            cuPauliPropError: If the library fails, e.g. on a CUDA error while the expansion is overwritten, which can
                leave it without valid terms.
        """
        if self._is_rehearsal:
            raise RuntimeError(
                "Cannot populate a rehearsal expansion. "
                "Create a non-rehearsal expansion using rehearsal_expansion.from_empty(...)."
            )
        # The sources share little: an expansion or view is copied on the stream by each process alone, while tuples
        # are packed from host memory by a blocking, collective call.
        if isinstance(other, (PauliExpansion, PauliExpansionView)):
            self._populate_from_expansion(other, stream)
        else:
            self._populate_from_terms(other, stream)

    def _populate_from_expansion(self, other, stream) -> None:
        """Copy the terms of a Pauli expansion or view into this expansion; see :meth:`populate_from`."""
        # Reject here what C would reject with a bare INVALID_VALUE, as _check_operand_compatible does for the other
        # methods' operands, except another storage location: copying across locations is allowed.
        if other._library_handle != self._library_handle:
            raise ValueError(
                "Other Pauli expansion must share the same LibraryHandle/device as the destination; transfer it with "
                ".to(...) first.")
        other_base = other.base if isinstance(other, PauliExpansionView) else other
        if other_base._is_rehearsal:
            raise RuntimeError(
                "Cannot populate from a rehearsal expansion, which holds no terms. "
                "Create a non-rehearsal expansion using rehearsal_expansion.from_empty(...)."
            )
        if isinstance(other, PauliExpansionView) and not other.is_valid:
            raise ValueError(
                "Other Pauli expansion view is stale (its base expansion was mutated after the view was created); "
                "recreate it with base.view(...).")
        if other_base.num_qubits != self.num_qubits:
            raise ValueError(
                "Other Pauli expansion must have the same number of qubits as the destination, got "
                f"{other_base.num_qubits} and {self.num_qubits}")
        if other_base.pauli_encoding != self.pauli_encoding:
            raise ValueError(
                "Other Pauli expansion must use the same Pauli encoding as "
                f"the destination, got {other_base.pauli_encoding.name} and "
                f"{self.pauli_encoding.name}"
            )
        if other_base.dtype != self.dtype:
            raise ValueError(
                f"Other Pauli expansion must have the same data type as the destination, got {other_base.dtype} and "
                f"{self.dtype}")
        if isinstance(other, PauliExpansionView):
            if other.base == self:
                raise ValueError("Cannot populate Pauli expansion from a view on itself")
            other_num_terms = other.end_index - other.start_index
        else:
            if other == self:
                raise ValueError("Cannot populate Pauli expansion from itself")
            other_num_terms = other.num_terms
            other = other.view()
        
        self._logger.info(f"Starting populate_from: {other_num_terms} terms")
        
        # Use GPU package for stream (fallback to "cuda" for CPU tensors)
        stream_package = self._package if self._package != "numpy" else "cuda"
        maybe_register_package(stream_package)
        stream_holder = nvmath_utils.get_or_create_stream(
            self._library_handle.device_id, stream, stream_package)
        
        timing = bool(self._logger.handlers)
        try:
            with nvmath_utils.cuda_call_ctx(stream_holder, self._blocking, timing) as (_, elapsed):
                cupp.pauli_expansion_populate_from_view(
                    int(self._library_handle), int(other), int(self), stream_holder.ptr)
        except cupp.cuPauliPropError as error:
            if error.status == cupp.Status.INSUFFICIENT_OUT_EXPANSION:
                # C checks only this process's capacity, before writing anything (population from tuples checks every
                # process's).
                raise ValueError(
                    f"Pauli expansion capacity is too small, required {other_num_terms} terms, "
                    f"got {self.capacity} terms") from error
            raise
        self._update_stamp += 1
        
        if elapsed.data is not None:
            self._logger.info(f"Populate completed in {elapsed.data:.3f} ms")
        else:
            self._logger.info("Populate completed")

    def _populate_from_terms(self, terms, stream) -> None:
        """Pack (pauli_string, qubit_indices, coeff) terms into this expansion; see :meth:`populate_from`."""
        # TODO: rank-local before a collective call, so it can hang the other ranks (see the module's top).
        # The C API reads these host arrays during the call, so they are kept alive until it returns.
        term_paulis, term_qubits, num_qubits_per_term, coeffs = self._flatten_terms(terms)
        num_terms = len(coeffs)

        self._logger.info(f"Starting populate_from: {num_terms} terms given as tuples")

        # Use GPU package for stream (fallback to "cuda" for CPU tensors)
        stream_package = self._package if self._package != "numpy" else "cuda"
        maybe_register_package(stream_package)
        stream_holder = nvmath_utils.get_or_create_stream(
            self._library_handle.device_id, stream, stream_package)

        timing = bool(self._logger.handlers)
        try:
            with nvmath_utils.cuda_call_ctx(stream_holder, self._blocking, timing) as (_, elapsed):
                cupp.pauli_expansion_populate_from_lists(
                    int(self._library_handle),
                    term_paulis.ctypes.data,
                    term_qubits.ctypes.data,
                    num_qubits_per_term.ctypes.data,
                    coeffs.ctypes.data,
                    num_terms,
                    int(self),
                    stream_holder.ptr)
        except cupp.cuPauliPropError as error:
            # Only a rejection of the arguments is sure to leave the views valid. Any other failure, on any process,
            # can follow C's invalidation of them (e.g. a CUDA error while overwriting).
            if error.status not in (cupp.Status.INVALID_VALUE, cupp.Status.INSUFFICIENT_OUT_EXPANSION):
                self._update_stamp += 1
            if error.status == cupp.Status.INSUFFICIENT_OUT_EXPANSION:
                # C checks every process's capacity before any process writes, so all of them raise this together.
                raise ValueError(
                    f"Pauli expansion capacity is too small on at least one process (this one has {num_terms} terms "
                    f"and capacity {self.capacity})") from error
            raise
        self._update_stamp += 1

        if elapsed.data is not None:
            self._logger.info(f"Populate completed in {elapsed.data:.3f} ms")
        else:
            self._logger.info("Populate completed")

    def _flatten_terms(self, terms):
        """
        Validate ``(pauli_string, qubit_indices, coeff)`` terms and flatten them into the host arrays (Paulis, qubits,
        per-term widths and coefficients) that the C API reads.
        """
        # A string or mapping is iterable but holds no such terms (e.g. a dictionary of Pauli strings to coefficients).
        if isinstance(terms, (str, bytes, Mapping)) or not isinstance(terms, Iterable):
            raise TypeError(
                "other must be a PauliExpansion, a PauliExpansionView or an iterable of "
                f"(pauli_string, qubit_indices, coeff) tuples, got {type(terms).__name__}.")

        # Validate each term up front, since the C API sees only the flattened lists, and flatten the terms into the
        # lists of Paulis, qubits and per-term widths it expects, gathering their coefficients.
        num_qubits = self.num_qubits
        term_paulis, term_qubits, num_qubits_per_term, values = [], [], [], []
        for term_index, term in enumerate(terms):
            if not isinstance(term, Sequence) or isinstance(term, (str, bytes)) or len(term) != 3:
                raise TypeError(
                    f"Term {term_index} must be a (pauli_string, qubit_indices, coeff) tuple, got {term!r}.")
            paulis, qubits, value = term
            # Name the term whose entry is not a sequence (e.g. the qubit of a single-qubit term, not in a list).
            try:
                if isinstance(paulis, (set, frozenset)):
                    raise TypeError
                paulis = list(paulis)
            except TypeError:
                raise TypeError(
                    f"The Pauli string of term {term_index} must be a string or a sequence of Pauli labels, "
                    f"got {paulis!r}.") from None
            try:
                if isinstance(qubits, (set, frozenset)):
                    raise TypeError
                qubits = _normalize_qubit_indices(qubits)
            except TypeError:
                raise TypeError(
                    f"The qubit indices of term {term_index} must be a sequence of integers, got {qubits!r}."
                ) from None
            if len(paulis) != len(qubits):
                raise ValueError(
                    f"The Pauli string and qubit indices of term {term_index} must have the same length, "
                    f"got {len(paulis)} and {len(qubits)}.")
            # A label that is not a string, even an unhashable one (e.g. a nested list), is unknown.
            unknown = [p for p in paulis if not isinstance(p, str) or p not in typemaps.PAULI_MAP]
            if unknown:
                raise ValueError(
                    f"The Pauli string of term {term_index} contains unknown Pauli label(s) {unknown}; "
                    "valid labels are 'I', 'X', 'Y' and 'Z'.")
            if any(q < 0 for q in qubits):
                raise ValueError(f"The qubit indices of term {term_index} must be non-negative, got {qubits}.")
            if any(q >= num_qubits for q in qubits):
                raise ValueError(
                    f"The qubit indices {qubits} of term {term_index} are out of range for a {num_qubits}-qubit "
                    f"expansion (valid range [0, {num_qubits})).")
            if len(set(qubits)) != len(qubits):
                raise ValueError(f"The qubit indices of term {term_index} must be unique, got {qubits}.")
            # Reject booleans, as _normalize_qubit_indices does for qubits, since NumPy would silently convert them,
            # and anything but a single value (e.g. a string or a list), which NumPy would not read as one number.
            if isinstance(value, (bool, np.bool_, str, bytes)) or value is None or np.ndim(value) != 0:
                raise TypeError(
                    f"The coefficient of term {term_index} must be an integer, real or complex number, got {value!r}.")
            term_paulis.extend(typemaps.PAULI_MAP[p] for p in paulis)
            term_qubits.extend(qubits)
            num_qubits_per_term.append(len(qubits))
            values.append(value)

        coeffs = np.asarray(values)  # raises TypeError for device arrays
        if coeffs.dtype.kind not in "iufc":
            raise TypeError(f"The coefficients must be integer, real or complex numbers, got dtype {coeffs.dtype}.")
        if not np.can_cast(coeffs.dtype, self.dtype, casting="same_kind"):
            raise TypeError(
                f"Coefficients of dtype {coeffs.dtype} cannot be converted to the expansion's dtype "
                f"{self.dtype} without changing their kind.")
        return (
            np.asarray(term_paulis, dtype=np.int32),
            np.asarray(term_qubits, dtype=np.int32),
            np.asarray(num_qubits_per_term, dtype=np.int32),
            np.ascontiguousarray(coeffs, dtype=self.dtype),
        )

    def view(
        self,
        start_index: int = 0,
        end_index: int = None,
        *,
        options: PauliExpansionOptions | dict | None = None,
    ) -> "PauliExpansionView":
        """
        Creates a non-owning view on a contiguous range of Pauli terms inside a Pauli operator expansion.

        In multi-process execution, the indices select from the calling
        process's local segment and are validated against its local term count.
        Different processes may select different local ranges.

        Args:
            start_index: The start index of the view (inclusive). If not specified, the view will start at the beginning of the Pauli expansion.
            end_index: The end index of the view (exclusive, one past the last element). If not specified, the view will end at the end of the currently valid terms in the Pauli expansion.
            options: Either a :class:`PauliExpansionOptions` object or a ``dict`` with matching keywords. If not
                provided, the view uses this expansion's allocator, memory limit and blocking mode. Fields left
                unset are resolved as described for :class:`PauliExpansionView`.

        Returns:
            A view on a contiguous range of Pauli terms inside a Pauli operator expansion. The view covers the range [start_index, end_index).
        """
        if end_index is None:
            end_index = self.num_terms
        elif end_index > self.num_terms:
            raise ValueError(f"End index must be less than or equal to the number of terms, got {end_index} and {self.num_terms}")
        return PauliExpansionView(
            self,
            start_index,
            end_index,
            options=options if options is not None else PauliExpansionOptions(
                allocator=self._workspace._allocator,
                memory_limit=self._workspace.memory_limit,
                blocking=self._blocking,
            ),
        )

    @property
    def storage_location(self) -> Literal["cpu", "gpu"]:
        """
        The storage location of the calling process's local expansion segment.
        """
        ret = cupp.pauli_expansion_get_storage_buffer(int(self._library_handle), int(self))
        storage_location = ret[-1]
        if storage_location == cupp.Memspace.HOST:
            return "cpu"
        elif storage_location == cupp.Memspace.DEVICE:
            return "gpu"
        else:
            raise ValueError(f"Invalid storage location: {storage_location}")

    # -------------------------------------------------------------------------
    # Convenience wrappers for PauliExpansionView compute methods
    # -------------------------------------------------------------------------

    def apply_operator(self,
                       operator: QuantumOperator,
                       truncation: Truncation | None = None,
                       expansion_out: Optional["PauliExpansion"] = None,
                       adjoint: bool = False,
                       sort_order: SortOrder | SortOrderLiteral = None,
                       keep_duplicates: bool = False,
                       rehearse: bool | None = None,
                       stream=None) -> "OperatorApplicationRehearsalInfo | PauliExpansion":
        """
        Applies a quantum operator to the Pauli expansion (out-of-place).

        This operation does not modify the input expansion; the result is written
        to a new or provided output expansion.

        This is a convenience method that creates a default view covering all terms
        and delegates to :meth:`PauliExpansionView.apply_operator`.

        In multi-process execution, the result and all rehearsed resource
        requirements are process-local. This operation is collective: all
        processes must use equivalent operators and the same ``adjoint``,
        ``truncation``, ``sort_order``, and ``keep_duplicates`` values. Completion includes
        communication needed for the local result but is not a separate
        cross-process barrier. See
        :meth:`PauliExpansionView.apply_operator` for the distributed semantics.

        Args:
            operator: The quantum operator to apply.
            truncation: Truncation strategy to apply (optional).
            expansion_out: The Pauli expansion to write the result to. If not provided,
                a new expansion will be allocated with the required capacity.
            adjoint: Whether to apply the adjoint of the operator (defaults to False).
            sort_order: Sort order for the output expansion. One of ``None`` or ``"internal"``
                (defaults to ``None``).
            keep_duplicates: Whether to keep duplicate Pauli strings in the output (defaults to False).
            rehearse: If True, only rehearse the operation. If None (default), automatically
                set to True for rehearsal expansions, False otherwise.
            stream: A stream object from the array package, a stream pointer (int), or None
                to use the package's current stream.

        Returns:
            If rehearse=True: A RehearsalInfo with the required resources.
            If rehearse=False: The output PauliExpansion.
        """
        if expansion_out is self:
            raise ValueError("expansion_out must not alias the input expansion (got expansion_out is self)")
        return self.view().apply_operator(
            operator=operator,
            truncation=truncation,
            expansion_out=expansion_out,
            adjoint=adjoint,
            sort_order=sort_order,
            keep_duplicates=keep_duplicates,
            rehearse=rehearse,
            stream=stream,
        )

    def trace_with_zero_state(
        self,
        rehearse: bool | None = None,
        stream=None,
    ) -> "RehearsalInfo | tuple[float | complex, float]":
        """
        Computes the trace of the Pauli expansion with the zero state ``|0...0>``.

        This computes :math:`\\langle 0 | \\rho | 0 \\rangle` where :math:`\\rho` is the operator
        represented by this Pauli expansion and :math:`|0\\rangle = |0...0\\rangle` is the
        all-zeros computational basis state.

        This is a convenience method that creates a default view covering all terms
        and delegates to :meth:`PauliExpansionView.trace_with_zero_state`.

        In multi-process execution, this is a collective operation over the
        full distributed expansion and returns the same global result on every
        process. Rehearsed workspace requirements remain process-local.

        Args:
            rehearse: If True, only rehearse the operation to determine resource requirements.
                If None (default), automatically set to True for rehearsal expansions,
                False otherwise.
            stream: A stream object from the array package, a stream pointer (int), or None
                to use the package's current stream.

        Returns:
            If rehearse=True: A :class:`RehearsalInfo` with the required workspace sizes.
            If rehearse=False: A tuple ``(trace_significand, trace_exponent)`` where
            ``trace = trace_significand * pow(2, trace_exponent)``.

        Raises:
            RuntimeError: If the base expansion is a rehearsal expansion and rehearse=False.
        """
        return self.view().trace_with_zero_state(rehearse=rehearse, stream=stream)

    def product_trace(
        self,
        other: "PauliExpansion | PauliExpansionView",
        adjoint: bool = False,
        rehearse: bool | None = None,
        stream=None,
    ) -> "RehearsalInfo | tuple[float | complex, float]":
        """
        Computes the product trace Tr(self^† * other) or Tr(self * other) with another Pauli expansion.

        This is a convenience method that creates default views covering all terms
        and delegates to :meth:`PauliExpansionView.product_trace`.

        In multi-process execution, this is a collective operation over both
        full distributed expansions and returns the same global result on every
        process. Both expansions must be globally deduplicated. Rehearsed
        workspace requirements remain process-local.

        Args:
            other: The other Pauli expansion (or view) to compute the product trace with.
            adjoint: If True, computes Tr(self^† * other). If False, computes Tr(self * other). Defaults to False.
            rehearse: If True, only rehearse the operation. If None (default), automatically
                set to True for rehearsal expansions, False otherwise.
            stream: A stream object from the array package, a stream pointer (int), or None
                to use the package's current stream.

        Returns:
            If rehearse=True: A RehearsalInfo with the required resources.
            If rehearse=False: A tuple ``(trace_significand, trace_exponent)`` where
            ``trace = trace_significand * pow(2, trace_exponent)``.
        """
        other_view = other if isinstance(other, PauliExpansionView) else other.view()
        return self.view().product_trace(
            other=other_view,
            adjoint=adjoint,
            rehearse=rehearse,
            stream=stream,
        )

    def sort(
        self,
        expansion_out: Optional["PauliExpansion"] = None,
        sort_order: SortOrder | SortOrderLiteral = "internal",
        rehearse: bool | None = None,
        stream=None,
    ) -> "RehearsalInfo | PauliExpansion":
        """
        Sorts the Pauli expansion by the specified sorting order (out-of-place).

        This operation does not modify the input expansion; the result is written
        to a new or provided output expansion.

        This is a convenience method that creates a default view covering all terms
        and delegates to :meth:`PauliExpansionView.sort`.

        In multi-process execution, sorting is process-local and does not
        establish a global order. Every process must use the same
        ``sort_order``.

        Args:
            expansion_out: The Pauli expansion to write the sorted result to. If not provided,
                a new expansion will be allocated with the required capacity.
            sort_order: Sort order to apply. One of ``"internal"`` or ``"little_endian_ascending"``
                (defaults to ``"internal"``). Note: ``None`` and :attr:`SortOrder.NONE` are
                not valid for sort operations.
            rehearse: If True, only rehearse the operation. If None (default), automatically
                set to True for rehearsal expansions, False otherwise.
            stream: A stream object from the array package, a stream pointer (int), or None
                to use the package's current stream.

        Returns:
            If rehearse=True: A RehearsalInfo with the required resources.
            If rehearse=False: The output PauliExpansion.
        """
        if expansion_out is self:
            raise ValueError("expansion_out must not alias the input expansion (got expansion_out is self)")
        return self.view().sort(
            expansion_out=expansion_out,
            sort_order=sort_order,
            rehearse=rehearse,
            stream=stream,
        )

    def deduplicate(
        self,
        expansion_out: Optional["PauliExpansion"] = None,
        sort_order: SortOrder | SortOrderLiteral = None,
        rehearse: bool | None = None,
        stream=None,
    ) -> "RehearsalInfo | PauliExpansion":
        """
        Deduplicates the Pauli expansion (out-of-place).

        Removes duplicate Pauli strings and sums their coefficients. This operation
        does not modify the input expansion; the result is written to a new or
        provided output expansion.

        This is a convenience method that creates a default view covering all terms
        and delegates to :meth:`PauliExpansionView.deduplicate`.

        In multi-process execution, duplicates are removed globally, including
        across processes. This operation is collective, but its completion does
        not imply a separate cross-process barrier. Deduplication may
        redistribute terms and increase one process's local term count. Every
        process must use the same ``sort_order``.

        Args:
            expansion_out: The Pauli expansion to write the deduplicated result to. If not provided,
                a new expansion will be allocated with the required capacity.
            sort_order: Sort order for the output expansion. One of ``None`` or ``"internal"``
                (defaults to ``None``).
            rehearse: If True, only rehearse the operation. If None (default), automatically
                set to True for rehearsal expansions, False otherwise.
            stream: A stream object from the array package, a stream pointer (int), or None
                to use the package's current stream.

        Returns:
            If rehearse=True: A RehearsalInfo with the required resources.
            If rehearse=False: The output PauliExpansion.
        """
        if expansion_out is self:
            raise ValueError("expansion_out must not alias the input expansion (got expansion_out is self)")
        return self.view().deduplicate(
            expansion_out=expansion_out,
            sort_order=sort_order,
            rehearse=rehearse,
            stream=stream,
        )

    def truncate(
        self,
        expansion_out: Optional["PauliExpansion"] = None,
        truncation: Truncation | None = None,
        rehearse: bool | None = None,
        stream=None,
    ) -> "RehearsalInfo | PauliExpansion":
        """
        Truncates the Pauli expansion based on the given truncation strategy (out-of-place).

        This operation does not modify the input expansion; the result is written
        to a new or provided output expansion.

        This is a convenience method that creates a default view covering all terms
        and delegates to :meth:`PauliExpansionView.truncate`.

        In multi-process execution, each process truncates its local terms
        independently. Every process must use the same truncation strategy.
        Blocking completion applies only on the calling process.

        Args:
            expansion_out: The Pauli expansion to write the truncated result to. If not provided,
                a new expansion will be allocated with the required capacity.
            truncation: Truncation strategy to apply (optional).
            rehearse: If True, only rehearse the operation. If None (default), automatically
                set to True for rehearsal expansions, False otherwise.
            stream: A stream object from the array package, a stream pointer (int), or None
                to use the package's current stream.

        Returns:
            If rehearse=True: A RehearsalInfo with the required resources.
            If rehearse=False: The output PauliExpansion.
        """
        if expansion_out is self:
            raise ValueError("expansion_out must not alias the input expansion (got expansion_out is self)")
        return self.view().truncate(
            expansion_out=expansion_out,
            truncation=truncation,
            rehearse=rehearse,
            stream=stream,
        )

    # ------------------------------------------------------------------
    # Backward differentiation convenience methods
    # ------------------------------------------------------------------

    def trace_with_zero_state_backward_diff(
        self,
        cotangent_trace,
        cotangent_trace_exponent,
        /,
        cotangent_expansion: "PauliExpansion | None" = None,
        rehearse: bool | None = None,
        stream=None,
    ) -> "TraceBackwardRehearsalInfo | PauliExpansion":
        """Backward pass for :meth:`trace_with_zero_state`.

        Convenience method that creates a default view and delegates to
        :meth:`PauliExpansionView.trace_with_zero_state_backward_diff`.

        .. warning::
            This method does not presently support multi-process execution.

        Args:
            cotangent_trace: Scalar cotangent :math:`\\tilde{t} = dL/dt`.
            cotangent_trace_exponent: Scalar cotangent for the trace-exponent
                output.
            cotangent_expansion: Pre-allocated expansion to receive coefficient
                cotangents, or ``None`` to auto-allocate. It must not be this expansion.
            rehearse: If True, only rehearse.
            stream: Stream object, pointer, or None.

        Returns:
            If ``rehearse=True``: a :class:`TraceBackwardRehearsalInfo`.
            If ``rehearse=False``: the cotangent :class:`PauliExpansion`.
        """
        return self.view().trace_with_zero_state_backward_diff(
            cotangent_trace,
            cotangent_trace_exponent,
            cotangent_expansion=cotangent_expansion,
            rehearse=rehearse,
            stream=stream,
        )

    def product_trace_backward_diff(
        self,
        other: "PauliExpansion | PauliExpansionView",
        cotangent_trace,
        cotangent_trace_exponent,
        /,
        cotangent_expansion1: "PauliExpansion | None" = None,
        cotangent_expansion2: "PauliExpansion | None" = None,
        adjoint: bool = False,
        rehearse: bool | None = None,
        stream=None,
    ) -> "ProductTraceBackwardRehearsalInfo | tuple[PauliExpansion, PauliExpansion]":
        """Backward pass for :meth:`product_trace`.

        Convenience method that creates default views and delegates to
        :meth:`PauliExpansionView.product_trace_backward_diff`.

        .. warning::
            This method does not presently support multi-process execution.

        Args:
            other: The other Pauli expansion (or view).
            cotangent_trace: Scalar cotangent.
            cotangent_trace_exponent: Scalar cotangent for the trace-exponent
                output.
            cotangent_expansion1: Receives cotangents for ``self``, or ``None``
                to auto-allocate.
            cotangent_expansion2: Receives cotangents for ``other``, or ``None``
                to auto-allocate. Must not be the same expansion as *cotangent_expansion1*.
            adjoint: Must match the forward call.
            rehearse: If True, only rehearse.
            stream: Stream object, pointer, or None.

        Returns:
            If ``rehearse=True``: a :class:`ProductTraceBackwardRehearsalInfo`.
            If ``rehearse=False``: a tuple ``(cotangent_expansion1, cotangent_expansion2)``.
        """
        other_view = other if isinstance(other, PauliExpansionView) else other.view()
        return self.view().product_trace_backward_diff(
            other_view,
            cotangent_trace,
            cotangent_trace_exponent,
            cotangent_expansion1=cotangent_expansion1,
            cotangent_expansion2=cotangent_expansion2,
            adjoint=adjoint,
            rehearse=rehearse,
            stream=stream,
        )

    def apply_operator_backward_diff(
        self,
        operator: QuantumOperator,
        cotangent_out: "PauliExpansionView",
        truncation: Truncation | None = None,
        cotangent_in: Optional["PauliExpansion"] = None,
        param_grads_out: "np.ndarray | None" = None,
        adjoint: bool = False,
        sort_order: "SortOrder | SortOrderLiteral" = None,
        keep_duplicates: bool = False,
        rehearse: bool | None = None,
        stream=None,
    ) -> "OperatorApplicationRehearsalInfo | tuple[PauliExpansion, np.ndarray | None]":
        """Backward pass for :meth:`apply_operator`.

        Convenience method that creates a default view and delegates to
        :meth:`PauliExpansionView.apply_operator_backward_diff`.

        .. warning::
            This method does not presently support multi-process execution.

        Args:
            operator: The quantum operator (must match the forward call).
            cotangent_out: Cotangent of the forward output.
            truncation: Must match the forward call.
            cotangent_in: Pre-allocated expansion for the input cotangent, or None.
                It must not be this expansion or the one *cotangent_out* is based on.
            param_grads_out: A writeable numpy array to accumulate parameter gradients into
                (shape ``(operator.num_differentiable_params,)`` and the coefficient
                dtype), or ``None`` to auto-allocate one.
            adjoint: Must match the forward call.
            sort_order: Sort order for the cotangent expansion.
            keep_duplicates: Whether duplicates are allowed.
            rehearse: If True, only rehearse.
            stream: Stream object, pointer, or None.

        Returns:
            If ``rehearse=True``: an :class:`OperatorApplicationRehearsalInfo`.
            If ``rehearse=False``: a tuple ``(cotangent_in, param_grads)`` where
            *cotangent_in* is the input cotangent :class:`PauliExpansion` and
            *param_grads* is a numpy array of parameter gradients (or ``None``
            for non-differentiable operators).
        """
        return self.view().apply_operator_backward_diff(
            operator=operator,
            cotangent_out=cotangent_out,
            truncation=truncation,
            cotangent_in=cotangent_in,
            param_grads_out=param_grads_out,
            adjoint=adjoint,
            sort_order=sort_order,
            keep_duplicates=keep_duplicates,
            rehearse=rehearse,
            stream=stream,
        )


class PauliExpansionView:
    """
    A view on a contiguous range of Pauli terms inside a Pauli operator expansion.

    In multi-process execution, a view selects a range from the calling
    process's local expansion segment. Different processes may use different
    local ranges.

    Args:
        pauli_expansion: The Pauli expansion.
        start_index: The process-local start index of the view.
        end_index: The process-local end index of the view.
        options: Either a :class:`PauliExpansionOptions` object or a ``dict`` with
            matching keywords (``allocator``, ``memory_limit``, ``blocking``). An unset
            ``blocking`` uses the expansion's mode, while ``allocator`` and ``memory_limit``
            take the :class:`PauliExpansionOptions` defaults. :meth:`PauliExpansion.view`
            without ``options`` copies all three from the expansion.
    """
    def __init__(
        self,
        pauli_expansion: PauliExpansion,
        start_index: int,
        end_index: int,
        *,
        options: PauliExpansionOptions | dict | None = None,
    ):
        self._pauli_expansion = pauli_expansion
        self._start_index = start_index
        self._end_index = end_index
        self._library_handle = pauli_expansion._library_handle
        self._ptr : int | None= cupp.pauli_expansion_create_contiguous_view(
            int(self._library_handle),
            int(self._pauli_expansion),
            self._start_index,
            self._end_index
        )
        self._library_handle.logger.debug(f"C API cupaulipropPauliExpansionCreateContiguousView returned ptr={self._ptr}")
        try:
            self._update_stamp = self.base._update_stamp
            options = nvmath_utils.check_or_create_options(PauliExpansionOptions, options, "pauli expansion options")
            # Create allocator based on base expansion's array package (use "cuda" as fallback for CPU tensors)
            allocator_package = self.base.package if self.base.package != "numpy" else "cuda"
            if options.allocator is not None:
                allocator = options.allocator
            else:
                maybe_register_package(allocator_package)
                allocator = nvmath_memory._MEMORY_MANAGER[allocator_package](
                    self._library_handle.device_id, self._library_handle._logger)
            self._workspace = Workspace(self._library_handle, allocator, options.memory_limit)
            self._blocking = options.blocking if options.blocking is not None else pauli_expansion._blocking
            self._last_compute_event = None
            # Register cleanup finalizer for safe resource release
            self._finalizer = register_finalizer(
                self, cupp.destroy_pauli_expansion_view, self._ptr, self._logger, "PauliExpansionView")
        except Exception:
            cupp.destroy_pauli_expansion_view(self._ptr)
            self._ptr = None
            raise
        self._logger.debug(f"PauliExpansionView created: range [{start_index}, {end_index})")

    @property
    def _logger(self):
        """Internal logger accessor, delegates to the library handle's logger."""
        return self._library_handle.logger

    @property
    def is_valid(self) -> bool:
        """
        Whether the view is valid.

        A view becomes invalid if the library performs a mutating operation on the underlyingPauli expansion after the view was created.
        """
        if int(self._library_handle) == 0:
            return False
        elif int(self._pauli_expansion) == 0:
            return False
        elif int(self) == 0:
            return False
        elif self._update_stamp != self.base._update_stamp:
            return False
        else:
            return True

    def _check_operand_compatible(self, operand: "PauliExpansion | PauliExpansionView", name: str) -> None:
        """Validate that a user-provided expansion operand is compatible with this view
        (same num_qubits / encoding / dtype / LibraryHandle / storage location) before its C
        descriptor is passed into a call bound to this view's handle. Mixing operands
        across handles/devices, storage locations, or dtypes is undefined behavior at
        the C layer, so reject it early with a clear error. A view operand whose base
        was mutated after it was created (``is_valid`` False) is likewise rejected, so a
        stale view is not silently forwarded to C. A rehearsal expansion has placeholder
        host buffers, so the storage location is not compared when either side is one:
        rehearsing needs no buffers, and computing with one is refused by the caller."""
        if isinstance(operand, PauliExpansionView) and not operand.is_valid:
            raise ValueError(
                f"{name} is a stale PauliExpansionView (its base expansion was mutated "
                f"after the view was created); recreate it with base.view(...)."
            )
        base = operand.base if isinstance(operand, PauliExpansionView) else operand
        if base.num_qubits != self.base.num_qubits:
            raise ValueError(
                f"{name} must have the same number of qubits as the view, got {base.num_qubits} and "
                f"{self.base.num_qubits}")
        if base.pauli_encoding != self.base.pauli_encoding:
            raise ValueError(
                f"{name} must have the same Pauli encoding as the view, got "
                f"{base.pauli_encoding.name} and {self.base.pauli_encoding.name}"
            )
        if base.dtype != self.base.dtype:
            raise ValueError(f"{name} must have the same data type as the view, got {base.dtype} and {self.base.dtype}")
        if base._library_handle != self.base._library_handle:
            raise ValueError(f"{name} must share the same LibraryHandle/device as the view; transfer it with .to(...) first.")
        if base._is_rehearsal or self.base._is_rehearsal:
            return
        if base.storage_location != self.base.storage_location:
            raise ValueError(
                f"{name} must be on the same storage location as the view, got {base.storage_location} and "
                f"{self.base.storage_location}; transfer it with .to(...) first.")

    def _check_output_compatible(self, expansion_out: "PauliExpansion", name: str) -> None:
        """:meth:`_check_operand_compatible` for an output buffer. Outputs are only written when
        computing, so a rehearsal expansion (placeholder buffers) is refused."""
        if expansion_out._is_rehearsal:
            raise RuntimeError(
                f"Cannot write {name} into a rehearsal expansion. "
                "Create a non-rehearsal expansion using rehearsal_expansion.from_empty(...)."
            )
        self._check_operand_compatible(expansion_out, name)

    @property
    def start_index(self) -> int:
        """
        The process-local start index (inclusive) of the view.
        """
        return self._start_index
    
    @property
    def end_index(self) -> int:
        """
        The process-local end index (exclusive) of the view.
        """
        return self._end_index

    @property
    def base(self) -> PauliExpansion:
        """
        The Pauli expansion that this view is based on.
        """
        return self._pauli_expansion

    @property
    def is_sorted(self) -> bool:
        """
        Returns whether the underlying Pauli expansion has a global sort order.
        
        Note: This reflects the sort status of the entire base expansion, not just the view's range.
        In multi-process execution, rank-local sorting alone returns ``False``.
        """
        return self.base.is_sorted

    @property
    def sort_order(self) -> SortOrderLiteral:
        """
        Returns the global sort order of the underlying Pauli expansion.
        
        Note: This reflects the sort order of the entire base expansion, not just the view's range.
        In multi-process execution, rank-local sorting alone is reported as
        ``None``.
        
        Returns:
            ``None``, ``"internal"``, or ``"little_endian_ascending"``.
        """
        return self.base.sort_order

    @property
    def pauli_encoding(self) -> PauliEncoding:
        """
        The packed Pauli encoding of the underlying expansion.
        """
        return self.base.pauli_encoding

    def _allocate_expansion(
        self,
        num_terms: int,
        sort_order: SortOrder | SortOrderLiteral = None,
        has_duplicates: bool = True,
        stream=None,
    ) -> PauliExpansion:
        """
        Allocates a new PauliExpansion with the specified capacity.
        
        The allocation uses the tensor wrapper's empty method, which delegates to the
        array package's native allocator (e.g., cupy.cuda.alloc, torch.empty).
        Users can customize allocation by configuring their package's allocator.
        
        Args:
            num_terms: The number of terms the expansion should be able to hold.
            sort_order: The sort order of the expansion (defaults to ``None``).
            has_duplicates: Whether the expansion may contain duplicates (defaults to True).
            stream: Optional stream for allocation.
            
        Returns:
            A new PauliExpansion with the specified capacity.
            
        Raises:
            RuntimeError: If the base expansion is on CPU (numpy arrays).
        """
        num_qubits = self.base.num_qubits
        dtype = self.base.dtype
        device_id = self._library_handle.device_id
        backend = self.base.package
        if backend == "numpy":
            raise RuntimeError(
                "Cannot allocate expansion: base expansion is on CPU. "
                "Transfer to GPU first using .to(device, package=...)")
        # A zero-term result still needs one aligned slot. create_pauli_expansion rejects a zero-size buffer.
        num_terms = max(int(num_terms), 1)
        # Get the tensor holder type for the backend
        tensor_type = tensor_wrapper._TENSOR_TYPES[backend]
        
        # Calculate buffer shapes
        ints_per_string = cupp.get_num_packed_integers_per_pauli_string(num_qubits)
        packed_paulis_shape = (num_terms, ints_per_string)
        coefs_shape = (num_terms,)
        
        # Allocate tensors using the package's native allocator
        maybe_register_package(backend)
        stream_holder = nvmath_utils.get_or_create_stream(device_id, stream, backend)
        packed_paulis_holder = tensor_type.empty(
            packed_paulis_shape, device_id=device_id, dtype="uint64", stream_holder=stream_holder
        )
        coefs_holder = tensor_type.empty(
            coefs_shape, device_id=device_id, dtype=dtype, stream_holder=stream_holder
        )
        
        return PauliExpansion(
            self._library_handle,
            num_qubits,
            0,  # num_terms starts at 0, capacity is determined by buffer size
            packed_paulis_holder,
            coefs_holder,
            sort_order=sort_order,
            has_duplicates=has_duplicates,
            pauli_encoding=self.base.pauli_encoding,
            options=PauliExpansionOptions(
                allocator=self._workspace._allocator,
                memory_limit=self._workspace.memory_limit,
                blocking=self._blocking,
            ),
        )

    def apply_operator(self,
                       operator: QuantumOperator,
                       truncation: Truncation | None = None,
                       expansion_out: Optional["PauliExpansion"] = None,
                       adjoint: bool = False,
                       sort_order: SortOrder | SortOrderLiteral = None,
                       keep_duplicates: bool = False,
                       rehearse: bool | None = None,
                       stream = None) -> OperatorApplicationRehearsalInfo | PauliExpansion:
        """
        Applies a quantum operator to the Pauli expansion view.

        The truncation is applied during operator application.
        
        If ``rehearse=True``, only the prepare phase is executed to determine resource requirements.

        In multi-process execution, ``expansion_out`` receives the calling
        process's local result, and rehearsed capacity and workspace
        requirements are process-local. This operation is collective: all
        processes must use equivalent operators and the same ``adjoint``,
        ``truncation``, ``sort_order``, and ``keep_duplicates`` values.
        ``sort_order`` describes local ordering, while
        ``keep_duplicates=False`` guarantees global deduplication. Duplicate
        coefficients are combined across processes before truncation; when
        duplicates are kept, truncation is process-local. Completion includes
        communication needed for the local result but is not a separate
        cross-process barrier. Very unlikely load imbalances can require more
        local capacity than rehearsal reports.
        
        Args:
            operator: The quantum operator to apply.
            truncation: Truncation strategy to apply (optional).
            expansion_out: The Pauli expansion to write the result to. If not provided,
                a new expansion will be allocated with the required capacity.
            adjoint: Whether to apply the adjoint of the operator (defaults to False).
            sort_order: Sort order for the output expansion. One of ``None`` or ``"internal"``
                (defaults to ``None``).
            keep_duplicates: Whether to keep duplicate Pauli strings in the output (defaults to False).
            rehearse: If True, only rehearse the operation. If None (default), automatically
                set to True for rehearsal expansions, False otherwise.
            stream: A stream object from the array package, a stream pointer (int), or None
                to use the package's current stream.
            
        Returns:
            If rehearse=True: A RehearsalInfo with the required resources.
            If rehearse=False: The output PauliExpansion.
        
        Raises:
            RuntimeError: If the base expansion is a rehearsal expansion and rehearse=False.
        """
        if expansion_out is self.base:
            raise ValueError("expansion_out must not alias the input expansion (got expansion_out is view.base)")
        # Resolve rehearse default based on base expansion's rehearsal status
        if rehearse is None:
            rehearse = self.base._is_rehearsal
        if self.base._is_rehearsal and not rehearse:
            raise RuntimeError(
                "Cannot perform computation on a rehearsal expansion. "
                "Create a non-rehearsal expansion using rehearsal_expansion.from_empty(...) or use rehearse=True."
            )
        
        self._logger.info(
            f"Starting apply_operator: operator={operator}, adjoint={adjoint}, "
            f"sort_order={sort_order}, rehearse={rehearse}"
        )
        
        stream_package = self.base._package if self.base._package != "numpy" else "cuda"
        maybe_register_package(stream_package)
        stream_holder = nvmath_utils.get_or_create_stream(
            self._library_handle.device_id, stream, stream_package)
        
        truncation_strategies = create_truncation_strategies(truncation)
        cupp_sort_order = sort_order_to_cupp(sort_order)

        # Re-check the operator's current qubit indices (type, sign, uniqueness) and their range.
        operator._validate_against_num_qubits(self.base.num_qubits)

        with operator._as_c_operator(self._library_handle) as operator_ptr:
            # Prepare phase
            self._logger.debug("Preparing operator application...")
            pauli_bytes, coef_size = cupp.pauli_expansion_view_prepare_operator_application(
                int(self._library_handle),
                int(self),
                operator_ptr,
                int(adjoint),
                int(cupp_sort_order),
                int(keep_duplicates),
                len(truncation_strategies),
                convert_truncation_strategies(truncation_strategies),
                self._workspace.memory_limit,
                int(self._workspace))
            
            device_ws, host_ws = self._workspace.get_required_sizes()
            # Avoid accessing .coeffs for package="cuda" (buffers are intentionally not user-exposed).
            num_terms = coef_size // self.base._coefs.itemsize
            self._logger.debug(f"Prepare complete: required {num_terms} terms, device_ws={device_ws}, host_ws={host_ws}")
            
            if rehearse:
                self._logger.info(f"Rehearsal complete: {num_terms} terms required")
                return OperatorApplicationRehearsalInfo(device_ws, host_ws, num_terms)
            
            # Compute phase - allocate expansion_out if not provided
            if expansion_out is None:
                self._logger.debug(f"Allocating output expansion with capacity {num_terms}")
                expansion_out = self._allocate_expansion(num_terms)
            else:
                self._check_output_compatible(expansion_out, "expansion_out")
                # TODO: rank-local between collective calls, so it can hang the other ranks (see the module's top).
                if expansion_out.capacity < num_terms:
                    raise ValueError(
                        f"Expansion out capacity is too small, required {num_terms} terms, "
                        f"got {expansion_out.capacity} terms")
            
            timing = bool(self._logger.handlers)
            with self._workspace.scratch_context(device_ws, host_ws, stream_holder) as (_, _dev_buf, _host_buf):
                with nvmath_utils.cuda_call_ctx(stream_holder, self._blocking, timing) as (self._last_compute_event, elapsed):
                    cupp.pauli_expansion_view_compute_operator_application(
                        int(self._library_handle),
                        int(self),
                        int(expansion_out),
                        operator_ptr,
                        int(adjoint),
                        int(cupp_sort_order),
                        int(keep_duplicates),
                        len(truncation_strategies),
                        convert_truncation_strategies(truncation_strategies),
                        int(self._workspace),
                        stream_holder.ptr
                    )
                expansion_out._update_stamp += 1
                if elapsed.data is not None:
                    self._logger.info(
                        f"Operator application completed in {elapsed.data:.3f} ms, "
                        f"output has {expansion_out.num_terms} terms")
                else:
                    self._logger.info(f"Operator application completed, output has {expansion_out.num_terms} terms")
                
                return expansion_out

    def __int__(self) -> int:
        """
        Returns the pointer to the Pauli expansion view.
        """
        if self._ptr is None:
            return 0
        else:
            return self._ptr
    
    @property
    def num_terms(self) -> int:
        """
        The number of terms in the calling process's local view.
        """
        return cupp.pauli_expansion_view_get_num_terms(int(self._library_handle), self._ptr)
    
    @property
    def storage_location(self) -> Literal["cpu", "gpu"]:
        """
        The storage location of the calling process's local view.

        Returns:
            Either ``"cpu"`` or ``"gpu"``. This is inherited from the base expansion.
        """
        return self.base.storage_location
    
    def _term(self, term_index: int):
        """
        The Pauli term at the specified index.
        """
        return cupp.pauli_expansion_view_get_term(int(self._library_handle), self._ptr, term_index)

    def trace_with_zero_state(
        self,
        rehearse: bool | None = None,
        stream=None,
    ) -> RehearsalInfo | tuple[float | complex, float]:
        """
        Computes the trace of the Pauli expansion view with the zero state ``|0...0>``.

        This computes :math:`\\langle 0 | \\rho | 0 \\rangle` where :math:`\\rho` is the operator
        represented by the terms in this view and :math:`|0\\rangle = |0...0\\rangle` is the
        all-zeros computational basis state.

        In multi-process execution, this is a collective operation that
        combines all process-local contributions and returns the same global
        result on every process. Rehearsed workspace requirements are local to
        the calling process.

        Args:
            rehearse: If True, only rehearse the operation to determine resource requirements.
                If None (default), automatically set to True for rehearsal expansions,
                False otherwise.
            stream: A stream object from the array package, a stream pointer (int), or None
                to use the package's current stream.

        Returns:
            If rehearse=True: A :class:`RehearsalInfo` with the required workspace sizes.
            If rehearse=False: A tuple ``(trace_significand, trace_exponent)`` where
            ``trace = trace_significand * pow(2, trace_exponent)``.

        Raises:
            RuntimeError: If the base expansion is a rehearsal expansion and rehearse=False.
        """
        # Resolve rehearse default based on base expansion's rehearsal status
        if rehearse is None:
            rehearse = self.base._is_rehearsal
        if self.base._is_rehearsal and not rehearse:
            raise RuntimeError(
                "Cannot perform computation on a rehearsal expansion. "
                "Create a non-rehearsal expansion using rehearsal_expansion.from_empty(...) or use rehearse=True."
            )
        
        self._logger.info(f"Starting trace_with_zero_state: {self.base.num_terms} terms, rehearse={rehearse}")
        
        stream_package = self.base.package if self.base.package != "numpy" else "cuda"
        maybe_register_package(stream_package)
        stream_holder = nvmath_utils.get_or_create_stream(
            self._library_handle.device_id, stream, stream_package)

        # Prepare workspace
        self._logger.debug("Preparing trace computation...")
        cupp.pauli_expansion_view_prepare_trace_with_zero_state(
            int(self._library_handle),
            int(self),
            self._workspace.memory_limit,
            int(self._workspace))
        
        device_ws, host_ws = self._workspace.get_required_sizes()
        self._logger.debug(f"Prepare complete: device_ws={device_ws}, host_ws={host_ws}")
        
        if rehearse:
            self._logger.info("Rehearsal complete for trace_with_zero_state")
            return RehearsalInfo(device_ws, host_ws)
        
        # Compute phase
        timing = bool(self._logger.handlers)
        with self._workspace.scratch_context(device_ws, host_ws, stream_holder) as (_, _dev_buf, _host_buf):
            # Allocate output buffers on host: trace significand and base-2 exponent.
            trace_significand_buffer = np.zeros(1, dtype=self.base.dtype)
            trace_exponent_buffer = np.zeros(1, dtype=np.float64)

            with nvmath_utils.cuda_call_ctx(stream_holder, self._blocking, timing) as (self._last_compute_event, elapsed):
                cupp.pauli_expansion_view_compute_trace_with_zero_state(
                    int(self._library_handle),
                    int(self),
                    trace_significand_buffer.ctypes.data,
                    trace_exponent_buffer.ctypes.data,
                    int(self._workspace),
                    stream_holder.ptr)
            # The Python return value is this host buffer. Non-blocking mode does not
            # wait for the compute stream, so a later caller sync would be too late.
            if not self._blocking:
                stream_holder.obj.sync()
        
        if elapsed.data is not None:
            self._logger.info(f"Trace computation completed in {elapsed.data:.3f} ms")
        else:
            self._logger.info("Trace computation completed")
        
        return (trace_significand_buffer[0].item(), float(trace_exponent_buffer[0]))
    

    def product_trace(
        self,
        other: "PauliExpansionView",
        adjoint: bool = False,
        rehearse: bool | None = None,
        stream=None,
    ) -> RehearsalInfo | tuple[float | complex, float]:
        """
        Computes the product trace Tr(self^† * other) or Tr(self * other) of two Pauli expansion views.
        
        This function computes the trace of the product of two Pauli operators by:
        1. Concatenating both views into workspace memory
        2. Sorting the combined terms by Pauli strings
        3. Identifying Pauli strings that appear exactly twice (once in each expansion)
        4. Multiplying the coefficients of matching pairs (with optional adjoint) and summing them
        
        If ``rehearse=True``, only the prepare phase is executed to determine resource requirements.

        In multi-process execution, both input views must be globally
        deduplicated. This collective operation combines all process-local
        contributions and returns the same global result on every process.
        Rehearsed workspace requirements are process-local; very unlikely
        redistribution imbalances can require more workspace at compute time.
        
        Args:
            other: The other Pauli expansion view to compute the product trace with.
            adjoint: If True, computes Tr(self^† * other) by taking the complex conjugate of 
                coefficients from self. If False, computes Tr(self * other). Defaults to False.
            rehearse: If True, only rehearse the operation. If None (default), automatically
                set to True if either expansion is a rehearsal expansion, False otherwise.
            stream: A stream object from the array package, a stream pointer (int), or None
                to use the package's current stream.
        
        Returns:
            If rehearse=True: A RehearsalInfo with the required resources.
            If rehearse=False: A tuple ``(trace_significand, trace_exponent)`` where
            ``trace = trace_significand * pow(2, trace_exponent)``.
        
        Raises:
            ValueError: If the views have different numbers of qubits, Pauli encodings, or data types.
            RuntimeError: If either expansion is a rehearsal expansion and rehearse=False.
        """
        # Resolve rehearse default: True if either base expansion is a rehearsal expansion
        if rehearse is None:
            rehearse = self.base._is_rehearsal or other.base._is_rehearsal
        if not rehearse:
            if self.base._is_rehearsal:
                raise RuntimeError(
                    "Cannot perform computation on a rehearsal expansion. "
                    "Create a non-rehearsal expansion using rehearsal_expansion.from_empty(...) or use rehearse=True."
                )
            if other.base._is_rehearsal:
                raise RuntimeError(
                    "Cannot perform computation with a rehearsal expansion. "
                    "Create a non-rehearsal expansion using rehearsal_expansion.from_empty(...) or use rehearse=True."
                )
        
        self._logger.info(
            f"Starting product_trace: {self.base.num_terms} x {other.base.num_terms} terms, adjoint={adjoint}, "
            f"rehearse={rehearse}")
        
        stream_package = self.base.package if self.base.package != "numpy" else "cuda"
        maybe_register_package(stream_package)
        stream_holder = nvmath_utils.get_or_create_stream(
            self._library_handle.device_id, stream, stream_package)
        
        # Validate that both views have matching shape, encoding, and data type.
        if self.base.num_qubits != other.base.num_qubits:
            raise ValueError(f"Views must have the same number of qubits, got {self.base.num_qubits} and {other.base.num_qubits}")
        if self.base.pauli_encoding != other.base.pauli_encoding:
            raise ValueError(
                "Views must have the same Pauli encoding, got "
                f"{self.base.pauli_encoding.name} and {other.base.pauli_encoding.name}"
            )
        if self.base.dtype != other.base.dtype:
            raise ValueError(f"Views must have the same data type, got {self.base.dtype} and {other.base.dtype}")
        if self.base._library_handle != other.base._library_handle:
            raise ValueError("product_trace operands must share the same LibraryHandle/device; transfer one with .to(...) first.")
        # A rehearsal expansion has placeholder host buffers and no storage location to compare.
        if (not (self.base._is_rehearsal or other.base._is_rehearsal)
                and self.base.storage_location != other.base.storage_location):
            raise ValueError(
                f"product_trace operands must be on the same storage location, got "
                f"{self.base.storage_location} and {other.base.storage_location}; transfer one with .to(...) first."
            )

        # Prepare workspace
        self._logger.debug("Preparing product trace computation...")
        cupp.pauli_expansion_view_prepare_trace_with_expansion_view(
            int(self._library_handle),
            int(self),
            int(other),
            self._workspace.memory_limit,
            int(self._workspace))
        
        device_ws, host_ws = self._workspace.get_required_sizes()
        self._logger.debug(f"Prepare complete: device_ws={device_ws}, host_ws={host_ws}")
        
        if rehearse:
            self._logger.info("Rehearsal complete for product_trace")
            return RehearsalInfo(device_ws, host_ws)
        
        # Compute phase
        timing = bool(self._logger.handlers)
        with self._workspace.scratch_context(device_ws, host_ws, stream_holder) as (_, _dev_buf, _host_buf):
            # Allocate output buffers on host: trace significand and base-2 exponent.
            trace_significand_buffer = np.zeros(1, dtype=self.base.dtype)
            trace_exponent_buffer = np.zeros(1, dtype=np.float64)
            
            with nvmath_utils.cuda_call_ctx(stream_holder, self._blocking, timing) as (self._last_compute_event, elapsed):
                cupp.pauli_expansion_view_compute_trace_with_expansion_view(
                    int(self._library_handle),
                    int(self),
                    int(other),
                    int(adjoint),  # takeAdjoint1: take adjoint of first view if requested
                    trace_significand_buffer.ctypes.data,
                    trace_exponent_buffer.ctypes.data,
                    int(self._workspace),
                    stream_holder.ptr)
            # The Python return value is this host buffer. Non-blocking mode does not
            # wait for the compute stream, so a later caller sync would be too late.
            if not self._blocking:
                stream_holder.obj.sync()
            
            if elapsed.data is not None:
                self._logger.info(f"Product trace completed in {elapsed.data:.3f} ms")
            else:
                self._logger.info("Product trace completed")
            
            return (trace_significand_buffer[0].item(), float(trace_exponent_buffer[0]))
    
    def sort(
        self,
        expansion_out: Optional["PauliExpansion"] = None,
        sort_order: SortOrder | SortOrderLiteral = "internal",
        rehearse: bool | None = None,
        stream=None,
    ) -> RehearsalInfo | PauliExpansion:
        """
        Sorts the Pauli expansion view by the specified sorting order and writes the result to the output expansion.
        
        If ``rehearse=True``, only the prepare phase is executed to determine resource requirements.

        In multi-process execution, every process sorts only its local view and
        must use the same ``sort_order``. The operation does not establish a
        global order, so the output expansion's global ``sort_order`` is
        ``None``. Rehearsed workspace requirements are process-local.
        
        Args:
            expansion_out: The Pauli expansion to write the sorted result to. If not provided,
                a new expansion will be allocated with the required capacity.
            sort_order: Sort order to apply. One of ``"internal"`` or ``"little_endian_ascending"``
                (defaults to ``"internal"``). Note: ``None`` and :attr:`SortOrder.NONE` are
                not valid for sort operations.
            rehearse: If True, only rehearse the operation. If None (default), automatically
                set to True for rehearsal expansions, False otherwise.
            stream: A stream object from the array package, a stream pointer (int), or None
                to use the package's current stream.
            
        Returns:
            If rehearse=True: A RehearsalInfo with the required resources.
            If rehearse=False: The output PauliExpansion.
        
        Raises:
            ValueError: If sort_order is ``None`` or :attr:`SortOrder.NONE`.
            RuntimeError: If the base expansion is a rehearsal expansion and rehearse=False.
        """
        if expansion_out is self.base:
            raise ValueError("expansion_out must not alias the input expansion (got expansion_out is view.base)")
        if sort_order is None or sort_order == SortOrder.NONE:
            raise ValueError("sort_order cannot be None or SortOrder.NONE for sort operations")
        # Resolve rehearse default based on base expansion's rehearsal status
        if rehearse is None:
            rehearse = self.base._is_rehearsal
        if self.base._is_rehearsal and not rehearse:
            raise RuntimeError(
                "Cannot perform computation on a rehearsal expansion. "
                "Create a non-rehearsal expansion using rehearsal_expansion.from_empty(...) or use rehearse=True."
            )
        
        num_terms = self.end_index - self.start_index
        self._logger.info(f"Starting sort: {num_terms} terms, sort_order={sort_order}, rehearse={rehearse}")
        
        stream_package = self.base.package if self.base.package != "numpy" else "cuda"
        maybe_register_package(stream_package)
        stream_holder = nvmath_utils.get_or_create_stream(
            self._library_handle.device_id, stream, stream_package)
        
        cupp_sort_order = sort_order_to_cupp(sort_order)
        
        # Prepare workspace
        self._logger.debug("Preparing sort...")
        cupp.pauli_expansion_view_prepare_sort(
            int(self._library_handle),
            int(self),
            cupp_sort_order,
            self._workspace.memory_limit,
            int(self._workspace))
        
        device_ws, host_ws = self._workspace.get_required_sizes()
        self._logger.debug(f"Prepare complete: device_ws={device_ws}, host_ws={host_ws}")
        
        if rehearse:
            self._logger.info("Rehearsal complete for sort")
            return OperatorApplicationRehearsalInfo(device_ws, host_ws, num_terms)
        
        # Compute phase - allocate expansion_out if not provided
        # Sort output has same number of terms as input
        if expansion_out is None:
            self._logger.debug(f"Allocating output expansion with capacity {num_terms}")
            expansion_out = self._allocate_expansion(num_terms)
        else:
            self._check_output_compatible(expansion_out, "expansion_out")
        
        timing = bool(self._logger.handlers)
        with self._workspace.scratch_context(device_ws, host_ws, stream_holder) as (_, _dev_buf, _host_buf):
            # Execute sort
            with nvmath_utils.cuda_call_ctx(stream_holder, self._blocking, timing) as (self._last_compute_event, elapsed):
                cupp.pauli_expansion_view_execute_sort(
                    int(self._library_handle),
                    int(self),
                    int(expansion_out),
                    cupp_sort_order,
                    int(self._workspace),
                    stream_holder.ptr)
            expansion_out._update_stamp += 1
            if elapsed.data is not None:
                self._logger.info(f"Sort completed in {elapsed.data:.3f} ms")
            else:
                self._logger.info("Sort completed")
        
        return expansion_out

    
    def deduplicate(
        self,
        expansion_out: Optional["PauliExpansion"] = None,
        sort_order: SortOrder | SortOrderLiteral = None,
        rehearse: bool | None = None,
        stream=None,
    ) -> RehearsalInfo | PauliExpansion:
        """
        Deduplicates the Pauli expansion view (removes duplicate Pauli strings and 
        sums their coefficients) and writes the result to the output expansion.
        
        If ``rehearse=True``, only the prepare phase is executed to determine resource requirements.

        In multi-process execution, duplicates are removed both within and
        across processes, and each process receives its local output segment.
        This operation is collective, but its completion does not imply a
        separate cross-process barrier. Every process must use the same
        ``sort_order``; it specifies only local ordering, and the output has no
        global sort-order guarantee. Redistribution can increase one process's
        local term count, so the output capacity reported by rehearsal is not
        guaranteed to be sufficient for pathologically imbalanced inputs.
        
        Args:
            expansion_out: The Pauli expansion to write the deduplicated result to. If not provided,
                a new expansion will be allocated with the required capacity.
            sort_order: Sort order for the output expansion. One of ``None`` or ``"internal"``
                (defaults to ``None``).
            rehearse: If True, only rehearse the operation. If None (default), automatically
                set to True for rehearsal expansions, False otherwise.
            stream: A stream object from the array package, a stream pointer (int), or None
                to use the package's current stream.
        
        Returns:
            If rehearse=True: A RehearsalInfo with the required resources.
            If rehearse=False: The output PauliExpansion.
        
        Raises:
            ValueError: If the input view is not sorted.
            RuntimeError: If the base expansion is a rehearsal expansion and rehearse=False.
        """
        if expansion_out is self.base:
            raise ValueError("expansion_out must not alias the input expansion (got expansion_out is view.base)")
        # Resolve rehearse default based on base expansion's rehearsal status
        if rehearse is None:
            rehearse = self.base._is_rehearsal
        if self.base._is_rehearsal and not rehearse:
            raise RuntimeError(
                "Cannot perform computation on a rehearsal expansion. "
                "Create a non-rehearsal expansion using rehearsal_expansion.from_empty(...) or use rehearse=True."
            )
        
        num_terms_in = self.end_index - self.start_index
        self._logger.info(f"Starting deduplicate: {num_terms_in} terms, sort_order={sort_order}, rehearse={rehearse}")
        
        stream_package = self.base.package if self.base.package != "numpy" else "cuda"
        maybe_register_package(stream_package)
        stream_holder = nvmath_utils.get_or_create_stream(
            self._library_handle.device_id, stream, stream_package)
        
        cupp_sort_order = sort_order_to_cupp(sort_order)
        
        # Prepare workspace
        self._logger.debug("Preparing deduplication...")
        cupp.pauli_expansion_view_prepare_deduplication(
            int(self._library_handle),
            int(self),
            int(cupp_sort_order),
            self._workspace.memory_limit,
            int(self._workspace))
        
        device_ws, host_ws = self._workspace.get_required_sizes()
        self._logger.debug(f"Prepare complete: device_ws={device_ws}, host_ws={host_ws}")
        
        # A single process never grows under deduplication. Multi-process
        # deduplication redistributes terms, and a process's share of the
        # result is only statistically bounded; twice the local term count
        # comfortably covers the library's requirement for roughly balanced
        # inputs, and an insufficient output is still reported cleanly at
        # execution for pathologically imbalanced ones.
        num_ranks = cupp.get_num_ranks(int(self._library_handle))
        required_terms = num_terms_in if num_ranks <= 1 else 2 * num_terms_in
        if rehearse:
            self._logger.info("Rehearsal complete for deduplicate")
            return OperatorApplicationRehearsalInfo(device_ws, host_ws, required_terms)

        # Compute phase - allocate expansion_out if not provided
        if expansion_out is None:
            self._logger.debug(f"Allocating output expansion with capacity {required_terms}")
            expansion_out = self._allocate_expansion(required_terms)
        else:
            self._check_output_compatible(expansion_out, "expansion_out")
        
        timing = bool(self._logger.handlers)
        with self._workspace.scratch_context(device_ws, host_ws, stream_holder) as (_, _dev_buf, _host_buf):
            # Execute deduplication
            with nvmath_utils.cuda_call_ctx(stream_holder, self._blocking, timing) as (self._last_compute_event, elapsed):
                cupp.pauli_expansion_view_execute_deduplication(
                    int(self._library_handle),
                    int(self),
                    int(expansion_out),
                    int(cupp_sort_order),
                    int(self._workspace),
                    stream_holder.ptr)
            expansion_out._update_stamp += 1
            if elapsed.data is not None:
                self._logger.info(
                    f"Deduplicate completed in {elapsed.data:.3f} ms, "
                    f"{num_terms_in} -> {expansion_out.num_terms} terms")
            else:
                self._logger.info(f"Deduplicate completed, {num_terms_in} -> {expansion_out.num_terms} terms")
        
        return expansion_out
    
    def truncate(
        self,
        expansion_out: Optional["PauliExpansion"] = None,
        truncation: Truncation | None = None,
        rehearse: bool | None = None,
        stream=None,
    ) -> RehearsalInfo | PauliExpansion:
        """
        Truncates the Pauli expansion view based on the given truncation strategy
        and writes the result to the output expansion.
        
        If ``rehearse=True``, only the prepare phase is executed to determine resource requirements.

        In multi-process execution, every process applies the same truncation
        strategy independently to its local terms and receives a local output
        segment. Removing terms preserves global sortedness and deduplication
        guarantees held by the input. Rehearsed workspace requirements are
        process-local. Blocking completion applies only on the calling process
        and does not synchronize other ranks.
        
        Args:
            expansion_out: The Pauli expansion to write the truncated result to. If not provided,
                a new expansion will be allocated with the required capacity.
            truncation: Truncation strategy to apply (optional).
            rehearse: If True, only rehearse the operation. If None (default), automatically
                set to True for rehearsal expansions, False otherwise.
            stream: A stream object from the array package, a stream pointer (int), or None
                to use the package's current stream.
                
        Returns:
            If rehearse=True: A RehearsalInfo with the required resources.
            If rehearse=False: The output PauliExpansion.
        
        Raises:
            RuntimeError: If the base expansion is a rehearsal expansion and rehearse=False.
        """
        if expansion_out is self.base:
            raise ValueError("expansion_out must not alias the input expansion (got expansion_out is view.base)")
        # Resolve rehearse default based on base expansion's rehearsal status
        if rehearse is None:
            rehearse = self.base._is_rehearsal
        if self.base._is_rehearsal and not rehearse:
            raise RuntimeError(
                "Cannot perform computation on a rehearsal expansion. "
                "Create a non-rehearsal expansion using rehearsal_expansion.from_empty(...) or use rehearse=True."
            )
        
        num_terms_in = self.end_index - self.start_index
        self._logger.info(f"Starting truncate: {num_terms_in} terms, truncation={truncation}, rehearse={rehearse}")
        
        stream_package = self.base.package if self.base.package != "numpy" else "cuda"
        maybe_register_package(stream_package)
        stream_holder = nvmath_utils.get_or_create_stream(
            self._library_handle.device_id, stream, stream_package)
        
        truncation_strategies = create_truncation_strategies(truncation)
        
        # Prepare workspace
        self._logger.debug("Preparing truncation...")
        cupp.pauli_expansion_view_prepare_truncation(
            int(self._library_handle),
            int(self),
            len(truncation_strategies),
            convert_truncation_strategies(truncation_strategies),
            self._workspace.memory_limit,
            int(self._workspace))
        
        device_ws, host_ws = self._workspace.get_required_sizes()
        self._logger.debug(f"Prepare complete: device_ws={device_ws}, host_ws={host_ws}")
        
        # Truncation output has at most as many terms as input
        if rehearse:
            self._logger.info("Rehearsal complete for truncate")
            return OperatorApplicationRehearsalInfo(device_ws, host_ws, num_terms_in)
        
        # Compute phase - allocate expansion_out if not provided
        if expansion_out is None:
            self._logger.debug(f"Allocating output expansion with capacity {num_terms_in}")
            expansion_out = self._allocate_expansion(num_terms_in)
        else:
            self._check_output_compatible(expansion_out, "expansion_out")
        
        timing = bool(self._logger.handlers)
        with self._workspace.scratch_context(device_ws, host_ws, stream_holder) as (_, _dev_buf, _host_buf):
            # Execute truncation
            with nvmath_utils.cuda_call_ctx(stream_holder, self._blocking, timing) as (self._last_compute_event, elapsed):
                cupp.pauli_expansion_view_execute_truncation(
                    int(self._library_handle),
                    int(self),
                    int(expansion_out),
                    len(truncation_strategies),
                    convert_truncation_strategies(truncation_strategies),
                    int(self._workspace),
                    stream_holder.ptr)
            expansion_out._update_stamp += 1
            if elapsed.data is not None:
                self._logger.info(f"Truncate completed in {elapsed.data:.3f} ms, {num_terms_in} -> {expansion_out.num_terms} terms")
            else:
                self._logger.info(f"Truncate completed, {num_terms_in} -> {expansion_out.num_terms} terms")
            
            return expansion_out

    # ------------------------------------------------------------------
    # Backward differentiation methods
    # ------------------------------------------------------------------

    def trace_with_zero_state_backward_diff(
        self,
        cotangent_trace,
        cotangent_trace_exponent,
        /,
        cotangent_expansion: "PauliExpansion | None" = None,
        rehearse: bool | None = None,
        stream=None,
    ) -> "TraceBackwardRehearsalInfo | PauliExpansion":
        """Backward pass for :meth:`trace_with_zero_state`.

        Propagates the scalar cotangent of the trace value back to coefficient
        cotangents of this view.

        .. warning::
            This method does not presently support multi-process execution.

        Args:
            cotangent_trace: Scalar cotangent :math:`\\tilde{t} = dL/dt` (same dtype
                as the expansion coefficients).  Can be a Python scalar or a
                1-element numpy array.
            cotangent_trace_exponent: Scalar cotangent for the trace-exponent output.
            cotangent_expansion: Pre-allocated :class:`PauliExpansion` to receive the
                coefficient cotangents, or ``None`` to auto-allocate. It must not be
                the expansion this view is based on.
            rehearse: If True, only the prepare phase runs (returns workspace
                requirements).  If None (default), automatically set based on the
                base expansion's rehearsal status.
            stream: A stream object, stream pointer (int), or None.

        Returns:
            If ``rehearse=True``: a :class:`TraceBackwardRehearsalInfo`.
            If ``rehearse=False``: the cotangent :class:`PauliExpansion`.
        """
        if cotangent_expansion is self.base:
            raise ValueError(
                "cotangent_expansion must not alias the input expansion (got cotangent_expansion is view.base)")
        if rehearse is None:
            rehearse = self.base._is_rehearsal
        if self.base._is_rehearsal and not rehearse:
            raise RuntimeError(
                "Cannot perform computation on a rehearsal expansion. "
                "Create a non-rehearsal expansion using rehearsal_expansion.from_empty(...) or use rehearse=True."
            )

        self._logger.info(f"Starting trace_with_zero_state_backward_diff, rehearse={rehearse}")

        stream_package = self.base.package if self.base.package != "numpy" else "cuda"
        maybe_register_package(stream_package)
        stream_holder = nvmath_utils.get_or_create_stream(
            self._library_handle.device_id, stream, stream_package)

        # Prepare
        self._logger.debug("Preparing backward trace with zero state...")
        _, required_coef_bytes = cupp.pauli_expansion_view_prepare_trace_with_zero_state_backward_diff(
            int(self._library_handle),
            int(self),
            self._workspace.memory_limit,
            int(self._workspace))
        required_terms = required_coef_bytes // self.base._coefs.itemsize

        device_ws, host_ws = self._workspace.get_required_sizes()
        self._logger.debug(
            f"Prepare complete: required_terms={required_terms}, device_ws={device_ws}, host_ws={host_ws}"
        )

        if rehearse:
            self._logger.info(f"Rehearsal complete: cotangent needs {required_terms} terms")
            return TraceBackwardRehearsalInfo(device_ws, host_ws, required_terms)

        # Auto-allocate cotangent expansion if not provided
        if cotangent_expansion is None:
            alloc_capacity = max(required_terms, 1)
            self._logger.debug(f"Allocating cotangent_expansion with capacity {alloc_capacity}")
            cotangent_expansion = self._allocate_expansion(alloc_capacity, stream=stream)
        else:
            self._check_output_compatible(cotangent_expansion, "cotangent_expansion")
            if cotangent_expansion.capacity < required_terms:
                raise ValueError(
                    f"cotangent_expansion capacity is too small, required {required_terms} terms, "
                    f"got {cotangent_expansion.capacity} terms"
                )

        # Compute
        # Ensure cotangents are host buffers with correct dtype.
        cotangent_trace_significand_buf = np.array([cotangent_trace], dtype=self.base.dtype).ravel()
        cotangent_trace_exponent_buf = np.array([cotangent_trace_exponent], dtype=np.float64).ravel()

        timing = bool(self._logger.handlers)
        with self._workspace.scratch_context(device_ws, host_ws, stream_holder) as (_, _dev_buf, _host_buf):
            with nvmath_utils.cuda_call_ctx(stream_holder, self._blocking, timing) as (self._last_compute_event, elapsed):
                cupp.pauli_expansion_view_compute_trace_with_zero_state_backward_diff(
                    int(self._library_handle),
                    int(self),
                    cotangent_trace_significand_buf.ctypes.data,
                    cotangent_trace_exponent_buf.ctypes.data,
                    int(cotangent_expansion),
                    int(self._workspace),
                    stream_holder.ptr)

        if elapsed.data is not None:
            self._logger.info(f"trace_with_zero_state_backward_diff completed in {elapsed.data:.3f} ms")
        else:
            self._logger.info("trace_with_zero_state_backward_diff completed")

        cotangent_expansion._update_stamp += 1
        return cotangent_expansion

    def product_trace_backward_diff(
        self,
        other: "PauliExpansionView",
        cotangent_trace,
        cotangent_trace_exponent,
        /,
        cotangent_expansion1: "PauliExpansion | None" = None,
        cotangent_expansion2: "PauliExpansion | None" = None,
        adjoint: bool = False,
        rehearse: bool | None = None,
        stream=None,
    ) -> "ProductTraceBackwardRehearsalInfo | tuple[PauliExpansion, PauliExpansion]":
        """Backward pass for :meth:`product_trace`.

        Propagates the scalar cotangent of the product-trace value back to
        coefficient cotangents for both input views.

        .. warning::
            This method does not presently support multi-process execution.

        Args:
            other: The other Pauli expansion view (same as in the forward
                :meth:`product_trace` call).
            cotangent_trace: Scalar cotangent :math:`\\tilde{t} = dL/dt`.
            cotangent_trace_exponent: Scalar cotangent for the trace-exponent output.
            cotangent_expansion1: Pre-allocated :class:`PauliExpansion` to receive
                coefficient cotangents for ``self``, or ``None`` to auto-allocate.
            cotangent_expansion2: Pre-allocated :class:`PauliExpansion` to receive
                coefficient cotangents for ``other``, or ``None`` to auto-allocate.
                Must not be the same expansion as ``cotangent_expansion1``.
            adjoint: Must match the *adjoint* flag used in the forward
                :meth:`product_trace` call.
            rehearse: If True, only the prepare phase runs.
            stream: A stream object, stream pointer (int), or None.

        Returns:
            If ``rehearse=True``: a :class:`ProductTraceBackwardRehearsalInfo`.
            If ``rehearse=False``: a tuple ``(cotangent_expansion1, cotangent_expansion2)``.

        Raises:
            ValueError: If ``cotangent_expansion1`` and ``cotangent_expansion2`` are the same expansion.
        """
        if cotangent_expansion1 is not None and cotangent_expansion1 is cotangent_expansion2:
            raise ValueError("cotangent_expansion1 and cotangent_expansion2 must be distinct expansions: each receives "
                             "the cotangents of one operand.")
        if rehearse is None:
            rehearse = self.base._is_rehearsal or other.base._is_rehearsal
        if not rehearse:
            if self.base._is_rehearsal:
                raise RuntimeError(
                    "Cannot perform computation on a rehearsal expansion. "
                    "Create a non-rehearsal expansion using rehearsal_expansion.from_empty(...) or use rehearse=True."
                )
            if other.base._is_rehearsal:
                raise RuntimeError(
                    "Cannot perform computation with a rehearsal expansion. "
                    "Create a non-rehearsal expansion using rehearsal_expansion.from_empty(...) or use rehearse=True."
                )

        self._logger.info(f"Starting product_trace_backward_diff, adjoint={adjoint}, rehearse={rehearse}")

        stream_package = self.base.package if self.base.package != "numpy" else "cuda"
        maybe_register_package(stream_package)
        stream_holder = nvmath_utils.get_or_create_stream(
            self._library_handle.device_id, stream, stream_package)

        # Validate that both views are compatible (same as the forward product_trace),
        # so mismatched inputs are rejected with a clear ValueError rather than an opaque
        # C-side INVALID_VALUE (or, for a dtype mismatch, silently wrong cotangents).
        if self.base.num_qubits != other.base.num_qubits:
            raise ValueError(f"Views must have the same number of qubits, got {self.base.num_qubits} and {other.base.num_qubits}")
        if self.base.pauli_encoding != other.base.pauli_encoding:
            raise ValueError(
                "Views must have the same Pauli encoding, got "
                f"{self.base.pauli_encoding.name} and {other.base.pauli_encoding.name}"
            )
        if self.base.dtype != other.base.dtype:
            raise ValueError(f"Views must have the same data type, got {self.base.dtype} and {other.base.dtype}")
        if self.base._library_handle != other.base._library_handle:
            raise ValueError("product_trace operands must share the same LibraryHandle/device; transfer one with .to(...) first.")
        # A rehearsal expansion has placeholder host buffers and no storage location to compare.
        if (not (self.base._is_rehearsal or other.base._is_rehearsal)
                and self.base.storage_location != other.base.storage_location):
            raise ValueError(
                f"product_trace operands must be on the same storage location, got "
                f"{self.base.storage_location} and {other.base.storage_location}; transfer one with .to(...) first."
            )
        # Prepare
        self._logger.debug("Preparing backward product trace...")
        (_, required_coef_bytes1,
         _, required_coef_bytes2) = cupp.pauli_expansion_view_prepare_trace_with_expansion_view_backward_diff(
            int(self._library_handle),
            int(self),
            int(other),
            self._workspace.memory_limit,
            int(self._workspace))
        required_terms1 = required_coef_bytes1 // self.base._coefs.itemsize
        required_terms2 = required_coef_bytes2 // other.base._coefs.itemsize

        device_ws, host_ws = self._workspace.get_required_sizes()
        self._logger.debug(
            f"Prepare complete: required_terms1={required_terms1}, required_terms2={required_terms2}, "
            f"device_ws={device_ws}, host_ws={host_ws}"
        )

        if rehearse:
            self._logger.info(
                f"Rehearsal complete: cotangent1 needs {required_terms1} terms, "
                f"cotangent2 needs {required_terms2} terms"
            )
            return ProductTraceBackwardRehearsalInfo(device_ws, host_ws, required_terms1, required_terms2)

        # Auto-allocate cotangent expansions if not provided
        if cotangent_expansion1 is None:
            alloc_capacity = max(required_terms1, 1)
            self._logger.debug(f"Allocating cotangent_expansion1 with capacity {alloc_capacity}")
            cotangent_expansion1 = self._allocate_expansion(alloc_capacity, stream=stream)
        else:
            self._check_output_compatible(cotangent_expansion1, "cotangent_expansion1")
            if cotangent_expansion1.capacity < required_terms1:
                raise ValueError(
                    f"cotangent_expansion1 capacity is too small, required {required_terms1} terms, "
                    f"got {cotangent_expansion1.capacity} terms"
                )
        if cotangent_expansion2 is None:
            alloc_capacity = max(required_terms2, 1)
            self._logger.debug(f"Allocating cotangent_expansion2 with capacity {alloc_capacity}")
            cotangent_expansion2 = other._allocate_expansion(alloc_capacity, stream=stream)
        else:
            self._check_output_compatible(cotangent_expansion2, "cotangent_expansion2")
            if cotangent_expansion2.capacity < required_terms2:
                raise ValueError(
                    f"cotangent_expansion2 capacity is too small, required {required_terms2} terms, "
                    f"got {cotangent_expansion2.capacity} terms"
                )

        # Compute
        cotangent_trace_significand_buf = np.array([cotangent_trace], dtype=self.base.dtype).ravel()
        cotangent_trace_exponent_buf = np.array([cotangent_trace_exponent], dtype=np.float64).ravel()

        timing = bool(self._logger.handlers)
        with self._workspace.scratch_context(device_ws, host_ws, stream_holder) as (_, _dev_buf, _host_buf):
            with nvmath_utils.cuda_call_ctx(stream_holder, self._blocking, timing) as (self._last_compute_event, elapsed):
                cupp.pauli_expansion_view_compute_trace_with_expansion_view_backward_diff(
                    int(self._library_handle),
                    int(self),
                    int(other),
                    int(adjoint),
                    cotangent_trace_significand_buf.ctypes.data,
                    cotangent_trace_exponent_buf.ctypes.data,
                    int(cotangent_expansion1),
                    int(cotangent_expansion2),
                    int(self._workspace),
                    stream_holder.ptr)

        if elapsed.data is not None:
            self._logger.info(f"product_trace_backward_diff completed in {elapsed.data:.3f} ms")
        else:
            self._logger.info("product_trace_backward_diff completed")

        cotangent_expansion1._update_stamp += 1
        cotangent_expansion2._update_stamp += 1
        return cotangent_expansion1, cotangent_expansion2

    def apply_operator_backward_diff(
        self,
        operator: QuantumOperator,
        cotangent_out: "PauliExpansionView",
        truncation: "Truncation | None" = None,
        cotangent_in: "PauliExpansion | None" = None,
        param_grads_out: "np.ndarray | None" = None,
        adjoint: bool = False,
        sort_order: "SortOrder | SortOrderLiteral" = None,
        keep_duplicates: bool = False,
        rehearse: bool | None = None,
        stream=None,
    ) -> "OperatorApplicationRehearsalInfo | tuple[PauliExpansion, np.ndarray | None]":
        """Backward pass for :meth:`apply_operator`.

        Computes the input cotangent (written to *cotangent_in*) and accumulates
        parameter gradients into *param_grads_out* (or an auto-allocated buffer).

        .. warning::
            This method does not presently support multi-process execution.

        Args:
            operator: The quantum operator (must match the forward :meth:`apply_operator` call).
            cotangent_out: Cotangent of the forward output, as a
                :class:`PauliExpansionView`.
            truncation: Truncation strategy (must match the forward call).
            cotangent_in: Pre-allocated :class:`PauliExpansion` for the input
                cotangent.  If ``None``, one is allocated automatically. It must
                not be the expansion this view or *cotangent_out* is based on.
            param_grads_out: A numpy array to accumulate parameter gradients into.
                Must have shape ``(operator.num_differentiable_params,)`` and dtype
                matching the expansion coefficient type, and be writeable.  If ``None`` (default),
                a zeroed numpy array of the correct shape/dtype is allocated
                automatically.
            adjoint: Must match the *adjoint* flag used in the forward call.
            sort_order: Sort order for the output cotangent expansion.
            keep_duplicates: Whether the output may contain duplicates.
            rehearse: If True, only the prepare phase runs.
            stream: A stream object, stream pointer (int), or None.

        Returns:
            If ``rehearse=True``: an :class:`OperatorApplicationRehearsalInfo`.
            If ``rehearse=False``: a tuple ``(cotangent_in, param_grads)`` where
            *cotangent_in* is the input cotangent :class:`PauliExpansion` and
            *param_grads* is a numpy array of parameter gradients (or ``None``
            for non-differentiable operators).
        """
        # C uses cotangent_in as scratch while still reading both inputs, so an alias corrupts them.
        if cotangent_in is self.base:
            raise ValueError("cotangent_in must not alias the input expansion (got cotangent_in is view.base)")
        if cotangent_in is cotangent_out.base:
            raise ValueError(
                "cotangent_in must not alias the cotangent_out expansion (got cotangent_in is cotangent_out.base)")
        if rehearse is None:
            rehearse = self.base._is_rehearsal
        if self.base._is_rehearsal and not rehearse:
            raise RuntimeError(
                "Cannot perform computation on a rehearsal expansion. "
                "Create a non-rehearsal expansion using rehearsal_expansion.from_empty(...) or use rehearse=True."
            )

        self._logger.info(
            f"Starting apply_operator_backward_diff: operator={operator}, adjoint={adjoint}, "
            f"sort_order={sort_order}, rehearse={rehearse}"
        )

        stream_package = self.base.package if self.base.package != "numpy" else "cuda"
        maybe_register_package(stream_package)
        stream_holder = nvmath_utils.get_or_create_stream(
            self._library_handle.device_id, stream, stream_package)

        truncation_strategies = create_truncation_strategies(truncation)
        cupp_sort_order = sort_order_to_cupp(sort_order)

        # cotangent_out is passed into the prepare/compute C call, so validate it up
        # front (handle/storage/dtype/num_qubits). The output buffer cotangent_in is
        # only used in the compute phase and is validated there (after the rehearse
        # early-return).
        self._check_operand_compatible(cotangent_out, "cotangent_out")
        if cotangent_out.base._is_rehearsal and not rehearse:
            raise RuntimeError(
                "Cannot perform computation with a rehearsal expansion. "
                "Create a non-rehearsal expansion using rehearsal_expansion.from_empty(...) or use rehearse=True."
            )

        # Infer gradient dtype from the expansion's coefficient type
        grad_dtype = str(self.base._coefs.dtype)

        # Re-check the operator's current qubit indices (type, sign, uniqueness) and their range.
        operator._validate_against_num_qubits(self.base.num_qubits)

        with operator._as_c_operator_with_grad(
                self._library_handle, param_grads_out, grad_dtype) as (operator_ptr, param_grads):
            # Prepare: get required buffer sizes for cotangent_in and workspace
            self._logger.debug("Preparing backward operator application...")
            _, coef_size = cupp.pauli_expansion_view_prepare_operator_application_backward_diff(
                int(self._library_handle),
                int(self),                          # viewIn
                int(cotangent_out),                 # cotangentOut
                operator_ptr,                       # quantumOperator
                int(adjoint),                       # adjoint
                int(cupp_sort_order),               # sortOrder
                int(keep_duplicates),               # keepDuplicates
                len(truncation_strategies) if truncation else 0,
                convert_truncation_strategies(truncation_strategies),
                self._workspace.memory_limit,
                int(self._workspace))

            device_ws, host_ws = self._workspace.get_required_sizes()
            num_terms = coef_size // self.base._coefs.itemsize
            self._logger.debug(
                f"Prepare complete: cotangent_in needs {num_terms} terms, "
                f"device_ws={device_ws}, host_ws={host_ws}"
            )

            if rehearse:
                self._logger.info(f"Rehearsal complete: cotangent_in needs {num_terms} terms")
                return OperatorApplicationRehearsalInfo(device_ws, host_ws, num_terms)

            # Allocate cotangent_in if not provided (capacity >= 1 to avoid zero-sized buffers)
            if cotangent_in is None:
                alloc_capacity = max(num_terms, 1)
                self._logger.debug(f"Allocating cotangent_in with capacity {alloc_capacity} (num_terms={num_terms})")
                cotangent_in = self._allocate_expansion(alloc_capacity, stream=stream)
            else:
                self._check_output_compatible(cotangent_in, "cotangent_in")
                if cotangent_in.capacity < num_terms:
                    raise ValueError(
                        f"cotangent_in capacity too small: need {num_terms} terms, "
                        f"got {cotangent_in.capacity}"
                    )

            timing = bool(self._logger.handlers)
            with self._workspace.scratch_context(device_ws, host_ws, stream_holder) as (_, _dev_buf, _host_buf):
                with nvmath_utils.cuda_call_ctx(stream_holder, self._blocking, timing) as (self._last_compute_event, elapsed):
                    cupp.pauli_expansion_view_compute_operator_application_backward_diff(
                        int(self._library_handle),
                        int(self),                      # viewIn
                        int(cotangent_out),              # cotangentOut
                        int(cotangent_in),               # cotangentIn
                        operator_ptr,                    # quantumOperator
                        int(adjoint),
                        int(cupp_sort_order),
                        int(keep_duplicates),
                        len(truncation_strategies) if truncation else 0,
                        convert_truncation_strategies(truncation_strategies),
                        int(self._workspace),
                        stream_holder.ptr)

            if elapsed.data is not None:
                self._logger.info(f"apply_operator_backward_diff completed in {elapsed.data:.3f} ms")
            else:
                self._logger.info("apply_operator_backward_diff completed")

            cotangent_in._update_stamp += 1
            return cotangent_in, param_grads

