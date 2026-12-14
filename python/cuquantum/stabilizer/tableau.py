# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Pythonic API for the cuStabilizer TableauEnsemble."""

from typing import Optional, Tuple, Union

import numpy as np

try:
    import cupy as cp
except ImportError:  # pragma: no cover - cupy is required at runtime
    cp = None

from cuquantum.bindings import custabilizer as custab
from nvmath import memory
from nvmath.internal import utils as nvmath_utils

from ._options import Options, _ManagedOptions
from .simulator import Circuit
from .utils import Array, Stream, _get_memptr, _ptr_as_cupy, _unpack_arrays

__all__ = ["TableauEnsemble"]

_Table = Union[memory.MemoryPointer, "cp.ndarray"]


def _words(bits: int) -> int:
    return (bits + 31) // 32


class TableauEnsemble:
    r"""A batch of independent stabilizer tableaus on the device.

    Each tableau stores the images of the basis Paulis under the inverse of the
    circuit unitary: generator ``i`` is the image of :math:`X_i`, generator
    ``i + num_qubits`` the image of :math:`Z_i`; each generator has
    ``num_qubits`` X bits, ``num_qubits`` Z bits and a sign bit. The ensemble
    starts in :math:`|0\rangle^{\otimes N}` on every tableau.

    Tables not passed in are allocated and owned by the ensemble; passed-in
    tables follow the :class:`FrameSimulator` rules: a bit-packed cupy array of
    the raw layout is used in place (zero copy), anything else is converted
    into an ensemble-owned copy, and the getters return arrays in the package
    of the last input (or ``package``). The measurement table has
    ``num_measurements`` rows with tableaus along the minor axis; an apply call
    writes the rows of its circuit from ``first_row``. ``DETECTOR`` and
    ``OBSERVABLE_INCLUDE`` are annotations with no effect here; compute their
    parities from the table.

    Raw (bit-packed) layouts, all ``uint8`` and C-contiguous:

    ==================  ==========================================  ==========================
    table               shape                                       bits
    ==================  ==========================================  ==========================
    ``x``, ``z``        ``(num_tableaus, tableau_stride)``          generator-major, row ``g``
                                                                    at byte ``g * ceil(N/32) * 4``
    ``s``               ``(num_tableaus, sign_stride)``             sign of generator ``g`` at bit ``g``
    ``mask``            ``(ensemble_stride,)``                      tableau ``r`` at bit ``r``
    ``measurement``     ``(num_measurements, ensemble_stride)``     row-major, tableau ``r`` at bit ``r``
    ``leakage_loss``    ``(2 * num_qubits, ensemble_stride)``       leaked plane, then lost plane
    ==================  ==========================================  ==========================

    with ``tableau_stride = 2 * N * ceil(N / 32) * 4``,
    ``sign_stride = ceil(2 * N / 32) * 4`` and
    ``ensemble_stride = ceil(num_tableaus / 32) * 4`` bytes.

    Args:
        num_qubits: Number of qubits per tableau.
        num_tableaus: Number of independent tableaus.
        num_measurements: Measurement rows to allocate
            (:attr:`Circuit.num_measurements`, summed over the circuits applied).
        leakage_loss: Allocate the leakage/loss table: a leaked plane and a lost
            plane, ``2 * num_qubits`` rows of ``ensemble_stride`` bytes, always
            together. Required for circuits with leakage or atom-loss
            instructions.
        x_table, z_table, s_table: Initial tableaus; all three or none. Without
            them every tableau starts as the identity. Raw layout when
            ``bit_packed``, else ``(num_tableaus, 2N, N)`` bits for ``x``/``z``
            and ``(num_tableaus, 2N)`` for ``s``.
        mask: Active tableaus; raw layout when ``bit_packed``, else
            ``(num_tableaus,)`` booleans. Default: all active.
        measurement_table: Measurement table; raw layout when ``bit_packed``,
            else ``(num_measurements, num_tableaus)`` bits.
        leakage_table: Leakage/loss table (implies ``leakage_loss=True``); raw layout when
            ``bit_packed``, else ``(2N, num_tableaus)`` bits.
        bit_packed: Whether the tables above are in the raw layout.
        package: ``"numpy"`` or ``"cupy"``: the package of returned arrays when
            no table is passed in.
        seed: Seed of the generator that draws a seed for each apply call
            without an explicit seed.
        stream: Optional CUDA stream for allocation and initialization.
        options: Optional :class:`Options`.

    Example:
        >>> circ = Circuit("H 0\nCX 0 1\nM 0 1")
        >>> ens = TableauEnsemble.from_circuit(circ, num_tableaus=1024)
        >>> ens.apply_circuit(circ)
        >>> m = ens.get_measurement_bits(bit_packed=False)   # (2, 1024)
        >>> bool((m[0] == m[1]).all())                       # Bell pair
        True
    """

    _options: _ManagedOptions
    num_qubits: int
    num_tableaus: int
    num_measurements: int
    has_leakage_loss: bool
    _rng: np.random.Generator
    _tableau_stride: int
    _sign_stride: int
    _ensemble_stride: int
    _x_ptr: Optional[_Table]
    _z_ptr: Optional[_Table]
    _s_ptr: Optional[_Table]
    _mask_ptr: Optional[_Table]
    _m_ptr: Optional[_Table]
    _l_ptr: Optional[_Table]
    _workspace_ptr: Optional[memory.MemoryPointer]
    _workspace_bytes: int
    _ensemble: int

    def __init__(
        self,
        num_qubits: int,
        num_tableaus: int,
        *,
        num_measurements: int = 0,
        leakage_loss: bool = False,
        x_table: Optional[Array] = None,
        z_table: Optional[Array] = None,
        s_table: Optional[Array] = None,
        mask: Optional[Array] = None,
        measurement_table: Optional[Array] = None,
        leakage_table: Optional[Array] = None,
        bit_packed: bool = True,
        package: str = "cupy",
        seed: Optional[int] = None,
        stream: Stream = None,
        options: Optional[Options] = None,
    ):
        if num_tableaus < 0 or num_qubits < 0:
            raise ValueError("num_qubits and num_tableaus must be non-negative")
        if options is None:
            options = Options()
        given = [t is not None for t in (x_table, z_table, s_table)]
        if any(given) and not all(given):
            raise ValueError("x_table, z_table and s_table must be given together")
        self.num_tableaus = int(num_tableaus)
        self.num_qubits = int(num_qubits)
        self.num_measurements = int(num_measurements)
        self.has_leakage_loss = bool(leakage_loss) or leakage_table is not None
        self._rng = np.random.default_rng(seed)

        self._options = _ManagedOptions(options, package)
        self._options.on_new_operands(package, "cpu")

        # Per-tableau strides: X and Z (generator-major: 2n rows of ceil(n/32) words) and S (one
        # bit per generator).
        n = self.num_qubits
        self._tableau_stride = 4 * 2 * n * _words(n)
        self._sign_stride = 4 * _words(2 * n)
        # Ensemble-wide stride for mask, M and L: tableaus along the minor axis.
        self._ensemble_stride = 4 * _words(self.num_tableaus)

        R = self.num_tableaus
        alloc = self._options.allocate_memory
        for name, table, size in (
            ("x", x_table, self._tableau_stride * R),
            ("z", z_table, self._tableau_stride * R),
            ("s", s_table, self._sign_stride * R),
            ("mask", mask, self._ensemble_stride),
            ("m", measurement_table, self._ensemble_stride * self.num_measurements),
            ("l", leakage_table, self._ensemble_stride * 2 * n),
        ):
            ptr = None
            if table is None and (name != "l" or self.has_leakage_loss):
                ptr = alloc(max(size, 4), stream, reset=True)
            setattr(self, f"_{name}_ptr", ptr)
        self._workspace_ptr = None
        self._workspace_bytes = 0

        self._ensemble = custab.create_tableau_ensemble(
            self.handle, n, R, self._tableau_stride, self._sign_stride
        )
        if x_table is None:
            self._initialize(0, stream)
        if mask is None:
            self.set_mask(None, stream=stream)
        self.set_input_tables(
            x=x_table, z=z_table, s=s_table, mask=mask, m=measurement_table,
            l=leakage_table, bit_packed=bit_packed, stream=stream,
        )
        self._logger.debug(
            f"Created TableauEnsemble: {n} qubits, {R} tableaus, "
            f"tableau_stride={self._tableau_stride}, sign_stride={self._sign_stride}"
        )

    @classmethod
    def from_circuit(
        cls, circuit: Circuit, num_tableaus: int, **kwargs
    ) -> "TableauEnsemble":
        """Create an ensemble sized for ``circuit``.

        ``num_qubits``, ``num_measurements`` and ``leakage_loss`` (set for leakage
        or loss instructions) are read from the circuit; remaining keyword arguments
        are forwarded to :class:`TableauEnsemble`.
        """
        for reserved in ("num_qubits", "num_measurements", "leakage_loss"):
            if reserved in kwargs:
                raise TypeError(
                    f"{reserved!r} is derived from `circuit`; omit it from from_circuit()."
                )
        return cls(
            circuit.num_qubits,
            num_tableaus,
            num_measurements=circuit.num_measurements,
            leakage_loss=circuit.has_leakage or circuit.has_loss,
            **kwargs,
        )

    # ------------------------------------------------------------------ props
    @property
    def _logger(self):
        return self._options.logger

    @property
    def handle(self) -> int:
        """The underlying cuStabilizer library handle."""
        return self._options.handle

    @property
    def ensemble(self) -> int:
        """The underlying C ``custabilizerTableauEnsemble_t``."""
        return self._ensemble

    @property
    def operands_package(self) -> str:
        """Package (``"numpy"`` or ``"cupy"``) of arrays returned by the getters."""
        return self._options.operands_package

    @property
    def tableau_stride(self) -> int:
        """Bytes per tableau in the raw ``x`` and ``z`` layouts."""
        return self._tableau_stride

    @property
    def sign_stride(self) -> int:
        """Bytes per tableau in the raw ``s`` layout."""
        return self._sign_stride

    @property
    def ensemble_stride(self) -> int:
        """Bytes per row in the raw ``mask``, ``measurement`` and ``leakage_loss`` layouts."""
        return self._ensemble_stride

    # ------------------------------------------------------------------ state
    def initialize(self, *, stream: Stream = None) -> None:
        """Write the identity tableau (state :math:`|0\\rangle^{\\otimes N}`) into every unmasked
        tableau and clear its leaked and lost flags; masked tableaus keep theirs.

        Args:
            stream: Optional CUDA stream.
        """
        self._initialize(_get_memptr(self._mask_ptr), stream)

    def _initialize(self, mask: int, stream: Stream) -> None:
        sh = self._options.get_or_create_stream(stream)
        custab.tableau_ensemble_initialize(
            self.handle,
            self._ensemble,
            mask,
            _get_memptr(self._x_ptr),
            _get_memptr(self._z_ptr),
            _get_memptr(self._s_ptr),
            _get_memptr(self._l_ptr) or 0,
            sh.ptr,
        )

    def set_mask(self, mask: Optional[Array], *, stream: Stream = None) -> None:
        """Select the active tableaus.

        Args:
            mask: Boolean or 0/1 array of length ``num_tableaus``; ``None``
                activates every tableau. Masked tableaus and their measurement
                bits are untouched by every subsequent call.
            stream: Optional CUDA stream.

        A circuit changes the mask too: ``MASK_SET(start, end)`` and
        ``MASK_XOR(start, end)`` over a tableau range, or ``MASK_SET``,
        ``MASK_XOR`` and ``MASK_AND`` with record targets (the parity of the
        listed ``rec[-k]`` bits, ``!rec[-k]`` inverted), which
        :meth:`apply_circuit` reads from this ensemble's measurement table.
        ``HERALD_LOSS_EVENT 0 1`` then ``MASK_AND !rec[-1]`` and
        ``MASK_AND !rec[-2]`` keeps the tableaus in which neither qubit was lost.
        """
        words = _words(self.num_tableaus)
        if mask is None:
            packed = np.full(words, 0xFFFFFFFF, dtype=np.uint32)
        else:
            m = np.asarray(cp.asnumpy(mask) if cp is not None and isinstance(mask, cp.ndarray) else mask)
            if m.shape != (self.num_tableaus,):
                raise ValueError(f"mask must have shape ({self.num_tableaus},), got {m.shape}")
            bits = np.zeros(words * 32, dtype=np.uint8)
            bits[: self.num_tableaus] = m.astype(bool)
            packed = np.packbits(bits, bitorder="little").view(np.uint32)
        sh = self._options.get_or_create_stream(stream)
        dst = _ptr_as_cupy(self._mask_ptr, words * 4, shape=(words,), dtype=np.uint32)
        with sh.ctx:
            dst.set(packed)

    def get_mask(self, bit_packed: bool = False) -> Array:
        """Return the active-tableau mask.

        Raw ``(ensemble_stride,)`` ``uint8`` when ``bit_packed``, else
        ``(num_tableaus,)`` booleans; in :attr:`operands_package`, a view of
        the ensemble state when bit-packed and cupy; otherwise a copy.
        View lifetime follows :meth:`get_tableau_bits`.
        """
        stride = self._ensemble_stride
        a = _ptr_as_cupy(self._mask_ptr, max(stride, 4), shape=(1, stride), dtype="uint8")
        if bit_packed:
            return self._to_package(a[0])
        (a,) = _unpack_arrays(self.num_tableaus, a)
        return self._to_package(a[0].astype(bool))

    def _raw_shape(self, name: str) -> Tuple[int, ...]:
        R, n = self.num_tableaus, self.num_qubits
        return {
            "x": (R, self._tableau_stride), "z": (R, self._tableau_stride), "s": (R, self._sign_stride),
            "mask": (self._ensemble_stride,),
            "m": (self.num_measurements, self._ensemble_stride),
            "l": (2 * n, self._ensemble_stride),
        }[name]

    def _unpacked_shape(self, name: str) -> Tuple[int, ...]:
        R, n = self.num_tableaus, self.num_qubits
        return {
            "x": (R, 2 * n, n), "z": (R, 2 * n, n), "s": (R, 2 * n),
            "mask": (R,), "m": (self.num_measurements, R), "l": (2 * n, R),
        }[name]

    def _pack(self, name: str, table) -> np.ndarray:
        """Host-side pack of an unpacked table into its raw layout."""
        a = np.asarray(cp.asnumpy(table) if cp is not None and isinstance(table, cp.ndarray) else table)
        if a.shape != self._unpacked_shape(name):
            raise ValueError(f"{name} table must have shape {self._unpacked_shape(name)}, got {a.shape}")
        a = a.astype(bool).astype(np.uint8)
        rows = a.reshape(-1, a.shape[-1]) if a.ndim > 1 else a.reshape(1, -1)
        row_bytes = 4 * _words(rows.shape[1])
        packed = np.zeros((rows.shape[0], row_bytes), dtype=np.uint8)
        packed[:, : (rows.shape[1] + 7) // 8] = np.packbits(rows, axis=1, bitorder="little")
        raw = np.zeros(self._raw_shape(name), dtype=np.uint8)
        if name in ("x", "z"):
            raw[:] = packed.reshape(self.num_tableaus, -1)
        elif name == "s":
            raw[:] = packed
        else:
            raw[...] = packed.reshape(raw.shape)
        return raw

    def set_input_tables(
        self,
        *,
        x: Optional[Array] = None,
        z: Optional[Array] = None,
        s: Optional[Array] = None,
        mask: Optional[Array] = None,
        m: Optional[Array] = None,
        l: Optional[Array] = None,
        bit_packed: bool = True,
        stream: Stream = None,
    ) -> None:
        """Attach user tables; ``None`` leaves a table unchanged.

        A bit-packed, C-contiguous cupy array of the raw layout (see the class
        docstring) is used in place and mutated by later calls. Any other input
        (numpy, unpacked, or not contiguous) is packed and copied into an
        ensemble-owned buffer. The package of the inputs becomes
        :attr:`operands_package`.

        Args:
            x, z, s: Tableau tables; see the constructor for the unpacked shapes.
            mask: Active-tableau mask.
            m: Measurement table.
            l: Leakage/loss table (requires ``leakage_loss=True``).
            bit_packed: Whether the inputs are in the raw layout.
            stream: Optional CUDA stream for the copies.
        """
        tables = {"x": x, "z": z, "s": s, "mask": mask, "m": m, "l": l}
        tables = {k: v for k, v in tables.items() if v is not None}
        if not tables:
            return
        if "l" in tables and not self.has_leakage_loss:
            raise ValueError("leakage table given but the ensemble was created without leakage_loss=True")
        is_cupy = [cp is not None and isinstance(v, cp.ndarray) for v in tables.values()]
        if any(is_cupy) and not all(is_cupy):
            raise ValueError("all tables passed together must be of the same package")
        if all(is_cupy):
            dev = {int(v.device.id) for v in tables.values()}
            if len(dev) != 1:
                raise ValueError("all tables must be on the same device")
            self._options.on_new_operands("cupy", dev.pop())
        else:
            self._options.on_new_operands("numpy", "cpu")

        sh = self._options.get_or_create_stream(stream)
        attr = {"x": "_x_ptr", "z": "_z_ptr", "s": "_s_ptr", "mask": "_mask_ptr", "m": "_m_ptr", "l": "_l_ptr"}
        for name, table in tables.items():
            raw_shape = self._raw_shape(name)
            if bit_packed:
                if tuple(table.shape) != raw_shape or table.dtype != np.uint8:
                    raise ValueError(
                        f"bit-packed {name} table must be uint8 of shape {raw_shape}, "
                        f"got {table.dtype} {tuple(table.shape)}"
                    )
                if cp is not None and isinstance(table, cp.ndarray) and table.flags.c_contiguous:
                    setattr(self, attr[name], table)  # zero copy
                    self._logger.debug(f"Using the caller's {name} table in place")
                    continue
                host = np.ascontiguousarray(cp.asnumpy(table) if cp is not None and isinstance(table, cp.ndarray) else table)
            else:
                host = self._pack(name, table)
            cur = getattr(self, attr[name])
            if cur is None or (cp is not None and isinstance(cur, cp.ndarray)):
                # no owned buffer yet, or the current one belongs to the caller: allocate
                cur = self._options.allocate_memory(max(host.nbytes, 4), stream)
                setattr(self, attr[name], cur)
            dst = _ptr_as_cupy(cur, max(host.nbytes, 4), shape=host.shape, dtype="uint8")
            with sh.ctx:
                dst.set(host)
            self._logger.debug(f"Copied the caller's {name} table into an owned buffer")

    # -------------------------------------------------------------- execution
    def workspace_size(self, circuit: Circuit) -> int:
        """Bytes of device workspace needed to apply ``circuit``."""
        return int(
            custab.tableau_ensemble_get_workspace_size(
                self.handle, self._ensemble, circuit.circuit
            )
        )

    def _ensure_workspace(self, circuit: Circuit, stream: Stream) -> None:
        need = self.workspace_size(circuit)
        if need > self._workspace_bytes:
            self._workspace_ptr = self._options.allocate_memory(need, stream)
            self._workspace_bytes = need

    def _check_circuit(self, circuit: Circuit, measure: bool, first_row: int = 0) -> None:
        if not isinstance(circuit, Circuit):
            raise TypeError(f"circuit must be cuquantum.stabilizer.Circuit, got {type(circuit)}")
        if circuit.num_qubits > self.num_qubits:
            raise ValueError(
                f"ensemble has {self.num_qubits} qubits, circuit needs {circuit.num_qubits}"
            )
        if (circuit.has_leakage or circuit.has_loss) and not self.has_leakage_loss:
            raise ValueError(
                "circuit has leakage or loss instructions; create the ensemble with leakage_loss=True"
            )
        if measure:
            if first_row < 0:
                raise ValueError("first_row must be non-negative")
            if first_row + circuit.num_measurements > self.num_measurements:
                raise ValueError(
                    f"ensemble has {self.num_measurements} measurement rows, circuit needs "
                    f"{circuit.num_measurements} from row {first_row}"
                )

    def _seed(self, seed: Optional[int]) -> int:
        return int(seed) if seed is not None else int(self._rng.integers(0, 2**63))

    def apply_measurement_free_circuit(
        self, circuit: Circuit, seed: Optional[int] = None, stream: Stream = None
    ) -> None:
        """Apply a circuit that neither collapses the state nor uses the measurement table:
        Clifford gates, error channels, leakage and loss channels, and masks with shot ranges.

        Measurements, resets, ``LOSS_RESET``, heralds and masks with record targets are
        rejected; use :meth:`apply_circuit` for those.

        Args:
            circuit: Circuit to apply.
            seed: Seed for error channels and leakage draws; drawn from the
                ensemble's generator when ``None``.
            stream: Optional CUDA stream.
        """
        self._check_circuit(circuit, measure=False)
        self._ensure_workspace(circuit, stream)
        sh = self._options.get_or_create_stream(stream)
        with nvmath_utils.cuda_call_ctx(sh, blocking=True, timing=False):
            custab.tableau_ensemble_apply_measurement_free_circuit(
                self.handle,
                self._ensemble,
                circuit.circuit,
                self._seed(seed),
                _get_memptr(self._mask_ptr),
                _get_memptr(self._x_ptr),
                _get_memptr(self._z_ptr),
                _get_memptr(self._s_ptr),
                _get_memptr(self._l_ptr) or 0,
                _get_memptr(self._workspace_ptr) or 0,
                self._workspace_bytes,
                sh.ptr,
            )

    def apply_circuit(
        self,
        circuit: Circuit,
        seed: Optional[int] = None,
        stream: Stream = None,
        *,
        first_row: int = 0,
    ) -> None:
        """Apply any circuit, writing its measurement outcomes into the measurement table.

        The call writes rows ``first_row .. first_row + circuit.num_measurements - 1``
        and no other row. A circuit applied in parts passes the running row
        count as ``first_row`` and a distinct seed per part; record lookbacks
        (``rec[-k]``) resolve within one call.

        Args:
            circuit: Circuit to apply.
            seed: Seed for error channels and measurement outcomes; drawn from
                the ensemble's generator when ``None``.
            stream: Optional CUDA stream.
            first_row: Measurement row the circuit's first record is written to.
        """
        self._check_circuit(circuit, measure=True, first_row=first_row)
        self._ensure_workspace(circuit, stream)
        sh = self._options.get_or_create_stream(stream)
        with nvmath_utils.cuda_call_ctx(sh, blocking=True, timing=False):
            custab.tableau_ensemble_apply_circuit(
                self.handle,
                self._ensemble,
                circuit.circuit,
                self._seed(seed),
                _get_memptr(self._mask_ptr),
                _get_memptr(self._x_ptr),
                _get_memptr(self._z_ptr),
                _get_memptr(self._s_ptr),
                _get_memptr(self._l_ptr) or 0,
                _get_memptr(self._m_ptr) + first_row * self._ensemble_stride,
                _get_memptr(self._workspace_ptr) or 0,
                self._workspace_bytes,
                sh.ptr,
            )

    apply = apply_circuit
    """Alias of :meth:`apply_circuit`, the general entry point."""

    # ---------------------------------------------------------------- readout
    def _to_package(self, a):
        return a.get() if self._options.operands_package == "numpy" else a

    def get_tableau_bits(self, bit_packed: bool = True) -> Tuple[Array, Array, Array]:
        """Return the ``(x, z, s)`` tables.

        Args:
            bit_packed: If ``True``, return the raw per-tableau buffers as
                ``uint8`` arrays: ``x`` and ``z`` of shape
                ``(num_tableaus, 2 * num_qubits, ceil(num_qubits / 32) * 4)`` and
                ``s`` of shape ``(num_tableaus, ceil(2 * num_qubits / 32) * 4)``.
                If ``False``, return unpacked bits: ``x`` and ``z`` of shape
                ``(num_tableaus, 2 * num_qubits, num_qubits)`` indexed
                ``[tableau, generator, qubit]`` and ``s`` of shape
                ``(num_tableaus, 2 * num_qubits)``.

        Bit-packed CuPy results are writable views valid for the ensemble's
        lifetime; other results are independent copies.
        """
        R, n = self.num_tableaus, self.num_qubits
        major, minor_bits = 2 * n, n
        minor_bytes = 4 * _words(minor_bits)
        stride, sign_stride = self._tableau_stride, self._sign_stride

        def rows(ptr, row_stride, used_bytes):
            raw = _ptr_as_cupy(ptr, max(row_stride * R, 4), shape=(R, row_stride), dtype="uint8")
            return raw[:, :used_bytes]

        x = rows(self._x_ptr, stride, major * minor_bytes).reshape(R, major, minor_bytes)
        z = rows(self._z_ptr, stride, major * minor_bytes).reshape(R, major, minor_bytes)
        s = rows(self._s_ptr, sign_stride, sign_stride)
        if bit_packed:
            return self._to_package(x), self._to_package(z), self._to_package(s)

        def unpack(a, bits):
            flat = a.reshape(-1, a.shape[-1])
            (u,) = _unpack_arrays(bits, flat)
            return u.reshape(*a.shape[:-1], bits)

        x = unpack(x, minor_bits)
        z = unpack(z, minor_bits)
        s = unpack(s, 2 * n)
        return self._to_package(x), self._to_package(z), self._to_package(s)

    def get_measurement_bits(self, bit_packed: bool = True) -> Array:
        """Return the measurement table.

        Shape ``(num_measurements, ensemble_stride_bytes)`` ``uint8`` when
        ``bit_packed``, else ``(num_measurements, num_tableaus)`` bits, in the
        order the applied circuits wrote them.

        Bit-packed cupy results are writable views; all others are copies.
        View lifetime follows :meth:`get_tableau_bits`.
        """
        return self._ensemble_rows(self._m_ptr, self.num_measurements, bit_packed)

    def get_leakage_bits(self, bit_packed: bool = True) -> Array:
        """Return the leaked-flag plane, shape ``(num_qubits, ...)`` as in :meth:`get_measurement_bits`.

        Bit-packed cupy results are writable views; all others are copies.
        View lifetime follows :meth:`get_tableau_bits`.

        Raises:
            RuntimeError: If the ensemble was created without ``leakage_loss=True``.
        """
        return self._l_plane(0, bit_packed)

    def get_loss_bits(self, bit_packed: bool = True) -> Array:
        """Return the lost-flag plane, shape ``(num_qubits, ...)`` as in :meth:`get_measurement_bits`.

        Bit-packed cupy results are writable views; all others are copies.
        View lifetime follows :meth:`get_tableau_bits`.

        Raises:
            RuntimeError: If the ensemble was created without ``leakage_loss=True``.
        """
        return self._l_plane(1, bit_packed)

    def _l_plane(self, plane: int, bit_packed: bool) -> Array:
        if self._l_ptr is None:
            raise RuntimeError("ensemble was created without leakage_loss=True")
        n, stride = self.num_qubits, self._ensemble_stride
        a = _ptr_as_cupy(self._l_ptr, max(2 * n * stride, 4), shape=(2 * n, stride), dtype="uint8")
        a = a[plane * n : (plane + 1) * n]
        if not bit_packed:
            (a,) = _unpack_arrays(self.num_tableaus, a)
        return self._to_package(a)

    def _ensemble_rows(self, ptr, nrows: int, bit_packed: bool) -> Array:
        stride = self._ensemble_stride
        a = _ptr_as_cupy(ptr, max(nrows * stride, 4), shape=(nrows, stride), dtype="uint8")
        if not bit_packed:
            (a,) = _unpack_arrays(self.num_tableaus, a)
        return self._to_package(a)

    def __del__(self):
        ens = getattr(self, "_ensemble", None)
        if ens:
            custab.destroy_tableau_ensemble(ens)
            self._ensemble = None

