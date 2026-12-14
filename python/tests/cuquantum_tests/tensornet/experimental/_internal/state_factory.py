# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import importlib
import numpy as np

from cuquantum.tensornet import contract, ExecutionCUDA
from cuquantum.tensornet.experimental import NetworkState, NetworkOperator
from cuquantum.tensornet.experimental._internal.network_state_utils import get_pauli_map

from nvmath.internal.utils import infer_object_package

from ...utils.data import ARRAY_BACKENDS
from ...utils.helpers import TensorBackend, get_dtype_name


def random_unitary(n, rng=None, *, dtype="complex128"):
    """Haar-random unitary/orthogonal matrix as a numpy ``(n, n)`` matrix.

    For complex dtypes, returns a Haar-random unitary (U(n)).
    For real dtypes, returns a Haar-random orthogonal matrix (O(n)), avoiding
    complex->real casts (and the associated ``ComplexWarning``).
    """
    if rng is None:
        rng = np.random.default_rng()
    dtype_s = get_dtype_name(dtype)
    n = int(n)
    if dtype_s in ("float32", "float64"):
        z = rng.standard_normal((n, n))
        q, r = np.linalg.qr(z)
        d = np.diagonal(r)
        # Fix the sign ambiguity so Q is distributed uniformly over O(n).
        q *= d / np.abs(d)
        return q.astype(dtype_s)
    else:
        z = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        q, r = np.linalg.qr(z)
        d = np.diagonal(r)
        q *= d / np.abs(d)
        return q.astype(dtype_s)


def _hilbert_dim_from_sd_gate_shape(shape):
    """Hilbert-space dimension for dense gates used in S/D layers only.

    * Rank 2 ``(d, d)``: one site, dimension ``d``.
    * Rank 4 ``(d1, d2, d1, d2)``: two sites, dimension ``d1 * d2``.

    Other ranks are not produced by :class:`StateFactory` single/double-qudit layers.
    """
    if len(shape) == 2:
        if shape[0] != shape[1]:
            raise ValueError(f"expected square 1-site gate (d, d), got {shape=}")
        return int(shape[0])
    if len(shape) == 4:
        return int(shape[0] * shape[1])
    raise ValueError(
        f"random_unitary_gate only supports 1-site (d,d) or 2-site (d1,d2,d1,d2) tensors; got {shape=}"
    )


def random_unitary_gate(backend, shape, dtype, rng):
    """Haar unitary as a gate tensor on ``backend`` (numpy / cupy / torch).

    Builds the unitary in numpy with :func:`random_unitary`, then ``asarray`` and reshape.
    ``shape`` must be a 1- or 2-site layout as in :meth:`StateFactory._append_single_qudit_layer`
    / ``_append_double_qudit_layer``.
    """
    n = _hilbert_dim_from_sd_gate_shape(shape)
    q = random_unitary(n, rng, dtype=dtype)
    t = backend.asarray(q)
    return t.reshape(shape) if len(shape) == 4 else t


def random_unitary_numpy(dim, rng, dtype="complex128"):
    """Same as ``random_unitary(dim, rng, dtype=...)``; kept for existing test imports."""
    return random_unitary(dim, rng, dtype=get_dtype_name(dtype))


def _random_hermitian(backend, shape, dtype, rng):
    """Return a random Hermitian tensor of the given 2D shape. So ⟨ψ|H|ψ⟩ is real; gradient formula matches cutn."""
    assert len(shape) == 2 and shape[0] == shape[1]
    xp = backend.module
    size = shape[0]
    A = backend.random((size, size), dtype, rng)
    # H = A + A† so H is Hermitian
    if hasattr(A, "conj"):
        H = A + A.conj().T
    else:
        H = A + xp.conj(A).T
    return H


def make_mpo_tensor_hermitian(t, which):
    """Make MPO tensor Hermitian in physical (ket, bra) indices so the full MPO is Hermitian.

    which: 'first' (ket, n, bra), 'middle' (p, ket, n, bra), or 'last' (p, ket, bra).
    """
    pkg = infer_object_package(t)
    if pkg == "torch":
        if which == "first":
            return (t + t.conj().permute(2, 1, 0)) * 0.5
        if which == "last":
            return (t + t.conj().permute(0, 2, 1)) * 0.5
        return (t + t.conj().permute(0, 3, 2, 1)) * 0.5
    xp = importlib.import_module("cupy") if pkg == "cupy" else np
    if which == "first":
        return (t + xp.conj(t).transpose(2, 1, 0)) * 0.5
    if which == "last":
        return (t + xp.conj(t).transpose(0, 2, 1)) * 0.5
    return (t + xp.conj(t).transpose(0, 3, 2, 1)) * 0.5


def _mpo_site_random_unitary(backend_obj, shape, which, dtype, rng):
    """MPO site tensor from Haar-random local ``dim``×``dim`` unitaries (one per bond slice).

    Layout matches :func:`make_mpo_tensor_hermitian` (``which`` is ``first`` / ``middle`` / ``last``).
    """
    t = backend_obj.zeros(shape, dtype=dtype)
    if which == "first":
        dim, bond, _ = shape
        for b in range(bond):
            t[:, b, :] = random_unitary_gate(backend_obj, (dim, dim), dtype, rng)
        return t
    if which == "last":
        bond, dim, _ = shape
        for b in range(bond):
            t[b, :, :] = random_unitary_gate(backend_obj, (dim, dim), dtype, rng)
        return t
    bond_prev, dim, bond_next, _ = shape
    for a in range(bond_prev):
        for b in range(bond_next):
            t[a, :, b, :] = random_unitary_gate(backend_obj, (dim, dim), dtype, rng)
    return t


def _execution_device_id(execution):
    """Device of an ``execution`` argument (dict or ExecutionCUDA); None if not given."""
    if isinstance(execution, dict):
        return execution.get("device_id")
    if isinstance(execution, ExecutionCUDA):
        return execution.device_id
    return None


def _build_network_operator(
    state_dims,
    rng,
    backend,
    dtype,
    options=None,
    execution=None,
    num_repeats=2,
    real_coefficients=True,
    use_random_unitary=False,
    use_random_hermitian=False,
    use_random_non_unitary=False,
    add_mpo=False,
):
    """Build a :class:`~cuquantum.tensornet.experimental.NetworkOperator`.

    Appends ``num_repeats`` random tensor-product terms. Optional ``add_mpo`` adds one random MPO
    spanning at least two modes (when ``n_modes >= 2``).

    Tensor choice for **each tensor slot** follows the mutually exclusive precedence below (first
    matching branch wins, as in the implementation).

    **Product terms**

        Exactly one logical family is selected per tensor slot among the mutually exclusive branches
        below (first true flag wins):

        #. ``use_random_hermitian``: dense Hermitian per mode (symmetrized); supports qudit
           ``state_dims``.
        #. ``use_random_non_unitary``: i.i.d. dense random (not guaranteed Hermitian or unitary).
        #. ``use_random_unitary``: Haar-style random unitary (orthogonal for real dtypes).

        If none of these are true, raises ``ValueError``. 

    **MPO sites** (when ``add_mpo`` is true)
        Same precedence as for product tensors. Requires the same validity: not all ``use_random_*``
        flags may be left false.

    Use ``add_mpo`` when you need product terms plus an MPO.

    Raises
    ------
    ValueError
        If ``use_random_unitary``, ``use_random_hermitian``, and ``use_random_non_unitary`` are all
        false.

    Parameters
    ----------
    state_dims, rng, backend, dtype, options, execution
        Passed through to ``NetworkOperator`` / tensor construction.
    num_repeats : int
        Number of random product terms to append.
    real_coefficients : bool
        If false and ``dtype`` is complex, product-term coefficients may gain an imaginary part.
    use_random_unitary, use_random_hermitian, use_random_non_unitary : bool
        Select the random-tensor family as above (first matching flag wins); at least one must be true.
    add_mpo : bool
        Append one extra MPO term after the products.
    """
    device_id = None if backend == "numpy" else _execution_device_id(execution)
    backend_obj = TensorBackend(backend=backend, device_id=device_id)
    operator_obj = NetworkOperator(state_dims, dtype=dtype, options=options, execution=execution)
    n_modes = len(state_dims)
    if not (use_random_unitary or use_random_hermitian or use_random_non_unitary):
        raise ValueError(
            "Set at least one of use_random_unitary, use_random_hermitian, "
            "or use_random_non_unitary when building via _build_network_operator."
        )

    prod_modes_formatted = [(q,) for q in range(n_modes)]
    for _ in range(num_repeats):
        coefficient = rng.random(1).item()
        if dtype.startswith("complex") and not real_coefficients:
            coefficient += 1j * rng.random(1).item()
        prod_tensors = []
        for q in range(n_modes):
            shape = (state_dims[q],) * 2
            if use_random_hermitian:
                prod_tensors.append(_random_hermitian(backend_obj, shape, dtype, rng))
            elif use_random_non_unitary:
                prod_tensors.append(backend_obj.random(shape, dtype, rng))
            else:
                prod_tensors.append(random_unitary_gate(backend_obj, shape, dtype, rng))
        operator_obj.append_product(coefficient, prod_modes_formatted, prod_tensors)

    if add_mpo and n_modes >= 2:

        def get_random_modes():
            num_rand_modes = rng.integers(2, len(state_dims) + 1)
            rand_modes = list(range(len(state_dims)))
            rng.shuffle(rand_modes)
            return rand_modes[:num_rand_modes]

        coefficient = rng.random(1).item()
        mpo_modes = get_random_modes()
        num_mpo_modes = len(mpo_modes)
        mpo_tensors = []
        bond_prev = None
        for i, m in enumerate(mpo_modes):
            bond_next = rng.integers(2, 5)
            dim = state_dims[m]
            if i == 0:
                shape = (dim, bond_next, dim)
                which = "first"
            elif i == num_mpo_modes - 1:
                shape = (bond_prev, dim, dim)
                which = "last"
            else:
                shape = (bond_prev, dim, bond_next, dim)
                which = "middle"
            if use_random_hermitian:
                t = backend_obj.random(shape, dtype, rng)
                t = make_mpo_tensor_hermitian(t, which)
            elif use_random_non_unitary:
                t = backend_obj.random(shape, dtype, rng)
            else:
                t = _mpo_site_random_unitary(backend_obj, shape, which, dtype, rng)
            mpo_tensors.append(t)
            bond_prev = bond_next
        operator_obj.append_mpo(coefficient, mpo_modes, mpo_tensors)
    return operator_obj


class NetworkOperatorFactory:

    def __init__(self, *args, **kwargs):
        self._args = args
        self._kwargs = kwargs

    def build(self):
        return _build_network_operator(*self._args, **self._kwargs)


def get_random_network_operator(state_dims, rng, backend, *, num_repeats=2, dtype='complex128', options=None, execution=None):
    device_id = None if backend == "numpy" else _execution_device_id(execution)
    backend = TensorBackend(backend=backend, device_id=device_id)
    operator_obj = NetworkOperator(state_dims, dtype=dtype, options=options, execution=execution)
    def get_random_modes():
        num_rand_modes = rng.integers(2, len(state_dims))
        rand_modes = list(range(len(state_dims)))
        rng.shuffle(rand_modes)
        return rand_modes[:num_rand_modes]

    # adding tensor product
    for _ in range(num_repeats):
        coefficient = rng.random(1).item()
        if dtype.startswith('complex'):
            coefficient += 1j * rng.random(1).item()
        prod_modes = get_random_modes()
        prod_tensors = []
        for i in prod_modes:
            shape = (state_dims[i], ) * 2
            t = backend.random(shape, dtype, rng)
            prod_tensors.append(t)
        prod_modes = [[i] for i in prod_modes]
        operator_obj.append_product(coefficient, prod_modes, prod_tensors)
    # adding MPOs
    for _ in range(num_repeats):
        coefficient = rng.random(1).item()
        if dtype.startswith('complex'):
            coefficient += 1j * rng.random(1).item()
        mpo_modes = get_random_modes()
        num_mpo_modes = len(mpo_modes)
        mpo_tensors = []
        bond_prev = None
        for i, m in enumerate(mpo_modes):
            bond_next = rng.integers(2, 5)
            dim = state_dims[m]
            if i == 0:
                shape = (dim, bond_next, dim)
            elif i == num_mpo_modes - 1:
                shape = (bond_prev, dim, dim)
            else:
                shape = (bond_prev, dim, bond_next, dim)
            t = backend.random(shape, dtype, rng)
            mpo_tensors.append(t)
            bond_prev = bond_next
        operator_obj.append_mpo(coefficient, mpo_modes, mpo_tensors)
    return operator_obj


def create_vqc_states(config, backend, *, with_control=False):
    # specify the dimensions of the tensor network state
    n_state_modes = 6
    state_mode_extents = (2, ) * n_state_modes
    dtype = 'complex128'

    assert backend in {'numpy', 'cupy'}
    module = importlib.import_module(backend)
    # create random operators
    module.random.seed(8) # seed is chosen such that the value based truncation in config will yield different output MPS extents for state_a and state_b
    random_complex = lambda *args, **kwargs: module.random.random(*args, **kwargs) + 1.j * module.random.random(*args, **kwargs)
    op_one_body = random_complex((2, 2,))
    if with_control:
        op_two_body_x = random_complex((2, 2,))
        op_two_body_y = random_complex((2, 2,))
    else:
        op_two_body_x = random_complex((2, 2, 2, 2))
        op_two_body_y = random_complex((2, 2, 2, 2))
    
    op_two_body_diagonal_x = random_complex((2, 2,))
    op_two_body_diagonal_y = random_complex((2, 2,))
    
    state_a = NetworkState(state_mode_extents, dtype=dtype, config=config)
    state_b = NetworkState(state_mode_extents, dtype=dtype, config=config)

    # apply one body tensor operators to the tensor network state
    for i in range(n_state_modes):
        modes_one_body = (i, )
        # op_one_body are fixed, therefore setting immutable to True
        tensor_id_a = state_a.apply_tensor_operator(modes_one_body, op_one_body, immutable=True)
        tensor_id_b = state_b.apply_tensor_operator(modes_one_body, op_one_body, immutable=True)
        assert tensor_id_a == tensor_id_b

    two_body_op_ids = []
    #  The first gate is diagonal gate
    tensor_id_a = state_a.apply_tensor_operator((0, 1), op_two_body_diagonal_x, diagonal=True, immutable=False, unitary=False)
    tensor_id_b = state_b.apply_tensor_operator((0, 1), op_two_body_diagonal_y, diagonal=True, immutable=False, unitary=False)
    assert tensor_id_a == tensor_id_b
    two_body_op_ids.append(tensor_id_a)
    
    # apply two body tensor operators to the tensor network state
    for i in range(0, n_state_modes, 2):
        if with_control:
            control_mode = (i, )
            target_mode = (i+1, )  
        else:
            control_mode = None
            target_mode = (i, i+1)
            
        tensor_id_a = state_a.apply_tensor_operator(target_mode, op_two_body_x, control_modes=control_mode, control_values=0, immutable=False)
        tensor_id_b = state_b.apply_tensor_operator(target_mode, op_two_body_y, control_modes=control_mode, control_values=0, immutable=False)
        assert tensor_id_a == tensor_id_b
        two_body_op_ids.append(tensor_id_a)
        if i == 2:
            #  The fourth gate is diagonal gate
            tensor_id_a = state_a.apply_tensor_operator((0, 5), op_two_body_diagonal_x, diagonal=True, immutable=False, unitary=False)
            tensor_id_b = state_b.apply_tensor_operator((0, 5), op_two_body_diagonal_y, diagonal=True, immutable=False, unitary=False)
            assert tensor_id_a == tensor_id_b
            two_body_op_ids.append(tensor_id_a)

    
    pauli_string = {'IXIXIX': 0.5, 'IYIYIY': 0.2, 'IZIZIZ': 0.3, 'IIIIII': 0.1, 'ZIZIZI': 0.4, 'XIXIXI': 0.2}
    operator = NetworkOperator.from_pauli_strings(pauli_string, dtype='complex128', backend=backend)

    return (state_a, op_two_body_x, op_two_body_diagonal_x), (state_b, op_two_body_y, op_two_body_diagonal_y), operator, two_body_op_ids

def apply_factory_sequence(network_state, sequence):
    tensor_ids = []
    for op, modes, gate_info in sequence:
        if gate_info is None:
            if isinstance(op, (list, tuple)):
                # MPO
                tensor_id = network_state.apply_mpo(modes, op)
            else:
                # GATE
                tensor_id = network_state.apply_tensor_operator(modes, op)
        elif 'gradient' in gate_info:
                # Plain tensor from S/D layers. Omit unitary when gate_info has no
                # flag so apply_tensor_operator classifies the operand (default None).
                tensor_id = network_state.apply_tensor_operator(
                    modes, op,
                    gradient=gate_info['gradient'],
                    unitary=gate_info.get('unitary'),
                )
        else:
            if 'diagonal_gate' in gate_info:
                # Factory diagonals are unitary phases; unitary=None classifies them.
                tensor_id = network_state.apply_tensor_operator(modes, op, diagonal=True)
            elif 'probabilities' in gate_info:
                is_unitary_channel = gate_info['probabilities'] is not None
                if is_unitary_channel:
                    tensor_id = network_state.apply_unitary_tensor_channel(modes, op, gate_info['probabilities'])
                else:
                    tensor_id = network_state.apply_general_tensor_channel(modes, op)
            else:
                assert 'control_modes' in gate_info
                assert 'control_values' in gate_info
                # Controlled-Tensor
                # NetworkState currently only support immutable controlled tensors
                tensor_id = network_state.apply_tensor_operator(modes, op, control_modes=gate_info['control_modes'], control_values=gate_info['control_values'], immutable=True)
        tensor_ids.append(tensor_id)
    return tensor_ids


class StateFactory:
    def __init__(
        self, 
        qudits, 
        dtype, 
        layers, 
        rng,
        *,
        backend='numpy',
        adjacent_double_layer=True,
        mpo_bond_dim=None,
        mpo_num_sites=None,
        mpo_geometry="adjacent-ordered",
        ct_target_place="last", # Controlled-Tensor: ct
        initial_mps_dim=None,
        mark_gradients=False,
        pure_state=None,
        mark_non_unitary=False, # If True, randomly mark some S/D gates as explicitly non-unitary tensors.
    ):
        self.pure_state = pure_state
        self.mark_gradients = bool(mark_gradients)
        self.mark_non_unitary = bool(mark_non_unitary)
        self.gradient_indices = []
        if isinstance(qudits, (int, np.integer)):
            self.num_qudits = qudits
            self.state_dims = (2, ) * self.num_qudits
        else:
            self.num_qudits = len(qudits)
            self.state_dims = qudits

        if backend not in ARRAY_BACKENDS:
            raise ValueError(f"Backend {backend} not supported")
        self.backend = TensorBackend(backend=backend)
        self.dtype = get_dtype_name(dtype)

        dims = set(self.state_dims)
        if len(dims) == 1 and dims.pop() == 2:
            # unitary/general channel only supported for qubits
            assert set(layers).issubset(set('SDCMAuUgG'))
        else:
            assert set(layers).issubset(set('SDCMA'))
        self.layers = layers

        self.rng = rng
        self.adjacent_double_layer = adjacent_double_layer

        # settings for MPO layer
        self.mpo_bond_dim = mpo_bond_dim
        if mpo_num_sites is None:
            self.mpo_num_sites = self.num_qudits
        else:
            mpo_num_sites = min(self.num_qudits, mpo_num_sites)
            assert mpo_num_sites >= 2
            self.mpo_num_sites = mpo_num_sites
        assert mpo_geometry in {"adjacent-ordered", "random-ordered", "random"}
        self.mpo_geometry = mpo_geometry
        assert ct_target_place in {"first", "middle", "last"}
        self.ct_target_place = ct_target_place
        self.initial_mps_dim = initial_mps_dim
        self.psi = None
        self._sequence = []

    def get_initial_state(self):
        if self.psi is None:
            self.psi = []
            if self.initial_mps_dim is None:
                for d in self.state_dims:
                    t = self.backend.zeros(d, dtype=self.dtype)
                    t[0] = 1
                    self.psi.append(t)
            else:
                virtual_dim = self.initial_mps_dim
                for i, d in enumerate(self.state_dims):
                    if i==0:
                        shape = (d, virtual_dim)
                    elif i == self.num_qudits - 1:
                        shape = (virtual_dim, d)
                    else:
                        shape = (virtual_dim, d, virtual_dim)
                    self.psi.append(self.backend.random(shape, self.dtype, self.rng))
        return self.psi

    def __str__(self):
        return (
            f"StateFactory(num_qudits={self.num_qudits}, dtype={self.dtype}, layers={self.layers}, "
            f"rng={self.rng.bit_generator.state}, backend={self.backend.name}, "
            f"adjacent_double_layer={self.adjacent_double_layer}, mpo_bond_dim={self.mpo_bond_dim}, "
            f"mpo_num_sites={self.mpo_num_sites}, mpo_geometry={self.mpo_geometry}, "
            f"ct_target_place={self.ct_target_place}, initial_mps_dim={self.initial_mps_dim}, "
            f"mark_gradients={self.mark_gradients}, mark_non_unitary={self.mark_non_unitary})"
        )

    @property
    def sequence(self):
        if not self._sequence:
            self._generate_raw_sequence()
        return self._sequence

    def get_gate_sequence_for_reference(self):
        """
        Return a gate sequence suitable for TorchRef.compute_expectation_with_gradients: list of (modes, gate_tensor, requires_grad).
        Each entry is (modes, gate_tensor, requires_grad, is_unitary). The optional 4th
        element defaults to True when omitted by callers; when False, the gate is a
        general (non-unitary) marked tensor for expectation-gradient tests.
        MPO, controlled, diagonal, and channel gates raise NotImplementedError.
        """
        out = []
        for op, modes, gate_info in self.sequence:
           
            # Only support plain gates: single tensor and gate_info limited to {"gradient", "unitary"}.
            if isinstance(op, (list, tuple)):
                raise NotImplementedError(
                    "get_gate_sequence_for_reference does not support MPO gates; "
                    "use a sequence with only S/D layers (plain tensor gates) for reference."
                )
            if "control_modes" in gate_info or "control_values" in gate_info:
                raise NotImplementedError(
                    "get_gate_sequence_for_reference does not support controlled gates; "
                    "use a sequence without C layer for reference."
                )
            if "diagonal_gate" in gate_info:
                raise NotImplementedError(
                    "get_gate_sequence_for_reference does not support diagonal gates; "
                    "use a sequence without A layer for reference."
                )
            if "probabilities" in gate_info:
                raise NotImplementedError(
                    "get_gate_sequence_for_reference does not support channel gates "
                    "(Kraus operators); use a sequence without U/G layers for reference."
                )
            requires_grad = gate_info.get("gradient", False)
            is_unitary = gate_info.get("unitary", True)
            gate_np = TensorBackend.to_numpy(op)
            out.append((tuple(modes), gate_np, requires_grad, is_unitary))
        return out

    def _generate_raw_sequence(self):
        double_layer_offset = 0
        for layer in self.layers:
            if layer == 'S':
                self._append_single_qudit_layer()
            elif layer == 'D':
                self._append_double_qudit_layer(offset=double_layer_offset)
                # intertwine double layers
                double_layer_offset = 1 - double_layer_offset
            elif layer == 'C':
                self._append_controlled_tensor_mpo_layer()
            elif layer == 'M':
                self._append_mpo_layer()
            elif layer.upper() == 'U':
                self._append_unitary_channel_layer(dense=layer=='U')
            elif layer.upper() == 'G':
                self._append_general_channel_layer(dense=layer=='G')
            elif layer.upper() == 'A':
                self._append_diagonal_qudit_layer()
            else:
                raise ValueError(f"layer type {layer} not supported")
    
    def append_sequence(self, sequence):
        self._sequence.append(sequence)
    
    def _get_pauli_map(self):
        is_complex = 'complex' in self.dtype
        if not hasattr(self, 'pauli_map'):
            complex_dtype = self.dtype if is_complex else {'float32': 'complex64', 'float64': 'complex128'}[self.dtype]
            self.pauli_map = get_pauli_map(self.backend.name, complex_dtype)
            if not is_complex:
                self.pauli_map = {p: self.pauli_map[p].real for p in 'IXZ'}
            pauli_keys = list(self.pauli_map.keys())
            for p1 in pauli_keys:
                for p2 in pauli_keys:
                    self.pauli_map[p1+p2] = self.backend.einsum('Aa,Bb->ABab', self.pauli_map[p1], self.pauli_map[p2])
        return self.pauli_map
    
    def _append_unitary_channel_layer(self, *, dense=True):
        is_complex = 'complex' in self.dtype
        pauli_map = self._get_pauli_map()
        qudits = list(range(self.num_qudits))
        self.rng.shuffle(qudits)
        if dense:
            self._sequence.append(([pauli_map['I'], pauli_map['X']], (qudits[0], ), {'probabilities': [0.95, 0.05]}))
            if is_complex:
                self._sequence.append(([pauli_map[p] for p in 'IXYZ'], (qudits[1], ), {'probabilities': [0.7, 0.15, 0.1, 0.05]}))
            else:
                self._sequence.append(([pauli_map[p] for p in 'IXZ'], (qudits[1], ), {'probabilities': [0.75, 0.15, 0.1]}))
        
        if (dense and self.num_qudits >= 4) or (not dense):
            target_qudits = qudits[2:4] if dense else qudits[:2]
            if is_complex:
                operands = [self.pauli_map[p] for p in ('XY', 'YZ', 'ZX')]
            else:
                operands = [self.pauli_map[p] for p in ('IX', 'IZ', 'XZ')]
            gate_info = {'probabilities': [0.7, 0.2, 0.1]}
            self._sequence.append((operands, target_qudits, gate_info))
        return  

    def _append_general_channel_layer(self, *, dense=True):
        is_complex = 'complex' in self.dtype
        pauli_map = self._get_pauli_map()
        qudits = list(range(self.num_qudits))
        self.rng.shuffle(qudits)
        if dense:
            g0, g1 = float(self.rng.random()), float(self.rng.random())
            dampling_channel = [
                self.backend.asarray([[1, 0], [0, np.sqrt(1 - g0)]], dtype=self.dtype),
                self.backend.asarray([[0, np.sqrt(g0)], [0, 0]], dtype=self.dtype)
            ]
            if is_complex:
                depolarizing_channel = [
                    (1 - g1) ** .5 * pauli_map['I'],
                    (g1 / 3.) ** .5 * pauli_map['X'],
                    (g1 / 3.) ** .5 * pauli_map['Y'],
                    (g1 / 3.) ** .5 * pauli_map['Z'],
                ]
            else:
                depolarizing_channel = [
                    (1 - g1) ** .5 * pauli_map['I'],
                    (g1 / 2.) ** .5 * pauli_map['X'],
                    (g1 / 2.) ** .5 * pauli_map['Z'],
                ]
            
            gate_info = {'probabilities': None}
            self._sequence.append((dampling_channel, (qudits[0], ), gate_info)) 
            self._sequence.append((depolarizing_channel, (qudits[1], ), gate_info)) 
        
        if (dense and self.num_qudits >= 4) or (not dense):
            target_qudits = qudits[2:4] if dense else qudits[:2]
            g = float(self.rng.random())
            if is_complex:
                operands = [
                    (1 - g) **.5 * pauli_map['XY'], 
                    (0.6 * g) ** .5 * pauli_map['YZ'], 
                    (0.4 * g) ** .5 * pauli_map['ZX'],
                ]
            else:
                operands = [
                    (1 - g) **.5 * pauli_map['IX'], 
                    (0.6 * g) ** .5 * pauli_map['IZ'], 
                    (0.4 * g) ** .5 * pauli_map['XZ'],
                ]
            gate_info = {'probabilities': None}
            self._sequence.append((operands, target_qudits, gate_info))
        return   
    
    def _create_random_unitary(self, shape):
        return random_unitary_gate(self.backend, shape, self.dtype, self.rng)

    def _append_single_qudit_layer(self):
        for i in range(self.num_qudits):
            shape = (self.state_dims[i],) * 2
            if self.mark_gradients:
                non_unitary = bool(self.mark_non_unitary and self.rng.choice([True, False]))
                gradient = bool(self.rng.choice([True, False]))
                gate_info = {"gradient": gradient, "unitary": not non_unitary}
                if non_unitary:
                    t = self.backend.random(shape, self.dtype, self.rng)
                    t = t / self.backend.norm(t)
                else:
                    t = random_unitary_gate(self.backend, shape, self.dtype, self.rng)
                self._sequence.append((t, (i,), gate_info))
                if gradient:
                    self.gradient_indices.append(len(self._sequence) - 1)
            else:
                t = self.backend.random(shape, self.dtype, self.rng)
                t = t + t.conj().T
                t /= self.backend.norm(t)
                self._sequence.append((t, (i,), None))

    def _append_double_qudit_layer(self, offset=0):
        for i in range(offset, self.num_qudits - 1, 2):
            j = i + 1 if self.adjacent_double_layer else self.rng.integers(i + 1, self.num_qudits)
            shape = (self.state_dims[i], self.state_dims[j]) * 2
            if self.mark_gradients:
                non_unitary = bool(self.mark_non_unitary and self.rng.choice([True, False]))
                gradient = bool(self.rng.choice([True, False]))
                gate_info = {"gradient": gradient, "unitary": not non_unitary}
                if non_unitary:
                    t = self.backend.random(shape, self.dtype, self.rng)
                    t = t / self.backend.norm(t)
                else:
                    t = random_unitary_gate(self.backend, shape, self.dtype, self.rng)
                self._sequence.append((t, (i, j), gate_info))
                if gradient:
                    self.gradient_indices.append(len(self._sequence) - 1)
            else:
                t = self.backend.random(shape, self.dtype, self.rng)
                try:
                    t = t + t.conj().transpose(2, 3, 0, 1)
                except TypeError:
                    t = t + t.conj().permute(2, 3, 0, 1)
                t /= self.backend.norm(t)
                self._sequence.append((t, (i, j), None))

    def _create_unitary_diagonal_gate(self, shape):
        if 'complex' in self.dtype:
            # Random phase between 0 and 2*pi
            phases = self.rng.uniform(0, 2 * np.pi, shape)
            phases = self.backend.asarray(phases, dtype=self.dtype)
            diagonal = self.backend.exp(1j * phases)
        else:  # Real dtype
            # ±1, randomly assigned
            signs = self.rng.choice([-1, 1], size=shape)
            diagonal = self.backend.asarray(signs, dtype=self.dtype)
        return diagonal
        
    def _append_diagonal_qudit_layer(self):
        # Add single-qudit diagonal gates
        for i in range(0, self.num_qudits, 2):
            shape = (self.state_dims[i],)
            diagonal = self._create_unitary_diagonal_gate(shape)
            self._sequence.append((diagonal, (i,), {'diagonal_gate': True}))

        # Add double-qudit diagonal gates (adjacent or non-adjacent based on setting)
        if self.adjacent_double_layer:
            for i in range(0, self.num_qudits - 1, 2):
                shape = (self.state_dims[i], self.state_dims[i + 1])
                diagonal = self._create_unitary_diagonal_gate(shape)
                self._sequence.append((diagonal, (i, i + 1), {'diagonal_gate': True}))
        else:
            for i in range(0, self.num_qudits - 3, 2):
                j = self.rng.integers(i + 2, self.num_qudits)
                shape = (self.state_dims[i], self.state_dims[j])
                diagonal = self._create_unitary_diagonal_gate(shape)
                self._sequence.append((diagonal, (i, j), {'diagonal_gate': True}))

    def _append_mpo_layer(self):
        if self.mpo_geometry == "adjacent-ordered":
            start_site = self.rng.integers(0, self.num_qudits-self.mpo_num_sites+1)
            modes = list(range(start_site, start_site+self.mpo_num_sites))
        elif self.mpo_geometry in {"random-ordered", "random"}:
            modes = list(range(self.num_qudits))
            self.rng.shuffle(modes)
            modes = modes[:self.mpo_num_sites]
            if self.mpo_geometry == "random-ordered":
                modes = sorted(modes)
        else:
            raise ValueError(f"mpo geometry {self.mpo_geometry} not supported")
        mpo_tensors = []
        for i, q in enumerate(modes):
            phys_dim = self.state_dims[q]
            if i == 0:
                shape = (phys_dim, self.mpo_bond_dim, phys_dim)
                transpose_order = (2,1,0)
            elif i == self.mpo_num_sites - 1:
                shape = (self.mpo_bond_dim, phys_dim, phys_dim)
                transpose_order = (0,2,1)
            else:
                shape = (self.mpo_bond_dim, phys_dim, ) * 2
                transpose_order = (0,3,2,1)
            t = self.backend.random(shape, self.dtype, self.rng)
            try:
                t = t + t.conj().transpose(*transpose_order)
            except TypeError:
                t = t + t.conj().permute(*transpose_order)
            t /= self.backend.norm(t)
            mpo_tensors.append(t)
        self._sequence.append((mpo_tensors, modes, None))

    def _append_controlled_tensor_mpo_layer(self):
        if self.mpo_geometry == "adjacent-ordered":
            start_site = self.rng.integers(0, self.num_qudits-self.mpo_num_sites+1)
            modes = list(range(start_site, start_site+self.mpo_num_sites))
        elif self.mpo_geometry in {"random-ordered", "random"}:
            modes = list(range(self.num_qudits))
            self.rng.shuffle(modes)
            modes = modes[:self.mpo_num_sites]
            modes = sorted(modes)
        else:
            raise ValueError(f"controlled-tensor-mpo geometry {self.mpo_geometry} not supported")
        
        target_modes = []
        control_modes = []
        if self.ct_target_place == "first":
            target_modes = [modes[0]]
            control_modes = modes[1:]
        elif self.ct_target_place == "middle":
            if(len(modes) < 3):
                raise ValueError(f"To apply target in the middle, #qubits should be > 2")
            idx = self.rng.integers(1, len(modes)-1)
            target_modes = [modes[idx]]
            modes.pop(idx)
            control_modes = modes
        elif self.ct_target_place == "last":
            target_modes = [modes[-1]]
            control_modes = modes[:-1]
        else:
            raise ValueError(f"controlled-tensor target place {self.ct_target_place} not supported")
        
        # control values
        control_values = []
        control_modes = sorted(control_modes)
        for cm in control_modes:
            v = self.rng.integers(0, self.state_dims[cm])
            control_values.append(v)
        # target data
        target_phys_dim = self.state_dims[target_modes[0]] # Currently we support only single-qubit target
        shape = (target_phys_dim, target_phys_dim)
        transpose_order = (1, 0)
        t = self.backend.random(shape, self.dtype, self.rng)
        try:
            t = t + t.conj().transpose(*transpose_order)
        except TypeError:
            t = t + t.conj().permute(*transpose_order)
        t /= self.backend.norm(t)
        gate_info = {'control_modes': control_modes, 'control_values': control_values}
        self._sequence.append((t, target_modes, gate_info))

    def compute_control_tensor(self, control_dim, control_val, rank, direction):
        c1_rank3 = self.backend.asarray([1, 0, 0, 0,  0, 0, 0, 1]).reshape(2, 2, 2)
        c0_rank3_dwon = self.backend.asarray([0, 0, 1, 0,  0, 1, 0, 0]).reshape(2, 2, 2)
        c0_rank3_up = self.backend.asarray([0, 0, 0, 1,  1, 0, 0, 0]).reshape(2, 2, 2)
        c1_rank4_down = self.backend.asarray([1, 0, 0, 0,  0, 1, 0, 0,  1, 0, 0, 0,  0, 0, 0, 1]).reshape(2, 2, 2, 2)
        c1_rank4_up = self.backend.asarray([1, 0, 1, 0,  0, 1, 0, 0,  0, 0, 0, 0,  0, 0, 0, 1]).reshape(2, 2, 2, 2)
        c0_rank4_down = self.backend.asarray([1, 0, 0, 0,  0, 1, 0, 0,  0, 0, 1, 0,  0, 1, 0, 0]).reshape(2, 2, 2, 2)
        c0_rank4_up = self.backend.asarray([1, 0, 0, 0,  0, 1, 0, 1,  0, 0, 1, 0,  0, 0, 0, 0]).reshape(2, 2, 2, 2)
        
        if control_dim == 2:
            if rank == "rank-3":
                if control_val == 1:
                    return c1_rank3
                elif control_val == 0 and direction == "down":
                     return c0_rank3_dwon
                elif control_val == 0 and direction == "up":
                        return c0_rank3_up
                else:
                    raise ValueError(f" Failed! Computing control tensor with rank {rank} and direction {direction} is not supported.")
            
            
            elif rank == "rank-4":
                if control_val == 1 and direction == "down":
                    return c1_rank4_down
                elif control_val == 1 and direction == "up":
                    return c1_rank4_up
                elif control_val == 0 and direction == "down":
                    return c0_rank4_down
                elif control_val == 0 and direction == "up":
                    return c0_rank4_up
                else:
                    raise ValueError(f" Failed! Computing control tensor with rank {rank} and direction {direction} is not supported.")
            else:
                raise ValueError(f" Failed! Control tensor can be rank-3 or rank-4, {rank} is not supported.")

        else: # It is a qudit with arbitrary extent/dimension
            if rank == "rank-3":
                if direction == "down":
                    shape = (control_dim, 2, control_dim)
                    ctrl_tensor = self.backend.zeros(shape)
                    for i in range(control_dim):
                        if i == control_val:
                            b = 1
                        else:
                            b = 0
                        ctrl_tensor[i][b][i] = 1
                    return ctrl_tensor
                elif direction == "up":
                    shape = (2, control_dim, control_dim)
                    ctrl_tensor = self.backend.zeros(shape)
                    for i in range(control_dim):
                        if i == control_val:
                            b = 1
                        else:
                            b = 0
                        ctrl_tensor[b][i][i] = 1
                    return ctrl_tensor
                else:
                    raise ValueError(f" Failed! Computing control tensor with direction {direction} is not supported.")

            elif rank == "rank-4":
                if direction == "down":
                    shape = (2, control_dim, 2, control_dim)
                    ctrl_tensor = self.backend.zeros(shape)
                    for b1 in range(2):
                        for i in range(control_dim):
                            if b1 == 1 and i == control_val:
                                b2 = 1
                            else:
                                b2 = 0
                            ctrl_tensor[b1][i][b2][i] = 1
                    return ctrl_tensor
                elif direction == "up":
                    shape = (2, control_dim, 2, control_dim)
                    ctrl_tensor = self.backend.zeros(shape)
                    for b2 in range(2):
                        for i in range(control_dim):
                            if b2 == 1 and i == control_val:
                                b1 = 1
                            else:
                                b1 = 0
                            ctrl_tensor[b1][i][b2][i] = 1
                    return ctrl_tensor
                else:
                    raise ValueError(f" Failed! Computing control tensor with direction {direction} is not supported.")

            else:
                raise ValueError(f" Failed! Control tensor can be rank-3 or rank-4, {rank} is not supported.")

    def compute_ct_mpo_tensors(self, control_modes, control_vals, target_modes, target_data):
        # Note: Input target_data has mode ABC...abc where ABCD are bra modes and abcd are ket modes
        # output MPO tensors (provide to apply_mpo) should have mode panA where p and n refers to modes connecting to previous and next site
        tensors = []
        modes = control_modes + target_modes
        modes = sorted(modes)
        n_qudits = len(modes)
        target_tensor_applied = 0
        for i, q in enumerate(modes):
            if i == 0: # rank-3
                if q == target_modes[0]: # target tensor
                    target = target_data.reshape(1, -1)[0]
                    t_dim = self.state_dims[q]
                    c0 = [0] * (t_dim ** 2)
                    for i in range(t_dim):
                        idx = i + (i * t_dim)
                        c0[idx] = 1
                    c0 = self.backend.asarray(c0)
                    t_temp = self.backend.vstack([c0, target])
                    # modes (n, A, a), i.e, virtual, bra, ket
                    t_temp = t_temp.reshape(2, t_dim, t_dim)
                    # convert to modes (a, n, A), i.e, ket, virtual, bra
                    try:
                        t_temp = t_temp.transpose(2, 0, 1)
                    except TypeError:
                        t_temp = t_temp.permute(2, 0, 1)
                    t = self.backend.asarray(t_temp, dtype=self.dtype)
                    target_tensor_applied = 1
                    tensors.append(t)
                else: # control tensor
                    c = self.compute_control_tensor(self.state_dims[q], control_vals[0], "rank-3", "down")
                    c = self.backend.asarray(c, dtype=self.dtype)
                    tensors.append(c)

            elif i == n_qudits-1: # rank-3
                if q == target_modes[0]: # target tensor
                    target = target_data.reshape(1, -1)[0]
                    t_dim = self.state_dims[q]
                    c0 = [0] * (t_dim ** 2)
                    for i in range(t_dim):
                        idx = i + (i * t_dim)
                        c0[idx] = 1
                    c0 = self.backend.asarray(c0)
                    # modes (p, A, a), i.e, virtual, bra, ket
                    t_temp = self.backend.vstack([c0, target])
                    t_temp = t_temp.reshape(2, t_dim, t_dim)
                    # convert to modes (p, a, A), i.e, virtual, ket, bra
                    try:
                        t_temp = t_temp.transpose(0, 2, 1)
                    except TypeError:
                        t_temp = t_temp.permute(0, 2, 1)
                    t = self.backend.asarray(t_temp, dtype=self.dtype)
                    target_tensor_applied = 1
                    tensors.append(t)
                else: # control tensor
                    c = self.compute_control_tensor(self.state_dims[q], control_vals[i-1], "rank-3", "up")
                    c = self.backend.asarray(c, dtype=self.dtype)
                    tensors.append(c)

            else: # rank-4
                if q == target_modes[0]: # target tensor
                    target = target_data.reshape(1, -1)[0]
                    t_dim = self.state_dims[q]
                    c0 = [0] * (t_dim ** 2)
                    for i in range(t_dim):
                        idx = i + (i * t_dim)
                        c0[idx] = 1
                    c0 = self.backend.asarray(c0)
                    t_temp = self.backend.vstack([c0, c0, c0, target])
                    # modes (p, n, A, a)
                    t_temp = t_temp.reshape(2, 2, t_dim, t_dim)
                    # convert to (p, a, n, A)
                    try:
                        t_temp = t_temp.transpose(0, 3, 1, 2)
                    except TypeError:
                        t_temp = t_temp.permute(0, 3, 1, 2)
                    t = self.backend.asarray(t_temp, dtype=self.dtype)
                    target_tensor_applied = 1
                    tensors.append(t)
                else: # control tensor
                    if target_tensor_applied == 1:
                        c = self.compute_control_tensor(self.state_dims[q], control_vals[i-1], "rank-4", "up")
                        c = self.backend.asarray(c, dtype=self.dtype)
                        tensors.append(c)
                    else:
                        c = self.compute_control_tensor(self.state_dims[q], control_vals[i], "rank-4", "down")
                        c = self.backend.asarray(c, dtype=self.dtype)
                        tensors.append(c)

        return tensors

    def get_sv_contraction_expression(self):
        operands = []
        # initial qudit mode
        qudit_modes = list(range(self.num_qudits))
        mode_frontier = self.num_qudits

        initial_state = self.get_initial_state()
        if self.initial_mps_dim is None:
            for i, t in enumerate(initial_state):
                operands += [t, [qudit_modes[i]]]            
        else:
            prev_mode = None
            for i, t in enumerate(initial_state):
                if i == 0:
                    modes = (qudit_modes[i], mode_frontier)
                elif i == self.num_qudits - 1:
                    modes = (prev_mode, qudit_modes[i])
                else:
                    modes = (prev_mode, qudit_modes[i], mode_frontier)
                prev_mode = mode_frontier
                mode_frontier += 1
                operands += [t, modes]
        
        for op, qudits, gate_info in self.sequence:
            if gate_info is not None:
                if 'control_values' in gate_info and 'control_modes' in gate_info:
                    # convert control tensor into MPO
                    ctrl_modes, ctrl_vals = gate_info['control_modes'], gate_info['control_values']
                    op = self.compute_ct_mpo_tensors(ctrl_modes, ctrl_vals, qudits, op)
                    qudits = qudits + ctrl_modes
                    qudits = sorted(qudits)
                    gate_info = None
                elif 'diagonal_gate' in gate_info:
                    pass
                else:
                    raise RuntimeError("Not the expected code path")
            n_qudits = len(qudits)
            if gate_info is not None and 'diagonal_gate' in gate_info:
                modes = [qudit_modes[q] for q in qudits]
                operands += [op, modes]
            elif isinstance(op, (list, tuple)):
                # for MPO
                prev_mode = None
                for i, q in enumerate(qudits):
                    mode_in = qudit_modes[q]
                    qudit_modes[q] = mode_frontier 
                    mode_frontier += 1
                    if i == 0:
                        modes = [mode_in, mode_frontier, qudit_modes[q]]
                        prev_mode = mode_frontier
                        mode_frontier += 1
                    elif i == n_qudits - 1:
                        modes = [prev_mode, mode_in, qudit_modes[q]]
                    else:
                        modes = [prev_mode, mode_in, mode_frontier, qudit_modes[q]]
                        prev_mode = mode_frontier
                        mode_frontier +=1
                    operands += [op[i], modes]
            else:
                modes_in = [qudit_modes[q] for q in qudits]
                modes_out = []
                for q in qudits:
                    qudit_modes[q] = mode_frontier
                    modes_out.append(mode_frontier)
                    mode_frontier +=1
                operands += [op, modes_out + modes_in]
        
        operands.append(qudit_modes)
        return operands
    
    def compute_state_vector(self):
        operands = self.get_sv_contraction_expression()
        return contract(*operands)

    def to_network_state(self, *, config=None, options=None, pure_state=None):
        p = pure_state if pure_state is not None else self.pure_state
        kwargs = {}
        if p is not None:
            kwargs['pure_state'] = p
        network_state = NetworkState(self.state_dims, dtype=self.dtype, config=config, options=options, **kwargs)
        if self.initial_mps_dim is not None:
            network_state.set_initial_mps(self.get_initial_state())
        apply_factory_sequence(network_state, self.sequence)
        return network_state
