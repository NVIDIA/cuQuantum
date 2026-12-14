#!/usr/bin/env python3
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES
#
# SPDX-License-Identifier: BSD-3-Clause

"""Example: a 10,000-qubit fermion checkerboard, using the pythonic cuPauliProp API.

Spinless fermions hop on a 100 x 100 square lattice, mapped to qubits by the Jordan-Wigner transformation.
Starting from a "checkerboard" state, we follow the occupation of the central site as the checkerboard
"melts" under Trotterized nearest-neighbor hopping, and check each result against the known, exact solution
of the circuit. The fermions stay free, so the Heisenberg-evolved observable grows only polynomially in the
number of Trotter steps, without truncation, to 331,776 Pauli strings of Pauli weight up to 2,324.

This is the pythonic counterpart of the C example ``fermion_checkerboard_example.cpp``, which explains the
physics in more detail, and has the same parameters and results. It dedicates 9.2 GB of GPU memory: in lieu
of letting every operation automatically allocate, it serves all memory requests from a fixed buffer.
"""
# Sphinx
import itertools
import time

import cupy as cp
import numpy as np
from nvmath import MemoryPointer

from cuquantum.pauliprop.experimental import (
    CliffordGate,
    LibraryHandle,
    PauliEncoding,
    PauliExpansion,
    PauliExpansionOptions,
    PauliRotationGate,
    get_num_packed_integers_per_pauli_string,
)

# The square lattice, with one qubit per site, in state |1> if the site holds a fermion
LATTICE_WIDTH = 100
LATTICE_HEIGHT = 100
NUM_QUBITS = LATTICE_WIDTH * LATTICE_HEIGHT

# The site whose occupation we follow
CENTER_X = LATTICE_WIDTH // 2
CENTER_Y = LATTICE_HEIGHT // 2

# Trotterized hopping under H = J sum h_jk, over nearest-neighbor bonds (j, k): each step applies
# exp(-i HOP_ANGLE h_jk) to every bond, in four layers of disjoint bonds
HOP_ANGLE = 0.2        # J dt
NUM_TROTTER_STEPS = 6  # The memory grows as its fourth power: 6 steps fit on a 16 GB GPU, but 7 do not
NUM_LAYERS_PER_STEP = 4

# After s steps, the observable involves the K = (4s)^2 sites of its light cone, and has K^2 Pauli strings
LIGHT_CONE_SIZE = (4 * NUM_TROTTER_STEPS) ** 2  # K
NUM_PAULI_STRINGS = LIGHT_CONE_SIZE**2          # K^2

# Capacities, in terms (a Pauli string and its coefficient). A rotation needs output room (2.1 K^2 with six
# steps, 2.43 K^2 with two) for twice its input, duplicates included, and 1.5 times that in workspace.
EXPANSION_CAPACITY = (5 * NUM_PAULI_STRINGS) // 2  # Enough for 1 to 9 steps
WORKSPACE_CAPACITY = (8 * EXPANSION_CAPACITY) // 5
SCRATCH_CAPACITY = NUM_PAULI_STRINGS               # For a copy of the deduplicated observable

# A term is a packed Pauli string and its float64 coefficient
NUM_PACKED_INTEGERS = get_num_packed_integers_per_pauli_string(NUM_QUBITS)
BYTES_PER_TERM = 8 * NUM_PACKED_INTEGERS + 8

# Deduplication keeps the expansion from otherwise growing exponentially, but at 10,000 qubits it costs more
# than a rotation, so deduplicating only after every 16th rotation is about twice as fast as after every one
NUM_ROTATIONS_BETWEEN_DEDUPLICATIONS = 16

# The absolute tolerance with which we check the results
TOLERANCE = 1e-10


def get_qubit_at_pos(x: int, y: int) -> int:
    """Return the qubit of site (x, y), numbering the sites row by row."""
    return x + LATTICE_WIDTH * y


def get_checkerboard_occupation() -> np.ndarray:
    """Return whether the checkerboard occupies the site of each qubit.

    It occupies the sites with odd x + y, so the central site starts empty.
    """
    y, x = np.divmod(np.arange(NUM_QUBITS), LATTICE_WIDTH)
    return (x + y) % 2 == 1


def get_bond_layer(layer: int) -> np.ndarray:
    """Return the bonds (j, k), with j < k, of one layer of a Trotter step, as the rows of an array.

    The layers hold the horizontal bonds starting at even x, then those starting at odd x, then the
    vertical bonds starting at even y, then those starting at odd y.
    """
    start = layer % 2
    if layer < 2:
        bonds = [(get_qubit_at_pos(x, y), get_qubit_at_pos(x + 1, y))
                 for y in range(LATTICE_HEIGHT) for x in range(start, LATTICE_WIDTH - 1, 2)]
    else:
        bonds = [(get_qubit_at_pos(x, y), get_qubit_at_pos(x, y + 1))
                 for y in range(start, LATTICE_HEIGHT - 1, 2) for x in range(LATTICE_WIDTH)]
    return np.array(bonds, dtype=np.int64).reshape(-1, 2)


def get_hop_rotations(j: int, k: int) -> list[PauliRotationGate]:
    """Return the two rotations whose product is exp(-i HOP_ANGLE h_jk), the hop between sites j < k.

    Jordan-Wigner, following the qubit order, maps h_jk = c_j^dag c_k + c_k^dag c_j to
    (X_j Z...Z X_k + Y_j Z...Z Y_k) / 2, with a Z on every qubit in between: a vertical hop acts on
    LATTICE_WIDTH + 1 = 101 consecutive qubits. The two Pauli strings commute, so the hop is the product of
    the rotations exp(-i angle/2 P) about them, both with angle = HOP_ANGLE.
    """
    qubits = list(range(j, k + 1))
    z_string = "Z" * (k - j - 1)
    return [PauliRotationGate(HOP_ANGLE, f"{pauli}{z_string}{pauli}", qubits) for pauli in "XY"]


def get_exact_central_occupation(bond_layers: list[np.ndarray], num_steps: int) -> float:
    """Return the exact occupation of the central site after num_steps Trotter steps.

    The hops keep the fermions free and conserve their number, so the evolved annihilation operator of the
    central site remains a linear combination of single-site ones, which makes this cheap. By symmetry,
    though, the occupation is even in HOP_ANGLE and the same for every order of the layers, so comparing with
    it cannot detect rotations of the wrong sign (or, equivalently, a wrong adjoint flag), nor layers applied
    in the wrong order.
    """
    # The evolved annihilation operator is the sum of amplitudes[r] c_r, initially the central site's
    amplitudes = np.zeros(NUM_QUBITS, dtype=np.complex128)
    amplitudes[get_qubit_at_pos(CENTER_X, CENTER_Y)] = 1.0

    # Each hop mixes the amplitudes of its two sites by the matrix [[cos, -i sin], [-i sin, cos]] of HOP_ANGLE
    diagonal = np.cos(HOP_ANGLE)
    off_diagonal = -1j * np.sin(HOP_ANGLE)

    # Apply the hops from the last to the first, as the simulation does, a layer of disjoint bonds at once
    for _ in range(num_steps):
        for bonds in reversed(bond_layers):
            j, k = bonds.T
            amplitudes_j = amplitudes[j]
            amplitudes_k = amplitudes[k]
            amplitudes[j] = diagonal * amplitudes_j + off_diagonal * amplitudes_k
            amplitudes[k] = off_diagonal * amplitudes_j + diagonal * amplitudes_k

    # The checkerboard is a Fock state, so the occupation sums |amplitudes[r]|^2 over its occupied sites r
    is_occupied = get_checkerboard_occupation()
    return float(np.sum(np.abs(amplitudes[is_occupied]) ** 2))


class PreAllocatedWorkspaceAllocator:
    """A workspace allocator which serves every request from the same preallocated buffer.

    This is safe only because our operations run one at a time, on one stream.
    """

    def __init__(self, device_id: int, size: int):
        with cp.cuda.Device(device_id):
            self._buffer = cp.empty(size, dtype=cp.uint8)

    def memalloc_async(self, size: int, stream) -> MemoryPointer:
        if size > self._buffer.nbytes:
            raise MemoryError(
                f"{size} bytes of workspace were requested, but only {self._buffer.nbytes} are preallocated")
        return MemoryPointer(self._buffer.data.ptr, size, finalizer=None)


def create_empty_expansion(
    handle: LibraryHandle, options: PauliExpansionOptions, capacity: int
) -> PauliExpansion:
    """Return an empty expansion with room for capacity terms, on buffers which we allocate.

    It holds CRUMB_I_X_Y_Z-encoded Pauli strings and real coefficients, as the observable stays Hermitian.
    """
    packed_paulis = cp.empty((capacity, NUM_PACKED_INTEGERS), dtype=cp.uint64)
    coefficients = cp.empty(capacity, dtype=cp.float64)
    return PauliExpansion(handle, NUM_QUBITS, num_terms=0, paulis=packed_paulis, coeffs=coefficients,
                          pauli_encoding=PauliEncoding.CRUMB_I_X_Y_Z, options=options)


def extend_light_cone(is_in_light_cone: np.ndarray, bonds: np.ndarray) -> np.ndarray:
    """Extend the light cone to the sites of the bonds which touch it, and return those bonds.

    The light cone holds the sites which the observable has reached. A hop between two sites outside it
    commutes with the observable, even where their Pauli strings overlap, so skipping it is exact: this cuts
    the circuit's 237,600 rotations to 4,870. As a layer's bonds are disjoint, the added sites touch none of
    the layer's other bonds.
    """
    light_cone_bonds = bonds[is_in_light_cone[bonds].any(axis=1)]
    is_in_light_cone[light_cone_bonds] = True
    return light_cone_bonds


def apply_hops(
    observable: PauliExpansion, spare: PauliExpansion, bonds: np.ndarray, num_rotations: int
) -> tuple[PauliExpansion, PauliExpansion, int]:
    """Evolve the observable through the hops on a layer's bonds.

    Each rotation writes its output to the spare expansion, and the two then swap roles. Return the evolved
    observable, the spare expansion, and the number of rotations applied so far, in the whole simulation.
    """
    # The two rotations of every hop, in the order of the bonds
    rotations = [rotation for j, k in bonds.tolist() for rotation in get_hop_rotations(j, k)]

    # Deduplicate after every 16th rotation of the simulation, and after the layer's last one, so that we
    # evaluate the expectation value, and the trace, of a deduplicated expansion
    last_rotation_number = num_rotations + len(rotations)
    for rotation_number, rotation in enumerate(rotations, start=num_rotations + 1):
        is_last_of_layer = rotation_number == last_rotation_number
        deduplicate = is_last_of_layer or rotation_number % NUM_ROTATIONS_BETWEEN_DEDUPLICATIONS == 0
        evolved = observable.apply_operator(
            rotation, expansion_out=spare, adjoint=True, keep_duplicates=not deduplicate)
        observable, spare = evolved, observable
    return observable, spare, last_rotation_number


def get_expectation_value_in_checkerboard(
    observable: PauliExpansion, scratch_expansions: list[PauliExpansion], is_in_light_cone: np.ndarray
) -> float:
    """Return the expectation value of the observable in the checkerboard state.

    The checkerboard state is prepared from the all-zero state by applying X gates upon the occupied sites.
    Since we are evolving the circuit in the Heisenberg picture, such gates can be incorporated into our
    propagation and applied last. Only Pauli strings of I and Z contribute in the all-zero state, and in
    this observable, each of those is a single Z upon a light-cone site, so we skip the X gates outside the
    light cone.
    """
    # Apply the X gates to a copy of the observable, alternating between the two scratch expansions
    occupied_qubits = np.flatnonzero(is_in_light_cone & get_checkerboard_occupation())
    current = observable
    for qubit, expansion_out in zip(occupied_qubits.tolist(), itertools.cycle(scratch_expansions)):
        current = current.apply_operator(CliffordGate("X", [qubit]), expansion_out=expansion_out,
                                         adjoint=True, keep_duplicates=True)  # X gates create no duplicates

    # The expectation value of the copy in |0...0> is returned as a significand and a base-two exponent
    significand, exponent = current.trace_with_zero_state()
    return significand * 2.0**exponent


def evolve_and_evaluate(
    observable: PauliExpansion, spare: PauliExpansion, scratch_expansions: list[PauliExpansion]
) -> tuple[PauliExpansion, list[float]]:
    """Evolve the observable through the circuit, printing a row of the table after every Trotter step.

    Return the evolved observable, and the deviation of each step's occupation from the exact one.
    """
    # Every Trotter step applies the same four layers of disjoint bonds
    bond_layers = [get_bond_layer(layer) for layer in range(NUM_LAYERS_PER_STEP)]

    # At first, the light cone holds only the central site
    is_in_light_cone = np.zeros(NUM_QUBITS, dtype=bool)
    is_in_light_cone[get_qubit_at_pos(CENTER_X, CENTER_Y)] = True

    # Apply one Trotter step at a time, printing a row of the table after each
    print(" step   J t   <n> cuPauliProp        <n> exact   Pauli strings   max. weight   elapsed")
    num_rotations = 0
    deviations = []
    start_time = time.perf_counter()
    for step in range(1, NUM_TROTTER_STEPS + 1):
        # Z(t) = U^dag Z U for the circuit U, so we apply each layer's adjoint, from the last to the first,
        # skipping the hops which do not touch the light cone
        for bonds in reversed(bond_layers):
            light_cone_bonds = extend_light_cone(is_in_light_cone, bonds)
            observable, spare, num_rotations = apply_hops(observable, spare, light_cone_bonds, num_rotations)

        # Evaluate the occupation (1 - <Z>) / 2, and compare it with the exact solution of the circuit
        z_expectation_value = get_expectation_value_in_checkerboard(
            observable, scratch_expansions, is_in_light_cone)
        occupation = (1.0 - z_expectation_value) / 2.0
        exact_occupation = get_exact_central_occupation(bond_layers, step)
        deviations.append(abs(occupation - exact_occupation))

        # The Pauli string of largest weight spans the light cone, from its first qubit to its last
        light_cone_qubits = np.flatnonzero(is_in_light_cone)
        max_weight = light_cone_qubits[-1] - light_cone_qubits[0] + 1

        # Print the step's row, whose elapsed time includes evaluating the occupations and their exact values
        dimensionless_time = HOP_ANGLE * step  # J t
        elapsed_seconds = time.perf_counter() - start_time
        print(f"{step:5d}{dimensionless_time:6.2f}{occupation:18.12f}{exact_occupation:17.12f}"
              f"{observable.num_terms:16d}{max_weight:14d}{elapsed_seconds:8.1f} s")

    # The circuit has two rotations per hop
    num_circuit_rotations = 2 * NUM_TROTTER_STEPS * sum(len(bonds) for bonds in bond_layers)
    print()
    print(f"Rotations applied:  {num_rotations} of the circuit's {num_circuit_rotations} "
          "(the others commute with the observable)")
    return observable, deviations


def main():
    title = "cuPauliProp Fermion Checkerboard Example (pythonic API)"
    print(title)
    print("=" * len(title))
    print()

    # Step 1: Create a library handle, and describe the simulation.
    handle = LibraryHandle()
    center_qubit = get_qubit_at_pos(CENTER_X, CENTER_Y)
    print(f"Lattice:     {LATTICE_WIDTH} x {LATTICE_HEIGHT} sites = {NUM_QUBITS} qubits")
    print(f"Hopping:     {NUM_TROTTER_STEPS} Trotter steps of J dt = {HOP_ANGLE}")
    print(f"Observable:  occupation n = (1 - Z) / 2 of site ({CENTER_X}, {CENTER_Y}) = qubit {center_qubit}")
    print("State:       checkerboard, sites with odd x + y occupied")

    # Step 2: Create the workspace and the Pauli expansions, and populate the first with the observable.

    # Size the workspace in bytes, and report the GPU memory that we dedicate to it and the expansions
    workspace_size = WORKSPACE_CAPACITY * BYTES_PER_TERM
    total_bytes = (2 * EXPANSION_CAPACITY + 2 * SCRATCH_CAPACITY + WORKSPACE_CAPACITY) * BYTES_PER_TERM
    print(f"Memory:      {total_bytes / 1e9:.3g} GB dedicated")
    print()

    # Every operation receives the same workspace buffer, and fails if it needs more than workspace_size
    allocator = PreAllocatedWorkspaceAllocator(handle.device_id, workspace_size)
    options = PauliExpansionOptions(allocator=allocator, memory_limit=workspace_size)

    # Two expansions for the observable, as each rotation writes to the other, and two scratch expansions for
    # evaluating its expectation values. apply_operator raises an error if an output expansion is too small.
    observable = create_empty_expansion(handle, options, EXPANSION_CAPACITY)
    spare = create_empty_expansion(handle, options, EXPANSION_CAPACITY)
    scratch_expansions = [create_empty_expansion(handle, options, SCRATCH_CAPACITY) for _ in range(2)]

    # The observable is Z upon the central qubit, given as a (Pauli string, qubits, coefficient) tuple
    observable.populate_from([("Z", [center_qubit], 1.0)])

    # Step 3: Evolve the observable, evaluating its expectation value after every Trotter step.
    observable, deviations = evolve_and_evaluate(observable, spare, scratch_expansions)

    # Step 4: Report and check the results.

    # Unitary evolution preserves Tr(Z(t)^2) = 2^NUM_QUBITS, returned as a significand and a base-two exponent
    significand, exponent = observable.product_trace(observable)
    sum_of_squared_coefficients = significand * 2.0 ** (exponent - NUM_QUBITS)
    print(f"Tr(Z(t)^2):         {significand:.15f} x 2^{int(exponent)} (exact: 2^{NUM_QUBITS})")
    print(f"Largest deviation:  {max(deviations):.1e} from the exact <n>")

    # Each occupation must match the exact one, and the squared coefficients must still sum to one
    matches_exact = all(deviation < TOLERANCE for deviation in deviations)  # False if a deviation is NaN
    is_normalized = abs(sum_of_squared_coefficients - 1.0) < TOLERANCE
    if not matches_exact:
        raise RuntimeError(f"An occupation does not match the exact one to within {TOLERANCE:g}.")
    if not is_normalized:
        raise RuntimeError(f"The squared coefficients sum to {sum_of_squared_coefficients!r}, not one.")
    print("The results are correct.")


main()
