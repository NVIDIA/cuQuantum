#!/usr/bin/env python3
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES
#
# SPDX-License-Identifier: BSD-3-Clause

"""Example: hybrid breadth-first and depth-first Pauli propagation, using the pythonic cuPauliProp API.

We evolve the observable Z_0 through a 100-qubit brickwork of random two-qubit Pauli rotations without any
truncation, although its Pauli expansion would outgrow the memory dedicated to it. Gates are first applied
breadth-first, each to the entire expansion, until one is refused because its output could outgrow the
preallocated buffers. That gate's input, the frontier, is then divided into views, each propagated depth-first
through the remaining gates, and their contributions to the expectation value are summed.

This is the pythonic counterpart of the C example ``bfs_dfs_hybrid_example.cpp``. Python's random module draws
a different circuit, whose expansion happens to grow more slowly, so this example dedicates only 0.8 GB of
device memory: enough for the breadth-first phase to reach the final layer, leaving most of the GPU free.
"""
# Sphinx
import math
import random
import time
from dataclasses import dataclass
from itertools import pairwise

import cupy as cp
from nvmath import MemoryPointer

from cuquantum.pauliprop.experimental import (
    LibraryHandle,
    PauliEncoding,
    PauliExpansion,
    PauliExpansionOptions,
    PauliExpansionView,
    PauliRotationGate,
    get_num_packed_integers_per_pauli_string,
)

# Parameters of the example, which may be changed

# Number of qubits represented by each Pauli expansion, arranged in a ring
NUM_EXPANSION_QUBITS = 100

# Number of brickwork layers of random two-qubit Pauli rotations
NUM_LAYERS = 15

# Number of views into which the frontier is divided, each of which is propagated depth-first
NUM_DEPTH_FIRST_VIEWS = 10

# Bytes of device memory dedicated to the simulation
MEMORY_BUDGET = 800_000_000

# Seed of the random circuit
RNG_SEED = 1234

# Packed Pauli encoding of every expansion: either CRUMB_I_X_Y_Z or PLANE_I_X_Z_Y works
PAULI_ENCODING = PauliEncoding.CRUMB_I_X_Y_Z

# Expectation value of Z_0, whatever the budget and views; set it to None after changing the circuit
REFERENCE_EXPECTATION_VALUE = -0.1590109465251898

# Absolute tolerance of the reference check, which allows for rounding errors (we saw at most 8e-17)
REFERENCE_TOLERANCE = 1e-12


def create_random_brickwork_circuit() -> list[PauliRotationGate]:
    """Return the gates of the random brickwork circuit, in their order of application to the observable.

    Layers alternately pair the qubits (0, 1), (2, 3), ... and (1, 2), ..., (NUM_EXPANSION_QUBITS - 1, 0),
    starting with the former. In the Heisenberg picture, the expectation value <0| U^dagger Z_0 U |0> of Z_0,
    in the state prepared by the circuit U = G_1 G_2 ... G_N, is computed by conjugating Z_0 with the adjoint
    of each gate in turn, starting with G_1, the last gate to act upon the state. The gates being random, we
    simply draw them in that order.
    """
    # Each layer pairs up all qubits of the ring, so their number must be even
    if NUM_EXPANSION_QUBITS % 2 != 0:
        raise ValueError("The brickwork ring needs an even number of qubits")

    # Draw the gates layer by layer
    rng = random.Random(RNG_SEED)
    circuit = []
    for layer in range(NUM_LAYERS):
        for qubit in range(layer % 2, NUM_EXPANSION_QUBITS, 2):
            # Choose a random non-identity Pauli for each of the two qubits, and a random angle
            qubits = [qubit, (qubit + 1) % NUM_EXPANSION_QUBITS]
            paulis = rng.choices("XYZ", k=len(qubits))
            angle = rng.uniform(-math.pi, math.pi)
            circuit.append(PauliRotationGate(angle, paulis, qubits))
    return circuit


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


def try_apply_gate(
    view: PauliExpansionView, gate: PauliRotationGate, expansion_out: PauliExpansion
) -> tuple[bool, int]:
    """Apply the gate to the view, overwriting expansion_out, unless the output might not fit.

    Return whether the gate was applied, and the number of output terms under the worst-case expansion growth,
    in which every Pauli string in the view branches into two. The gate is applied in adjoint,
    P -> G^dagger P G, as the Heisenberg picture requires, without truncation but merging duplicate strings.
    """
    # Rehearse the application, which reports the worst-case number of output terms
    num_req_out_terms = view.apply_operator(gate, adjoint=True, rehearse=True).num_terms_required

    # Refuse the gate if expansion_out cannot hold that many, though only some strings branch in practice
    if num_req_out_terms > expansion_out.capacity:
        return False, num_req_out_terms

    # The output is sure to fit, so apply the gate
    view.apply_operator(gate, expansion_out=expansion_out, adjoint=True)
    return True, num_req_out_terms


def compute_expectation_value(view: PauliExpansionView) -> float:
    """Return the trace of the view with the all-zero state, Tr(view |0...0><0...0|)."""
    # The trace is returned as a significand and a base-two exponent
    significand, exponent = view.trace_with_zero_state()
    return significand * 2.0**exponent


@dataclass
class Frontier:
    """The expansion left by the breadth-first phase, and the number of gates applied to reach it."""

    expansion: PauliExpansion
    num_gates_applied: int


def propagate_breadth_first(
    circuit: list[PauliRotationGate], expansions: tuple[PauliExpansion, PauliExpansion]
) -> tuple[Frontier, PauliExpansion]:
    """Apply gates to the entire expansion until one is refused, and return the frontier and spare expansion.

    The first expansion holds the observable, and the two then take turns holding each gate's output.
    """
    # Announce the phase, and time it on the host, as every computation blocks
    print("Breadth-first phase...")
    start_time = time.perf_counter()

    # Apply the gates in turn, ping-ponging between the two expansions, until one is refused
    expansion_in, expansion_out = expansions
    num_gates_applied = 0
    next_reported_num_terms = 10
    for gate_number, gate in enumerate(circuit, start=1):
        # Attempt to apply the gate to a view of every term in the latest expansion
        was_applied, num_req_out_terms = try_apply_gate(expansion_in.view(), gate, expansion_out)

        # Report the refusal, which ends the breadth-first phase
        if not was_applied:
            print(f"  gate {gate_number} was refused, since its {expansion_in.num_terms} input terms could "
                  f"branch into {num_req_out_terms}, exceeding the expansion capacity of "
                  f"{expansion_out.capacity}")
            break

        # Report each time the expansion grows by another order of magnitude
        num_output_terms = expansion_out.num_terms
        if num_output_terms >= next_reported_num_terms:
            print(f"  after gate {gate_number}: {num_output_terms} terms")
            next_reported_num_terms *= 10

        # Treat the output expansion as the input to the next gate
        expansion_in, expansion_out = expansion_out, expansion_in
        num_gates_applied = gate_number

    # Summarize the phase, whose final expansion is the frontier
    elapsed_seconds = time.perf_counter() - start_time
    print(f"  applied {num_gates_applied} of {len(circuit)} gates, producing {expansion_in.num_terms} terms, "
          f"in {elapsed_seconds:.6g} seconds")
    print()
    return Frontier(expansion_in, num_gates_applied), expansion_out


def propagate_depth_first(
    circuit: list[PauliRotationGate], frontier: Frontier, spares: tuple[PauliExpansion, PauliExpansion]
) -> float:
    """Propagate each view of the frontier through the remaining gates, and return the expectation value.

    The frontier is divided into NUM_DEPTH_FIRST_VIEWS contiguous views, whose contributions to the
    expectation value are summed. The frontier stays untouched, as each view in turn is propagated by
    ping-ponging between the two spare expansions.
    """
    # Announce the phase, and time it on the host, as every computation blocks
    print("Depth-first phase...")
    start_time = time.perf_counter()

    # Divide the frontier into near-equal contiguous slices, one per view
    num_terms = frontier.expansion.num_terms
    slice_bounds = [k * num_terms // NUM_DEPTH_FIRST_VIEWS for k in range(NUM_DEPTH_FIRST_VIEWS + 1)]

    # Propagate each view through the remaining gates, summing their contributions and peak numbers of terms
    remaining_gates = circuit[frontier.num_gates_applied:]
    expansion_in, expansion_out = spares
    expectation_value = 0.0
    sum_of_peak_num_terms = 0
    for view_number, (start_index, end_index) in enumerate(pairwise(slice_bounds), start=1):
        # Create a view of the next slice of the untouched frontier
        view = frontier.expansion.view(start_index, end_index)
        peak_num_terms = view.num_terms

        # Apply the remaining gates in turn, ping-ponging between the two spare expansions
        for gate_number, gate in enumerate(remaining_gates, start=frontier.num_gates_applied + 1):
            # Attempt to apply the gate to the latest view
            was_applied, num_req_out_terms = try_apply_gate(view, gate, expansion_out)

            # A view which cannot reach the end would need subdividing, which this example does not do
            if not was_applied:
                raise RuntimeError(
                    f"Gate {gate_number} was refused for view {view_number}, since its {view.num_terms} "
                    f"terms could branch into {num_req_out_terms}, exceeding the expansion capacity of "
                    f"{expansion_out.capacity}. Increase NUM_DEPTH_FIRST_VIEWS.")

            # Treat the output expansion as the input to the next gate
            expansion_in, expansion_out = expansion_out, expansion_in
            view = expansion_in.view()
            peak_num_terms = max(peak_num_terms, view.num_terms)

        # The expectation value is linear in the expansion, so the views' contributions simply sum
        view_expectation_value = compute_expectation_value(view)
        expectation_value += view_expectation_value
        sum_of_peak_num_terms += peak_num_terms
        print(f"  view {view_number}: {end_index - start_index} terms, peaking at {peak_num_terms} terms, "
              f"contributed {view_expectation_value:.6g} (running sum {expectation_value:.6g})")

    # Summarize the phase; the views' peaks sum to an upper bound on the size of a breadth-first expansion
    elapsed_seconds = time.perf_counter() - start_time
    print(f"  applied the remaining {len(remaining_gates)} gates to each of {NUM_DEPTH_FIRST_VIEWS} views "
          f"in {elapsed_seconds:.6g} seconds")
    print(f"  the views' peaks sum to {sum_of_peak_num_terms} terms, versus the expansion capacity of "
          f"{expansion_out.capacity}")
    print()
    return expectation_value


def check_expectation_value(expectation_value: float) -> None:
    """Check the expectation value against REFERENCE_EXPECTATION_VALUE, raising an error if they disagree."""
    difference = abs(expectation_value - REFERENCE_EXPECTATION_VALUE)
    matches_reference = difference <= REFERENCE_TOLERANCE  # False if the expectation value is NaN
    if not matches_reference:
        raise RuntimeError(
            f"The expectation value {expectation_value!r} differs from the reference value "
            f"{REFERENCE_EXPECTATION_VALUE!r} by {difference:.1e}, more than the tolerance of "
            f"{REFERENCE_TOLERANCE:.0e}. After changing NUM_EXPANSION_QUBITS, NUM_LAYERS or RNG_SEED, "
            "set REFERENCE_EXPECTATION_VALUE to None.")
    print(f"The expectation value agrees with the reference value {REFERENCE_EXPECTATION_VALUE!r} "
          f"to within {difference:.1e}")
    print()


def main():
    title = "cuPauliProp breadth-first/depth-first hybrid example (pythonic API)"
    print(title)
    print("=" * len(title))
    print()

    # Step 1: Create a library handle.
    handle = LibraryHandle()

    # Step 2: Create the workspace and the Pauli expansions, and populate the first with the observable.

    # Determine how many bytes each term takes
    num_packed_integers = get_num_packed_integers_per_pauli_string(NUM_EXPANSION_QUBITS)
    bytes_per_term = 8 * num_packed_integers + 8  # A packed Pauli string and its float64 coefficient

    # Dedicate half of the memory budget to the workspace, and divide the other half between three expansions
    workspace_size = MEMORY_BUDGET // 2
    capacity = (MEMORY_BUDGET - workspace_size) // 3 // bytes_per_term

    # Draw all workspace from one preallocated buffer, which caps its size, and make computations blocking
    allocator = PreAllocatedWorkspaceAllocator(handle.device_id, workspace_size)
    options = PauliExpansionOptions(allocator=allocator, memory_limit=workspace_size, blocking=True)

    # Create three empty expansions. The breadth-first phase ping-pongs between A and B, leaving the
    # frontier in one of them; the depth-first phase ping-pongs between the other and C.
    expansion_a, expansion_b, expansion_c = (
        PauliExpansion(
            handle, NUM_EXPANSION_QUBITS, num_terms=0,
            paulis=cp.empty((capacity, num_packed_integers), dtype=cp.uint64),
            coeffs=cp.empty(capacity, dtype=cp.float64),
            pauli_encoding=PAULI_ENCODING, options=options)
        for _ in range(3)
    )

    # Populate A with the observable Z_0, given as a (Pauli string, qubits, coefficient) tuple
    expansion_a.populate_from([("Z", [0], 1.0)])

    # Step 3: Describe the simulation.
    num_gates_per_layer = NUM_EXPANSION_QUBITS // 2
    workspace_gigabytes = workspace_size / 1e9
    expansion_gigabytes = capacity * bytes_per_term / 1e9
    print(f"Observable: Z_0 upon {NUM_EXPANSION_QUBITS} qubits")
    print(f"Circuit:    {NUM_LAYERS} brickwork layers of {num_gates_per_layer} random two-qubit "
          "Pauli rotations")
    print(f"Memory:     workspace of {workspace_gigabytes:.6g} GB, and three expansions of "
          f"{expansion_gigabytes:.6g} GB (capacity {capacity} terms) each")
    print()

    # Step 4: Prepare the circuit, and start the timer.
    circuit = create_random_brickwork_circuit()
    start_time = time.perf_counter()

    # Step 5: Apply gates breadth-first, each to the entire expansion, until one is refused.
    frontier, spare = propagate_breadth_first(circuit, (expansion_a, expansion_b))

    # Step 6: Propagate the frontier depth-first through the remaining gates, if any.
    if frontier.num_gates_applied < len(circuit):
        expectation_value = propagate_depth_first(circuit, frontier, (spare, expansion_c))
    else:
        # The whole circuit fit in memory, so the frontier is the final expansion
        print("The entire circuit was applied breadth-first, so no depth-first phase is necessary")
        print()
        expectation_value = compute_expectation_value(frontier.expansion.view())

    # Step 7: Report the results.
    total_seconds = time.perf_counter() - start_time
    print(f"Expectation value: {expectation_value:.6g}")
    print(f"Total runtime:     {total_seconds:.6g} seconds")
    print()

    # Step 8: Check the expectation value against the reference value, if there is one.
    if REFERENCE_EXPECTATION_VALUE is not None:
        check_expectation_value(expectation_value)


main()
