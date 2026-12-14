#!/usr/bin/env python3
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES
#
# SPDX-License-Identifier: BSD-3-Clause

"""Example: how often to deduplicate a Pauli expansion, using the pythonic cuPauliProp API.

Evolving an observable through a circuit can reach a Pauli string along many paths, each of which leaves its
own term in the Pauli expansion. Deduplication merges these terms into one, summing their coefficients: it
keeps the expansion small, but costs time and workspace. We evolve the average magnetization of a
transverse-field Ising model on a 6 x 5 lattice through three Trotter steps, without truncation. Deduplicating
after every N-th operator, we time every interval N from 1 upward, until one needs more memory than we
dedicate. This shows that the optimal frequency of deduplication can be non-trivial to predict.

This is the pythonic counterpart of the C example ``deduplication_frequency_example.cpp``, and gives the same
statistics and expectation value for every interval that both run. It dedicates 5 GiB of GPU memory rather
than 10.5 GiB, so its sweep stops at N = 46 rather than 59; EXPANSION_CAPACITY = 2**27 and
WORKSPACE_SIZE = 9 * 2**29 restore the C example's sizes and sweep. The pythonic API adds about 0.2 ms of host
work to each operator, which shrinks the relative differences between the intervals' runtimes.
"""
# Sphinx
import time
from collections.abc import Callable
from dataclasses import dataclass

import cupy as cp
from nvmath import MemoryPointer

from cuquantum.bindings.cupauliprop import Status, cuPauliPropError
from cuquantum.pauliprop.experimental import (
    LibraryHandle,
    OperatorApplicationRehearsalInfo,
    PauliEncoding,
    PauliExpansion,
    PauliExpansionOptions,
    PauliRotationGate,
    RehearsalInfo,
    get_num_packed_integers_per_pauli_string,
)

# The lattice, with open boundaries
LATTICE_WIDTH = 6
LATTICE_HEIGHT = 5
NUM_QUBITS = LATTICE_WIDTH * LATTICE_HEIGHT

# The transverse-field Ising model H = J sum_<i,j> Z_i Z_j + h sum_i X_i, over nearest-neighbor bonds <i,j>
COUPLING = 1.0  # J
FIELD = 1.0     # h

# First-order Trotter steps of duration dt, made of Pauli rotations exp(-i angle/2 P)
NUM_TROTTER_STEPS = 3
TIME_STEP = 0.25                              # dt
X_ROTATION_ANGLE = 2 * FIELD * TIME_STEP      # exp(-i h dt X_i) on every site
ZZ_ROTATION_ANGLE = 2 * COUPLING * TIME_STEP  # exp(-i J dt Z_i Z_j) on every bond

# The GPU memory that we dedicate: two expansions of 1.5 GiB, and a workspace of 2 GiB
EXPANSION_CAPACITY = 2**26  # Terms per expansion
WORKSPACE_SIZE = 2 * 2**30  # Bytes
NUM_PACKED_INTEGERS = get_num_packed_integers_per_pauli_string(NUM_QUBITS)  # uint64 per Pauli string
BYTES_PER_TERM = 8 * NUM_PACKED_INTEGERS + 8  # A packed Pauli string and its float64 coefficient
BYTES_PER_GIB = 2**30

# The sweep, which runs every interval NUM_TRIALS times and reports its fastest trial
NUM_TRIALS = 3
TOLERANCE = 1e-12  # How closely every interval's expectation value must agree with N = 1's


def get_qubit(x: int, y: int) -> int:
    """Return the qubit of site (x, y), numbering the sites row by row."""
    return x + LATTICE_WIDTH * y


def get_trotter_circuit() -> list[PauliRotationGate]:
    """Return the Pauli rotations of all Trotter steps, in circuit order."""
    # Horizontal bonds, in layers of disjoint bonds (a brickwork) starting at even and then odd x
    bonds = []
    for parity in range(2):
        for y in range(LATTICE_HEIGHT):
            for x in range(parity, LATTICE_WIDTH - 1, 2):
                bonds.append([get_qubit(x, y), get_qubit(x + 1, y)])

    # Vertical bonds, likewise in layers starting at even and then odd y
    for parity in range(2):
        for x in range(LATTICE_WIDTH):
            for y in range(parity, LATTICE_HEIGHT - 1, 2):
                bonds.append([get_qubit(x, y), get_qubit(x, y + 1)])

    # Each step rotates every site about X, and then every bond about ZZ
    circuit = []
    for _ in range(NUM_TROTTER_STEPS):
        circuit += [PauliRotationGate(X_ROTATION_ANGLE, "X", [qubit]) for qubit in range(NUM_QUBITS)]
        circuit += [PauliRotationGate(ZZ_ROTATION_ANGLE, "ZZ", bond) for bond in bonds]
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


@dataclass
class PropagationResult:
    """The statistics, expectation value and runtime of one propagation trial."""

    fits_in_memory: bool = True          # False if an operation would have exceeded the dedicated memory
    num_deduplications: int = 0          # Operators applied with keep_duplicates=False
    max_num_terms: int = 0               # Largest expansion produced, counting duplicates
    memory_needed_bytes: int = 0         # Needed by two expansions and a workspace for every operation
    expectation_value: float = 0.0       # <0...0| observable(t) |0...0>
    runtime_seconds: float = 0.0         # From the first operator to the expectation value


def rehearse(operation: Callable[..., RehearsalInfo], *args, **kwargs) -> RehearsalInfo | None:
    """Return what an operation could need, or None if its workspace would exceed the memory limit.

    Passing rehearse=True to an operation reports what it could need without performing it, but raises
    cuPauliPropError, with status INSUFFICIENT_WORKSPACE, if its workspace would exceed the memory limit.
    """
    try:
        return operation(*args, **kwargs, rehearse=True)
    except cuPauliPropError as error:
        if error.status == Status.INSUFFICIENT_WORKSPACE:
            return None
        raise


def run_propagation_trial(
    circuit: list[PauliRotationGate],
    observable: list[tuple[str, list[int], float]],
    deduplication_interval: int,
    expansions: list[PauliExpansion],
) -> PropagationResult:
    """Evolve the observable through the circuit, and compute its expectation value in |0...0>.

    We deduplicate the output of every N-th operator but the last, where N is deduplication_interval, and
    abandon the propagation before its first operation that would exceed the dedicated memory. The two
    expansions alternate as input and output, and their options provide the workspace of every operation.
    """
    # The statistics, and the most output terms and workspace that any operation needs
    result = PropagationResult()
    max_needs = OperatorApplicationRehearsalInfo(0, 0, 0)

    # Populate the input expansion, then start the timer: populate_from returns once the terms are in place
    expansion_in, expansion_out = expansions
    expansion_in.populate_from(observable)
    result.max_num_terms = len(observable)
    start_time = time.perf_counter()

    # Evolve in the Heisenberg picture, applying the adjoints of the gates in reverse order
    num_operators = len(circuit)
    for operator_number, gate in enumerate(reversed(circuit), start=1):
        # Deduplicate every N-th operator's output, except the last: duplicates don't change the trace
        keep_duplicates = operator_number % deduplication_interval != 0 or operator_number == num_operators

        # Abandon the propagation if the operator's workspace or output would exceed the dedicated memory
        view = expansion_in.view()
        needs = rehearse(view.apply_operator, gate, adjoint=True, keep_duplicates=keep_duplicates)
        if needs is None or needs.num_terms_required > expansion_out.capacity:
            return PropagationResult(fits_in_memory=False)
        max_needs |= needs

        # Apply the operator, overwriting the output expansion, and record its statistics
        view.apply_operator(gate, expansion_out=expansion_out, adjoint=True, keep_duplicates=keep_duplicates)
        result.max_num_terms = max(result.max_num_terms, expansion_out.num_terms)
        if not keep_duplicates:
            result.num_deduplications += 1

        # The output expansion becomes the input of the next operator
        expansion_in, expansion_out = expansion_out, expansion_in

    # Likewise abandon the propagation if the trace's workspace would exceed the dedicated memory
    evolved_observable = expansion_in.view()
    trace_needs = rehearse(evolved_observable.trace_with_zero_state)
    if trace_needs is None:
        return PropagationResult(fits_in_memory=False)
    max_needs |= trace_needs

    # Compute the expectation value <0...0| observable(t) |0...0> from the trace's significand and exponent
    significand, exponent = evolved_observable.trace_with_zero_state()
    result.expectation_value = significand * 2.0**exponent

    # The trace returns once the GPU has finished all the work, so we can stop the timer
    result.runtime_seconds = time.perf_counter() - start_time

    # Record the memory needed: two expansions that hold the largest output, and the largest workspace
    bytes_per_expansion = max_needs.num_terms_required * BYTES_PER_TERM
    result.memory_needed_bytes = 2 * bytes_per_expansion + max_needs.device_scratch_workspace_required
    return result


def get_abbreviated_term_count(count: int) -> str:
    """Abbreviate a count to three significant figures and a magnitude suffix, e.g. 4489522 to 4.49M."""
    # Divide by thousands while the value would round to 1000 or more, up to billions
    suffixes = ["", "K", "M", "B"]
    value = float(count)
    magnitude = 0
    while value >= 999.5 and magnitude < len(suffixes) - 1:
        value /= 1000
        magnitude += 1

    # Keep three significant figures, except that counts below 1000 have no decimals
    if magnitude == 0 or value >= 99.95:
        decimals = 0
    elif value >= 9.995:
        decimals = 1
    else:
        decimals = 2
    return f"{value:.{decimals}f}{suffixes[magnitude]}"


def sweep_deduplication_intervals(
    circuit: list[PauliRotationGate],
    observable: list[tuple[str, list[int], float]],
    expansions: list[PauliExpansion],
) -> dict[int, PropagationResult]:
    """Time every deduplication interval N from 1 upward, until one exceeds the dedicated memory.

    Print a row of the table for every interval, and return the fastest run of each that fits, keyed by N.
    """
    # An untimed propagation first pays one-off costs, such as loading GPU kernels
    run_propagation_trial(circuit, observable, deduplication_interval=1, expansions=expansions)

    # One row per interval: its deduplications, largest expansion, memory needed and fastest runtime
    print("Deduplicating after every N-th operator:")
    print()
    print("      N   deduplications     max. terms   memory (GiB)   runtime (ms)")

    # Rarer deduplication lets the expansion grow, so stop at the first N that exceeds the dedicated memory
    results = {}
    for interval in range(1, len(circuit) + 1):
        first_trial = run_propagation_trial(circuit, observable, interval, expansions)
        if not first_trial.fits_in_memory:
            print(f"{interval:7d}   exceeds the dedicated memory, so we stop here")
            break

        # Repeat the propagation, and keep the fastest trial
        repeated_trials = [run_propagation_trial(circuit, observable, interval, expansions)
                           for _ in range(NUM_TRIALS - 1)]
        fastest_trial = min([first_trial, *repeated_trials], key=lambda trial: trial.runtime_seconds)
        results[interval] = fastest_trial

        # Print the interval's row of the table
        deduplications = fastest_trial.num_deduplications
        max_terms = get_abbreviated_term_count(fastest_trial.max_num_terms)
        memory_gib = fastest_trial.memory_needed_bytes / BYTES_PER_GIB
        runtime_ms = 1e3 * fastest_trial.runtime_seconds
        print(f"{interval:7d}{deduplications:17d}{max_terms:>15}{memory_gib:15.2f}{runtime_ms:15.1f}")
    return results


def main():
    title = "cuPauliProp Deduplication Frequency Example (pythonic API)"
    print(title)
    print("=" * len(title))
    print()

    # Step 1: Create a library handle on the current device, and the circuit.
    handle = LibraryHandle()
    circuit = get_trotter_circuit()

    # Step 2: List the observable M = (1/n) sum_i Z_i as (Pauli string, qubits, coefficient) tuples.
    observable = [("Z", [qubit], 1.0 / NUM_QUBITS) for qubit in range(NUM_QUBITS)]

    # Step 3: Dedicate the GPU memory.

    # Every operation shares one workspace, whose size limits the algorithms that the library may choose
    allocator = PreAllocatedWorkspaceAllocator(handle.device_id, WORKSPACE_SIZE)
    options = PauliExpansionOptions(allocator=allocator, memory_limit=WORKSPACE_SIZE)

    # The two expansions alternate as the input and the output of every operator
    expansions = [
        PauliExpansion(
            handle, NUM_QUBITS, num_terms=0,
            paulis=cp.empty((EXPANSION_CAPACITY, NUM_PACKED_INTEGERS), dtype=cp.uint64),
            coeffs=cp.empty(EXPANSION_CAPACITY, dtype=cp.float64),
            pauli_encoding=PauliEncoding.CRUMB_I_X_Y_Z, options=options)
        for _ in range(2)
    ]

    # Step 4: Describe the simulation.
    coupling_dt = COUPLING * TIME_STEP
    field_dt = FIELD * TIME_STEP
    total_memory_gib = (2 * EXPANSION_CAPACITY * BYTES_PER_TERM + WORKSPACE_SIZE) / BYTES_PER_GIB
    print(f"Lattice:     {LATTICE_WIDTH} x {LATTICE_HEIGHT} sites ({NUM_QUBITS} qubits), open boundaries")
    print(f"Circuit:     {NUM_TROTTER_STEPS} Trotter steps of J dt = {coupling_dt:g} and "
          f"h dt = {field_dt:g}, {len(circuit)} Pauli rotations")
    print(f"Observable:  M = (1/{NUM_QUBITS}) sum_i Z_i, in the state |0...0>")
    print("Truncation:  none")
    print(f"Memory:      {total_memory_gib:g} GiB dedicated")
    print()

    # Step 5: Time every deduplication interval, until one exceeds the dedicated memory.
    results = sweep_deduplication_intervals(circuit, observable, expansions)

    # Step 6: Report and check the results.

    # Stop if even deduplicating after every operator exceeds the dedicated memory
    if not results:
        raise RuntimeError("Not even N = 1 fits in the dedicated memory.")

    # Report the expectation value and the smallest, fastest and slowest intervals
    expectation_value = results[1].expectation_value
    runtimes = {interval: trial.runtime_seconds for interval, trial in results.items()}
    fastest_interval = min(runtimes, key=runtimes.get)
    slowest_interval = max(runtimes, key=runtimes.get)
    smallest_runtime_ms = 1e3 * runtimes[1]
    fastest_runtime_ms = 1e3 * runtimes[fastest_interval]
    slowest_runtime_ms = 1e3 * runtimes[slowest_interval]
    print()
    print(f"Expectation value <M>:   {expectation_value:.12f}")
    print(f"Smallest interval:       N = 1, taking {smallest_runtime_ms:.1f} ms")
    print(f"Fastest interval:        N = {fastest_interval}, taking {fastest_runtime_ms:.1f} ms")
    print(f"Slowest interval:        N = {slowest_interval}, taking {slowest_runtime_ms:.1f} ms")

    # Deduplication only merges terms, so every interval must give the same expectation value, up to rounding
    if not all(abs(run.expectation_value - expectation_value) <= TOLERANCE for run in results.values()):
        raise RuntimeError("The expectation values of the intervals disagree.")
    print("Every interval gave the same expectation value.")


main()
