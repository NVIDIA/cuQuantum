# cuStabilizer Demos

Two samples: `custabilizer_demo` runs a circuit on the Pauli frame simulator,
`tableau_ensemble_demo` on the tableau ensemble.

## Frame simulator: `custabilizer_demo`

The demo simulates a Bell state preparation circuit:
```
Z_ERROR(0.3) 0   # Randomize z bits of the frame on qubit 0
H 0              # Swap X and Z bits on qubit 0
CNOT 0 1         # X_target ^= X_control
M 1 2            # Measure qubits 1 and 2
```

Output: the X and Z tables (one bit per qubit and shot of the frame) and the
measurement table.

## Tableau ensemble: `tableau_ensemble_demo`

A tableau ensemble is a set of independent stabilizer tableaus, one per
trajectory: each tracks its own state, draws its own measurement outcomes and
its own noise and leakage. A frame simulator is faster than the tableau
ensemble. Use the frame simulator for circuits without leakage and the leakage
frame simulator for circuits with leakage. Use the tableau ensemble for
circuits with post-selection or atom loss, because the frame simulators cannot
run these circuits.
The two demos' measurement tables mean different things: the frame demo prints
flips relative to the reference run, this demo prints the outcomes.

64 independent tableaus run one syndrome round of a distance-3 repetition
code and the data readout. A frame simulator could run this circuit too; the
demo shows how to call the tableau ensemble:
```
R 0 1 2 3 4                        # every qubit to |0>
X_ERROR(0.1) 0 2 4                 # independent bit flip on each data qubit
CX 0 1 2 3                         # ancilla 1 collects Z0, ancilla 3 collects Z2;
CX 2 1 4 3                         # then Z2 and Z4: one instruction, disjoint targets
MR 1 3                             # M rows 0 and 1; ancillas back to |0>
DETECTOR rec[-2]                   # ancilla 1 outcome: 1 when exactly one neighbour flipped
DETECTOR rec[-1]                   # ancilla 3 outcome
M 0 2 4                            # M rows 2, 3 and 4
DETECTOR rec[-5] rec[-3] rec[-2]   # ancilla 1 against data 0 and 2
DETECTOR rec[-4] rec[-2] rec[-1]   # ancilla 3 against data 2 and 4
OBSERVABLE_INCLUDE(0) rec[-3]      # logical Z, read from data qubit 0
```

The program parses the circuit, reads `NUM_QUBITS` and
`NUM_MEASUREMENT_BITS`, applies the circuit to the tableau ensemble with
`apply_circuit` and prints the M table (one row per measurement, one bit
per tableau). `DETECTOR` and `OBSERVABLE_INCLUDE` are annotations: the
tableau ensemble records measurements only, and the parities are the GF(2)
product of a host-built CSR matrix (one row per detector, columns = the M rows
its `rec[-k]` targets name) with the M table via
`custabilizerGF2SparseDenseMatrixMultiply`. Every parity is 0 without noise,
so the printed rows are the detection events; the observable row is data
qubit 0's readout, 1 when the logical value flipped. The same circuit then runs in
two parts with `first_row` and a distinct seed per part; the handle keeps no
position, and the program checks that the two M tables agree bit for bit (the
second part draws no random bits).

## Building

### Prerequisites

1. CUDA Toolkit (11.0 or later)
2. CMake (3.27.0 or later)
3. cuStabilizer

### Build the example

From this directory:
```bash
cmake -B build -S .
cmake --build build --verbose
./build/custabilizer_demo
./build/tableau_ensemble_demo
```

#### CMake Package Discovery

This sample uses a `FindCuStabilizer.cmake` package that automatically searches for cuStabilizer in:
- The local distribution: `../{build/lib,include}`
- Environment variables: `CUSTABILIZER_ROOT`, `LD_LIBRARY_PATH`, `LIBRARY_PATH`, `CPATH`, etc.
- Standard system paths: `/usr/local/{lib,include}` and `/usr/{lib,include}`

If cuStabilizer is in a non-standard location, use environment variables:
```bash
export CUSTABILIZER_ROOT=/path/to/custabilizer
cmake -B build -S .
...
```

#### Using cuStabilizer in Your Own CMake Project

Copy `cmake/FindCuStabilizer.cmake` to your project and use:
```cmake
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
find_package(CuStabilizer REQUIRED)
target_link_libraries(your_target PRIVATE cuStabilizer::cuStabilizer)
```


