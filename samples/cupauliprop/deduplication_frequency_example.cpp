/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/**
 * @file deduplication_frequency_example.cpp
 * @brief An example exploring how often to deduplicate a Pauli expansion. Independent application of
 *        operators upon a Pauli expansion can result in duplicate Pauli strings, wasting memory and
 *        potentially slowing future operations. Deduplication merges these duplicates into one term,
 *        summing their coefficients: it reduces the expansion size, but costs time and workspace. We
 *        simulate a Trotterized transverse-field Ising model on a 6 x 5 lattice of 30 qubits, without
 *        truncation, deduplicating after every N-th operator, and print the runtime of every N from 1
 *        upward, until an interval needs more memory than we dedicate. This example illustrates how
 *        the choice of when to deduplicate affects runtime and memory usage.
 */

#include <cupauliprop.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <utility>
#include <vector>


// Sphinx: #1
// ========================================================================
// CUDA and cuPauliProp error handling
// ========================================================================

#define HANDLE_CUPP_ERROR(x)                               \
{                                                          \
  const auto err = x;                                      \
  if (err != CUPAULIPROP_STATUS_SUCCESS)                   \
  {                                                        \
    printf("cuPauliProp error %s in line %d\n",            \
           cupaulipropGetErrorString(err), __LINE__);      \
    fflush(stdout);                                        \
    std::abort();                                          \
  }                                                        \
};

#define HANDLE_CUDA_ERROR(x)                                \
{                                                           \
  const auto err = x;                                       \
  if (err != cudaSuccess)                                   \
  {                                                         \
    const char * error = cudaGetErrorString(err);           \
    printf("CUDA Error: %s in line %d\n", error, __LINE__); \
    fflush(stdout);                                         \
    std::abort();                                           \
  }                                                         \
};


// Sphinx: #2
// ========================================================================
// Transverse-field Ising model
// ========================================================================

// We simulate Trotterized time evolution under the transverse-field Ising model
//
//    H = J sum_<i,j> Z_i Z_j + h sum_i X_i
//
// on a LATTICE_WIDTH x LATTICE_HEIGHT lattice with open boundaries, where <i,j> runs over the
// nearest-neighbor bonds. Starting from |0...0>, we measure the average magnetization
// M = (1/n) sum_i Z_i of all n sites after NUM_TROTTER_STEPS first-order Trotter steps of duration
// dt. Each step applies exp(-i h dt X_i) to every site, then exp(-i J dt Z_i Z_j) to every bond.
// These are Pauli rotations exp(-i angle/2 P), as created by
// cupaulipropCreatePauliRotationGateOperator(), with angles 2 h dt and 2 J dt.

const int LATTICE_WIDTH     = 6;
const int LATTICE_HEIGHT    = 5;
const int NUM_QUBITS        = LATTICE_WIDTH * LATTICE_HEIGHT;
const int NUM_TROTTER_STEPS = 3;

const double COUPLING  = 1.0;   // J
const double FIELD     = 1.0;   // h
const double TIME_STEP = 0.25;  // dt

const double X_ROTATION_ANGLE  = 2 * FIELD * TIME_STEP;
const double ZZ_ROTATION_ANGLE = 2 * COUPLING * TIME_STEP;


// Sphinx: #3
// ========================================================================
// Circuit construction
// ========================================================================

// The bonds are applied in layers of disjoint bonds (a brickwork): horizontal bonds starting at
// even and then odd x, then vertical bonds starting at even and then odd y.

std::vector<cupaulipropQuantumOperator_t> createTrotterCircuit(cupaulipropHandle_t handle) {

  const auto getQubitAtPos = [](int x, int y) -> int32_t { return x + LATTICE_WIDTH * y; };

  // Prepare Hamiltonian layout.
  const int NUM_BONDS =
    (LATTICE_WIDTH - 1) * LATTICE_HEIGHT + LATTICE_WIDTH * (LATTICE_HEIGHT - 1);
  int32_t bonds[NUM_BONDS][2];
  int nextBond = 0;
  const auto addBond = [&](int32_t first, int32_t second) {
    bonds[nextBond][0] = first;
    bonds[nextBond][1] = second;
    nextBond++;
  };
  for (int parity = 0; parity < 2; parity++)
    for (int y = 0; y < LATTICE_HEIGHT; y++)
      for (int x = parity; x + 1 < LATTICE_WIDTH; x += 2)
        addBond(getQubitAtPos(x, y), getQubitAtPos(x + 1, y));
  for (int parity = 0; parity < 2; parity++)
    for (int x = 0; x < LATTICE_WIDTH; x++)
      for (int y = parity; y + 1 < LATTICE_HEIGHT; y += 2)
        addBond(getQubitAtPos(x, y), getQubitAtPos(x, y + 1));

  // Prepare Hamiltonian terms (to become rotation generators).
  const cupaulipropPauliKind_t xPaulis[1]  = {CUPAULIPROP_PAULI_X};
  const cupaulipropPauliKind_t zzPaulis[2] = {CUPAULIPROP_PAULI_Z, CUPAULIPROP_PAULI_Z};

  // Prepare Trotter circuit of exp(-itH).
  std::vector<cupaulipropQuantumOperator_t> circuit;
  for (int step = 0; step < NUM_TROTTER_STEPS; step++) {
    for (int32_t qubit = 0; qubit < NUM_QUBITS; qubit++) {
      cupaulipropQuantumOperator_t gate;
      HANDLE_CUPP_ERROR(cupaulipropCreatePauliRotationGateOperator(
        handle, X_ROTATION_ANGLE, 1, &qubit, xPaulis, &gate));
      circuit.push_back(gate);
    }
    for (const auto & bond : bonds) {
      cupaulipropQuantumOperator_t gate;
      HANDLE_CUPP_ERROR(cupaulipropCreatePauliRotationGateOperator(
        handle, ZZ_ROTATION_ANGLE, 2, bond, zzPaulis, &gate));
      circuit.push_back(gate);
    }
  }
  return circuit;
}


// Sphinx: #4
// ========================================================================
// Memory budget
// ========================================================================

// Each Pauli expansion stores its packed Pauli strings and their coefficients in two GPU buffers,
// and some operations need additional workspace. The API's 'Prepare' functions report how much
// memory the next operation could need. Deduplicating rarely lets the expansion grow far larger
// than deduplicating often, and deduplicating a large expansion needs a workspace as large as the
// expansion itself, so rare deduplication soon needs more memory than we can dedicate. We dedicate
// a fixed 10.5 GiB, and our sweep stops at the first interval which would exceed it, abandoning
// that interval before its first operation which would exceed it. We also report how much memory
// each interval needed.

const size_t EXPANSION_PAULI_MEM = 2048 * (1LLU << 20); // bytes = 2 GiB.
const size_t EXPANSION_COEF_MEM  = 1024 * (1LLU << 20); // bytes = 1 GiB.
const size_t WORKSPACE_MEM       = 4608 * (1LLU << 20); // bytes = 4.5 GiB.

// We group our buffers together for concision.
struct DeviceBuffers {
  void * pauliBuffers[2] = {};  // Packed Pauli strings of two expansions.
  void * coefBuffers[2] = {};   // Coefficients of two expansions.
  void * workspaceBuffer = nullptr;
};


// Sphinx: #5
// ========================================================================
// Propagation with periodic deduplication
// ========================================================================

// We propagate an observable through the circuit in the Heisenberg picture, and therefore evaluate
// the circuit in reverse, applying the adjoint of each operator. Each application chooses, through
// its keepDuplicates argument, whether its output may contain duplicate Pauli strings. Forbidding
// them (keepDuplicates = 0) makes the operation perform deduplication, which costs additional time
// and workspace memory, but shrinks the expansion that every later operator must process. During
// circuit evaluation, we deduplicate after every deduplicationInterval applied operators; because
// we do not truncate, this does not affect the final expectation value.

// We group together the relevant results of one circuit evaluation.
struct PropagationResult {
  bool    fitsInMemory     = true;  // False if an operation would exceed the dedicated buffers.
  int     numDeduplications = 0;    // Operators applied with keepDuplicates = 0.
  int64_t maxNumTerms       = 0;    // Largest expansion produced, counting duplicates.
  int64_t memoryNeededBytes = 0;    // Needed by two expansions and a workspace for every operation.
  double  expectationValue  = 0.0;  // <0...0| observable(t) |0...0>.
  double  runtimeSeconds    = 0.0;  // From the first operator to the expectation value.
};

PropagationResult runPropagationTrial(
  cupaulipropHandle_t handle,
  const std::vector<cupaulipropQuantumOperator_t> & circuit,
  int deduplicationInterval,
  const DeviceBuffers & buffers,
  cupaulipropWorkspaceDescriptor_t workspace,
  cudaStream_t stream
) {
  PropagationResult result;
  int64_t maxExpansionMem = 0;
  int64_t maxWorkspaceMem = 0;

  // Create the input and output expansions, both initially empty.
  cupaulipropPauliExpansion_t inExpansion;
  cupaulipropPauliExpansion_t outExpansion;
  HANDLE_CUPP_ERROR(cupaulipropCreatePauliExpansion(
    handle, NUM_QUBITS, CUPAULIPROP_PAULI_ENCODING_CRUMB_I_X_Y_Z,
    buffers.pauliBuffers[0], EXPANSION_PAULI_MEM, buffers.coefBuffers[0], EXPANSION_COEF_MEM,
    CUDA_R_64F, 0, CUPAULIPROP_SORT_ORDER_NONE, 0, &inExpansion));
  HANDLE_CUPP_ERROR(cupaulipropCreatePauliExpansion(
    handle, NUM_QUBITS, CUPAULIPROP_PAULI_ENCODING_CRUMB_I_X_Y_Z,
    buffers.pauliBuffers[1], EXPANSION_PAULI_MEM, buffers.coefBuffers[1], EXPANSION_COEF_MEM,
    CUDA_R_64F, 0, CUPAULIPROP_SORT_ORDER_NONE, 0, &outExpansion));

  // Populate the input expansion with M = (1/n) sum_i Z_i.
  cupaulipropPauliKind_t observablePaulis[NUM_QUBITS];
  int32_t observableQubits[NUM_QUBITS];
  int32_t numQubitsPerTerm[NUM_QUBITS];
  double observableCoefs[NUM_QUBITS];
  std::fill_n(observablePaulis, NUM_QUBITS, CUPAULIPROP_PAULI_Z);
  std::iota(observableQubits, observableQubits + NUM_QUBITS, 0);
  std::fill_n(numQubitsPerTerm, NUM_QUBITS, 1);
  std::fill_n(observableCoefs, NUM_QUBITS, 1.0 / NUM_QUBITS);
  HANDLE_CUPP_ERROR(cupaulipropPauliExpansionPopulateFromLists(
    handle, observablePaulis, observableQubits, numQubitsPerTerm,
    observableCoefs, NUM_QUBITS, inExpansion, stream));
  HANDLE_CUDA_ERROR(cudaStreamSynchronize(stream));

  result.maxNumTerms = NUM_QUBITS;

  // Sphinx: #6
  // ========================================================================
  // Operator application
  // ========================================================================

  // We will apply each circuit operator in turn, only sometimes with deduplication
  // enabled, until we have exhausted our memory budgets.

  // Start a timer, which will measure all Prepare and Compute calls below.
  const auto startTime = std::chrono::steady_clock::now();

  // We define a trial-stopping function so we can exit early upon memory exhaustion.
  const auto finishTrial = [&](bool fitsInMemory) {
    const auto endTime = std::chrono::steady_clock::now();
    result.fitsInMemory = fitsInMemory;
    result.runtimeSeconds = std::chrono::duration<double>(endTime - startTime).count();
    result.memoryNeededBytes = 2 * maxExpansionMem + maxWorkspaceMem;
    HANDLE_CUPP_ERROR(cupaulipropDestroyPauliExpansion(inExpansion));
    HANDLE_CUPP_ERROR(cupaulipropDestroyPauliExpansion(outExpansion));
    return result;
  };

  // Process each operator in turn.
  const int numOperators = static_cast<int>(circuit.size());

  for (int numApplied = 0; numApplied < numOperators; numApplied++) {
    const cupaulipropQuantumOperator_t gate = circuit[numOperators - 1 - numApplied];

    // Deduplicate the output of every deduplicationInterval-th operator, except the final one.
    const int numAppliedAfter = numApplied + 1;
    const int32_t keepDuplicates =
      (numAppliedAfter % deduplicationInterval != 0) || (numAppliedAfter == numOperators);

    // Prepare a view of the entire input expansion.
    cupaulipropPauliExpansionView_t inView;
    int64_t numInTerms;
    HANDLE_CUPP_ERROR(cupaulipropPauliExpansionGetNumTerms(handle, inExpansion, &numInTerms));
    HANDLE_CUPP_ERROR(cupaulipropPauliExpansionCreateContiguousView(
      handle, inExpansion, 0, numInTerms, &inView));

    // Determine memory needed by operator application (and possibly deduplication).
    int64_t reqPauliMem;
    int64_t reqCoefMem;
    int64_t reqWorkspaceMem;
    const cupaulipropStatus_t prepareStatus = cupaulipropPauliExpansionViewPrepareOperatorApplication(
      handle, inView, gate, /*adjoint=*/1, CUPAULIPROP_SORT_ORDER_NONE, keepDuplicates,
      /*truncations=*/0, nullptr, WORKSPACE_MEM,
      &reqPauliMem, &reqCoefMem, workspace);

    // Finish if the operator application exceeds the workspace or output expansion capacities.
    if (prepareStatus == CUPAULIPROP_STATUS_INSUFFICIENT_WORKSPACE ||
        (prepareStatus == CUPAULIPROP_STATUS_SUCCESS &&
         (reqPauliMem > static_cast<int64_t>(EXPANSION_PAULI_MEM) ||
          reqCoefMem  > static_cast<int64_t>(EXPANSION_COEF_MEM))))
    {
      HANDLE_CUPP_ERROR(cupaulipropDestroyPauliExpansionView(inView));
      return finishTrial(false);
    }

    // Update the memory trackers.
    HANDLE_CUPP_ERROR(prepareStatus);
    HANDLE_CUPP_ERROR(cupaulipropWorkspaceGetMemorySize(
      handle, workspace, CUPAULIPROP_MEMSPACE_DEVICE, CUPAULIPROP_WORKSPACE_SCRATCH, &reqWorkspaceMem));
    maxExpansionMem = std::max(maxExpansionMem, reqPauliMem + reqCoefMem);
    maxWorkspaceMem = std::max(maxWorkspaceMem, reqWorkspaceMem);

    // Reattach the workspace (detached by Prepare above).
    HANDLE_CUPP_ERROR(cupaulipropWorkspaceSetMemory(
      handle, workspace, CUPAULIPROP_MEMSPACE_DEVICE, CUPAULIPROP_WORKSPACE_SCRATCH,
      buffers.workspaceBuffer, WORKSPACE_MEM));

    // Apply the operator, possibly deduplicating.
    HANDLE_CUPP_ERROR(cupaulipropPauliExpansionViewComputeOperatorApplication(
      handle, inView, outExpansion, gate, /*adjoint=*/1, CUPAULIPROP_SORT_ORDER_NONE, keepDuplicates,
      /*truncations=*/0, nullptr, workspace, stream));

    // Track the expansion size.
    int64_t numOutTerms;
    HANDLE_CUPP_ERROR(cupaulipropPauliExpansionGetNumTerms(handle, outExpansion, &numOutTerms));
    result.maxNumTerms = std::max(result.maxNumTerms, numOutTerms);
    result.numDeduplications += !keepDuplicates;

    // Prepare outExpansion as the next input expansion.
    HANDLE_CUPP_ERROR(cupaulipropDestroyPauliExpansionView(inView));
    std::swap(inExpansion, outExpansion);
  }

  // Sphinx: #7
  // ========================================================================
  // Expectation value
  // ========================================================================

  // Compute the expectation value of the observable, treating the circuit as operating
  // upon the zero state. This is included in our timing, since its runtime also depends
  // on the size of the expansion, and also requires separate Prepare and Compute calls.

  // Prepare a fresh view of all terms of the final expansion.
  cupaulipropPauliExpansionView_t view;
  int64_t numTerms;
  HANDLE_CUPP_ERROR(cupaulipropPauliExpansionGetNumTerms(handle, inExpansion, &numTerms));
  HANDLE_CUPP_ERROR(cupaulipropPauliExpansionCreateContiguousView(
    handle, inExpansion, 0, numTerms, &view));

  // Ensure we have sufficient workspace to compute the trace.
  const cupaulipropStatus_t prepareStatus = cupaulipropPauliExpansionViewPrepareTraceWithZeroState(
    handle, view, WORKSPACE_MEM, workspace);
  if (prepareStatus == CUPAULIPROP_STATUS_INSUFFICIENT_WORKSPACE) {
    HANDLE_CUPP_ERROR(cupaulipropDestroyPauliExpansionView(view));
    return finishTrial(false);
  }
  HANDLE_CUPP_ERROR(prepareStatus);

  // Record the required workspace, then re-attach the workspace buffer.
  int64_t reqWorkspaceMem;
  HANDLE_CUPP_ERROR(cupaulipropWorkspaceGetMemorySize(
    handle, workspace, CUPAULIPROP_MEMSPACE_DEVICE, CUPAULIPROP_WORKSPACE_SCRATCH, &reqWorkspaceMem));
  maxWorkspaceMem = std::max(maxWorkspaceMem, reqWorkspaceMem);
  HANDLE_CUPP_ERROR(cupaulipropWorkspaceSetMemory(
    handle, workspace, CUPAULIPROP_MEMSPACE_DEVICE, CUPAULIPROP_WORKSPACE_SCRATCH,
    buffers.workspaceBuffer, WORKSPACE_MEM));

  // Compute the trace.
  double traceSignificand;
  double traceExponent;
  HANDLE_CUPP_ERROR(cupaulipropPauliExpansionViewComputeTraceWithZeroState(
    handle, view, &traceSignificand, &traceExponent, workspace, stream));
  HANDLE_CUDA_ERROR(cudaStreamSynchronize(stream));
  result.expectationValue = traceSignificand * std::pow(2.0, traceExponent);

  HANDLE_CUPP_ERROR(cupaulipropDestroyPauliExpansionView(view));
  return finishTrial(true);
}


// Sphinx: #8
// ========================================================================
// Helpers
// ========================================================================

const double BYTES_PER_GIB = 1LLU << 30;

// Abbreviates a count, e.g. 4000000 to 4.00M.
std::string getAbbreviatedTermCount(int64_t count) {
  const char * suffixes[] = {"", "K", "M", "B"};
  double value = static_cast<double>(count);
  int magnitude = 0;
  while (value >= 999.5 && magnitude < 3) {
    value /= 1000;
    magnitude++;
  }
  const int decimals = (magnitude == 0 || value >= 99.95) ? 0 : (value >= 9.995) ? 1 : 2;
  char text[32];
  snprintf(text, sizeof(text), "%.*f%s", decimals, value, suffixes[magnitude]);
  return text;
}


// ========================================================================
// Main
// ========================================================================

int main() {
  std::cout << "cuPauliProp Deduplication Frequency Example" << std::endl;
  std::cout << "===========================================" << std::endl << std::endl;

  // We use the default stream (0) on the first device.
  HANDLE_CUDA_ERROR(cudaSetDevice(0));
  cudaStream_t stream = 0;
  cupaulipropHandle_t handle;
  HANDLE_CUPP_ERROR(cupaulipropCreate(&handle));

  auto circuit = createTrotterCircuit(handle);
  const int numOperators = static_cast<int>(circuit.size());

  // Allocate the device memory described in 'Memory budget' above.
  DeviceBuffers buffers;
  for (int i = 0; i < 2; i++) {
    HANDLE_CUDA_ERROR(cudaMalloc(&buffers.pauliBuffers[i], EXPANSION_PAULI_MEM));
    HANDLE_CUDA_ERROR(cudaMalloc(&buffers.coefBuffers[i], EXPANSION_COEF_MEM));
  }
  HANDLE_CUDA_ERROR(cudaMalloc(&buffers.workspaceBuffer, WORKSPACE_MEM));

  cupaulipropWorkspaceDescriptor_t workspace;
  HANDLE_CUPP_ERROR(cupaulipropCreateWorkspaceDescriptor(handle, &workspace));

  const size_t totalMem = 2 * EXPANSION_PAULI_MEM + 2 * EXPANSION_COEF_MEM + WORKSPACE_MEM;
  std::cout << "Lattice:     " << LATTICE_WIDTH << " x " << LATTICE_HEIGHT << " sites ("
            << NUM_QUBITS << " qubits), open boundaries" << std::endl;
  std::cout << "Circuit:     " << NUM_TROTTER_STEPS << " Trotter steps of J dt = " << COUPLING * TIME_STEP
            << " and h dt = " << FIELD * TIME_STEP << ", " << numOperators << " Pauli rotations" << std::endl;
  std::cout << "Observable:  M = (1/" << NUM_QUBITS << ") sum_i Z_i, in the state |0...0>" << std::endl;
  std::cout << "Truncation:  none" << std::endl;
  std::cout << "Memory:      " << totalMem / BYTES_PER_GIB << " GiB dedicated\n" << std::endl;


  // Sphinx: #9
  // ========================================================================
  // Sweep of the deduplication interval
  // ========================================================================

  // We time every deduplication interval N, from 1 (deduplicating after every operator) upward,
  // and stop at the first interval which needs more than the dedicated memory. The first
  // propagation pays one-off costs, such as loading GPU kernels, so we first run one untimed
  // propagation. We then time each interval several times, and report the fastest.

  runPropagationTrial(handle, circuit, 1, buffers, workspace, stream);

  std::cout << "Deduplicating after every N-th operator:\n" << std::endl;
  std::cout << "      N   deduplications     max. terms   memory (GiB)   runtime (ms)" << std::endl;
  std::vector<PropagationResult> results;

  // Try every deduplication interval until failure.
  for (int interval = 1; interval <= numOperators; interval++) {

    std::cout << std::setw(7) << interval;

    // Run the trial three times, stopping the sweep if it exceeds the memory budget.
    PropagationResult fastestTrial = runPropagationTrial(handle, circuit, interval, buffers, workspace, stream);
    if (!fastestTrial.fitsInMemory) {
      std::cout << "   exceeds the dedicated memory, so we stop here" << std::endl;
      break;
    }

    for (int rep = 2; rep <= 3; rep++) {
      PropagationResult result = runPropagationTrial(handle, circuit, interval, buffers, workspace, stream);
      if (result.runtimeSeconds < fastestTrial.runtimeSeconds)
        fastestTrial = result;
    }

    // Record the fastest trial, including its expectation value and memory usage.
    results.push_back(fastestTrial);

    std::cout << std::setw(17) << fastestTrial.numDeduplications
              << std::setw(15) << getAbbreviatedTermCount(fastestTrial.maxNumTerms)
              << std::fixed << std::setprecision(2) << std::setw(15) << fastestTrial.memoryNeededBytes / BYTES_PER_GIB
              << std::setprecision(1) << std::setw(15) << 1e3 * fastestTrial.runtimeSeconds << std::endl;
  }


  // Sphinx: #10
  // ========================================================================
  // Results
  // ========================================================================

  // Deduplication only merges terms, so every interval must give the same expectation value, up to
  // floating-point rounding. We check this, report the smallest, fastest and slowest intervals, and
  // exit with a failure if the values disagree; results[i] holds interval N = i + 1.

  const double tolerance = 1e-12;
  bool valuesAgree = true;
  size_t fastest = 0;
  size_t slowest = 0;
  for (size_t i = 1; i < results.size(); i++) {
    if (!(std::abs(results[i].expectationValue - results[0].expectationValue) <= tolerance))
      valuesAgree = false;
    if (results[i].runtimeSeconds < results[fastest].runtimeSeconds)
      fastest = i;
    if (results[i].runtimeSeconds > results[slowest].runtimeSeconds)
      slowest = i;
  }

  if (results.empty()) {
    std::cout << "\nNot even N = 1 fits in the dedicated memory." << std::endl;
  } else {
    std::cout << "\nExpectation value <M>:   " << std::setprecision(12)
              << results[0].expectationValue << std::endl;
    std::cout << "Smallest interval:       N = 1, taking " << std::setprecision(1)
              << 1e3 * results[0].runtimeSeconds << " ms" << std::endl;
    std::cout << "Fastest interval:        N = " << fastest + 1 << ", taking " << std::setprecision(1)
              << 1e3 * results[fastest].runtimeSeconds << " ms" << std::endl;
    std::cout << "Slowest interval:        N = " << slowest + 1 << ", taking "
              << 1e3 * results[slowest].runtimeSeconds << " ms" << std::endl;
    std::cout << (valuesAgree ? "Every interval gave the same expectation value."
                              : "The expectation values DISAGREE!") << std::endl;
  }


  // Sphinx: #11
  // ========================================================================
  // Clean up
  // ========================================================================

  for (auto & gate : circuit)
    HANDLE_CUPP_ERROR(cupaulipropDestroyOperator(gate));

  HANDLE_CUPP_ERROR(cupaulipropDestroyWorkspaceDescriptor(workspace));
  HANDLE_CUDA_ERROR(cudaFree(buffers.workspaceBuffer));
  for (int i = 0; i < 2; i++) {
    HANDLE_CUDA_ERROR(cudaFree(buffers.pauliBuffers[i]));
    HANDLE_CUDA_ERROR(cudaFree(buffers.coefBuffers[i]));
  }
  HANDLE_CUPP_ERROR(cupaulipropDestroy(handle));

  return (!results.empty() && valuesAgree) ? EXIT_SUCCESS : EXIT_FAILURE;
}
