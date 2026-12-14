/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/**
 * @file bfs_dfs_hybrid_example.cpp
 * @brief Demonstrates a hybrid of "breadth-first" and "depth-first" Pauli propagation, to
 *        simulate a circuit whose untruncated Pauli expansion would outgrow the device memory
 *        dedicated to it. The observable Z_0 is evolved through a 100-qubit brickwork of random
 *        two-qubit Pauli rotations without any truncation. At first, every gate is applied to
 *        the entire expansion ("breadth-first"), until a gate is refused because its worst-case
 *        expansion growth would not fit in the pre-allocated device buffers. The resulting
 *        expansion (the "frontier") is then divided into views, each of which is propagated
 *        separately through the remainder of the circuit ("depth-first"), and their contributions
 *        to the final expectation value are summed.
 */

#include <cupauliprop.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <utility>
#include <vector>


// Sphinx: #1
// ========================================================================
// HYPER-PARAMETERS (can be changed)
// ========================================================================

// Number of qubits represented by each Pauli expansion, arranged in a ring
constexpr int32_t NUM_EXPANSION_QUBITS = 100;
static_assert(NUM_EXPANSION_QUBITS % 2 == 0, "The brickwork ring needs an even number of qubits");

// Number of layers of the brickwork circuit, each of which pairs every qubit with one of
// its two neighbors in the ring and applies a random two-qubit Pauli rotation to each pair
constexpr int32_t NUM_LAYERS = 15;

// Number of views into which the frontier (the expansion left by the breadth-first
// phase) is divided, each of which is separately propagated depth-first
constexpr int32_t NUM_DEPTH_FIRST_VIEWS = 10;

// Bytes of device memory dedicated to the simulation, which a GPU with 16 GiB of memory can spare
constexpr int64_t MEMORY_BUDGET = 12LL * 1024 * 1024 * 1024; // 12 GiB

// Seed of the random circuit
constexpr uint64_t RNG_SEED = 1234;

// Either Pauli encoding works; this example uses the CRUMB_I_X_Y_Z encoding
constexpr auto PAULI_ENCODING = CUPAULIPROP_PAULI_ENCODING_CRUMB_I_X_Y_Z;


// Sphinx: #2
// ========================================================================
// CONSTANTS (are strictly fixed)
// ========================================================================

// Our Pauli expansions maintain real, double-precision coefficients
constexpr auto COEF_TYPE = CUDA_R_64F;

// Each random Pauli rotation acts upon exactly two qubits, with an angle drawn
// uniformly from [-PI, PI)
constexpr int32_t NUM_QUBITS_PER_ROTATION = 2;
constexpr double PI = 3.14159265358979323846;

// We evolve the observable in the Heisenberg picture,
// so each gate G is applied in adjoint: P -> G^dagger P G
constexpr int32_t ADJOINT = 1;

// We never truncate the expansion, but we do merge duplicate Pauli strings
// (which is lossless), leaving the resulting order of terms to the library
constexpr auto SORT_ORDER = CUPAULIPROP_SORT_ORDER_NONE;
constexpr int32_t KEEP_DUPLICATES = 0;
constexpr int32_t NUM_TRUNC_STRATS = 0;
constexpr cupaulipropTruncationStrategy_t* TRUNC_STRATS = nullptr;

// Each expansion is created empty, and hence without duplicates
constexpr int32_t HAS_DUPLICATES = 0;

// Memory sizes are reported in gibibytes
constexpr double BYTES_PER_GIB = 1024.0 * 1024.0 * 1024.0;


// Sphinx: #3
// ========================================================================
// ERROR HANDLING
// ========================================================================

#define HANDLE_CUPP_ERROR(x)                                             \
{                                                                        \
  const auto err = x;                                                    \
  if (err != CUPAULIPROP_STATUS_SUCCESS) {                               \
    std::cerr << "cuPauliProp error at line " << __LINE__ << ": "        \
              << cupaulipropGetErrorString(err) << " (" << err << ")"    \
              << std::endl;                                              \
    std::abort();                                                        \
  }                                                                      \
}


#define HANDLE_CUDA_ERROR(x)                                             \
{                                                                        \
  const auto err = x;                                                    \
  if (err != cudaSuccess) {                                              \
    std::cerr << "CUDA error at line " << __LINE__ << ": "               \
              << cudaGetErrorString(err) << std::endl;                   \
    std::abort();                                                        \
  }                                                                      \
}


// Sphinx: #4
// ========================================================================
// RANDOM BRICKWORK CIRCUIT PREPARATION
// ========================================================================

// This example applies a circuit composed of random rotations in a brickwork
// topology, constructed below.

cupaulipropQuantumOperator_t createRandomRotationGate(
  cupaulipropHandle_t handle, std::mt19937_64& rng, int32_t qubit0, int32_t qubit1)
{
  const int32_t qubits[NUM_QUBITS_PER_ROTATION] = {qubit0, qubit1};

  // Choose a random non-identity Pauli operator for each target qubit
  const cupaulipropPauliKind_t pauliChoices[3] = {
    CUPAULIPROP_PAULI_X, CUPAULIPROP_PAULI_Y, CUPAULIPROP_PAULI_Z};
  std::uniform_int_distribution<int32_t> pauliDist(0, 2);
  cupaulipropPauliKind_t paulis[NUM_QUBITS_PER_ROTATION];
  paulis[0] = pauliChoices[pauliDist(rng)];
  paulis[1] = pauliChoices[pauliDist(rng)];

  // Choose a random rotation angle
  std::uniform_real_distribution<double> angleDist(-PI, PI);
  const double angle = angleDist(rng);

  cupaulipropQuantumOperator_t gate;
  HANDLE_CUPP_ERROR( cupaulipropCreatePauliRotationGateOperator(
    handle, angle, NUM_QUBITS_PER_ROTATION, qubits, paulis, &gate) );
  return gate;
}


// Layers alternately pair the qubits (0,1), (2,3), ... and (1,2), (3,4), ...,
// (NUM_EXPANSION_QUBITS - 1, 0), starting with the former
std::vector<cupaulipropQuantumOperator_t> createRandomBrickworkCircuit(cupaulipropHandle_t handle)
{
  std::mt19937_64 rng(RNG_SEED);

  std::vector<cupaulipropQuantumOperator_t> circuit;
  for (int32_t layer = 0; layer < NUM_LAYERS; ++layer)
    for (int32_t qubit = layer % 2; qubit < NUM_EXPANSION_QUBITS; qubit += 2)
      circuit.push_back(createRandomRotationGate(
        handle, rng, qubit, (qubit + 1) % NUM_EXPANSION_QUBITS));

  return circuit;
}


// Sphinx: #5
// ========================================================================
// GATE APPLICATION AND EXPECTATION VALUE
// ========================================================================

// Attemptedly applies the gate to the view, overwriting the output expansion,
// and returns true. Otherwise, if the output expansion has insufficient capacity
// to store the worst-case growth under the gate, the output expansion remains
// unchanged and false is returned. In both scenarios, parameter numReqOutTerms
// is updated to be the required capacity. We assume the workspace is always sufficient.
bool tryApplyGate(
  cupaulipropHandle_t handle,
  cudaStream_t stream,
  cupaulipropPauliExpansionView_t inView,
  cupaulipropQuantumOperator_t gate,
  cupaulipropPauliExpansion_t outExpansion,
  int64_t outTermCapacity,
  cupaulipropWorkspaceDescriptor_t workspace,
  void* d_workspaceBuffer,
  int64_t workspaceBufferSize,
  int64_t pauliBytesPerTerm,
  int64_t* numReqOutTerms)
{
  // Determine the necessary capacity of outEpansion. This Prepare call informs
  // us of the necessary Pauli and coefficient buffer sizes, as well as the needed
  // workspace, but we will only consult the Pauli buffer size below. Note if our
  // workspace size is insufficient, the Prepare call below will return an error.
  int64_t reqPauliBufferSize;
  int64_t reqCoefBufferSize; // dummy
  HANDLE_CUPP_ERROR( cupaulipropPauliExpansionViewPrepareOperatorApplication(
    handle, inView, gate, ADJOINT,
    SORT_ORDER, KEEP_DUPLICATES, NUM_TRUNC_STRATS, TRUNC_STRATS,
    workspaceBufferSize, &reqPauliBufferSize, &reqCoefBufferSize, workspace) );

  // Refuse the gate if the output expansion has insufficient term capacity
  *numReqOutTerms = reqPauliBufferSize / pauliBytesPerTerm;
  if (*numReqOutTerms > outTermCapacity)
    return false;

  // The Prepare call detached the workspace buffer, so re-attach it
  HANDLE_CUPP_ERROR( cupaulipropWorkspaceSetMemory(
    handle, workspace,
    CUPAULIPROP_MEMSPACE_DEVICE, CUPAULIPROP_WORKSPACE_SCRATCH,
    d_workspaceBuffer, workspaceBufferSize) );

  // The output is sure to fit inside outExpansion, so apply the gate upon inView
  HANDLE_CUPP_ERROR( cupaulipropPauliExpansionViewComputeOperatorApplication(
    handle, inView, outExpansion, gate,
    ADJOINT, SORT_ORDER, KEEP_DUPLICATES, NUM_TRUNC_STRATS, TRUNC_STRATS,
    workspace, stream) );
  return true;
}


// Sphinx: #6
// Computes the trace of the view with the all-zero state, Tr(view |0...0><0...0|)
double computeExpectationValue(
  cupaulipropHandle_t handle,
  cudaStream_t stream,
  cupaulipropPauliExpansionView_t view,
  cupaulipropWorkspaceDescriptor_t workspace,
  void* d_workspaceBuffer,
  int64_t workspaceBufferSize)
{
  // Confirm our workspace size is sufficient (else below returns an error)
  HANDLE_CUPP_ERROR( cupaulipropPauliExpansionViewPrepareTraceWithZeroState(
    handle, view, workspaceBufferSize, workspace) );
  HANDLE_CUPP_ERROR( cupaulipropWorkspaceSetMemory(
    handle, workspace,
    CUPAULIPROP_MEMSPACE_DEVICE, CUPAULIPROP_WORKSPACE_SCRATCH,
    d_workspaceBuffer, workspaceBufferSize) );

  // Compute the trace, which is returned as a significand and a base-two exponent
  double significand;
  double exponent;
  HANDLE_CUPP_ERROR( cupaulipropPauliExpansionViewComputeTraceWithZeroState(
    handle, view, &significand, &exponent, workspace, stream) );

  // The trace is computed asynchronously, so we must synchronize before reading it
  HANDLE_CUDA_ERROR( cudaStreamSynchronize(stream) );
  return significand * std::pow(2.0, exponent);
}


// Sphinx: #7
// ========================================================================
// MAIN
// ========================================================================

int main()
{
  std::cout << "cuPauliProp breadth-first/depth-first hybrid example" << std::endl;
  std::cout << "====================================================" << std::endl << std::endl;


  // Sphinx: #8
  /*
   * PREPARE LIBRARY
   */

  HANDLE_CUDA_ERROR( cudaSetDevice(0) );
  cudaStream_t stream = 0;

  cupaulipropHandle_t handle;
  HANDLE_CUPP_ERROR( cupaulipropCreate(&handle) );


  // Sphinx: #9
  /*
   * PREPARE MEMORY
   */

  // Determine how many bytes are needed to store one Pauli string and one coefficient
  int32_t numPackedInts;
  HANDLE_CUPP_ERROR(
    cupaulipropGetNumPackedIntegersPerPauliString(NUM_EXPANSION_QUBITS, &numPackedInts) );
  const int64_t pauliBytesPerTerm = numPackedInts * sizeof(cupaulipropPackedIntegerType_t);
  const int64_t coefBytesPerTerm = sizeof(double); // COEF_TYPE = CUDA_R_64F

  // Ensure that the memory budget fits within the free device memory
  size_t freeMem;
  size_t totalMem;
  HANDLE_CUDA_ERROR( cudaMemGetInfo(&freeMem, &totalMem) );
  if (static_cast<int64_t>(freeMem) < MEMORY_BUDGET) {
    std::cerr << "The memory budget of " << MEMORY_BUDGET / BYTES_PER_GIB << " GiB exceeds the free device "
              << "memory of " << freeMem / BYTES_PER_GIB << " GiB. Decrease MEMORY_BUDGET, and increase "
              << "NUM_DEPTH_FIRST_VIEWS should the views then outgrow memory. Exiting..." << std::endl;
    std::exit(EXIT_FAILURE);
  }

  // Dedicate half of the memory budget to the workspace, and divide the other half between three
  // equally sized expansions. The workspace must accommodate the worst-case expansion growth of
  // every gate we prepare, even one we then refuse, for simplicity. Note that choosing the workspace
  // to be triple the size of an expansion is a simple and potentially wasteful heuristic.
  const int64_t workspaceBufferSize = MEMORY_BUDGET / 2;
  const int64_t expansionTermCapacity =
    (MEMORY_BUDGET - workspaceBufferSize) / 3 / (pauliBytesPerTerm + coefBytesPerTerm);
  const int64_t expansionPauliBufferSize = expansionTermCapacity * pauliBytesPerTerm;
  const int64_t expansionCoefBufferSize = expansionTermCapacity * coefBytesPerTerm;

  // Allocate the buffers for the three expansions
  void* d_expansionAPauliBuffer;
  void* d_expansionACoefBuffer;
  void* d_expansionBPauliBuffer;
  void* d_expansionBCoefBuffer;
  void* d_expansionCPauliBuffer;
  void* d_expansionCCoefBuffer;
  HANDLE_CUDA_ERROR( cudaMalloc(&d_expansionAPauliBuffer, expansionPauliBufferSize) );
  HANDLE_CUDA_ERROR( cudaMalloc(&d_expansionACoefBuffer, expansionCoefBufferSize) );
  HANDLE_CUDA_ERROR( cudaMalloc(&d_expansionBPauliBuffer, expansionPauliBufferSize) );
  HANDLE_CUDA_ERROR( cudaMalloc(&d_expansionBCoefBuffer, expansionCoefBufferSize) );
  HANDLE_CUDA_ERROR( cudaMalloc(&d_expansionCPauliBuffer, expansionPauliBufferSize) );
  HANDLE_CUDA_ERROR( cudaMalloc(&d_expansionCCoefBuffer, expansionCoefBufferSize) );

  // Allocate one user-owned workspace buffer and create its descriptor
  void* d_workspaceBuffer;
  HANDLE_CUDA_ERROR( cudaMalloc(&d_workspaceBuffer, workspaceBufferSize) );
  cupaulipropWorkspaceDescriptor_t workspace;
  HANDLE_CUPP_ERROR( cupaulipropCreateWorkspaceDescriptor(handle, &workspace) );


  // Sphinx: #10
  /*
   * PREPARE EXPANSIONS
   */

  // Create three empty expansions. The breadth-first phase ping-pongs between A and B; the
  // depth-first phase keeps the frontier in A while ping-ponging between B and C. In principle,
  // the frontier could instead be held in host memory and each view copied to the device in turn,
  // so that two larger expansions could replace the three, and fewer views would be needed.
  cupaulipropPauliExpansion_t expansionA;
  cupaulipropPauliExpansion_t expansionB;
  cupaulipropPauliExpansion_t expansionC;
  HANDLE_CUPP_ERROR( cupaulipropCreatePauliExpansion(
    handle, NUM_EXPANSION_QUBITS, PAULI_ENCODING,
    d_expansionAPauliBuffer, expansionPauliBufferSize,
    d_expansionACoefBuffer, expansionCoefBufferSize,
    COEF_TYPE, /*numLocalTerms=*/0, SORT_ORDER, HAS_DUPLICATES, &expansionA) );
  HANDLE_CUPP_ERROR( cupaulipropCreatePauliExpansion(
    handle, NUM_EXPANSION_QUBITS, PAULI_ENCODING,
    d_expansionBPauliBuffer, expansionPauliBufferSize,
    d_expansionBCoefBuffer, expansionCoefBufferSize,
    COEF_TYPE, /*numLocalTerms=*/0, SORT_ORDER, HAS_DUPLICATES, &expansionB) );
  HANDLE_CUPP_ERROR( cupaulipropCreatePauliExpansion(
    handle, NUM_EXPANSION_QUBITS, PAULI_ENCODING,
    d_expansionCPauliBuffer, expansionPauliBufferSize,
    d_expansionCCoefBuffer, expansionCoefBufferSize,
    COEF_TYPE, /*numLocalTerms=*/0, SORT_ORDER, HAS_DUPLICATES, &expansionC) );

  // Populate expansion A with the observable Z_0, a single term with coefficient one.
  const cupaulipropPauliKind_t observablePaulis[] = {CUPAULIPROP_PAULI_Z};
  const int32_t observableQubits[] = {0};
  const int32_t numQubitsPerObservableTerm[] = {1};
  const double observableCoef = 1.0;
  HANDLE_CUPP_ERROR( cupaulipropPauliExpansionPopulateFromLists(
    handle, observablePaulis, observableQubits, numQubitsPerObservableTerm,
    &observableCoef, /*numLocalTerms=*/1, expansionA, stream) );

  std::cout << "Observable: Z_0 upon " << NUM_EXPANSION_QUBITS << " qubits" << std::endl;
  std::cout << "Circuit:    " << NUM_LAYERS << " brickwork layers of " << NUM_EXPANSION_QUBITS / 2
            << " random two-qubit Pauli rotations" << std::endl;
  std::cout << "Memory:     workspace of " << workspaceBufferSize / BYTES_PER_GIB
            << " GiB, and three expansions of "
            << (expansionPauliBufferSize + expansionCoefBufferSize) / BYTES_PER_GIB
            << " GiB (capacity " << expansionTermCapacity << " terms) each" << std::endl << std::endl;


  // Sphinx: #11
  /*
   * PREPARE CIRCUIT
   */

  auto circuit = createRandomBrickworkCircuit(handle);

  // Start timing once all preceding work has finished
  HANDLE_CUDA_ERROR( cudaStreamSynchronize(stream) );
  const auto startTime = std::chrono::steady_clock::now();


  // Sphinx: #12
  /*
   * BREADTH-FIRST PHASE
   */

  std::cout << "Breadth-first phase..." << std::endl;

  // Apply gates upon the entire expansion, ping-ponging between expansions A and B,
  // until one is refused because B cannot has insufficient capacity for the gate's result
  const int32_t numGates = static_cast<int32_t>(circuit.size());
  int32_t numGatesAppliedBreadthFirst = 0;
  int64_t nextReportedNumTerms = 10;

  for (; numGatesAppliedBreadthFirst < numGates; ++numGatesAppliedBreadthFirst) {

    // Create a view of every term in the latest expansion
    int64_t numInputTerms;
    HANDLE_CUPP_ERROR( cupaulipropPauliExpansionGetNumTerms(
      handle, expansionA, &numInputTerms) );
    cupaulipropPauliExpansionView_t inView;
    HANDLE_CUPP_ERROR( cupaulipropPauliExpansionCreateContiguousView(
      handle, expansionA, 0, numInputTerms, &inView) );

    // Attempt to apply the next gate to the entire expansion
    int64_t numReqOutTerms;
    const bool wasApplied = tryApplyGate(
      handle, stream, inView, circuit[numGatesAppliedBreadthFirst],
      expansionB, expansionTermCapacity, workspace, d_workspaceBuffer, workspaceBufferSize,
      pauliBytesPerTerm, &numReqOutTerms);
    HANDLE_CUPP_ERROR( cupaulipropDestroyPauliExpansionView(inView) );

    // Report the refusal, which ends the breadth-first phase
    if (!wasApplied) {
      std::cout << "  gate " << numGatesAppliedBreadthFirst + 1 << " was refused, since its "
                << numInputTerms << " input terms could branch into " << numReqOutTerms
                << ", exceeding the expansion capacity of " << expansionTermCapacity << std::endl;
      break;
    }

    // Otherwise, treat the output expansion as the input to the next gate
    std::swap(expansionA, expansionB);

    // Report each time the expansion grows by another order of magnitude
    int64_t numOutputTerms;
    HANDLE_CUPP_ERROR( cupaulipropPauliExpansionGetNumTerms(
      handle, expansionA, &numOutputTerms) );
    if (numOutputTerms >= nextReportedNumTerms) {
      std::cout << "  after gate " << numGatesAppliedBreadthFirst + 1 << ": "
                << numOutputTerms << " terms" << std::endl;
      nextReportedNumTerms *= 10;
    }
  }

  // The expansion left in A is the frontier
  int64_t numFrontierTerms;
  HANDLE_CUPP_ERROR( cupaulipropPauliExpansionGetNumTerms(
    handle, expansionA, &numFrontierTerms) );
  const auto breadthFirstEndTime = std::chrono::steady_clock::now();
  std::cout << "  applied " << numGatesAppliedBreadthFirst << " of " << numGates
            << " gates, producing " << numFrontierTerms << " terms, in "
            << std::chrono::duration<double>(breadthFirstEndTime - startTime).count() << " seconds"
            << std::endl << std::endl;


  // Sphinx: #13
  /*
   * DEPTH-FIRST PHASE
   */

  double expectationValue;

  if (numGatesAppliedBreadthFirst == numGates) {

    // The whole circuit fit in memory, so the expectation value is simply that of the final expansion
    std::cout << "The entire circuit was applied breadth-first, so no depth-first phase is necessary"
              << std::endl << std::endl;
    cupaulipropPauliExpansionView_t view;
    HANDLE_CUPP_ERROR( cupaulipropPauliExpansionCreateContiguousView(
      handle, expansionA, 0, numFrontierTerms, &view) );
    expectationValue = computeExpectationValue(
      handle, stream, view, workspace, d_workspaceBuffer, workspaceBufferSize);
    HANDLE_CUPP_ERROR( cupaulipropDestroyPauliExpansionView(view) );

  } else {

    // Divide the frontier in expansion A into smaller views, propagate each through
    // the remaining gates using spare expansions B and C, and sum their contributions
    // to the output expectation value
    std::cout << "Depth-first phase..." << std::endl;
    expectationValue = 0;
    int64_t sumOfPeakNumTerms = 0;

    for (int32_t viewInd = 0; viewInd < NUM_DEPTH_FIRST_VIEWS; ++viewInd) {

      // Create a view of the next near-equal slice of the untouched frontier
      const int64_t startInd = (numFrontierTerms * viewInd) / NUM_DEPTH_FIRST_VIEWS;
      const int64_t endInd   = (numFrontierTerms * (viewInd + 1)) / NUM_DEPTH_FIRST_VIEWS;
      cupaulipropPauliExpansionView_t view;
      HANDLE_CUPP_ERROR( cupaulipropPauliExpansionCreateContiguousView(
        handle, expansionA, startInd, endInd, &view) );
      const int64_t numSliceTerms = endInd - startInd;
      int64_t numViewTerms = numSliceTerms;
      int64_t peakNumTerms = numSliceTerms;

      for (int32_t gateInd = numGatesAppliedBreadthFirst; gateInd < numGates; ++gateInd) {

        // Attempt to apply the next gate, then release the view of the old input expansion
        int64_t numReqOutTerms;
        const bool wasApplied = tryApplyGate(
          handle, stream, view, circuit[gateInd],
          expansionC, expansionTermCapacity, workspace, d_workspaceBuffer, workspaceBufferSize,
          pauliBytesPerTerm, &numReqOutTerms);
        HANDLE_CUPP_ERROR( cupaulipropDestroyPauliExpansionView(view) );

        // A view which cannot reach the end could be recursively subdivided, but for simplicity,
        // this example merely fails
        if (!wasApplied) {
          std::cerr << "Gate " << gateInd + 1 << " was refused for view " << viewInd + 1
                    << ", since its " << numViewTerms << " terms could branch into " << numReqOutTerms
                    << ", exceeding the expansion capacity of " << expansionTermCapacity
                    << ". Increase NUM_DEPTH_FIRST_VIEWS. Exiting..." << std::endl;
          std::exit(EXIT_FAILURE);
        }

        // Treat the output expansion as the input to the next gate
        std::swap(expansionB, expansionC);
        HANDLE_CUPP_ERROR( cupaulipropPauliExpansionGetNumTerms(
          handle, expansionB, &numViewTerms) );
        HANDLE_CUPP_ERROR( cupaulipropPauliExpansionCreateContiguousView(
          handle, expansionB, 0, numViewTerms, &view) );
        peakNumTerms = std::max(peakNumTerms, numViewTerms);
      }

      // The expectation value is linear in the expansion, so the views' contributions simply sum
      const double viewExpectationValue = computeExpectationValue(
        handle, stream, view, workspace, d_workspaceBuffer, workspaceBufferSize);
      HANDLE_CUPP_ERROR( cupaulipropDestroyPauliExpansionView(view) );
      expectationValue += viewExpectationValue;
      sumOfPeakNumTerms += peakNumTerms;

      std::cout << "  view " << viewInd + 1 << ": " << numSliceTerms
                << " terms, peaking at " << peakNumTerms << " terms, contributed "
                << viewExpectationValue << " (running sum " << expectationValue << ")"
                << std::endl;
    }

    const auto depthFirstEndTime = std::chrono::steady_clock::now();
    std::cout << "  applied the remaining " << numGates - numGatesAppliedBreadthFirst
              << " gates to each of " << NUM_DEPTH_FIRST_VIEWS << " views in "
              << std::chrono::duration<double>(depthFirstEndTime - breadthFirstEndTime).count() << " seconds"
              << std::endl;

    // The views' peaks sum to an upper bound on the size of a breadth-first expansion,
    // which would also have merged duplicate strings between views
    std::cout << "  the views' peaks sum to " << sumOfPeakNumTerms
              << " terms, versus the expansion capacity of " << expansionTermCapacity
              << std::endl << std::endl;
  }


  // Sphinx: #14
  /*
   * REPORT
   */

  const auto endTime = std::chrono::steady_clock::now();
  std::cout << "Expectation value: " << expectationValue << std::endl;
  std::cout << "Total runtime:     " << std::chrono::duration<double>(endTime - startTime).count()
            << " seconds" << std::endl << std::endl;


  // Sphinx: #15
  /*
   * CLEAN UP
   */

  for (auto gate : circuit)
    HANDLE_CUPP_ERROR( cupaulipropDestroyOperator(gate) );
  HANDLE_CUPP_ERROR( cupaulipropDestroyPauliExpansion(expansionA) );
  HANDLE_CUPP_ERROR( cupaulipropDestroyPauliExpansion(expansionB) );
  HANDLE_CUPP_ERROR( cupaulipropDestroyPauliExpansion(expansionC) );
  HANDLE_CUDA_ERROR( cudaFree(d_expansionAPauliBuffer) );
  HANDLE_CUDA_ERROR( cudaFree(d_expansionACoefBuffer) );
  HANDLE_CUDA_ERROR( cudaFree(d_expansionBPauliBuffer) );
  HANDLE_CUDA_ERROR( cudaFree(d_expansionBCoefBuffer) );
  HANDLE_CUDA_ERROR( cudaFree(d_expansionCPauliBuffer) );
  HANDLE_CUDA_ERROR( cudaFree(d_expansionCCoefBuffer) );
  HANDLE_CUPP_ERROR( cupaulipropDestroyWorkspaceDescriptor(workspace) );
  HANDLE_CUDA_ERROR( cudaFree(d_workspaceBuffer) );
  HANDLE_CUPP_ERROR( cupaulipropDestroy(handle) );

  return EXIT_SUCCESS;
}
