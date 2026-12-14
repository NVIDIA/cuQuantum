/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/**
 * @file fermion_checkerboard_example.cpp
 * @brief An example demonstrating cuPauliProp simulation of 10,000 qubits: spinless fermions
 *        hopping on a 100 x 100 square lattice, mapped to qubits by the Jordan-Wigner transformation.
 *        Starting from a "checkerboard" state, in which every other site is occupied, we follow the
 *        occupation of the central site as the checkerboard "melts" under Trotterized nearest-neighbor
 *        hopping. In the Heisenberg picture, this observable grows to 331,776 Pauli strings, whose Pauli
 *        weight reaches 2,324. Because the fermions stay free, the expansion grows only polynomially in
 *        the number of Trotter steps, without truncation. This system has a known, exact solution, which
 *        the example also calculates (on the host) to validate every result.
 */

#include <cupauliprop.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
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
// Lattice and Jordan-Wigner transformation
// ========================================================================

// Each lattice site holds one qubit, numbered row by row: site (x, y) is qubit x + LATTICE_WIDTH * y,
// and |1> means the site is occupied by a fermion. The Jordan-Wigner transformation follows the
// same order, so the hop between sites j < k carries a Z on every qubit in between:
//
//    h_jk = c_j^dag c_k + c_k^dag c_j = (X_j Z_{j+1} ... Z_{k-1} X_k + Y_j Z_{j+1} ... Z_{k-1} Y_k) / 2.
//
// A horizontal hop (k = j + 1) is therefore a two-qubit operator, while a vertical hop
// (k = j + LATTICE_WIDTH) acts on LATTICE_WIDTH + 1 = 101 consecutive qubits.

const int LATTICE_WIDTH  = 100;
const int LATTICE_HEIGHT = 100;
const int32_t NUM_QUBITS = LATTICE_WIDTH * LATTICE_HEIGHT;

const int CENTER_X = LATTICE_WIDTH / 2;
const int CENTER_Y = LATTICE_HEIGHT / 2;

int32_t getQubitAtPos(int x, int y) {
  return x + LATTICE_WIDTH * y;
}

// The checkerboard occupies the sites with odd x + y, so the central site starts empty
bool isInitiallyOccupied(int32_t qubit) {
  return (qubit % LATTICE_WIDTH + qubit / LATTICE_WIDTH) % 2 == 1;
}


// Sphinx: #3
// ========================================================================
// Circuit: Trotterized hopping
// ========================================================================

// Each Trotter step approximates evolution for a time dt under the hopping Hamiltonian H = J sum h_jk
// over nearest-neighbor bonds (j, k). It applies exp(-i HOP_ANGLE h_jk), with HOP_ANGLE = J dt, to every
// bond, in four layers of disjoint bonds: horizontal bonds starting at even x, then at odd x, then
// vertical bonds starting at even y, then at odd y. After s steps, the circuit's light cone (the sites
// the observable has reached) is a 4s x 4s square. The memory grows as the fourth power of
// NUM_TROTTER_STEPS (see 'Memory usage' below): six steps fit on a 16 GB GPU, but seven do not.

const double HOP_ANGLE = 0.2;
const int NUM_TROTTER_STEPS = 6;
const int NUM_LAYERS_PER_STEP = 4;

// A bond (j, k) between two sites, with j < k
using Bond = std::pair<int32_t, int32_t>;

// Returns the bonds of one layer of a Trotter step
std::vector<Bond> getBondLayer(int layer) {
  std::vector<Bond> bonds;
  const int start = layer % 2;
  if (layer < 2) {
    for (int y = 0; y < LATTICE_HEIGHT; y++)
      for (int x = start; x + 1 < LATTICE_WIDTH; x += 2)
        bonds.push_back({getQubitAtPos(x, y), getQubitAtPos(x + 1, y)});
  } else {
    for (int y = start; y + 1 < LATTICE_HEIGHT; y += 2)
      for (int x = 0; x < LATTICE_WIDTH; x++)
        bonds.push_back({getQubitAtPos(x, y), getQubitAtPos(x, y + 1)});
  }
  return bonds;
}

// The two Pauli strings of h_jk commute, so exp(-i HOP_ANGLE h_jk) is the product of two cuPauliProp
// rotations exp(-i angle/2 P), both with angle = HOP_ANGLE: one about P = X_j Z ... Z X_k, and one
// about P = Y_j Z ... Z Y_k. This function creates the one whose end qubits carry endPauli.
cupaulipropQuantumOperator_t createHopRotation(
  cupaulipropHandle_t handle, int32_t j, int32_t k, cupaulipropPauliKind_t endPauli
) {
  // A Z on every qubit from j to k, then endPauli at both ends
  const int32_t numQubits = k - j + 1;
  std::vector<int32_t> qubits(numQubits);
  std::iota(qubits.begin(), qubits.end(), j);
  std::vector<cupaulipropPauliKind_t> paulis(numQubits, CUPAULIPROP_PAULI_Z);
  paulis.front() = paulis.back() = endPauli;

  cupaulipropQuantumOperator_t rotation;
  HANDLE_CUPP_ERROR(cupaulipropCreatePauliRotationGateOperator(
    handle, HOP_ANGLE, numQubits, qubits.data(), paulis.data(), &rotation));
  return rotation;
}


// Sphinx: #4
// ========================================================================
// Exact solution
// ========================================================================

// The hops keep the fermions free and conserve their number, so the Heisenberg-evolved annihilation
// operator of the central site remains a linear combination c(t) = sum_r w_r c_r of single-site ones,
// which the host evolves exactly. By symmetry, though, the occupation is even in HOP_ANGLE and the same
// for every order of the four layers, so comparing with it cannot detect rotations of the wrong sign
// (or, equivalently, a wrong adjoint flag), nor layers applied in the wrong order.
double getExactCentralOccupation(int numSteps) {
  // Initially, c(t) is the annihilation operator of the central site
  std::vector<std::complex<double>> w(NUM_QUBITS, 0.0);
  w[getQubitAtPos(CENTER_X, CENTER_Y)] = 1.0;

  // Each hop mixes the amplitudes of its two sites by [[cos phi, -i sin phi], [-i sin phi, cos phi]],
  // where phi = HOP_ANGLE
  const double diag = std::cos(HOP_ANGLE);
  const std::complex<double> offDiag(0, -std::sin(HOP_ANGLE));

  // Apply the hops from the last gate to the first, as the simulation does
  for (int step = 0; step < numSteps; step++) {
    for (int layer = NUM_LAYERS_PER_STEP - 1; layer >= 0; layer--) {
      for (auto [j, k] : getBondLayer(layer)) {
        const auto wj = w[j], wk = w[k];
        w[j] = diag * wj + offDiag * wk;
        w[k] = offDiag * wj + diag * wk;
      }
    }
  }

  // The checkerboard is a Fock state, so <n(t)> = sum_r |w_r|^2 <n_r(0)>
  double occupation = 0;
  for (int32_t r = 0; r < NUM_QUBITS; r++)
    if (isInitiallyOccupied(r))
      occupation += std::norm(w[r]);  // |w_r|^2
  return occupation;
}

// The absolute tolerance with which we check the results
const double TOLERANCE = 1e-10;


// Sphinx: #5
// ========================================================================
// Memory usage
// ========================================================================

// After s Trotter steps, the observable involves only the K = (4s)^2 sites of its light cone, a 4s x 4s
// square, and is a sum of exactly K^2 Pauli strings: a Z on each site, and two per pair of sites.
//
// Different paths through the circuit produce the same Pauli strings, which deduplication merges to keep
// the expansion from otherwise growing exponentially. At 10,000 qubits, though, deduplication costs more
// than a rotation, so we deduplicate only after every 16th rotation and at the end of each layer, which
// is about twice as fast as deduplicating after every rotation.
//
// With the duplicates kept between deduplications, the expansion reaches at most 1.21 K^2 terms (1.05 K^2
// with six steps), and a rotation can double it, so 'Prepare' asks for up to 2.43 K^2 terms of output
// capacity, and 1.5 times that in workspace. We allow 2.5 K^2 terms in each expansion for the observable
// (enough for 1 to 9 steps), 1.6 times that in workspace, and K^2 in each scratch expansion, which holds a
// deduplicated copy: 9.2 GB in total with six steps.

const int64_t LIGHT_CONE_SIZE = (4 * NUM_TROTTER_STEPS) * (4 * NUM_TROTTER_STEPS);  // K
const int64_t NUM_PAULI_STRINGS = LIGHT_CONE_SIZE * LIGHT_CONE_SIZE;                // K^2

const int64_t EXPANSION_CAPACITY = (5 * NUM_PAULI_STRINGS) / 2;
const int64_t SCRATCH_CAPACITY = NUM_PAULI_STRINGS;
const int64_t WORKSPACE_CAPACITY = (8 * EXPANSION_CAPACITY) / 5;  // in terms (Pauli string and coefficient)

const int NUM_ROTATIONS_BETWEEN_DEDUPLICATIONS = 16;


// Sphinx: #6
// ========================================================================
// Main
// ========================================================================

// We create four Pauli expansions, the first initialized to the observable Z upon the central qubit,
// and evolve it through the Trotter circuit, one step at a time. After each step, we evaluate its
// expectation value in the checkerboard state, and compare the resulting occupation with the exact
// solution of the circuit. Finally, we check that Tr(Z(t)^2) is preserved.

int main() {
  std::cout << "cuPauliProp Fermion Checkerboard Example" << std::endl;
  std::cout << "========================================" << std::endl << std::endl;


  // Sphinx: #7
  // ========================================================================
  // Library setup
  // ========================================================================

  HANDLE_CUDA_ERROR(cudaSetDevice(0));
  cudaStream_t stream = 0;
  cupaulipropHandle_t handle;
  HANDLE_CUPP_ERROR(cupaulipropCreate(&handle));

  // Describe the simulation
  const int32_t centerQubit = getQubitAtPos(CENTER_X, CENTER_Y);
  std::cout << "Lattice:     " << LATTICE_WIDTH << " x " << LATTICE_HEIGHT << " sites = " << NUM_QUBITS
            << " qubits" << std::endl;
  std::cout << "Hopping:     " << NUM_TROTTER_STEPS << " Trotter steps of J dt = " << HOP_ANGLE << std::endl;
  std::cout << "Observable:  occupation n = (1 - Z) / 2 of site (" << CENTER_X << ", " << CENTER_Y
            << ") = qubit " << centerQubit << std::endl;
  std::cout << "State:       checkerboard, sites with odd x + y occupied" << std::endl;


  // Sphinx: #8
  // ========================================================================
  // Pauli expansion and workspace preparation
  // ========================================================================

  // Expansion settings: real coefficients (the observable stays Hermitian), CRUMB_I_X_Y_Z-encoded Pauli strings,
  // and no sort order requested of any operation
  const cudaDataType_t dataType = CUDA_R_64F;
  const cupaulipropPauliEncoding_t pauliEncoding = CUPAULIPROP_PAULI_ENCODING_CRUMB_I_X_Y_Z;
  const cupaulipropSortOrder_t sortOrder = CUPAULIPROP_SORT_ORDER_NONE;

  // Each term holds a packed Pauli string and a coefficient of dataType
  int32_t numPackedInts;
  HANDLE_CUPP_ERROR(cupaulipropGetNumPackedIntegersPerPauliString(NUM_QUBITS, &numPackedInts));
  const size_t pauliMemPerTerm = numPackedInts * sizeof(cupaulipropPackedIntegerType_t);
  const size_t coefMemPerTerm = sizeof(double);

  // Size the expansions and the workspace, and report their total: expansions 0 and 1 hold the observable
  // (input and output, swapped after every rotation), and 2 and 3 are scratch expansions for evaluating
  // expectation values
  const int numExpansions = 4;
  const int64_t capacities[numExpansions] = {
    EXPANSION_CAPACITY, EXPANSION_CAPACITY, SCRATCH_CAPACITY, SCRATCH_CAPACITY};
  size_t pauliMems[numExpansions], coefMems[numExpansions];
  const size_t workspaceMem = WORKSPACE_CAPACITY * (pauliMemPerTerm + coefMemPerTerm);
  size_t totalMem = workspaceMem;
  for (int i = 0; i < numExpansions; i++) {
    pauliMems[i] = capacities[i] * pauliMemPerTerm;
    coefMems[i] = capacities[i] * coefMemPerTerm;
    totalMem += pauliMems[i] + coefMems[i];
  }
  std::cout << "Memory:      " << std::setprecision(3) << totalMem / 1e9 << " GB dedicated\n" << std::endl;

  // All four expansions start empty
  void * d_pauliBuffers[numExpansions];
  void * d_coefBuffers[numExpansions];
  cupaulipropPauliExpansion_t expansions[numExpansions];
  for (int i = 0; i < numExpansions; i++) {
    HANDLE_CUDA_ERROR(cudaMalloc(&d_pauliBuffers[i], pauliMems[i]));
    HANDLE_CUDA_ERROR(cudaMalloc(&d_coefBuffers[i], coefMems[i]));
    HANDLE_CUPP_ERROR(cupaulipropCreatePauliExpansion(
      handle, NUM_QUBITS, pauliEncoding,
      d_pauliBuffers[i], pauliMems[i], d_coefBuffers[i], coefMems[i],
      dataType, /*numLocalTerms=*/0, sortOrder, /*hasDuplicates=*/0, &expansions[i]));
  }
  int inIndex = 0;  // the Trotter rotations read expansions[inIndex] and write expansions[1 - inIndex]

  // We populate the input expansion with the observable, a single term: Z upon the central qubit, with
  // unit coefficient
  const cupaulipropPauliKind_t observablePaulis[] = {CUPAULIPROP_PAULI_Z};
  const int32_t observableQubits[] = {centerQubit};
  const int32_t numQubitsPerObservableTerm[] = {1};
  const double observableCoef = 1.0;
  const int64_t numObservableTerms = 1;
  HANDLE_CUPP_ERROR(cupaulipropPauliExpansionPopulateFromLists(
    handle, observablePaulis, observableQubits, numQubitsPerObservableTerm,
    &observableCoef, numObservableTerms, expansions[inIndex], stream));

  cupaulipropWorkspaceDescriptor_t workspace;
  HANDLE_CUPP_ERROR(cupaulipropCreateWorkspaceDescriptor(handle, &workspace));
  void * d_workspaceBuffer;
  HANDLE_CUDA_ERROR(cudaMalloc(&d_workspaceBuffer, workspaceMem));

  // Each 'Prepare' function detaches the buffer from the workspace descriptor, so we re-attach it before
  // each 'Compute'. 'Prepare' also fails if the operation needs more than workspaceMem.
  auto attachWorkspace = [&]() {
    HANDLE_CUPP_ERROR(cupaulipropWorkspaceSetMemory(
      handle, workspace, CUPAULIPROP_MEMSPACE_DEVICE, CUPAULIPROP_WORKSPACE_SCRATCH,
      d_workspaceBuffer, workspaceMem));
  };

  // Creates a view of every term of expansions[index]
  auto createViewOfAllTerms = [&](int index) {
    int64_t numTerms;
    HANDLE_CUPP_ERROR(cupaulipropPauliExpansionGetNumTerms(handle, expansions[index], &numTerms));
    cupaulipropPauliExpansionView_t view;
    HANDLE_CUPP_ERROR(cupaulipropPauliExpansionCreateContiguousView(
      handle, expansions[index], 0, numTerms, &view));
    return view;
  };


  // Sphinx: #9
  // ========================================================================
  // Operator application
  // ========================================================================

  // Applies the adjoint of an operator (Heisenberg picture) to all terms of expansions[in],
  // overwriting expansions[out]
  auto applyOperator = [&](int in, int out, cupaulipropQuantumOperator_t oper, int32_t keepDuplicates) {
    cupaulipropPauliExpansionView_t inView = createViewOfAllTerms(in);

    int64_t reqPauliMem, reqCoefMem;
    HANDLE_CUPP_ERROR(cupaulipropPauliExpansionViewPrepareOperatorApplication(
      handle, inView, oper, /*adjoint=*/1, sortOrder, keepDuplicates,
      /*numTruncationStrategies=*/0, /*truncationStrategies=*/nullptr,
      workspaceMem, &reqPauliMem, &reqCoefMem, workspace));
    if (reqPauliMem > static_cast<int64_t>(pauliMems[out]) ||
        reqCoefMem > static_cast<int64_t>(coefMems[out])) {
      std::cout << "Insufficient expansion capacity; deduplicate more often or increase "
                << "EXPANSION_CAPACITY (or SCRATCH_CAPACITY). Exiting..." << std::endl;
      std::abort();
    }
    attachWorkspace();

    HANDLE_CUPP_ERROR(cupaulipropPauliExpansionViewComputeOperatorApplication(
      handle, inView, expansions[out], oper, /*adjoint=*/1, sortOrder, keepDuplicates,
      /*numTruncationStrategies=*/0, /*truncationStrategies=*/nullptr, workspace, stream));
    HANDLE_CUPP_ERROR(cupaulipropDestroyPauliExpansionView(inView));
  };


  // Sphinx: #10
  // ========================================================================
  // Expectation value in the checkerboard state
  // ========================================================================

  // The checkerboard state is prepared from the all-zero state by applying X gates upon the occupied
  // sites. Since we are evolving the circuit in the Heisenberg picture, such gates can be incorporated
  // into our propagation and applied last. We apply them to a copy of the evolved observable, and take
  // the copy's expectation value in the all-zero state, to which only Pauli strings of I and Z contribute.
  // In this observable, each of those is a single Z upon a light-cone site, so we skip the X gates
  // outside the light cone.
  auto getExpectationValueInCheckerboard = [&](int in, const std::vector<char> & isInLightCone) {
    int current = in;
    for (int32_t qubit = 0; qubit < NUM_QUBITS; qubit++) {
      if (!isInLightCone[qubit] || !isInitiallyOccupied(qubit))
        continue;
      const int next = (current == 2) ? 3 : 2;  // alternate between the scratch expansions 2 and 3
      cupaulipropQuantumOperator_t xGate;
      HANDLE_CUPP_ERROR(cupaulipropCreateCliffordGateOperator(
        handle, CUPAULIPROP_CLIFFORD_GATE_X, &qubit, &xGate));
      applyOperator(current, next, xGate, /*keepDuplicates=*/1);  // X gates create no duplicates
      HANDLE_CUPP_ERROR(cupaulipropDestroyOperator(xGate));
      current = next;
    }

    cupaulipropPauliExpansionView_t view = createViewOfAllTerms(current);
    HANDLE_CUPP_ERROR(cupaulipropPauliExpansionViewPrepareTraceWithZeroState(
      handle, view, workspaceMem, workspace));
    attachWorkspace();

    double significand, exponent;
    HANDLE_CUPP_ERROR(cupaulipropPauliExpansionViewComputeTraceWithZeroState(
      handle, view, &significand, &exponent, workspace, stream));
    HANDLE_CUDA_ERROR(cudaStreamSynchronize(stream));
    HANDLE_CUPP_ERROR(cupaulipropDestroyPauliExpansionView(view));
    return significand * std::pow(2.0, exponent);
  };


  // Sphinx: #11
  // ========================================================================
  // Evolution of the observable through the circuit
  // ========================================================================

  // In the Heisenberg picture, Z(t) = U^dag Z U for the circuit U, so we apply the adjoint of each
  // rotation, from the last to the first. All Trotter steps are identical, so after s steps the
  // expansion holds Z(t), the observable at time t = s dt, whose expectation value we then evaluate.
  //
  // A hop between two sites outside the light cone (the sites the observable has reached so far)
  // commutes with the observable, as both are even fermionic operators on disjoint sets of sites, and
  // Jordan-Wigner preserves this commutation even where their Pauli strings overlap. Applying such a
  // hop would leave the expansion unchanged but still copy all of it, so we skip it. This is exact,
  // and reduces the 237,600 rotations of the circuit to 4,870.

  // At first, the light cone holds only the central site
  std::vector<char> isInLightCone(NUM_QUBITS, false);
  isInLightCone[centerQubit] = true;
  int32_t firstInLightCone = centerQubit, lastInLightCone = centerQubit;

  int64_t numRotations = 0;
  double maxDeviation = 0;
  bool isCorrect = true;

  // The Pauli string of largest weight spans the light cone, from its first qubit to its last, and the
  // elapsed time includes evaluating the expectation values and the exact solutions
  std::cout << " step   J t   <n> cuPauliProp        <n> exact   Pauli strings   max. weight   elapsed"
            << std::endl;

  HANDLE_CUDA_ERROR(cudaStreamSynchronize(stream));
  const auto startTime = std::chrono::steady_clock::now();

  for (int step = 1; step <= NUM_TROTTER_STEPS; step++) {
    for (int layer = NUM_LAYERS_PER_STEP - 1; layer >= 0; layer--) {
      // Select this layer's bonds touching the light cone, then add their sites to it (a layer's
      // bonds are disjoint, so none of the others touches the added sites)
      std::vector<Bond> bonds;
      for (auto bond : getBondLayer(layer))
        if (isInLightCone[bond.first] || isInLightCone[bond.second])
          bonds.push_back(bond);
      for (auto [j, k] : bonds) {
        isInLightCone[j] = isInLightCone[k] = true;
        firstInLightCone = std::min(firstInLightCone, j);
        lastInLightCone = std::max(lastInLightCone, k);
      }

      // Deduplicate after every 16th rotation, and after the layer's last, so that we evaluate the
      // expectation value, and the trace, of a deduplicated expansion
      const int64_t lastRotationOfLayer = numRotations + 2 * static_cast<int64_t>(bonds.size());
      for (auto [j, k] : bonds) {
        for (auto endPauli : {CUPAULIPROP_PAULI_X, CUPAULIPROP_PAULI_Y}) {
          numRotations++;
          const bool deduplicate = (numRotations == lastRotationOfLayer)
                                   || (numRotations % NUM_ROTATIONS_BETWEEN_DEDUPLICATIONS == 0);
          cupaulipropQuantumOperator_t rotation = createHopRotation(handle, j, k, endPauli);
          applyOperator(inIndex, 1 - inIndex, rotation, /*keepDuplicates=*/!deduplicate);
          HANDLE_CUPP_ERROR(cupaulipropDestroyOperator(rotation));
          inIndex = 1 - inIndex;
        }
      }
    }

    // Evaluate the occupation (1 - <Z>) / 2 and compare it with the exact solution of the circuit
    const double occupation = (1.0 - getExpectationValueInCheckerboard(inIndex, isInLightCone)) / 2.0;
    const double exactOccupation = getExactCentralOccupation(step);
    const double deviation = std::abs(occupation - exactOccupation);
    maxDeviation = std::max(maxDeviation, deviation);
    isCorrect = isCorrect && (deviation < TOLERANCE);  // also false if the occupation is NaN

    int64_t numTerms;
    HANDLE_CUPP_ERROR(cupaulipropPauliExpansionGetNumTerms(handle, expansions[inIndex], &numTerms));
    const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - startTime).count();

    std::cout << std::setw(5) << step
              << std::fixed << std::setprecision(2) << std::setw(6) << HOP_ANGLE * step
              << std::setprecision(12) << std::setw(18) << occupation << std::setw(17) << exactOccupation
              << std::setw(16) << numTerms
              << std::setw(14) << (lastInLightCone - firstInLightCone + 1)
              << std::setprecision(1) << std::setw(8) << seconds << " s" << std::endl;
  }

  // The circuit has two rotations per hop
  int64_t numCircuitRotations = 0;
  for (int layer = 0; layer < NUM_LAYERS_PER_STEP; layer++)
    numCircuitRotations += 2 * getBondLayer(layer).size() * NUM_TROTTER_STEPS;
  std::cout << "\nRotations applied:  " << numRotations << " of the circuit's " << numCircuitRotations
            << " (the others commute with the observable)" << std::endl;


  // Sphinx: #12
  // ========================================================================
  // Normalization check
  // ========================================================================

  // Unitary evolution preserves Tr(Z(t)^2) = 2^NUM_QUBITS, i.e. the squared coefficients of the Pauli
  // strings still sum to one. The trace of the product of two expansions is returned as a significand
  // and a base-two exponent, since 2^10000 overflows a double. The trace requires a deduplicated view,
  // which the last rotation of each layer ensured.

  cupaulipropPauliExpansionView_t view = createViewOfAllTerms(inIndex);
  HANDLE_CUPP_ERROR(cupaulipropPauliExpansionViewPrepareTraceWithExpansionView(
    handle, view, view, workspaceMem, workspace));
  attachWorkspace();

  double traceSignificand, traceExponent;
  HANDLE_CUPP_ERROR(cupaulipropPauliExpansionViewComputeTraceWithExpansionView(
    handle, view, view, /*takeAdjoint1=*/0, &traceSignificand, &traceExponent, workspace, stream));
  HANDLE_CUDA_ERROR(cudaStreamSynchronize(stream));
  HANDLE_CUPP_ERROR(cupaulipropDestroyPauliExpansionView(view));

  const double sumOfSquaredCoefs = traceSignificand * std::pow(2.0, traceExponent - NUM_QUBITS);
  isCorrect = isCorrect && (std::abs(sumOfSquaredCoefs - 1.0) < TOLERANCE);

  std::cout << "Tr(Z(t)^2):         " << std::fixed << std::setprecision(15) << traceSignificand
            << " x 2^" << static_cast<int>(traceExponent) << " (exact: 2^" << NUM_QUBITS << ")" << std::endl;
  std::cout << "Largest deviation:  " << std::scientific << std::setprecision(1) << maxDeviation
            << " from the exact <n>" << std::endl;
  std::cout << (isCorrect ? "The results are correct." : "The results are WRONG!") << std::endl;


  // Sphinx: #13
  // ========================================================================
  // Clean up
  // ========================================================================

  HANDLE_CUPP_ERROR(cupaulipropDestroyWorkspaceDescriptor(workspace));
  HANDLE_CUDA_ERROR(cudaFree(d_workspaceBuffer));
  for (int i = 0; i < numExpansions; i++) {
    HANDLE_CUPP_ERROR(cupaulipropDestroyPauliExpansion(expansions[i]));
    HANDLE_CUDA_ERROR(cudaFree(d_pauliBuffers[i]));
    HANDLE_CUDA_ERROR(cudaFree(d_coefBuffers[i]));
  }
  HANDLE_CUPP_ERROR(cupaulipropDestroy(handle));

  return isCorrect ? EXIT_SUCCESS : EXIT_FAILURE;
}
