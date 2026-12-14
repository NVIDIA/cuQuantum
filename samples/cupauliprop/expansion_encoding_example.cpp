/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/**
 * @file expansion_encoding_example.cpp
 * @brief An example demonstrating how to manually encode Pauli strings into the packed integer
 *        representations used by cuPauliProp. We demonstrate preparation of Pauli expansion
 *        buffers using all presently supported Pauli encodings (CUPAULIPROP_PAULI_ENCODING_CRUMB_I_X_Y_Z and
 *        CUPAULIPROP_PAULI_ENCODING_PLANE_I_X_Z_Y), as a manual alternative to calling
 *        cupaulipropPauliExpansionPopulateFromLists(). The prepared expansion is the Hamiltonian of
 *        a 70-qubit ferromagnetic Heisenberg chain in a magnetic field, whose expectation value in
 *        the all-zero state is known analytically, and is reproduced using either encoding.
 *        We also validate our manual preparation of the encoded expansions is consistent with that
 *        output from cupaulipropPauliExpansionPopulateFromLists().
 */

#include <cupauliprop.h>
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <bitset>
#include <algorithm>
#include <cmath>
#include <cstdlib>


// Sphinx: #1
// ========================================================================
// CUDA and cuPauliProp error handling
// ========================================================================

#define HANDLE_CUPP_ERROR(x)                               \
{                                                          \
  const auto err = x;                                      \
  if (err != CUPAULIPROP_STATUS_SUCCESS)                   \
  {                                                        \
    printf("cuPauliProp error in line %d\n", __LINE__);    \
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
// Observable (Heisenberg chain Hamiltonian)
// ========================================================================

// This demo considers the Pauli strings of an observable which are initially
// specified in the natural "sparse" way; each term is a coefficient and a
// corresponding list of non-identity Pauli operators upon distinct qubits,
// all other qubits being implicitly identity. Our observable is the Hamiltonian
// of a 1D ferromagnetic Heisenberg chain of n qubits in a longitudinal magnetic
// field,
//    H = - J sum_i (X_i X_{i+1} + Y_i Y_{i+1} + Z_i Z_{i+1}) - h sum_i Z_i.
// When J,h > 0, the all-zero state is its ground state, with energy
//    <0|H|0> = - J (n-1) - h n,
// since every Pauli string containing only I and Z operators has an
// expectation value of one in the all-zero state, and all others zero.
// We choose 70 qubits, so that each Pauli string spans several packed
// integers, as elaborated upon below.

const int32_t NUM_QUBITS = 70;
static_assert(NUM_QUBITS > 64, "The display of Y_63 Y_64 below requires more than 64 qubits");
const double COUPLING_J = 1.0;
const double FIELD_H = 0.5;

struct SparsePauliTerm {
  double coef;
  std::vector<cupaulipropPauliKind_t> paulis;
  std::vector<int32_t> qubits;
};

std::vector<SparsePauliTerm> getHeisenbergChainTerms() {
  std::vector<SparsePauliTerm> terms;

  // Nearest-neighbor interactions -J (X_i X_{i+1} + Y_i Y_{i+1} + Z_i Z_{i+1})
  const cupaulipropPauliKind_t kinds[] = {
    CUPAULIPROP_PAULI_X, CUPAULIPROP_PAULI_Y, CUPAULIPROP_PAULI_Z};

  for (int32_t i=0; i<NUM_QUBITS-1; i++)
    for (auto kind : kinds)
      terms.push_back({-COUPLING_J, {kind, kind}, {i, i+1}});

  // Magnetic field -h Z_i
  for (int32_t i=0; i<NUM_QUBITS; i++)
    terms.push_back({-FIELD_H, {CUPAULIPROP_PAULI_Z}, {i}});

  return terms;
}


// Sphinx: #3
// ========================================================================
// Encoding Pauli strings as packed integers
// ========================================================================

// cuPauliProp represents each Pauli string by a fixed number of packed integers,
// S, as returned by cupaulipropGetNumPackedIntegersPerPauliString().
// How the bits of those S packed integers encode the Pauli operators is chosen
// per Pauli expansion, by its encoding:
//
//  - CUPAULIPROP_PAULI_ENCODING_CRUMB_I_X_Y_Z stores each qubit's Pauli kind (the
//    value of cupaulipropPauliKind_t, i.e. I=0, X=1, Y=2, Z=3) as a two-
//    bit "crumb" (i.e. I=00, X=01, Y=10, Z=11), with qubit q encoded within the
//    packed integer at index q/32, and therein, at bits 2*(q%32) and 2*(q%32)+1.
//    Only the leading ceil(n/32) "data packed integers" hold qubits; when that
//    count is odd, the final integer is an additional "padding integer",
//    such that the total number of packed integers S is always even.
//
//  - CUPAULIPROP_PAULI_ENCODING_PLANE_I_X_Z_Y splits the S integers into an X
//    plane (the first S/2) and a Z plane (the last S/2), each holding one
//    bit per qubit, with qubit q at bit q%64 of integer q/64 of each plane.
//    The X plane bit is set to encode X and Y, and the Z plane bit is set to
//    encode Y and Z. That is, the corresponding bits of an X plane and Z plane
//    both being set indicates a Y operator on the encoded qubit.
//
// In either encoding, all "padding bits" which encode no qubit (the unused
// high crumbs of the last data integer and the entire padding integer, or
// the bits beyond the last qubit in the final integer of each plane) must be
// zero, since cuPauliProp neither checks nor repairs them. The below function
// packs a single sparse Pauli string in either encoding. Starting from all-zero
// integers (i.e. all-identity) guarantees that the padding bits are zero, and
// that all unspecified qubits are identity. Each given qubit index must be
// less than NUM_QUBITS, and appear at most once per string.

std::vector<cupaulipropPackedIntegerType_t> getPackedPauliString(
  cupaulipropPauliEncoding_t encoding,
  const std::vector<cupaulipropPauliKind_t> & paulis,
  const std::vector<int32_t> & qubits
) {
  int32_t numPackedInts;
  HANDLE_CUPP_ERROR(cupaulipropGetNumPackedIntegersPerPauliString(
    NUM_QUBITS, &numPackedInts));

  // All integers start zero, and only the bits of the given qubits are set below
  std::vector<cupaulipropPackedIntegerType_t> packed(numPackedInts, 0);

  // Process one input (pauli, qubit) pair at a time
  for (size_t i=0; i<qubits.size(); i++) {

    const int32_t q = qubits[i];
    const cupaulipropPauliKind_t pauli = paulis[i];

    if (encoding == CUPAULIPROP_PAULI_ENCODING_CRUMB_I_X_Y_Z) {

      // Write the two-bit Pauli kind into crumb q%32 of integer q/32
      const int32_t intInd = q / 32;
      const int32_t shift = 2 * (q % 32);
      packed[intInd] |= static_cast<cupaulipropPackedIntegerType_t>(pauli) << shift;

    } else if (encoding == CUPAULIPROP_PAULI_ENCODING_PLANE_I_X_Z_Y) {

      // Set bit q%64 of integer q/64 of the X plane (for X and Y) and/or
      // of the Z plane, which begins at integer S/2 (for Y and Z)
      const int32_t xIntInd = q / 64;
      const int32_t zIntInd = numPackedInts / 2 + q / 64;
      const auto bit = static_cast<cupaulipropPackedIntegerType_t>(1) << (q % 64);

      if (pauli == CUPAULIPROP_PAULI_X || pauli == CUPAULIPROP_PAULI_Y)
        packed[xIntInd] |= bit;
      if (pauli == CUPAULIPROP_PAULI_Y || pauli == CUPAULIPROP_PAULI_Z)
        packed[zIntInd] |= bit;

    } else {
      std::cout << "Unrecognized encoding!" << std::endl;
      std::abort();
    }
  }

  return packed;
}


// Sphinx: #4
// ========================================================================
// Packed Pauli string display
// ========================================================================

// To visualize how the two encodings differ, the below function prints each
// packed integer of a Pauli string in binary, with the least significant bit
// rightmost, alongside the range of qubits which that integer encodes (and
// its plane, in the PLANE_I_X_Z_Y encoding), or else that it is a padding integer.

void printPackedPauliString(
  cupaulipropPauliEncoding_t encoding,
  const std::vector<cupaulipropPackedIntegerType_t> & packed
) {
  const int32_t numPackedInts = static_cast<int32_t>(packed.size());
  const bool isCrumb = (encoding == CUPAULIPROP_PAULI_ENCODING_CRUMB_I_X_Y_Z);

  for (int32_t i=0; i<numPackedInts; i++) {
    std::cout << "    integer " << i << ": " << std::bitset<64>(packed[i]);

    // Each integer encodes a contiguous range of qubits (unless it is padding)
    const int32_t numQubitsPerInt = isCrumb? 32 : 64;
    const int32_t firstQubit = numQubitsPerInt * (isCrumb? i : i % (numPackedInts/2));
    const int32_t lastQubit = std::min(firstQubit + numQubitsPerInt, NUM_QUBITS) - 1;

    if (!isCrumb)
      std::cout << ((i < numPackedInts/2)? "  X plane," : "  Z plane,");
    if (firstQubit < NUM_QUBITS)
      std::cout << "  qubits " << firstQubit << "-" << lastQubit << std::endl;
    else
      std::cout << "  padding integer" << std::endl;
  }
}


// Sphinx: #5
// ========================================================================
// Main
// ========================================================================

// For each of the two Pauli encodings in turn, we pack every term of the
// observable into a contiguous host buffer of packed integers (alongside a
// buffer of coefficients), copy these to the GPU, and create a Pauli
// expansion directly from the pre-initialized device buffers; this is the
// manual alternative to cupaulipropPauliExpansionPopulateFromLists. We then
// compute the expectation value of the observable in the all-zero state,
// i.e. Tr(expansion * |0><0|), and check it agrees with the analytic value,
// before checking our packing against that of the library itself. Finally,
// we free all allocated memory like good citizens.


int main() {
  std::cout << "cuPauliProp Expansion Encoding Example" << std::endl;
  std::cout << "======================================" << std::endl << std::endl;


  // Sphinx: #6
  // ========================================================================
  // Library setup
  // ========================================================================

  int deviceId = 0;
  HANDLE_CUDA_ERROR(cudaSetDevice(deviceId));

  // cuPauliProp operations accept a cudaStream_t argument for asynchronous usage
  // We use the default stream (0) in this example
  cudaStream_t stream = 0;
  cupaulipropHandle_t handle;
  HANDLE_CUPP_ERROR(cupaulipropCreate(&handle));


  // Sphinx: #7
  // ========================================================================
  // Memory preparation
  // ========================================================================

  // Obtain the observable's terms, and its analytic expectation value
  auto terms = getHeisenbergChainTerms();
  const int64_t numTerms = static_cast<int64_t>(terms.size());
  const double analyticExpec = - COUPLING_J * (NUM_QUBITS - 1) - FIELD_H * NUM_QUBITS;

  // Every Pauli string occupies S packed integers, in either encoding
  int32_t numPackedInts;
  HANDLE_CUPP_ERROR(cupaulipropGetNumPackedIntegersPerPauliString(
    NUM_QUBITS, &numPackedInts));

  std::cout << "Observable H: " << NUM_QUBITS << "-qubit Heisenberg chain Hamiltonian, with..." << std::endl;
  std::cout << "  Number of terms:              " << numTerms << std::endl;
  std::cout << "  Packed integers per string:   " << numPackedInts << std::endl;
  std::cout << "  Analytic <0|H|0>:             " << analyticExpec << "\n" << std::endl;

  // Because the storage width is independent of the encoding, the same device
  // buffers (sized to fit precisely all terms) can serve both encodings below
  size_t pauliBufferSize = numTerms * numPackedInts * sizeof(cupaulipropPackedIntegerType_t);
  size_t coefBufferSize  = numTerms * sizeof(double);

  void * d_pauliBuffer;
  void * d_coefBuffer;
  HANDLE_CUDA_ERROR(cudaMalloc(&d_pauliBuffer, pauliBufferSize));
  HANDLE_CUDA_ERROR(cudaMalloc(&d_coefBuffer,  coefBufferSize));

  // We also create a workspace, which we will later verify is sufficiently large
  size_t workspaceMem = 1 << 20; // bytes = 1 MiB
  cupaulipropWorkspaceDescriptor_t workspace;
  HANDLE_CUPP_ERROR(cupaulipropCreateWorkspaceDescriptor(handle, &workspace));

  void * d_workspaceBuffer;
  HANDLE_CUDA_ERROR(cudaMalloc(&d_workspaceBuffer, workspaceMem));


  // Sphinx: #8
  // ========================================================================
  // Packing of the observable in each encoding
  // ========================================================================

  // We repeat the remaining steps for each encoding in turn, failing should
  // either encoding disagree with the analytic expectation value, or with the
  // packing of cupaulipropPauliExpansionPopulateFromLists
  const cupaulipropPauliEncoding_t encodings[] = {
    CUPAULIPROP_PAULI_ENCODING_CRUMB_I_X_Y_Z,
    CUPAULIPROP_PAULI_ENCODING_PLANE_I_X_Z_Y
  };

  int exitCode = EXIT_SUCCESS;

  for (auto encoding : encodings) {

    // Pack every term into a contiguous host buffer of numTerms * S integers,
    // wherein term t occupies integers [t*S, (t+1)*S), in the given encoding
    std::vector<cupaulipropPackedIntegerType_t> h_paulis;
    std::vector<double> h_coefs;

    for (const auto & term : terms) {
      auto packed = getPackedPauliString(encoding, term.paulis, term.qubits);
      h_paulis.insert(h_paulis.end(), packed.begin(), packed.end());
      h_coefs.push_back(term.coef);
    }

    // Display the packing of Pauli string Y_63 Y_64 (a term of the observable)
    // to illustrate the encoding, since its two qubits are stored in different
    // packed integers, in either encoding
    const char * encodingName = (encoding == CUPAULIPROP_PAULI_ENCODING_CRUMB_I_X_Y_Z)?
      "CUPAULIPROP_PAULI_ENCODING_CRUMB_I_X_Y_Z" : "CUPAULIPROP_PAULI_ENCODING_PLANE_I_X_Z_Y";
    std::cout << "Encoding: " << encodingName << std::endl;
    std::cout << "  Packed integers of one term of H, Y_63 Y_64:" << std::endl;
    printPackedPauliString(encoding, getPackedPauliString(
      encoding, {CUPAULIPROP_PAULI_Y, CUPAULIPROP_PAULI_Y}, {63, 64}));


    // Sphinx: #9
    // ========================================================================
    // Pauli expansion creation
    // ========================================================================

    // Overwrite the device buffers with the packed Pauli strings and coefficients
    HANDLE_CUDA_ERROR(cudaMemcpy(
      d_pauliBuffer, h_paulis.data(), pauliBufferSize, cudaMemcpyHostToDevice));
    HANDLE_CUDA_ERROR(cudaMemcpy(
      d_coefBuffer, h_coefs.data(), coefBufferSize, cudaMemcpyHostToDevice));

    // Create a Pauli expansion wherein all numTerms pre-initialized terms are
    // interpreted as per the given encoding. We truthfully indicate that the
    // terms are unique (by construction), permitting cuPauliProp to perform
    // optimizations, but are not sorted (with respect to the encoding-specific
    // CUPAULIPROP_SORT_ORDER_LITTLE_ENDIAN_ASCENDING order).
    cupaulipropPauliExpansion_t expansion;
    cupaulipropSortOrder_t sortOrder = CUPAULIPROP_SORT_ORDER_NONE;
    int32_t hasDuplicates = 0;
    cudaDataType_t dataType = CUDA_R_64F;

    HANDLE_CUPP_ERROR(cupaulipropCreatePauliExpansion(
      handle, NUM_QUBITS, encoding,
      d_pauliBuffer, pauliBufferSize,
      d_coefBuffer,  coefBufferSize,
      dataType, numTerms, sortOrder, hasDuplicates,
      &expansion));


    // Sphinx: #10
    // ========================================================================
    // Evaluation of the expectation value of the observable
    // ========================================================================

    // The expectation value in the all-zero state is Tr(expansion * |0><0|),
    // which we compute upon a view of the full expansion
    cupaulipropPauliExpansionView_t view;
    HANDLE_CUPP_ERROR(cupaulipropPauliExpansionCreateContiguousView(
      handle, expansion, 0, numTerms, &view));

    // Check that the existing workspace memory is sufficient to compute the trace
    int64_t reqWorkspaceMem;
    HANDLE_CUPP_ERROR(cupaulipropPauliExpansionViewPrepareTraceWithZeroState(
      handle, view, workspaceMem, workspace));
    HANDLE_CUPP_ERROR(cupaulipropWorkspaceGetMemorySize(
      handle, workspace,
      CUPAULIPROP_MEMSPACE_DEVICE, CUPAULIPROP_WORKSPACE_SCRATCH,
      &reqWorkspaceMem));
    if (reqWorkspaceMem > static_cast<int64_t>(workspaceMem)) {
      std::cout
        << "Insufficient workspace buffer size to compute the trace. Exiting..."
        << std::endl;
      std::abort();
    }

    // Beware that we must (re)attach the buffer to the workspace after Prepare
    HANDLE_CUPP_ERROR(cupaulipropWorkspaceSetMemory(
      handle, workspace,
      CUPAULIPROP_MEMSPACE_DEVICE, CUPAULIPROP_WORKSPACE_SCRATCH,
      d_workspaceBuffer, workspaceMem));

    double expecSignificand;
    double expecExponent;
    HANDLE_CUPP_ERROR(cupaulipropPauliExpansionViewComputeTraceWithZeroState(
      handle, view, &expecSignificand, &expecExponent, workspace, stream));

    // The CUDA stream must be synchronized before accessing the trace output
    HANDLE_CUDA_ERROR(cudaStreamSynchronize(stream));
    double expec = expecSignificand * std::pow(2.0, expecExponent);

    std::cout << std::endl << "  <0|H|0> from the manually packed H: " << expec << std::endl;
    if (std::abs(expec - analyticExpec) > 1E-9) {
      std::cout << "  Disagrees with the analytic <0|H|0>!" << std::endl;
      exitCode = EXIT_FAILURE;
    }


    // Sphinx: #11
    // ========================================================================
    // Comparison with cupaulipropPauliExpansionPopulateFromLists
    // ========================================================================

    // The above check cannot catch every packing mistake, so we finally compare
    // our packing with that of cupaulipropPauliExpansionPopulateFromLists,
    // which overwrites the expansion's buffers (d_pauliBuffer and d_coefBuffer)
    // with the same terms, in the same order, packed in its encoding.
    // It accepts the terms as flat lists, wherein term t contributes the next
    // numQubitsPerTerm[t] Pauli operators and qubits. Overwriting the expansion
    // invalidates its view, which we therefore destroy first.
    HANDLE_CUPP_ERROR(cupaulipropDestroyPauliExpansionView(view));

    std::vector<cupaulipropPauliKind_t> flatPaulis;
    std::vector<int32_t> flatQubits;
    std::vector<int32_t> numQubitsPerTerm;
    for (const auto & term : terms) {
      flatPaulis.insert(flatPaulis.end(), term.paulis.begin(), term.paulis.end());
      flatQubits.insert(flatQubits.end(), term.qubits.begin(), term.qubits.end());
      numQubitsPerTerm.push_back(static_cast<int32_t>(term.paulis.size()));
    }
    HANDLE_CUPP_ERROR(cupaulipropPauliExpansionPopulateFromLists(
      handle, flatPaulis.data(), flatQubits.data(), numQubitsPerTerm.data(),
      h_coefs.data(), numTerms, expansion, stream));

    std::vector<cupaulipropPackedIntegerType_t> h_populatedPaulis(h_paulis.size());
    HANDLE_CUDA_ERROR(cudaMemcpy(
      h_populatedPaulis.data(), d_pauliBuffer, pauliBufferSize, cudaMemcpyDeviceToHost));
    if (h_populatedPaulis == h_paulis) {
      std::cout << "  Packed integers of all " << numTerms
                << " terms agree with cupaulipropPauliExpansionPopulateFromLists" << std::endl;
    } else {
      std::cout << "  Packed integers disagree with cupaulipropPauliExpansionPopulateFromLists!" << std::endl;
      exitCode = EXIT_FAILURE;
    }
    std::cout << std::endl;


    // Sphinx: #12
    // ========================================================================
    // Clean up
    // ========================================================================

    // Destroy this encoding's expansion before the buffers are reused
    HANDLE_CUPP_ERROR(cupaulipropDestroyPauliExpansion(expansion));
  }

  HANDLE_CUPP_ERROR(cupaulipropDestroyWorkspaceDescriptor(workspace));
  HANDLE_CUDA_ERROR(cudaFree(d_workspaceBuffer));

  HANDLE_CUDA_ERROR(cudaFree(d_pauliBuffer));
  HANDLE_CUDA_ERROR(cudaFree(d_coefBuffer));

  HANDLE_CUPP_ERROR(cupaulipropDestroy(handle));

  return exitCode;
}
