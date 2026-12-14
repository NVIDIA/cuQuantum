/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#include "custabilizer.hpp"

void cuda_check(cudaError_t error, const char* what)
{
  if (error != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
}

template <class T>
T* upload(const std::vector<T>& host)
{
  T* device = nullptr;
  cuda_check(cudaMalloc(&device, host.size() * sizeof(T)), "cudaMalloc");
  cuda_check(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy");
  return device;
}

// A bit table row holds one bit per tableau: tableau r is bit r % 32 of word r / 32.
void print_rows(const std::vector<uint32_t>& table, size_t words_per_row,
                const std::vector<std::string>& names, const char* title)
{
  size_t width = 0;
  for (const auto& name : names) width = std::max(width, name.size());
  std::cout << title << " (first 32 tableaus):\n";
  for (size_t row = 0; row < names.size(); row++) {
    std::cout << "  " << std::left << std::setw(width) << names[row] << ": ";
    const uint32_t word = table[row * words_per_row];
    for (int t = 0; t < 32; t++) {
      std::cout << ((word >> t) & 1);
      if (t % 8 == 7 && t != 31) std::cout << ' ';
    }
    std::cout << '\n';
  }
}

int main()
{
  std::cout << "cuStabilizer Demo: Tableau Ensemble\n"
               "===================================\n\n";

  // Distance-3 repetition code: data qubits 0 2 4, ancillas 1 3. One syndrome round, then data
  // readout. M rows, in circuit order: 0 1 = ancillas (MR 1 3), 2 3 4 = data (M 0 2 4).
  const std::string round =
      "R 0 1 2 3 4\n"                       // every qubit to |0>
      "X_ERROR(0.1) 0 2 4\n"                // independent bit flip on each data qubit
      "CX 0 1 2 3\n"                        // ancilla 1 collects Z0, ancilla 3 collects Z2;
      "CX 2 1 4 3\n"                        // then Z2 and Z4: one instruction, disjoint targets
      "MR 1 3\n"                            // M rows 0 and 1; ancillas back to |0>
      "DETECTOR rec[-2]\n"                  // ancilla 1 outcome: 1 when exactly one neighbour flipped
      "DETECTOR rec[-1]\n";                 // ancilla 3 outcome
  const std::string readout =
      "M 0 2 4\n"                           // M rows 2, 3 and 4
      "DETECTOR rec[-5] rec[-3] rec[-2]\n"  // ancilla 1 against data 0 and 2
      "DETECTOR rec[-4] rec[-2] rec[-1]\n"  // ancilla 3 against data 2 and 4
      "OBSERVABLE_INCLUDE(0) rec[-3]\n";    // logical Z, read from data qubit 0
  const std::string text = round + readout;
  const size_t num_tableaus = 64;
  const uint64_t seed = 7;

  std::cout << "Circuit:\n" << text << "\n";

  try {
    custabilizer::Circuit circuit(text);
    const int64_t num_qubits = circuit.get_attribute(CUSTABILIZER_CIRCUIT_NUM_QUBITS);
    const int64_t num_rows = circuit.get_attribute(CUSTABILIZER_CIRCUIT_NUM_MEASUREMENT_BITS);
    std::cout << "Qubits: " << num_qubits << ", measurement rows: " << num_rows
              << ", tableaus: " << num_tableaus << "\n\n";

    // The whole circuit in one call. DETECTOR and OBSERVABLE_INCLUDE are annotations: the
    // ensemble records measurements only.
    custabilizer::TableauEnsemble ens(num_qubits, num_tableaus, num_rows);
    ens.apply_circuit(circuit, seed);
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    const std::vector<uint32_t> m = ens.get_m_table();
    const size_t words_per_row = ens.ensemble_stride_bytes / sizeof(uint32_t);
    print_rows(m, words_per_row, {"anc 1", "anc 3", "data 0", "data 2", "data 4"}, "M table");

    // Detector and observable parities are the GF(2) product C = A * M. A is CSR with one row
    // per detector (the observable is one more row); its column indices are the absolute M rows
    // the rec[-k] targets resolve to. They are written out here for the circuit above; a general
    // caller derives them from the parsed circuit while counting measurements.
    const std::vector<std::vector<uint64_t>> targets = {{0}, {1}, {0, 2, 3}, {1, 3, 4}, {2}};
    std::vector<uint64_t> offsets{0}, columns;
    for (const auto& row : targets) {
      columns.insert(columns.end(), row.begin(), row.end());
      offsets.push_back(columns.size());
    }
    uint64_t* columns_d = upload(columns);
    uint64_t* offsets_d = upload(offsets);
    uint32_t* parity_d = nullptr;
    cuda_check(cudaMalloc(&parity_d, targets.size() * ens.ensemble_stride_bytes), "cudaMalloc");
    // n is the native width of an M row in bits, 32 * ceil(num_tableaus / 32).
    CUSTABILIZER_CHECK(custabilizerGF2SparseDenseMatrixMultiply(
                           ens.handle, targets.size(), ens.ensemble_stride_bytes * 8, num_rows,
                           columns.size(), columns_d, offsets_d, ens.m_table_d, 0, parity_d, 0),
                       "custabilizerGF2SparseDenseMatrixMultiply failed");
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    std::vector<uint32_t> parity(targets.size() * words_per_row);
    cuda_check(cudaMemcpy(parity.data(), parity_d, parity.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost),
               "cudaMemcpy");
    std::cout << '\n';
    print_rows(parity, words_per_row,
               {"D0 = anc 1", "D1 = anc 3", "D2 = anc 1 ^ data 0 ^ data 2",
                "D3 = anc 3 ^ data 2 ^ data 4", "L0 = data 0 (observable flip)"},
               "Parities");
    // A detection event is a parity XOR the same product over a noiseless run of the circuit
    // (beta = 1 accumulates the second product into parity_d). Every parity of this circuit is
    // 0 without noise, so the rows above are the detection events: D0 and D1 are 1 when exactly
    // one of their two neighbours flipped, D2 and D3 stay 0 because nothing happens between the
    // round and the readout,
    // L0 is the observable flip (data qubit 0 read 1), what a decoder predicts from D0..D3.
    cudaFree(columns_d);
    cudaFree(offsets_d);
    cudaFree(parity_d);

    // The same circuit in two parts. The handle keeps no position: a call writes rows
    // 0..NUM_MEASUREMENT_BITS(part)-1 of the M table from first_row, so the caller passes the row
    // count of the parts before, and a distinct seed per part. The round keeps the whole run's
    // seed and holds every random draw; the readout draws none, so the table equals the
    // whole-circuit run bit for bit.
    custabilizer::Circuit part_round(round), part_readout(readout);
    custabilizer::TableauEnsemble split(num_qubits, num_tableaus, num_rows);
    split.apply_circuit(part_round, seed);
    split.apply_circuit(part_readout, seed + 1,
                            part_round.get_attribute(CUSTABILIZER_CIRCUIT_NUM_MEASUREMENT_BITS));
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    std::cout << "\nSplit run equals whole run: " << (split.get_m_table() == m ? "yes" : "no") << "\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}
