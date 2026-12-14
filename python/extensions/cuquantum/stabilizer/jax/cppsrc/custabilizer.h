/*
 * Copyright 2025-2026 NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
 *
 * NOTICE TO LICENSEE:
 *
 * This source code and/or documentation ("Licensed Deliverables") are
 * subject to NVIDIA intellectual property rights under U.S. and
 * international Copyright laws.
 *
 * These Licensed Deliverables contained herein is PROPRIETARY and
 * CONFIDENTIAL to NVIDIA and is being provided under the terms and
 * conditions of a form of NVIDIA software license agreement by and
 * between NVIDIA and Licensee ("License Agreement") or electronically
 * accepted by Licensee.  Notwithstanding any terms or conditions to
 * the contrary in the License Agreement, reproduction or disclosure
 * of the Licensed Deliverables to any third party without the express
 * written consent of NVIDIA is prohibited.
 *
 * NOTWITHSTANDING ANY TERMS OR CONDITIONS TO THE CONTRARY IN THE
 * LICENSE AGREEMENT, NVIDIA MAKES NO REPRESENTATION ABOUT THE
 * SUITABILITY OF THESE LICENSED DELIVERABLES FOR ANY PURPOSE.  IT IS
 * PROVIDED "AS IS" WITHOUT EXPRESS OR IMPLIED WARRANTY OF ANY KIND.
 * NVIDIA DISCLAIMS ALL WARRANTIES WITH REGARD TO THESE LICENSED
 * DELIVERABLES, INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY,
 * NONINFRINGEMENT, AND FITNESS FOR A PARTICULAR PURPOSE.
 * NOTWITHSTANDING ANY TERMS OR CONDITIONS TO THE CONTRARY IN THE
 * LICENSE AGREEMENT, IN NO EVENT SHALL NVIDIA BE LIABLE FOR ANY
 * SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL DAMAGES, OR ANY
 * DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
 * WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS
 * ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE
 * OF THESE LICENSED DELIVERABLES.
 *
 * U.S. Government End Users.  These Licensed Deliverables are a
 * "commercial item" as that term is defined at 48 C.F.R. 2.101 (OCT
 * 1995), consisting of "commercial computer software" and "commercial
 * computer software documentation" as such terms are used in 48
 * C.F.R. 12.212 (SEPT 1995) and is provided to the U.S. Government
 * only as a commercial end item.  Consistent with 48 C.F.R.12.212 and
 * 48 C.F.R. 227.7202-1 through 227.7202-4 (JUNE 1995), all
 * U.S. Government End Users acquire the Licensed Deliverables with
 * only those rights set forth herein.
 *
 * Any use of the Licensed Deliverables in individual and commercial
 * software must include, in the user documentation and internal
 * comments to the code, the above Disclaimer and U.S. Government End
 * Users Notice.
 * </blockquote>}
 */

/**
 * @file
 * @brief This file contains all public function declarations of the
 * cuStabilizer library.
 */

#pragma once

#include <cuda_runtime_api.h>

// LIBRARY VERSION

#define CUSTABILIZER_MAJOR 0 //!< cuStabilizer major version.
#define CUSTABILIZER_MINOR 6 //!< cuStabilizer minor version.
#define CUSTABILIZER_PATCH 0 //!< cuStabilizer patch version.
#define CUSTABILIZER_VERSION \
  (CUSTABILIZER_MAJOR * 10000 + CUSTABILIZER_MINOR * 100 + CUSTABILIZER_PATCH) //!< cuStabilizer version

#if defined(__cplusplus)
#include <cstdint>
#include <cstdio>

extern "C" {
#else
#include <stdint.h>
#include <stdio.h>

#endif // defined(__cplusplus)

// -- < Constants and Enums > --

/**
 * \brief Status codes returned by the cuStabilizer library.
 */
typedef enum {
  /** The operation has completed successfully. */
  CUSTABILIZER_STATUS_SUCCESS = 0,
  /** Unspecified failure. */
  CUSTABILIZER_STATUS_ERROR = 1,
  /** cuStabilizer is not initialized. */
  CUSTABILIZER_STATUS_NOT_INITIALIZED = 2,
  /** One or more arguments are invalid. */
  CUSTABILIZER_STATUS_INVALID_VALUE = 3,
  /** Operation or feature is not supported. */
  CUSTABILIZER_STATUS_NOT_SUPPORTED = 4,
  /** Device memory allocation failed. */
  CUSTABILIZER_STATUS_ALLOC_FAILED = 5,
  /** Internal error occurred. */
  CUSTABILIZER_STATUS_INTERNAL_ERROR = 6,
  /** Insufficient workspace provided. */
  CUSTABILIZER_STATUS_INSUFFICIENT_WORKSPACE = 7,
  /** CUDA error occurred. */
  CUSTABILIZER_STATUS_CUDA_ERROR = 8,
  /** Insufficient storage for sparse output; resize and retry. */
  CUSTABILIZER_STATUS_INSUFFICIENT_SPARSE_STORAGE = 9,
} custabilizerStatus_t;

// -- </ Constants and Enums > --


// -- < Types and Structures > --

/**
 * \ingroup Circuit
 * \brief Opaque data structure holding the Circuit.
 *
 */
typedef void* custabilizerCircuit_t;

/**
 * \ingroup FrameSimulator
 * \brief Opaque data structure holding the simulator state.
 *
 */
typedef void* custabilizerFrameSimulator_t;

/**
 * \ingroup LeakageFrameSimulator
 * \brief Opaque data structure holding the leakage-aware simulator state.
 *
 */
typedef void* custabilizerLeakageFrameSimulator_t;

/**
 * \ingroup TableauEnsemble
 * \brief Opaque data structure holding the tableau ensemble dimensions and stride.
 *
 */
typedef void* custabilizerTableauEnsemble_t;

/**
 * \brief Opaque data structure holding the library context.
 */
typedef void* custabilizerHandle_t;

/**
 * \brief Integer type for specifying bit-packed tables.
 */
typedef uint32_t custabilizerBitInt_t;

// -- </ Types and Structures > --


/**
 * \brief Returns the semantic version number of the cuStabilizer library.
 * \return Combined version number in format 10000 * major + 100 * minor +
 * patch.
 */
int custabilizerGetVersion();

/**
 * \brief Get the description string for a given cuStabilizer status code.
 *
 * \param[in] status The status code.
 * \return A null-terminated string describing the status code.
 */
const char* custabilizerGetErrorString(custabilizerStatus_t status);

/**
 * \brief Create and initialize the library context.
 *
 * \param[out] handle Library handle.
 * \return custabilizerStatus_t
 */
custabilizerStatus_t custabilizerCreate(custabilizerHandle_t* handle);

/**
 * \brief Destroy the library context.
 *
 * \param[in] handle Library handle.
 * \return custabilizerStatus_t
 */
custabilizerStatus_t custabilizerDestroy(custabilizerHandle_t handle);


// -- < Circuit methods > --

/**
 * \defgroup Circuit Circuit
 * \{
 */

/**
 * \brief Returns the size of the device buffer required for a circuit.
 *
 * \param[in] handle Library handle.
 * \param[in] circuitString String representation of the circuit.
 * \param[out] bufferSize Size of the buffer in bytes.
 * \return custabilizerStatus_t
 */
custabilizerStatus_t custabilizerCircuitSizeFromString(const custabilizerHandle_t handle,
                                                       const char* circuitString,
                                                       int64_t* bufferSize);

/**
 * \brief Create a new circuit from a string representation.
 *
 * The string format is compatible with
 * [Stim](https://github.com/quantumlib/Stim) circuit string.
 *
 * \param[in] handle Library handle.
 * \param[in] circuitString String representation of the circuit.
 * \param[in,out] bufferDevice Device buffer to store the circuit.
 * \param[in] bufferSize Size of the device buffer in bytes.
 * \param[out] circuit Pointer to the created circuit.
 * \return custabilizerStatus_t
 *
 * Example:
 *
 * \code
 * custabilizerHandle_t handle;
 * custabilizerCreate(&handle);
 *
 * char circuitString[] =
 *    "H 0\n"
 *    "X_ERROR(0.5) 1\n"
 *    "CNOT 0 1\n";
 * int64_t bufferSize;
 * custabilizerCircuit_t circuit;
 * custabilizerCircuitSizeFromString(handle, circuitString, &bufferSize);
 * void *buffer;
 * cudaMalloc(&buffer, bufferSize);
 * custabilizerCreateCircuitFromString(handle, circuitString, buffer,
 *                                     bufferSize, &circuit);
 * \endcode
 *
 * Use \ref custabilizerFrameSimulatorApplyCircuit to run the circuit.
 *
 */
custabilizerStatus_t custabilizerCreateCircuitFromString(const custabilizerHandle_t handle,
                                                         const char* circuitString,
                                                         void* bufferDevice,
                                                         int64_t bufferSize,
                                                         custabilizerCircuit_t* circuit);

/**
 * \brief Destroy a circuit.
 *
 * \param[in] circuit Circuit to destroy.
 * \return custabilizerStatus_t
 */
custabilizerStatus_t custabilizerDestroyCircuit(custabilizerCircuit_t circuit);

/** \} */

/**
 * \brief Read-only structural attributes of a \ref custabilizerCircuit_t.
 *
 * Each attribute is written into a caller-owned host buffer whose size must
 * match the attribute's value type. Current attributes use a host \c int64_t
 * (booleans as 0 or 1).
 */
typedef enum {
  /** Number of qubits = max qubit index + 1 (0 for an empty circuit). */
  CUSTABILIZER_CIRCUIT_NUM_QUBITS = 0,
  /** Number of M/MX/MY/MR* gates. */
  CUSTABILIZER_CIRCUIT_NUM_MEASUREMENT_GATES = 1,
  /** Number of DETECTOR instructions (one per instruction). */
  CUSTABILIZER_CIRCUIT_NUM_DETECTORS = 2,
  /** Number of REPEAT blocks across all nesting levels. */
  CUSTABILIZER_CIRCUIT_NUM_REPEAT_BLOCKS = 3,
  /** Total reset operations, per target. */
  CUSTABILIZER_CIRCUIT_NUM_RESETS = 4,
  /** Number of single-qubit Clifford gates (one per target). */
  CUSTABILIZER_CIRCUIT_NUM_1Q_GATES = 5,
  /** Number of two-qubit Clifford gates (one per control-target pair). */
  CUSTABILIZER_CIRCUIT_NUM_2Q_GATES = 6,
  /** 1 if the circuit has an error channel, a leakage or loss channel, or a herald with a
   *  nonzero flip probability, else 0. */
  CUSTABILIZER_CIRCUIT_HAS_NOISE = 7,
  /** Total leakage instructions across all blocks. */
  CUSTABILIZER_CIRCUIT_NUM_LEAKAGE_INSTRUCTIONS = 8,
  /** Number of herald leakage readouts (HERALD_LEAKAGE_EVENT targets). */
  CUSTABILIZER_CIRCUIT_NUM_LEAKAGE_READOUTS = 9,
  /** Measurement bits per shot = M/MX/MY/MR* targets + HERALD_LEAKAGE_EVENT targets
   *  + HERALD_LOSS_EVENT targets; pass this as `numMeasurements` when creating a
   *  simulator. */
  CUSTABILIZER_CIRCUIT_NUM_MEASUREMENT_BITS = 10,
  /** Total loss instructions (LOSS1, LOSS2, LOSS_PROPAGATE, LOSS_RESET,
   *  HERALD_LOSS_EVENT) across all blocks. */
  CUSTABILIZER_CIRCUIT_NUM_LOSS_INSTRUCTIONS = 11,
} custabilizerCircuitAttributes_t;

/**
 * \ingroup Circuit
 * \brief Read a single structural attribute of a \ref custabilizerCircuit_t.
 *
 * Writes the attribute value into \p buffer. Boolean attributes use 0 or 1.
 * \p sizeInBytes must be large enough for the attribute's value type.
 *
 * See \ref custabilizerCircuitAttributes_t.
 *
 * \param[in] handle Library handle.
 * \param[in] circuit Circuit returned by \ref custabilizerCreateCircuitFromString.
 * \param[in] attribute Value from \ref custabilizerCircuitAttributes_t.
 * \param[out] buffer Caller-owned host buffer receiving the attribute value.
 * \param[in] sizeInBytes Size of \p buffer in bytes; must be large enough for the
 *            attribute's value type.
 * \return custabilizerStatus_t. Returns \ref CUSTABILIZER_STATUS_INVALID_VALUE if
 *         \p circuit or \p buffer is NULL, \p attribute is unknown,
 *         \p sizeInBytes is too small, or \p buffer is misaligned.
 */
custabilizerStatus_t custabilizerCircuitGetAttribute(const custabilizerHandle_t handle,
                                                     const custabilizerCircuit_t circuit,
                                                     custabilizerCircuitAttributes_t attribute,
                                                     void* buffer,
                                                     size_t sizeInBytes);

// -- </ Circuit methods > --


// -- < Frame simulator methods > --

/**
 * \defgroup FrameSimulator FrameSimulator
 * \{
 */

/**
 * \brief Create a FrameSimulator
 *
 * \param[in] handle Library handle.
 * \param[in] numQubits Number of qubits in the Pauli frame.
 * \param[in] numShots Number of samples to simulate.
 * \param[in] numMeasurements Number of measurement bits per shot; also the
 *            row offset at which DETECTOR outputs are written into the
 *            measurement table. See \ref CUSTABILIZER_CIRCUIT_NUM_MEASUREMENT_BITS.
 * \param[in] tableStrideMajor Stride over the major axis for all input bit
 *            tables. Specified in bytes and must be a multiple of 4.
 * \param[out] frameSimulator Pointer to the created frame simulator.
 * \return custabilizerStatus_t
 *
 * \details
 * The stride is specified by the `tableStrideMajor` parameter, which is
 * usually `(numShots + 7)/8` padded to the next multiple of 4.
 *
 * The data is updated by calling \ref custabilizerFrameSimulatorApplyCircuit.
 *
 * \see custabilizerCreateLeakageFrameSimulator
 */
custabilizerStatus_t custabilizerCreateFrameSimulator(const custabilizerHandle_t handle,
                                                      int64_t numQubits,
                                                      int64_t numShots,
                                                      int64_t numMeasurements,
                                                      int64_t tableStrideMajor,
                                                      custabilizerFrameSimulator_t* frameSimulator);

/**
 * \brief Destroy the FrameSimulator
 *
 * \param[in] frameSimulator Frame simulator to destroy.
 * \return custabilizerStatus_t
 */
custabilizerStatus_t custabilizerDestroyFrameSimulator(custabilizerFrameSimulator_t frameSimulator);

/**
 * \brief Run Pauli frame simulation using the circuit
 *
 * Circuits containing leakage or loss instructions, or shot-masking
 * instructions with record targets, are rejected.
 *
 * \param[in] handle Library handle.
 * \param[in] frameSimulator An instance of FrameSimulator with parameters
 *            consistent with the bit tables
 * \param[in] circuit Circuit acting on at most `numQubits` qubits and
 *            producing at most `numMeasurements` measurement bits.
 *            See \ref CUSTABILIZER_CIRCUIT_NUM_MEASUREMENT_BITS.
 * \param[in] randomizeFrameAfterMeasurement Disabling the randomization is
 *            helpful in some cases to focus on the error frame propagation.
 * \param[in] seed Random seed.
 * \param[in,out] xTableDevice Device buffer of the X bit table in qubit-major order.
 *            Must be of size at least `numQubits` * `tableStrideMajor`
 * \param[in,out] zTableDevice Device buffer of the Z bit table in qubit-major order.
 *            Must be of size at least `numQubits` * `tableStrideMajor`
 * \param[in,out] mTableDevice Device buffer of the measurement bit table in
 *            measurement-major order: `numMeasurements` measurement rows
 *            followed by `numDetectors` DETECTOR rows
 *            (`numDetectors = \ref CUSTABILIZER_CIRCUIT_NUM_DETECTORS`).
 *            Must be of size at least
 *            `(numMeasurements + numDetectors) * tableStrideMajor`.
 * \param[in] stream CUDA stream the simulation is enqueued on; the tables are complete once it
 *            is synchronized.
 * \return custabilizerStatus_t
 *
 * \see custabilizerLeakageFrameSimulatorApplyCircuit
 * \see https://docs.nvidia.com/cuda/cuquantum/latest/custabilizer/overview.html#supported-circuit-instructions
 *
 * \details
 * Use \ref custabilizerCreateFrameSimulator to create a frame simulator with
 * appropriate parameters for this call.
 * The method accepts an initial state in the form of bit tables.
 * All bit tables assume LSB ordering. That is, the bit for the first shot is
 * stored at mask 0x1. If the buffers are smaller than required minimum size,
 * the behavior is undefined.
 *
 * The `xTableDevice` and `zTableDevice` specify the initial Pauli frame in a qubit-major format.
 * The operator on Pauli string `I` and qubit `J` is encoded by
 * bits `I` on row `J` in x_table and z_table.
 *
 * \code
 *  (x_table[J][I], z_table[J][I])   Pauli operator
 *               0, 0                     I
 *               0, 1                     Z
 *               1, 0                     X
 *               1, 1                     Y
 * \endcode
 *
 * Here is an illustrative example of bit tables with 4 paulis on 3 qubits:
 * `XYZ`, `IIZ`, `XII`, `IIY`.
 *
 * \code
 * int64_t numQubits = 3;
 * int64_t numShots = 32;
 * int64_t numMeasurements = 2;
 * int64_t numDetectors = 0;
 * int64_t stride = (numShots + 7) / 8;
 * int bit_table_bytes = numQubits * stride;
 * int m_table_bytes = (numMeasurements + numDetectors) * stride;
 * int bit_int_bytes = sizeof(custabilizerBitInt_t);
 * custabilizerBitInt_t x_table[bit_table_bytes / bit_int_bytes] = {
 *     //    IXIX 
 *     //    IIIY
 *     //    YIZZ 
 * // pauli  4321
 *     0x00000101, // Qubit 0
 *     0x00000001, // Qubit 1
 *     0x00001000  // Qubit 2
 * };
 * custabilizerBitInt_t z_table[bit_table_bytes / bit_int_bytes] = {
 * // pauli  4321
 *     0x00000000, // Qubit 0
 *     0x00000001, // Qubit 1
 *     0x00001011  // Qubit 2
 * };
 * custabilizerBitInt_t m_table[m_table_bytes / bit_int_bytes] = {
 *     0x00000000,
 *     0x00000000
 * };
 * custabilizerBitInt_t *xTableDevice, *zTableDevice, *mTableDevice;
 * cudaMalloc(&xTableDevice, bit_table_bytes);
 * cudaMalloc(&zTableDevice, bit_table_bytes);
 * cudaMalloc(&mTableDevice, m_table_bytes);
 * cudaMemcpy(xTableDevice, x_table, bit_table_bytes, cudaMemcpyHostToDevice);
 * cudaMemcpy(zTableDevice, z_table, bit_table_bytes, cudaMemcpyHostToDevice);
 * cudaMemcpy(mTableDevice, m_table, m_table_bytes, cudaMemcpyHostToDevice);
 *
 * custabilizerHandle_t handle;
 * custabilizerCreate(&handle);
 * custabilizerFrameSimulator_t frameSimulator;
 * custabilizerStatus_t status = custabilizerCreateFrameSimulator(handle,
 *                               numQubits, numShots, numMeasurements,
 *                               stride, &frameSimulator);
 *
 * int seed = 5;
 * cudaStream_t stream = 0;
 * int rnd_frame = 0;
 * // Assuming `circuit` is defined earlier
 * status = custabilizerFrameSimulatorApplyCircuit(
 *                               handle, frameSimulator, circuit, rnd_frame,
 *                               seed, xTableDevice, zTableDevice, mTableDevice, stream);
 *
 * custabilizerDestroyFrameSimulator(frameSimulator);
 * cudaFree(xTableDevice);
 * cudaFree(zTableDevice);
 * cudaFree(mTableDevice);
 * custabilizerDestroy(handle);
 *
 * \endcode
 */
custabilizerStatus_t custabilizerFrameSimulatorApplyCircuit(const custabilizerHandle_t handle,
                                                            custabilizerFrameSimulator_t frameSimulator,
                                                            const custabilizerCircuit_t circuit,
                                                            int randomizeFrameAfterMeasurement,
                                                            uint64_t seed,
                                                            custabilizerBitInt_t* xTableDevice,
                                                            custabilizerBitInt_t* zTableDevice,
                                                            custabilizerBitInt_t* mTableDevice,
                                                            cudaStream_t stream);

/** \} */
// -- </ Frame simulator methods > --


// -- < Leakage frame simulator methods > --

/**
 * \defgroup LeakageFrameSimulator LeakageFrameSimulator
 * \{
 */

/**
 * \brief Create a LeakageFrameSimulator
 *
 * \param[in] handle Library handle.
 * \param[in] numQubits Number of qubits in the Pauli and leakage tables.
 * \param[in] numShots Number of samples to simulate.
 * \param[in] numMeasurements Number of measurement bits per shot; also the
 *            row offset at which DETECTOR outputs are written into the
 *            measurement table. See \ref CUSTABILIZER_CIRCUIT_NUM_MEASUREMENT_BITS.
 * \param[in] tableStrideMajor Stride over the major axis for all input bit
 *            tables. Specified in bytes and must be a multiple of 4.
 * \param[out] leakageFrameSimulator Pointer to the created leakage frame simulator.
 * \return custabilizerStatus_t
 *
 * \details
 * The stride is specified by the `tableStrideMajor` parameter, which is
 * usually `(numShots + 7)/8` padded to the next multiple of 4.
 *
 * The data is updated by calling \ref custabilizerLeakageFrameSimulatorApplyCircuit.
 *
 * \see custabilizerCreateFrameSimulator
 */
custabilizerStatus_t custabilizerCreateLeakageFrameSimulator(
    const custabilizerHandle_t handle,
    int64_t numQubits,
    int64_t numShots,
    int64_t numMeasurements,
    int64_t tableStrideMajor,
    custabilizerLeakageFrameSimulator_t* leakageFrameSimulator);

/**
 * \brief Destroy the LeakageFrameSimulator
 *
 * \param[in] leakageFrameSimulator Leakage frame simulator to destroy.
 * \return custabilizerStatus_t
 */
custabilizerStatus_t custabilizerDestroyLeakageFrameSimulator(
    custabilizerLeakageFrameSimulator_t leakageFrameSimulator);

/**
 * \brief Run leakage-aware Pauli frame simulation using the circuit
 *
 * Circuits containing loss instructions or shot-masking instructions with
 * record targets are rejected.
 *
 * \param[in] handle Library handle.
 * \param[in] leakageFrameSimulator An instance of LeakageFrameSimulator with
 *            parameters consistent with the bit tables.
 * \param[in] circuit Circuit acting on at most `numQubits` qubits and
 *            producing at most `numMeasurements` measurement bits.
 *            See \ref CUSTABILIZER_CIRCUIT_NUM_MEASUREMENT_BITS.
 * \param[in] randomizeFrameAfterMeasurement Disabling the randomization is
 *            helpful in some cases to focus on the error frame propagation.
 * \param[in] seed Random seed.
 * \param[in,out] xTableDevice Device buffer of the X bit table in qubit-major order.
 *            Must be of size at least `numQubits` * `tableStrideMajor`.
 * \param[in,out] zTableDevice Device buffer of the Z bit table in qubit-major order.
 *            Must be of size at least `numQubits` * `tableStrideMajor`.
 * \param[in,out] lTableDevice Device buffer of the leakage bit table in
 *            qubit-major order. Must be of size at least
 *            `numQubits` * `tableStrideMajor`. Bit `(q, shot)` is 1 when qubit
 *            `q` is in the leaked subspace for shot `shot`.
 * \param[in,out] mTableDevice Device buffer of the measurement bit table in
 *            measurement-major order: `numMeasurements` measurement rows
 *            followed by `numDetectors` DETECTOR rows
 *            (`numDetectors = \ref CUSTABILIZER_CIRCUIT_NUM_DETECTORS`).
 *            Must be of size at least
 *            `(numMeasurements + numDetectors) * tableStrideMajor`.
 * \param[in] stream CUDA stream the simulation is enqueued on; the tables are complete once it
 *            is synchronized.
 * \return custabilizerStatus_t
 *
 * \see custabilizerFrameSimulatorApplyCircuit
 * \see https://docs.nvidia.com/cuda/cuquantum/latest/custabilizer/overview.html#supported-circuit-instructions
 *
 * \details
 * Use \ref custabilizerCreateLeakageFrameSimulator to create a leakage frame
 * simulator with appropriate parameters for this call.
 * The method accepts an initial state in the form of bit tables.
 * All bit tables assume LSB ordering. That is, the bit for the first shot is
 * stored at mask 0x1. If the buffers are smaller than required minimum size,
 * the behavior is undefined.
 *
 * The `xTableDevice` and `zTableDevice` specify the initial Pauli frame in a
 * qubit-major format. The operator on Pauli string `I` and qubit `J` is encoded
 * by bits `I` on row `J` in x_table and z_table.
 *
 * \code
 * int64_t numQubits = 3;
 * int64_t numShots = 32;
 * int64_t numMeasurements = 2;
 * int64_t numDetectors = 0;
 * int64_t stride = (numShots + 7) / 8;
 * int bit_table_bytes = numQubits * stride;
 * int m_table_bytes = (numMeasurements + numDetectors) * stride;
 * custabilizerBitInt_t *xTableDevice, *zTableDevice, *lTableDevice, *mTableDevice;
 * cudaMalloc(&xTableDevice, bit_table_bytes);
 * cudaMalloc(&zTableDevice, bit_table_bytes);
 * cudaMalloc(&lTableDevice, bit_table_bytes);
 * cudaMalloc(&mTableDevice, m_table_bytes);
 *
 * custabilizerHandle_t handle;
 * custabilizerCreate(&handle);
 * custabilizerLeakageFrameSimulator_t leakageFrameSimulator;
 * custabilizerStatus_t status = custabilizerCreateLeakageFrameSimulator(
 *     handle, numQubits, numShots, numMeasurements, stride, &leakageFrameSimulator);
 *
 * int seed = 5;
 * cudaStream_t stream = 0;
 * int rnd_frame = 0;
 * // Assuming `circuit` is defined earlier
 * status = custabilizerLeakageFrameSimulatorApplyCircuit(
 *     handle, leakageFrameSimulator, circuit, rnd_frame, seed, xTableDevice,
 *     zTableDevice, lTableDevice, mTableDevice, stream);
 *
 * custabilizerDestroyLeakageFrameSimulator(leakageFrameSimulator);
 * cudaFree(xTableDevice);
 * cudaFree(zTableDevice);
 * cudaFree(lTableDevice);
 * cudaFree(mTableDevice);
 * custabilizerDestroy(handle);
 * \endcode
 */
custabilizerStatus_t custabilizerLeakageFrameSimulatorApplyCircuit(
    const custabilizerHandle_t handle,
    custabilizerLeakageFrameSimulator_t leakageFrameSimulator,
    const custabilizerCircuit_t circuit,
    int randomizeFrameAfterMeasurement,
    uint64_t seed,
    custabilizerBitInt_t* xTableDevice,
    custabilizerBitInt_t* zTableDevice,
    custabilizerBitInt_t* lTableDevice,
    custabilizerBitInt_t* mTableDevice,
    cudaStream_t stream);

/** \} */
// -- </ Leakage frame simulator methods > --


// -- < Tableau ensemble methods > --

/**
 * \defgroup TableauEnsemble TableauEnsemble
 * \{
 */

/**
 * \brief Create a TableauEnsemble
 *
 * \param[in] handle Library handle.
 * \param[in] numQubits Number of qubits per tableau.
 * \param[in] numTableaus Number of independent tableaus in the ensemble.
 * \param[in] tableauStrideBytes Bytes between consecutive tableaus in the X
 *            and Z buffers: a multiple of 4, at least the per-tableau X (or
 *            Z) table size.
 * \param[in] signStrideBytes Bytes between consecutive tableaus' sign vectors:
 *            a multiple of 4, at least the per-tableau sign vector size.
 * \param[out] tableauEnsemble Pointer to the created tableau ensemble.
 * \return custabilizerStatus_t
 *
 * \details
 * A tableau is the inverse tableau of a Clifford U that maps |0...0> to the
 * current state: row i is U^dagger X_i U and row numQubits + i is
 * U^dagger Z_i U (0 <= i < numQubits), each with numQubits X bits, numQubits
 * Z bits and a sign bit. Storage is row-major: a row's bits are contiguous in
 * words of \ref custabilizerBitInt_t. Per-tableau sizes in bytes:
 *
 * \code
 *   X and Z tables, each                   2*numQubits * ceil(numQubits/32) * 4
 *   signs                                  ceil(2*numQubits/32) * 4
 * \endcode
 *
 * A stride above the minimum pads between tableaus. Required buffer sizes in
 * bytes, for every call on the ensemble:
 *
 * \code
 *   xTableDevice, zTableDevice, each   (numTableaus-1)*tableauStrideBytes + 2*numQubits*ceil(numQubits/32)*4
 *   sTableDevice                       (numTableaus-1)*signStrideBytes + ceil(2*numQubits/32)*4
 *   maskDevice                         ceil(numTableaus/32)*4
 *   lTableDevice                       numQubits*ceil(numTableaus/32)*4 per plane
 *   mTableDevice                       NUM_MEASUREMENT_BITS*ceil(numTableaus/32)*4
 *   workspaceDevice                    custabilizerTableauEnsembleGetWorkspaceSize
 * \endcode
 *
 * The handle stores dimensions and strides only; all buffers are passed on
 * every call, and no state crosses calls.
 */
custabilizerStatus_t custabilizerCreateTableauEnsemble(const custabilizerHandle_t handle,
                                                       int64_t numQubits,
                                                       int64_t numTableaus,
                                                       int64_t tableauStrideBytes,
                                                       int64_t signStrideBytes,
                                                       custabilizerTableauEnsemble_t* tableauEnsemble);

/**
 * \brief Destroy the TableauEnsemble
 *
 * \param[in] tableauEnsemble Tableau ensemble to destroy.
 * \return custabilizerStatus_t
 */
custabilizerStatus_t custabilizerDestroyTableauEnsemble(custabilizerTableauEnsemble_t tableauEnsemble);

/**
 * \brief Query the workspace size needed to apply a circuit
 *
 * \param[in] handle Library handle.
 * \param[in] tableauEnsemble Tableau ensemble.
 * \param[in] circuit Circuit to be applied with
 *            \ref custabilizerTableauEnsembleApplyMeasurementFreeCircuit or
 *            \ref custabilizerTableauEnsembleApplyCircuit.
 * \param[out] workspaceSizeBytes Required workspace size in bytes.
 * \return custabilizerStatus_t
 *
 * \details
 * The size depends on the circuit and the device the ensemble runs on;
 * query on that device. A larger workspace is valid. Nothing in the
 * workspace persists across calls.
 */
custabilizerStatus_t custabilizerTableauEnsembleGetWorkspaceSize(
    const custabilizerHandle_t handle,
    const custabilizerTableauEnsemble_t tableauEnsemble,
    const custabilizerCircuit_t circuit,
    size_t* workspaceSizeBytes);

/**
 * \brief Write the identity tableau into every unmasked tableau and clear its leakage flags
 *
 * \param[in] handle Library handle.
 * \param[in] tableauEnsemble Tableau ensemble.
 * \param[in] maskDevice Device buffer of ceil(numTableaus/32) words; bit r
 *            selects tableau r. NULL selects all tableaus.
 * \param[out] xTableDevice Device buffer of the X tables, one per tableau.
 * \param[out] zTableDevice Device buffer of the Z tables, one per tableau.
 * \param[out] sTableDevice Device buffer of the sign vectors.
 * \param[in,out] lTableDevice Device buffer of the leakage table in qubit-major
 *            order with numTableaus along the minor axis, two row planes of
 *            numQubits rows of ceil(numTableaus/32) words (leaked, then lost)
 *            as in \ref custabilizerTableauEnsembleApplyMeasurementFreeCircuit.
 *            The selected tableaus' bits are cleared in every row of both
 *            planes; the other bits are kept.
 *            NULL leaves no table to clear.
 * \param[in] stream CUDA stream.
 * \return custabilizerStatus_t
 *
 * \details
 * Row i becomes X_i and row i + numQubits becomes Z_i with all signs zero,
 * which represents the state |0...0>.
 */
custabilizerStatus_t custabilizerTableauEnsembleInitialize(const custabilizerHandle_t handle,
                                                           custabilizerTableauEnsemble_t tableauEnsemble,
                                                           const custabilizerBitInt_t* maskDevice,
                                                           custabilizerBitInt_t* xTableDevice,
                                                           custabilizerBitInt_t* zTableDevice,
                                                           custabilizerBitInt_t* sTableDevice,
                                                           custabilizerBitInt_t* lTableDevice,
                                                           cudaStream_t stream);

/**
 * \brief Apply a measurement-free circuit to the tableau ensemble
 *
 * Instructions that collapse the state or use the measurement table are
 * rejected: measurement and reset instructions, `LOSS_RESET`, herald
 * instructions, and shot-masking instructions with record targets.
 *
 * \param[in] handle Library handle.
 * \param[in] tableauEnsemble Tableau ensemble.
 * \param[in] circuit Circuit acting on at most `numQubits` qubits.
 * \param[in] seed Random seed for error channels, leakage and loss draws.
 * \param[in,out] maskDevice Device buffer of ceil(numTableaus/32) words; bit r
 *            enables tableau r. Updated by shot-masking instructions.
 * \param[in,out] xTableDevice Device buffer of the X tables, one per tableau.
 * \param[in,out] zTableDevice Device buffer of the Z tables, one per tableau.
 * \param[in,out] sTableDevice Device buffer of the sign vectors.
 * \param[in,out] lTableDevice Leakage table in qubit-major order with
 *            numTableaus along the minor axis: two row planes of numQubits
 *            rows of ceil(numTableaus/32) words, leaked then lost. Bit (q, r)
 *            of a plane is 1 when qubit q of tableau r is leaked (lost).
 *            NULL when no leakage or loss table is required.
 * \param[in] workspaceDevice Device workspace of at least the size returned by
 *            \ref custabilizerTableauEnsembleGetWorkspaceSize.
 * \param[in] workspaceSizeBytes Size of \p workspaceDevice in bytes.
 * \param[in] stream CUDA stream.
 * \return custabilizerStatus_t
 *
 * \see https://docs.nvidia.com/cuda/cuquantum/latest/custabilizer/overview.html#supported-circuit-instructions
 *
 * \details
 * Operations skip a masked tableau; shot-masking instructions can change the mask.
 * Applying a circuit in parts yields the same distribution as applying it
 * whole. The same part with the same seed yields the same bits. Reusing a
 * seed between parts correlates their draws.
 *
 * A workspace serves one apply at a time; calls whose GPU work may overlap use
 * separate workspaces. An ensemble likewise serves one apply at a time.
 */
custabilizerStatus_t custabilizerTableauEnsembleApplyMeasurementFreeCircuit(
    const custabilizerHandle_t handle,
    custabilizerTableauEnsemble_t tableauEnsemble,
    const custabilizerCircuit_t circuit,
    uint64_t seed,
    custabilizerBitInt_t* maskDevice,
    custabilizerBitInt_t* xTableDevice,
    custabilizerBitInt_t* zTableDevice,
    custabilizerBitInt_t* sTableDevice,
    custabilizerBitInt_t* lTableDevice,
    void* workspaceDevice,
    size_t workspaceSizeBytes,
    cudaStream_t stream);

/**
 * \brief Apply a supported circuit to the tableau ensemble and record measurement outcomes
 *
 * \param[in] handle Library handle.
 * \param[in] tableauEnsemble Tableau ensemble.
 * \param[in] circuit Any circuit accepted by
 *            \ref custabilizerTableauEnsembleApplyMeasurementFreeCircuit, which may
 *            additionally include measurement and reset instructions, `LOSS_RESET`,
 *            herald instructions, and shot-masking instructions with record targets.
 * \param[in] seed Random seed for error channels and measurement outcomes.
 * \param[in,out] maskDevice Device buffer of ceil(numTableaus/32) words; bit r
 *            enables tableau r. Updated by shot-masking instructions.
 * \param[in,out] xTableDevice Device buffer of the X tables, one per tableau.
 * \param[in,out] zTableDevice Device buffer of the Z tables, one per tableau.
 * \param[in,out] sTableDevice Device buffer of the sign vectors.
 * \param[in,out] lTableDevice Leakage table as in
 *            \ref custabilizerTableauEnsembleApplyMeasurementFreeCircuit, or NULL.
 * \param[out] mTableDevice Device buffer of the measurement table in
 *            measurement-major order with numTableaus along the minor axis,
 *            packed as in \ref custabilizerFrameSimulatorApplyCircuit. The call
 *            writes rows 0 .. \ref CUSTABILIZER_CIRCUIT_NUM_MEASUREMENT_BITS - 1
 *            of the circuit and no other row.
 * \param[in] workspaceDevice Device workspace of at least the size returned by
 *            \ref custabilizerTableauEnsembleGetWorkspaceSize.
 * \param[in] workspaceSizeBytes Size of \p workspaceDevice in bytes.
 * \param[in] stream CUDA stream.
 * \return custabilizerStatus_t
 *
 * \see https://docs.nvidia.com/cuda/cuquantum/latest/custabilizer/overview.html#supported-circuit-instructions
 *
 * \details
 * Measurement outcomes are written to \p mTableDevice.
 * Operations skip a masked tableau and its measurement bits; shot-masking instructions can
 * change the mask.
 * Detector and observable annotations produce no output.
 *
 * Applying a circuit in parts yields the same distribution as applying it
 * whole if each part includes the measurement records it reads. The same
 * part with the same seed yields the same bits. Reusing a seed between
 * parts correlates their draws. Advance \p mTableDevice by the number of
 * rows written before applying the next part.
 *
 * A workspace serves one apply at a time; calls whose GPU work may overlap use
 * separate workspaces. An ensemble likewise serves one apply at a time.
 */
custabilizerStatus_t custabilizerTableauEnsembleApplyCircuit(
    const custabilizerHandle_t handle,
    custabilizerTableauEnsemble_t tableauEnsemble,
    const custabilizerCircuit_t circuit,
    uint64_t seed,
    custabilizerBitInt_t* maskDevice,
    custabilizerBitInt_t* xTableDevice,
    custabilizerBitInt_t* zTableDevice,
    custabilizerBitInt_t* sTableDevice,
    custabilizerBitInt_t* lTableDevice,
    custabilizerBitInt_t* mTableDevice,
    void* workspaceDevice,
    size_t workspaceSizeBytes,
    cudaStream_t stream);

/** \} */
// -- </ Tableau ensemble methods > --

// -- < RNG methods > --

/**
 * \defgroup Rng Rng
 * \{
 */

/**
 * \brief Sample Bernoulli random bits from a probability array.
 *
 * Generates a dense bit-packed matrix of shape (numProbs, numSamples) where
 * row \p i contains independent Bernoulli(\p probs[i]) samples.
 *
 * The output is bit-packed using \ref custabilizerBitInt_t. Row \p i occupies
 * words \p [i * numSamples/32, (i+1) * numSamples/32). Within each word,
 * bit \p b corresponds to sample (word_index * 32 + b).
 *
 * \param[in] handle Library handle.
 * \param[in] numSamples Number of samples (minor dimension). Must be a multiple of 32.
 * \param[in] numProbs Number of probabilities (major dimension).
 * \param[in] probs Probability array of length \p numProbs (device-accessible pointer).
 *            Values should be in [0, 1]; out-of-range values are clamped, NaN is treated as 0.
 * \param[in] seed Random seed.
 * \param[out] samples Output buffer for bit-packed samples (device-accessible pointer). Must have at least
 *             (numProbs * numSamples / 32) words.
 * \param[in] stream CUDA stream.
 * \return custabilizerStatus_t
 */
custabilizerStatus_t custabilizerSampleProbArray(custabilizerHandle_t handle,
                                                 int64_t numSamples,
                                                 int64_t numProbs,
                                                 const double* probs,
                                                 uint64_t seed,
                                                 custabilizerBitInt_t* samples,
                                                 cudaStream_t stream);

/**
 * \brief Query the device workspace size required for sparse Bernoulli sampling.
 *
 * The returned size depends on \p numProbs and \p numSamples. A single
 * workspace allocation can be reused across calls with different seeds,
 * probability values, or output buffers, as long as numProbs and numSamples
 * do not exceed those used in the Prepare call.
 *
 * \param[in] handle Library handle.
 * \param[in] numSamples Number of samples.
 * \param[in] numProbs Number of probabilities.
 * \param[out] workspaceSize Required device workspace size in bytes.
 * \return custabilizerStatus_t
 */
custabilizerStatus_t custabilizerSampleProbArraySparsePrepare(custabilizerHandle_t handle,
                                                              int64_t numSamples,
                                                              int64_t numProbs,
                                                              size_t* workspaceSize);

/**
 * \brief Sample Bernoulli random bits from a probability array and return a CSR matrix.
 *
 * Generates a CSR matrix of shape (numSamples, numProbs), where each row \p s
 * contains column indices \p e such that an independent Bernoulli(\p probs[e]) trial succeeded.
 *
 * The CSR data is returned via \p rowOffsets (length \p numSamples+1) and \p columnIndices
 * (length \p *nnz on input).
 *
 * Capacity handling:
 * - On input, \p *nnz is the capacity of \p columnIndices (number of entries).
 * - On successful return, \p *nnz is the number of non-zeros written.
 * - If capacity is insufficient, returns \ref CUSTABILIZER_STATUS_INSUFFICIENT_SPARSE_STORAGE and sets
 *   \p *nnz to the required number of non-zeros.
 *
 * Column indices within each row are NOT sorted; they follow probability-sort
 * order from the tiled sampling kernel.
 *
 * \param[in] handle Library handle.
 * \param[in] numSamples Number of samples (rows / shots).
 * \param[in] numProbs Number of probabilities (columns).
 * \param[in] probs Probability array of length \p numProbs (device-accessible pointer).
 *            Values should be in [0, 1]; out-of-range values are clamped, NaN is treated as 0.
 * \param[in] seed Random seed.
 * \param[in,out] nnz On input, capacity of \p columnIndices. On output, number of non-zeros used (or required).
 * \param[out] columnIndices Output CSR column indices (device-accessible pointer), length at least \p *nnz on input.
 * \param[out] rowOffsets Output CSR row offsets (device-accessible pointer), length \p numSamples+1.
 * \param[in] workspace Device-accessible workspace of at least the size returned by Prepare.
 * \param[in] workspaceSize Size of workspace in bytes.
 * \param[in] stream CUDA stream.
 * \return custabilizerStatus_t
 */
custabilizerStatus_t custabilizerSampleProbArraySparseCompute(custabilizerHandle_t handle,
                                                              int64_t numSamples,
                                                              int64_t numProbs,
                                                              const double* probs,
                                                              uint64_t seed,
                                                              uint64_t* nnz,
                                                              uint64_t* columnIndices,
                                                              uint64_t* rowOffsets,
                                                              void* workspace,
                                                              size_t workspaceSize,
                                                              cudaStream_t stream);

/** \} */

// -- </ RNG methods > --


// -- < Linear algebra methods > --

/**
 * \defgroup Linalg Linalg
 * \{
 */

/**
 * \brief Compute GF(2) sparse-dense matrix multiplication \p C = A @ B.
 *
 * \p A is sparse (CSR), \p B is bit-packed dense.
 *
 * Shapes:
 * - \p A is CSR with shape (m, k)
 * - \p B is bit-packed dense with shape (k, n)
 * - \p C is bit-packed dense with shape (m, n)
 *
 * Packing requirement:
 * - \p n must be a multiple of 32 so that rows are word-aligned in the bit-packed storage.
 *
 * The multiplication is over GF(2): \( C = A \otimes B + \beta C \)
 *   - beta == 0: \( C  = A \otimes B \)  (assign, C is not read)
 *   - beta == 1: \( C ^= A \otimes B \)  (XOR-accumulate)
 *
 * \param[in] handle Library handle.
 * \param[in] m Number of rows of \p A and \p C.
 * \param[in] n Number of columns of \p B and \p C (must be a multiple of 32).
 * \param[in] k Number of columns of \p A and rows of \p B.
 * \param[in] nnz Number of non-zeros in \p A and length of \p columnIndices.
 * \param[in] columnIndices CSR column indices of \p A (device-accessible pointer), length \p nnz.
 * \param[in] rowOffsets CSR row offsets of \p A (device-accessible pointer), length \p m+1.
 * \param[in] B Bit-packed dense input matrix \p B (device-accessible pointer).
 * \param[in] beta 0 for assign (C not read), 1 for XOR-accumulate.
 * \param[in,out] C Bit-packed dense output matrix \p C (device-accessible pointer).
 * \param[in] stream CUDA stream.
 * \return custabilizerStatus_t
 */
custabilizerStatus_t custabilizerGF2SparseDenseMatrixMultiply(custabilizerHandle_t handle,
                                                              uint64_t m,
                                                              uint64_t n,
                                                              uint64_t k,
                                                              uint64_t nnz,
                                                              const uint64_t* columnIndices,
                                                              const uint64_t* rowOffsets,
                                                              const custabilizerBitInt_t* B,
                                                              int32_t beta,
                                                              custabilizerBitInt_t* C,
                                                              cudaStream_t stream);

/**
 * \brief Compute GF(2) sparse-sparse matrix multiplication \p C = A @ B.
 *
 * Both \p A and \p B are in CSR format with element-level sparsity.
 * \p B stores individual column indices (bit positions), not bit-packed words.
 *
 * Shapes:
 * - \p A is CSR with shape (m, k)
 * - \p B is CSR with shape (k, n), column indices are bit positions in [0, n)
 * - \p C is bit-packed dense with shape (m, n)
 *
 * Packing requirement:
 * - \p n must be a multiple of 32 so that rows are word-aligned in the bit-packed storage.
 *
 *   - beta == 0: \( C  = A \otimes B \)  (assign, C is not read)
 *   - beta == 1: \( C ^= A \otimes B \)  (XOR-accumulate)
 *
 * \param[in] handle Library handle.
 * \param[in] m Number of rows of \p A and \p C.
 * \param[in] n Number of columns of \p B and \p C (must be a multiple of 32).
 * \param[in] k Number of columns of \p A and rows of \p B.
 * \param[in] aColumnIndices CSR column indices of \p A (device-accessible pointer).
 * \param[in] aRowOffsets CSR row offsets of \p A (device-accessible pointer), length \p m+1.
 * \param[in] bNNZ Number of non-zeros in \p B.
 * \param[in] bColumnIndices CSR column indices of \p B (device-accessible pointer), length \p bNNZ.
 *            Column indices within each row must be sorted in ascending order.
 * \param[in] bRowOffsets CSR row offsets of \p B (device-accessible pointer), length \p k+1.
 * \param[in] beta 0 for assign (C not read), 1 for XOR-accumulate.
 * \param[in,out] C Bit-packed dense output matrix \p C (device-accessible pointer).
 * \param[in] stream CUDA stream.
 * \return custabilizerStatus_t
 */
custabilizerStatus_t custabilizerGF2SparseSparseMatrixMultiply(custabilizerHandle_t handle,
                                                               uint64_t m,
                                                               uint64_t n,
                                                               uint64_t k,
                                                               const uint64_t* aColumnIndices,
                                                               const uint64_t* aRowOffsets,
                                                               uint64_t bNNZ,
                                                               const uint64_t* bColumnIndices,
                                                               const uint64_t* bRowOffsets,
                                                               int32_t beta,
                                                               custabilizerBitInt_t* C,
                                                               cudaStream_t stream);

/** \} */

// -- </ Linear algebra methods > --


#if defined(__cplusplus)
} // extern "C"
#endif // defined(__cplusplus)
