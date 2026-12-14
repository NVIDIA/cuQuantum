# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# This code was automatically generated across versions from 25.11.0 to 26.12.0. Do not modify it directly.


# <<<< PREAMBLE CONTENT >>>>

from libc.stdint cimport (
    int32_t,
    int64_t,
    uint64_t,
)


# <<<< END OF PREAMBLE CONTENT >>>>

from ._internal cimport custabilizer as _custabilizer


###############################################################################
# Wrapper functions
###############################################################################

cdef int custabilizerGetVersion() except?-42 nogil:
    return _custabilizer._custabilizerGetVersion()


cdef const char* custabilizerGetErrorString(custabilizerStatus_t status) except?NULL nogil:
    return _custabilizer._custabilizerGetErrorString(status)


cdef custabilizerStatus_t custabilizerCreate(custabilizerHandle_t* handle) except?_CUSTABILIZERSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _custabilizer._custabilizerCreate(handle)


cdef custabilizerStatus_t custabilizerDestroy(custabilizerHandle_t handle) except?_CUSTABILIZERSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _custabilizer._custabilizerDestroy(handle)


cdef custabilizerStatus_t custabilizerCircuitSizeFromString(const custabilizerHandle_t handle, const char* circuitString, int64_t* bufferSize) except?_CUSTABILIZERSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _custabilizer._custabilizerCircuitSizeFromString(handle, circuitString, bufferSize)


cdef custabilizerStatus_t custabilizerCreateCircuitFromString(const custabilizerHandle_t handle, const char* circuitString, void* bufferDevice, int64_t bufferSize, custabilizerCircuit_t* circuit) except?_CUSTABILIZERSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _custabilizer._custabilizerCreateCircuitFromString(handle, circuitString, bufferDevice, bufferSize, circuit)


cdef custabilizerStatus_t custabilizerDestroyCircuit(custabilizerCircuit_t circuit) except?_CUSTABILIZERSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _custabilizer._custabilizerDestroyCircuit(circuit)


cdef custabilizerStatus_t custabilizerCreateFrameSimulator(const custabilizerHandle_t handle, int64_t numQubits, int64_t numShots, int64_t numMeasurements, int64_t tableStrideMajor, custabilizerFrameSimulator_t* frameSimulator) except?_CUSTABILIZERSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _custabilizer._custabilizerCreateFrameSimulator(handle, numQubits, numShots, numMeasurements, tableStrideMajor, frameSimulator)


cdef custabilizerStatus_t custabilizerDestroyFrameSimulator(custabilizerFrameSimulator_t frameSimulator) except?_CUSTABILIZERSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _custabilizer._custabilizerDestroyFrameSimulator(frameSimulator)


cdef custabilizerStatus_t custabilizerFrameSimulatorApplyCircuit(const custabilizerHandle_t handle, custabilizerFrameSimulator_t frameSimulator, const custabilizerCircuit_t circuit, int randomizeFrameAfterMeasurement, uint64_t seed, custabilizerBitInt_t* xTableDevice, custabilizerBitInt_t* zTableDevice, custabilizerBitInt_t* mTableDevice, cudaStream_t stream) except?_CUSTABILIZERSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _custabilizer._custabilizerFrameSimulatorApplyCircuit(handle, frameSimulator, circuit, randomizeFrameAfterMeasurement, seed, xTableDevice, zTableDevice, mTableDevice, stream)


cdef custabilizerStatus_t custabilizerSampleProbArray(custabilizerHandle_t handle, int64_t numSamples, int64_t numProbs, const double* probs, uint64_t seed, custabilizerBitInt_t* samples, cudaStream_t stream) except?_CUSTABILIZERSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _custabilizer._custabilizerSampleProbArray(handle, numSamples, numProbs, probs, seed, samples, stream)


cdef custabilizerStatus_t custabilizerSampleProbArraySparsePrepare(custabilizerHandle_t handle, int64_t numSamples, int64_t numProbs, size_t* workspaceSize) except?_CUSTABILIZERSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _custabilizer._custabilizerSampleProbArraySparsePrepare(handle, numSamples, numProbs, workspaceSize)


cdef custabilizerStatus_t custabilizerSampleProbArraySparseCompute(custabilizerHandle_t handle, int64_t numSamples, int64_t numProbs, const double* probs, uint64_t seed, uint64_t* nnz, uint64_t* columnIndices, uint64_t* rowOffsets, void* workspace, size_t workspaceSize, cudaStream_t stream) except?_CUSTABILIZERSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _custabilizer._custabilizerSampleProbArraySparseCompute(handle, numSamples, numProbs, probs, seed, nnz, columnIndices, rowOffsets, workspace, workspaceSize, stream)


cdef custabilizerStatus_t custabilizerGF2SparseDenseMatrixMultiply(custabilizerHandle_t handle, uint64_t m, uint64_t n, uint64_t k, uint64_t nnz, const uint64_t* columnIndices, const uint64_t* rowOffsets, const custabilizerBitInt_t* B, int32_t beta, custabilizerBitInt_t* C, cudaStream_t stream) except?_CUSTABILIZERSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _custabilizer._custabilizerGF2SparseDenseMatrixMultiply(handle, m, n, k, nnz, columnIndices, rowOffsets, B, beta, C, stream)


cdef custabilizerStatus_t custabilizerGF2SparseSparseMatrixMultiply(custabilizerHandle_t handle, uint64_t m, uint64_t n, uint64_t k, const uint64_t* aColumnIndices, const uint64_t* aRowOffsets, uint64_t bNNZ, const uint64_t* bColumnIndices, const uint64_t* bRowOffsets, int32_t beta, custabilizerBitInt_t* C, cudaStream_t stream) except?_CUSTABILIZERSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _custabilizer._custabilizerGF2SparseSparseMatrixMultiply(handle, m, n, k, aColumnIndices, aRowOffsets, bNNZ, bColumnIndices, bRowOffsets, beta, C, stream)


cdef custabilizerStatus_t custabilizerCircuitGetAttribute(const custabilizerHandle_t handle, const custabilizerCircuit_t circuit, custabilizerCircuitAttributes_t attribute, void* buffer, size_t sizeInBytes) except?_CUSTABILIZERSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _custabilizer._custabilizerCircuitGetAttribute(handle, circuit, attribute, buffer, sizeInBytes)


cdef custabilizerStatus_t custabilizerCreateLeakageFrameSimulator(const custabilizerHandle_t handle, int64_t numQubits, int64_t numShots, int64_t numMeasurements, int64_t tableStrideMajor, custabilizerLeakageFrameSimulator_t* leakageFrameSimulator) except?_CUSTABILIZERSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _custabilizer._custabilizerCreateLeakageFrameSimulator(handle, numQubits, numShots, numMeasurements, tableStrideMajor, leakageFrameSimulator)


cdef custabilizerStatus_t custabilizerDestroyLeakageFrameSimulator(custabilizerLeakageFrameSimulator_t leakageFrameSimulator) except?_CUSTABILIZERSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _custabilizer._custabilizerDestroyLeakageFrameSimulator(leakageFrameSimulator)


cdef custabilizerStatus_t custabilizerLeakageFrameSimulatorApplyCircuit(const custabilizerHandle_t handle, custabilizerLeakageFrameSimulator_t leakageFrameSimulator, const custabilizerCircuit_t circuit, int randomizeFrameAfterMeasurement, uint64_t seed, custabilizerBitInt_t* xTableDevice, custabilizerBitInt_t* zTableDevice, custabilizerBitInt_t* lTableDevice, custabilizerBitInt_t* mTableDevice, cudaStream_t stream) except?_CUSTABILIZERSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _custabilizer._custabilizerLeakageFrameSimulatorApplyCircuit(handle, leakageFrameSimulator, circuit, randomizeFrameAfterMeasurement, seed, xTableDevice, zTableDevice, lTableDevice, mTableDevice, stream)


cdef custabilizerStatus_t custabilizerCreateTableauEnsemble(const custabilizerHandle_t handle, int64_t numQubits, int64_t numTableaus, int64_t tableauStrideBytes, int64_t signStrideBytes, custabilizerTableauEnsemble_t* tableauEnsemble) except?_CUSTABILIZERSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _custabilizer._custabilizerCreateTableauEnsemble(handle, numQubits, numTableaus, tableauStrideBytes, signStrideBytes, tableauEnsemble)


cdef custabilizerStatus_t custabilizerDestroyTableauEnsemble(custabilizerTableauEnsemble_t tableauEnsemble) except?_CUSTABILIZERSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _custabilizer._custabilizerDestroyTableauEnsemble(tableauEnsemble)


cdef custabilizerStatus_t custabilizerTableauEnsembleGetWorkspaceSize(const custabilizerHandle_t handle, const custabilizerTableauEnsemble_t tableauEnsemble, const custabilizerCircuit_t circuit, size_t* workspaceSizeBytes) except?_CUSTABILIZERSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _custabilizer._custabilizerTableauEnsembleGetWorkspaceSize(handle, tableauEnsemble, circuit, workspaceSizeBytes)


cdef custabilizerStatus_t custabilizerTableauEnsembleInitialize(const custabilizerHandle_t handle, custabilizerTableauEnsemble_t tableauEnsemble, const custabilizerBitInt_t* maskDevice, custabilizerBitInt_t* xTableDevice, custabilizerBitInt_t* zTableDevice, custabilizerBitInt_t* sTableDevice, custabilizerBitInt_t* lTableDevice, cudaStream_t stream) except?_CUSTABILIZERSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _custabilizer._custabilizerTableauEnsembleInitialize(handle, tableauEnsemble, maskDevice, xTableDevice, zTableDevice, sTableDevice, lTableDevice, stream)


cdef custabilizerStatus_t custabilizerTableauEnsembleApplyMeasurementFreeCircuit(const custabilizerHandle_t handle, custabilizerTableauEnsemble_t tableauEnsemble, const custabilizerCircuit_t circuit, uint64_t seed, custabilizerBitInt_t* maskDevice, custabilizerBitInt_t* xTableDevice, custabilizerBitInt_t* zTableDevice, custabilizerBitInt_t* sTableDevice, custabilizerBitInt_t* lTableDevice, void* workspaceDevice, size_t workspaceSizeBytes, cudaStream_t stream) except?_CUSTABILIZERSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _custabilizer._custabilizerTableauEnsembleApplyMeasurementFreeCircuit(handle, tableauEnsemble, circuit, seed, maskDevice, xTableDevice, zTableDevice, sTableDevice, lTableDevice, workspaceDevice, workspaceSizeBytes, stream)


cdef custabilizerStatus_t custabilizerTableauEnsembleApplyCircuit(const custabilizerHandle_t handle, custabilizerTableauEnsemble_t tableauEnsemble, const custabilizerCircuit_t circuit, uint64_t seed, custabilizerBitInt_t* maskDevice, custabilizerBitInt_t* xTableDevice, custabilizerBitInt_t* zTableDevice, custabilizerBitInt_t* sTableDevice, custabilizerBitInt_t* lTableDevice, custabilizerBitInt_t* mTableDevice, void* workspaceDevice, size_t workspaceSizeBytes, cudaStream_t stream) except?_CUSTABILIZERSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _custabilizer._custabilizerTableauEnsembleApplyCircuit(handle, tableauEnsemble, circuit, seed, maskDevice, xTableDevice, zTableDevice, sTableDevice, lTableDevice, mTableDevice, workspaceDevice, workspaceSizeBytes, stream)
