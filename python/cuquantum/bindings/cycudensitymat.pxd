# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES
#
# SPDX-License-Identifier: BSD-3-Clause
#
# This code was automatically generated across versions from 26.06.0 to 26.12.0. Do not modify it directly.


# <<<< PREAMBLE CONTENT >>>>

from libc.stdint cimport (
    int32_t,
    int64_t,
)


# <<<< END OF PREAMBLE CONTENT >>>>

from libc.stdio cimport FILE


###############################################################################
# Types (structs, enums, ...)
###############################################################################

# enums
ctypedef enum cudensitymatStatus_t "cudensitymatStatus_t":
    CUDENSITYMAT_STATUS_SUCCESS "CUDENSITYMAT_STATUS_SUCCESS" = 0
    CUDENSITYMAT_STATUS_NOT_INITIALIZED "CUDENSITYMAT_STATUS_NOT_INITIALIZED" = 1
    CUDENSITYMAT_STATUS_ALLOC_FAILED "CUDENSITYMAT_STATUS_ALLOC_FAILED" = 3
    CUDENSITYMAT_STATUS_INVALID_VALUE "CUDENSITYMAT_STATUS_INVALID_VALUE" = 7
    CUDENSITYMAT_STATUS_ARCH_MISMATCH "CUDENSITYMAT_STATUS_ARCH_MISMATCH" = 8
    CUDENSITYMAT_STATUS_EXECUTION_FAILED "CUDENSITYMAT_STATUS_EXECUTION_FAILED" = 13
    CUDENSITYMAT_STATUS_INTERNAL_ERROR "CUDENSITYMAT_STATUS_INTERNAL_ERROR" = 14
    CUDENSITYMAT_STATUS_NOT_SUPPORTED "CUDENSITYMAT_STATUS_NOT_SUPPORTED" = 15
    CUDENSITYMAT_STATUS_CALLBACK_ERROR "CUDENSITYMAT_STATUS_CALLBACK_ERROR" = 16
    CUDENSITYMAT_STATUS_CUBLAS_ERROR "CUDENSITYMAT_STATUS_CUBLAS_ERROR" = 17
    CUDENSITYMAT_STATUS_CUDA_ERROR "CUDENSITYMAT_STATUS_CUDA_ERROR" = 18
    CUDENSITYMAT_STATUS_INSUFFICIENT_WORKSPACE "CUDENSITYMAT_STATUS_INSUFFICIENT_WORKSPACE" = 19
    CUDENSITYMAT_STATUS_INSUFFICIENT_DRIVER "CUDENSITYMAT_STATUS_INSUFFICIENT_DRIVER" = 20
    CUDENSITYMAT_STATUS_IO_ERROR "CUDENSITYMAT_STATUS_IO_ERROR" = 21
    CUDENSITYMAT_STATUS_CUTENSOR_VERSION_MISMATCH "CUDENSITYMAT_STATUS_CUTENSOR_VERSION_MISMATCH" = 22
    CUDENSITYMAT_STATUS_NO_DEVICE_ALLOCATOR "CUDENSITYMAT_STATUS_NO_DEVICE_ALLOCATOR" = 23
    CUDENSITYMAT_STATUS_CUTENSOR_ERROR "CUDENSITYMAT_STATUS_CUTENSOR_ERROR" = 24
    CUDENSITYMAT_STATUS_CUSOLVER_ERROR "CUDENSITYMAT_STATUS_CUSOLVER_ERROR" = 25
    CUDENSITYMAT_STATUS_DEVICE_ALLOCATOR_ERROR "CUDENSITYMAT_STATUS_DEVICE_ALLOCATOR_ERROR" = 26
    CUDENSITYMAT_STATUS_DISTRIBUTED_FAILURE "CUDENSITYMAT_STATUS_DISTRIBUTED_FAILURE" = 27
    CUDENSITYMAT_STATUS_INTERRUPTED "CUDENSITYMAT_STATUS_INTERRUPTED" = 28
    CUDENSITYMAT_STATUS_CUTENSORNET_ERROR "CUDENSITYMAT_STATUS_CUTENSORNET_ERROR" = 29
    _CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR "_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR" = -42

ctypedef enum cudensitymatComputeType_t "cudensitymatComputeType_t":
    CUDENSITYMAT_COMPUTE_16F "CUDENSITYMAT_COMPUTE_16F" = (1U << 0U)
    CUDENSITYMAT_COMPUTE_32F "CUDENSITYMAT_COMPUTE_32F" = (1U << 2U)
    CUDENSITYMAT_COMPUTE_64F "CUDENSITYMAT_COMPUTE_64F" = (1U << 4U)
    CUDENSITYMAT_COMPUTE_16BF "CUDENSITYMAT_COMPUTE_16BF" = (1U << 10U)
    CUDENSITYMAT_COMPUTE_TF32 "CUDENSITYMAT_COMPUTE_TF32" = (1U << 12U)
    CUDENSITYMAT_COMPUTE_3XTF32 "CUDENSITYMAT_COMPUTE_3XTF32" = (1U << 13U)
    CUDENSITYMAT_COMPUTE_9X16BF "CUDENSITYMAT_COMPUTE_9X16BF" = (1U << 14U)
    CUDENSITYMAT_COMPUTE_64F_FIXEDPOINT_EMULATED "CUDENSITYMAT_COMPUTE_64F_FIXEDPOINT_EMULATED" = (1U << 15U)
    CUDENSITYMAT_COMPUTE_4X16F "CUDENSITYMAT_COMPUTE_4X16F" = (1U << 16U)

ctypedef enum cudensitymatDistributedProvider_t "cudensitymatDistributedProvider_t":
    CUDENSITYMAT_DISTRIBUTED_PROVIDER_NONE "CUDENSITYMAT_DISTRIBUTED_PROVIDER_NONE" = 0
    CUDENSITYMAT_DISTRIBUTED_PROVIDER_MPI "CUDENSITYMAT_DISTRIBUTED_PROVIDER_MPI" = 1
    CUDENSITYMAT_DISTRIBUTED_PROVIDER_NCCL "CUDENSITYMAT_DISTRIBUTED_PROVIDER_NCCL" = 2

ctypedef enum cudensitymatCallbackDevice_t "cudensitymatCallbackDevice_t":
    CUDENSITYMAT_CALLBACK_DEVICE_CPU "CUDENSITYMAT_CALLBACK_DEVICE_CPU"
    CUDENSITYMAT_CALLBACK_DEVICE_GPU "CUDENSITYMAT_CALLBACK_DEVICE_GPU"

ctypedef enum cudensitymatDifferentiationDir_t "cudensitymatDifferentiationDir_t":
    CUDENSITYMAT_DIFFERENTIATION_DIR_BACKWARD "CUDENSITYMAT_DIFFERENTIATION_DIR_BACKWARD" = 1

ctypedef enum cudensitymatStatePurity_t "cudensitymatStatePurity_t":
    CUDENSITYMAT_STATE_PURITY_PURE "CUDENSITYMAT_STATE_PURITY_PURE"
    CUDENSITYMAT_STATE_PURITY_MIXED "CUDENSITYMAT_STATE_PURITY_MIXED"

ctypedef enum cudensitymatElementaryOperatorSparsity_t "cudensitymatElementaryOperatorSparsity_t":
    CUDENSITYMAT_OPERATOR_SPARSITY_NONE "CUDENSITYMAT_OPERATOR_SPARSITY_NONE" = 0
    CUDENSITYMAT_OPERATOR_SPARSITY_MULTIDIAGONAL "CUDENSITYMAT_OPERATOR_SPARSITY_MULTIDIAGONAL" = 1

ctypedef enum cudensitymatOperatorSpectrumKind_t "cudensitymatOperatorSpectrumKind_t":
    CUDENSITYMAT_OPERATOR_SPECTRUM_LARGEST "CUDENSITYMAT_OPERATOR_SPECTRUM_LARGEST" = 0
    CUDENSITYMAT_OPERATOR_SPECTRUM_SMALLEST "CUDENSITYMAT_OPERATOR_SPECTRUM_SMALLEST" = 1
    CUDENSITYMAT_OPERATOR_SPECTRUM_LARGEST_REAL "CUDENSITYMAT_OPERATOR_SPECTRUM_LARGEST_REAL" = 2
    CUDENSITYMAT_OPERATOR_SPECTRUM_SMALLEST_REAL "CUDENSITYMAT_OPERATOR_SPECTRUM_SMALLEST_REAL" = 3

ctypedef enum cudensitymatOperatorSpectrumConfig_t "cudensitymatOperatorSpectrumConfig_t":
    CUDENSITYMAT_OPERATOR_SPECTRUM_CONFIG_MAX_EXPANSION "CUDENSITYMAT_OPERATOR_SPECTRUM_CONFIG_MAX_EXPANSION" = 0
    CUDENSITYMAT_OPERATOR_SPECTRUM_CONFIG_MAX_RESTARTS "CUDENSITYMAT_OPERATOR_SPECTRUM_CONFIG_MAX_RESTARTS" = 1
    CUDENSITYMAT_OPERATOR_SPECTRUM_CONFIG_MIN_BLOCK_SIZE "CUDENSITYMAT_OPERATOR_SPECTRUM_CONFIG_MIN_BLOCK_SIZE" = 2

ctypedef enum cudensitymatBoundaryCondition_t "cudensitymatBoundaryCondition_t":
    CUDENSITYMAT_BOUNDARY_CONDITION_OPEN "CUDENSITYMAT_BOUNDARY_CONDITION_OPEN" = 0

ctypedef enum cudensitymatTimePropagationScopeKind_t "cudensitymatTimePropagationScopeKind_t":
    CUDENSITYMAT_PROPAGATION_SCOPE_SPLIT "CUDENSITYMAT_PROPAGATION_SCOPE_SPLIT" = 1

ctypedef enum cudensitymatEigenDecompositionScopeKind_t "cudensitymatEigenDecompositionScopeKind_t":
    CUDENSITYMAT_EIGEN_SCOPE_FULL "CUDENSITYMAT_EIGEN_SCOPE_FULL" = 0
    CUDENSITYMAT_EIGEN_SCOPE_SPLIT "CUDENSITYMAT_EIGEN_SCOPE_SPLIT" = 1

ctypedef enum cudensitymatTimePropagationScopeSplitKind_t "cudensitymatTimePropagationScopeSplitKind_t":
    CUDENSITYMAT_PROPAGATION_SCOPE_SPLIT_TDVP "CUDENSITYMAT_PROPAGATION_SCOPE_SPLIT_TDVP" = 0

ctypedef enum cudensitymatEigenDecompositionScopeSplitKind_t "cudensitymatEigenDecompositionScopeSplitKind_t":
    CUDENSITYMAT_EIGEN_SCOPE_SPLIT_DMRG "CUDENSITYMAT_EIGEN_SCOPE_SPLIT_DMRG" = 0
    CUDENSITYMAT_EIGEN_SCOPE_SPLIT_SHIFT_INVERT_DMRG "CUDENSITYMAT_EIGEN_SCOPE_SPLIT_SHIFT_INVERT_DMRG" = 1

ctypedef enum cudensitymatTimePropagationApproachKind_t "cudensitymatTimePropagationApproachKind_t":
    CUDENSITYMAT_PROPAGATION_APPROACH_KRYLOV "CUDENSITYMAT_PROPAGATION_APPROACH_KRYLOV" = 0

ctypedef enum cudensitymatEigenDecompositionApproachKind_t "cudensitymatEigenDecompositionApproachKind_t":
    CUDENSITYMAT_EIGEN_APPROACH_KRYLOV "CUDENSITYMAT_EIGEN_APPROACH_KRYLOV" = 0
    CUDENSITYMAT_EIGEN_APPROACH_LINEAR "CUDENSITYMAT_EIGEN_APPROACH_LINEAR" = 1

ctypedef enum cudensitymatTimePropagationAttribute_t "cudensitymatTimePropagationAttribute_t":
    CUDENSITYMAT_PROPAGATION_SPLIT_SCOPE_KIND "CUDENSITYMAT_PROPAGATION_SPLIT_SCOPE_KIND" = 0
    CUDENSITYMAT_PROPAGATION_SPLIT_SCOPE_TDVP_CONFIG "CUDENSITYMAT_PROPAGATION_SPLIT_SCOPE_TDVP_CONFIG" = 3
    CUDENSITYMAT_PROPAGATION_APPROACH_KRYLOV_CONFIG "CUDENSITYMAT_PROPAGATION_APPROACH_KRYLOV_CONFIG" = 10

ctypedef enum cudensitymatEigenDecompositionAttribute_t "cudensitymatEigenDecompositionAttribute_t":
    CUDENSITYMAT_EIGEN_SPLIT_SCOPE_KIND "CUDENSITYMAT_EIGEN_SPLIT_SCOPE_KIND" = 0
    CUDENSITYMAT_EIGEN_SPLIT_SCOPE_DMRG_CONFIG "CUDENSITYMAT_EIGEN_SPLIT_SCOPE_DMRG_CONFIG" = 3
    CUDENSITYMAT_EIGEN_APPROACH_KRYLOV_CONFIG "CUDENSITYMAT_EIGEN_APPROACH_KRYLOV_CONFIG" = 10
    CUDENSITYMAT_EIGEN_APPROACH_LINEAR_CONFIG "CUDENSITYMAT_EIGEN_APPROACH_LINEAR_CONFIG" = 11

ctypedef enum cudensitymatTimePropagationApproachKrylovConfigAttribute_t "cudensitymatTimePropagationApproachKrylovConfigAttribute_t":
    CUDENSITYMAT_PROPAGATION_APPROACH_KRYLOV_TOLERANCE "CUDENSITYMAT_PROPAGATION_APPROACH_KRYLOV_TOLERANCE" = 0
    CUDENSITYMAT_PROPAGATION_APPROACH_KRYLOV_MAX_DIM "CUDENSITYMAT_PROPAGATION_APPROACH_KRYLOV_MAX_DIM" = 1
    CUDENSITYMAT_PROPAGATION_APPROACH_KRYLOV_MIN_BETA "CUDENSITYMAT_PROPAGATION_APPROACH_KRYLOV_MIN_BETA" = 2
    CUDENSITYMAT_PROPAGATION_APPROACH_KRYLOV_ADAPTIVE_STEP_SIZE "CUDENSITYMAT_PROPAGATION_APPROACH_KRYLOV_ADAPTIVE_STEP_SIZE" = 3

ctypedef enum cudensitymatEigenDecompositionApproachKrylovConfigAttribute_t "cudensitymatEigenDecompositionApproachKrylovConfigAttribute_t":
    CUDENSITYMAT_EIGEN_APPROACH_KRYLOV_MAX_DIM "CUDENSITYMAT_EIGEN_APPROACH_KRYLOV_MAX_DIM" = 0
    CUDENSITYMAT_EIGEN_APPROACH_KRYLOV_MAX_RESTARTS "CUDENSITYMAT_EIGEN_APPROACH_KRYLOV_MAX_RESTARTS" = 1
    CUDENSITYMAT_EIGEN_APPROACH_KRYLOV_MIN_BLOCK_SIZE "CUDENSITYMAT_EIGEN_APPROACH_KRYLOV_MIN_BLOCK_SIZE" = 2

ctypedef enum cudensitymatTimePropagationScopeSplitTDVPConfigAttribute_t "cudensitymatTimePropagationScopeSplitTDVPConfigAttribute_t":
    CUDENSITYMAT_PROPAGATION_SPLIT_SCOPE_TDVP_ORDER "CUDENSITYMAT_PROPAGATION_SPLIT_SCOPE_TDVP_ORDER" = 0
    CUDENSITYMAT_PROPAGATION_SPLIT_SCOPE_TDVP_NUM_SITES "CUDENSITYMAT_PROPAGATION_SPLIT_SCOPE_TDVP_NUM_SITES" = 1
    CUDENSITYMAT_PROPAGATION_SPLIT_SCOPE_TDVP_SVD_CONFIG "CUDENSITYMAT_PROPAGATION_SPLIT_SCOPE_TDVP_SVD_CONFIG" = 2

ctypedef enum cudensitymatEigenDecompositionScopeSplitDMRGConfigAttribute_t "cudensitymatEigenDecompositionScopeSplitDMRGConfigAttribute_t":
    CUDENSITYMAT_EIGEN_SPLIT_SCOPE_DMRG_NUM_SITES "CUDENSITYMAT_EIGEN_SPLIT_SCOPE_DMRG_NUM_SITES" = 0
    CUDENSITYMAT_EIGEN_SPLIT_SCOPE_DMRG_SVD_CONFIG "CUDENSITYMAT_EIGEN_SPLIT_SCOPE_DMRG_SVD_CONFIG" = 1
    CUDENSITYMAT_EIGEN_SPLIT_SCOPE_DMRG_MAX_SWEEPS "CUDENSITYMAT_EIGEN_SPLIT_SCOPE_DMRG_MAX_SWEEPS" = 2
    CUDENSITYMAT_EIGEN_SPLIT_SCOPE_DMRG_ENERGY_TOLERANCE "CUDENSITYMAT_EIGEN_SPLIT_SCOPE_DMRG_ENERGY_TOLERANCE" = 3
    CUDENSITYMAT_EIGEN_SPLIT_SCOPE_DMRG_MAX_POWER_ITERATIONS "CUDENSITYMAT_EIGEN_SPLIT_SCOPE_DMRG_MAX_POWER_ITERATIONS" = 4

ctypedef enum cudensitymatEigenDecompositionApproachLinearConfigAttribute_t "cudensitymatEigenDecompositionApproachLinearConfigAttribute_t":
    CUDENSITYMAT_EIGEN_APPROACH_LINEAR_MAX_ITERATIONS "CUDENSITYMAT_EIGEN_APPROACH_LINEAR_MAX_ITERATIONS" = 0

ctypedef enum cudensitymatStateFittingScopeKind_t "cudensitymatStateFittingScopeKind_t":
    CUDENSITYMAT_FITTING_SCOPE_FULL "CUDENSITYMAT_FITTING_SCOPE_FULL" = 0
    CUDENSITYMAT_FITTING_SCOPE_SPLIT "CUDENSITYMAT_FITTING_SCOPE_SPLIT" = 1

ctypedef enum cudensitymatStateFittingScopeSplitKind_t "cudensitymatStateFittingScopeSplitKind_t":
    CUDENSITYMAT_FITTING_SCOPE_SPLIT_ALS "CUDENSITYMAT_FITTING_SCOPE_SPLIT_ALS" = 0

ctypedef enum cudensitymatStateFittingApproachKind_t "cudensitymatStateFittingApproachKind_t":
    CUDENSITYMAT_FITTING_APPROACH_LINSOLVE "CUDENSITYMAT_FITTING_APPROACH_LINSOLVE" = 0

ctypedef enum cudensitymatStateFittingAttribute_t "cudensitymatStateFittingAttribute_t":
    CUDENSITYMAT_FITTING_SPLIT_SCOPE_KIND "CUDENSITYMAT_FITTING_SPLIT_SCOPE_KIND" = 0
    CUDENSITYMAT_FITTING_SPLIT_SCOPE_ALS_CONFIG "CUDENSITYMAT_FITTING_SPLIT_SCOPE_ALS_CONFIG" = 3
    CUDENSITYMAT_FITTING_APPROACH_LINSOLVE_CONFIG "CUDENSITYMAT_FITTING_APPROACH_LINSOLVE_CONFIG" = 10

ctypedef enum cudensitymatStateFittingScopeSplitALSConfigAttribute_t "cudensitymatStateFittingScopeSplitALSConfigAttribute_t":
    CUDENSITYMAT_FITTING_SPLIT_SCOPE_ALS_NUM_SITES "CUDENSITYMAT_FITTING_SPLIT_SCOPE_ALS_NUM_SITES" = 0
    CUDENSITYMAT_FITTING_SPLIT_SCOPE_ALS_SVD_CONFIG "CUDENSITYMAT_FITTING_SPLIT_SCOPE_ALS_SVD_CONFIG" = 1
    CUDENSITYMAT_FITTING_SPLIT_SCOPE_ALS_MAX_SWEEPS "CUDENSITYMAT_FITTING_SPLIT_SCOPE_ALS_MAX_SWEEPS" = 2
    CUDENSITYMAT_FITTING_SPLIT_SCOPE_ALS_TOLERANCE "CUDENSITYMAT_FITTING_SPLIT_SCOPE_ALS_TOLERANCE" = 3

ctypedef enum cudensitymatStateFittingApproachLinSolveConfigAttribute_t "cudensitymatStateFittingApproachLinSolveConfigAttribute_t":
    CUDENSITYMAT_FITTING_APPROACH_LINSOLVE_TOLERANCE "CUDENSITYMAT_FITTING_APPROACH_LINSOLVE_TOLERANCE" = 0

ctypedef enum cudensitymatSVDConfigAttribute_t "cudensitymatSVDConfigAttribute_t":
    CUDENSITYMAT_SVD_CONFIG_ABS_CUTOFF "CUDENSITYMAT_SVD_CONFIG_ABS_CUTOFF" = 0
    CUDENSITYMAT_SVD_CONFIG_REL_CUTOFF "CUDENSITYMAT_SVD_CONFIG_REL_CUTOFF" = 1
    CUDENSITYMAT_SVD_CONFIG_DISCARDED_WEIGHT_CUTOFF "CUDENSITYMAT_SVD_CONFIG_DISCARDED_WEIGHT_CUTOFF" = 2
    CUDENSITYMAT_SVD_CONFIG_MAX_EXTENT "CUDENSITYMAT_SVD_CONFIG_MAX_EXTENT" = 3

ctypedef enum cudensitymatEigenDecompositionSpectrumKind_t "cudensitymatEigenDecompositionSpectrumKind_t":
    CUDENSITYMAT_EIGEN_SPECTRUM_LARGEST "CUDENSITYMAT_EIGEN_SPECTRUM_LARGEST" = 0
    CUDENSITYMAT_EIGEN_SPECTRUM_SMALLEST "CUDENSITYMAT_EIGEN_SPECTRUM_SMALLEST" = 1
    CUDENSITYMAT_EIGEN_SPECTRUM_LARGEST_REAL "CUDENSITYMAT_EIGEN_SPECTRUM_LARGEST_REAL" = 2
    CUDENSITYMAT_EIGEN_SPECTRUM_SMALLEST_REAL "CUDENSITYMAT_EIGEN_SPECTRUM_SMALLEST_REAL" = 3

ctypedef enum cudensitymatMemspace_t "cudensitymatMemspace_t":
    CUDENSITYMAT_MEMSPACE_DEVICE "CUDENSITYMAT_MEMSPACE_DEVICE" = 0
    CUDENSITYMAT_MEMSPACE_HOST "CUDENSITYMAT_MEMSPACE_HOST" = 1

ctypedef enum cudensitymatWorkspaceKind_t "cudensitymatWorkspaceKind_t":
    CUDENSITYMAT_WORKSPACE_SCRATCH "CUDENSITYMAT_WORKSPACE_SCRATCH" = 0

cdef extern from *:
    """
    #include <driver_types.h>
    #include <library_types.h>
    #include <cuComplex.h>

    #define CUDENSITYMAT_ALLOCATOR_NAME_LEN 64
    """
    ctypedef void* cudaStream_t 'cudaStream_t'

    ctypedef enum cudaDataType_t:
        CUDA_R_32F
        CUDA_C_32F
        CUDA_R_64F
        CUDA_C_64F
    ctypedef cudaDataType_t cudaDataType 'cudaDataType'

    ctypedef int libraryPropertyType_t 'libraryPropertyType_t'
    ctypedef int libraryPropertyType 'libraryPropertyType'

    ctypedef struct cuDoubleComplex:
        double x
        double y

    # constants
    const int CUDENSITYMAT_ALLOCATOR_NAME_LEN

# types
ctypedef void* cudensitymatHandle_t 'cudensitymatHandle_t'

ctypedef void* cudensitymatState_t 'cudensitymatState_t'

ctypedef void* cudensitymatElementaryOperator_t 'cudensitymatElementaryOperator_t'

ctypedef void* cudensitymatMatrixOperator_t 'cudensitymatMatrixOperator_t'

ctypedef void* cudensitymatMatrixProductOperator_t 'cudensitymatMatrixProductOperator_t'

ctypedef void* cudensitymatOperatorTerm_t 'cudensitymatOperatorTerm_t'

ctypedef void* cudensitymatOperator_t 'cudensitymatOperator_t'

ctypedef void* cudensitymatOperatorAction_t 'cudensitymatOperatorAction_t'

ctypedef void* cudensitymatExpectation_t 'cudensitymatExpectation_t'

ctypedef void* cudensitymatOperatorSpectrum_t 'cudensitymatOperatorSpectrum_t'

ctypedef void* cudensitymatWorkspaceDescriptor_t 'cudensitymatWorkspaceDescriptor_t'

ctypedef void* cudensitymatTimePropagation_t 'cudensitymatTimePropagation_t'

ctypedef void* cudensitymatEigenDecomposition_t 'cudensitymatEigenDecomposition_t'

ctypedef void* cudensitymatTimePropagationApproachKrylovConfig_t 'cudensitymatTimePropagationApproachKrylovConfig_t'

ctypedef void* cudensitymatEigenDecompositionApproachKrylovConfig_t 'cudensitymatEigenDecompositionApproachKrylovConfig_t'

ctypedef void* cudensitymatTimePropagationScopeSplitTDVPConfig_t 'cudensitymatTimePropagationScopeSplitTDVPConfig_t'

ctypedef void* cudensitymatEigenDecompositionScopeSplitDMRGConfig_t 'cudensitymatEigenDecompositionScopeSplitDMRGConfig_t'

ctypedef void* cudensitymatEigenDecompositionApproachLinearConfig_t 'cudensitymatEigenDecompositionApproachLinearConfig_t'

ctypedef void* cudensitymatStateFittingScopeSplitALSConfig_t 'cudensitymatStateFittingScopeSplitALSConfig_t'

ctypedef void* cudensitymatStateFittingApproachLinSolveConfig_t 'cudensitymatStateFittingApproachLinSolveConfig_t'

ctypedef void* cudensitymatSVDConfig_t 'cudensitymatSVDConfig_t'

ctypedef void* cudensitymatDistributedRequest_t 'cudensitymatDistributedRequest_t'

ctypedef void* cudensitymatStateAccumulation_t 'cudensitymatStateAccumulation_t'

ctypedef void* cudensitymatStateNorm_t 'cudensitymatStateNorm_t'

ctypedef void* cudensitymatStateTrace_t 'cudensitymatStateTrace_t'

ctypedef void* cudensitymatStateInnerProduct_t 'cudensitymatStateInnerProduct_t'

ctypedef void* cudensitymatStateScaling_t 'cudensitymatStateScaling_t'

ctypedef struct cudensitymatDistributedCommunicator_t 'cudensitymatDistributedCommunicator_t':
    void* commPtr
    size_t commSize

ctypedef int32_t (*cudensitymatScalarCallback_t 'cudensitymatScalarCallback_t')(
    double time,
    int64_t batchSize,
    int32_t numParams,
    const double* params,
    cudaDataType_t dataType,
    void* scalarStorage,
    cudaStream_t stream
)

ctypedef int32_t (*cudensitymatTensorCallback_t 'cudensitymatTensorCallback_t')(
    cudensitymatElementaryOperatorSparsity_t sparsity,
    int32_t numModes,
    const int64_t modeExtents[],
    const int32_t diagonalOffsets[],
    double time,
    int64_t batchSize,
    int32_t numParams,
    const double* params,
    cudaDataType_t dataType,
    void* tensorStorage,
    cudaStream_t stream
)

ctypedef int32_t (*cudensitymatScalarGradientCallback_t 'cudensitymatScalarGradientCallback_t')(
    double time,
    int64_t batchSize,
    int32_t numParams,
    const double* params,
    cudaDataType_t dataType,
    void* scalarGrad,
    double* paramsGrad,
    cudaStream_t stream
)

ctypedef int32_t (*cudensitymatTensorGradientCallback_t 'cudensitymatTensorGradientCallback_t')(
    cudensitymatElementaryOperatorSparsity_t sparsity,
    int32_t numModes,
    const int64_t modeExtents[],
    const int32_t diagonalOffsets[],
    double time,
    int64_t batchSize,
    int32_t numParams,
    const double* params,
    cudaDataType_t dataType,
    void* tensorGrad,
    double* paramsGrad,
    cudaStream_t stream
)

ctypedef struct cudensitymatDistributedInterface_t 'cudensitymatDistributedInterface_t':
    int version
    int (*getNumRanks)(const cudensitymatDistributedCommunicator_t*, int32_t*)
    int (*getNumRanksShared)(const cudensitymatDistributedCommunicator_t*, int32_t*)
    int (*getProcRank)(const cudensitymatDistributedCommunicator_t*, int32_t*)
    int (*barrier)(const cudensitymatDistributedCommunicator_t*, void*)
    int (*createRequest)(cudensitymatDistributedRequest_t*)
    int (*destroyRequest)(cudensitymatDistributedRequest_t)
    int (*waitRequest)(cudensitymatDistributedRequest_t)
    int (*testRequest)(cudensitymatDistributedRequest_t, int32_t*)
    int (*groupStart)()
    int (*groupEnd)()
    int (*send)(const cudensitymatDistributedCommunicator_t*, const void*, int32_t, cudaDataType_t, int32_t, int32_t)
    int (*sendAsync)(const cudensitymatDistributedCommunicator_t*, const void*, int32_t, cudaDataType_t, int32_t, int32_t, cudensitymatDistributedRequest_t)
    int (*receive)(const cudensitymatDistributedCommunicator_t*, void*, int32_t, cudaDataType_t, int32_t, int32_t)
    int (*receiveAsync)(const cudensitymatDistributedCommunicator_t*, void*, int32_t, cudaDataType_t, int32_t, int32_t, cudensitymatDistributedRequest_t)
    int (*bcast)(const cudensitymatDistributedCommunicator_t*, void*, int32_t, cudaDataType_t, int32_t)
    int (*allreduce)(const cudensitymatDistributedCommunicator_t*, const void*, void*, int32_t, cudaDataType_t)
    int (*allreduceInPlace)(const cudensitymatDistributedCommunicator_t*, void*, int32_t, cudaDataType_t)
    int (*allreduceInPlaceMin)(const cudensitymatDistributedCommunicator_t*, void*, int32_t, cudaDataType_t)
    int (*allreduceDoubleIntMinloc)(const cudensitymatDistributedCommunicator_t*, const void*, void*)
    int (*allgather)(const cudensitymatDistributedCommunicator_t*, const void*, void*, int32_t, cudaDataType_t)

ctypedef void (*cudensitymatLoggerCallback_t 'cudensitymatLoggerCallback_t')(
    int32_t logLevel,
    const char* functionName,
    const char* message
)

ctypedef void (*cudensitymatLoggerCallbackData_t 'cudensitymatLoggerCallbackData_t')(
    int32_t logLevel,
    const char* functionName,
    const char* message,
    void* userData
)

ctypedef struct cudensitymatWrappedScalarCallback_t 'cudensitymatWrappedScalarCallback_t':
    cudensitymatScalarCallback_t callback
    cudensitymatCallbackDevice_t device
    void* wrapper

ctypedef struct cudensitymatWrappedTensorCallback_t 'cudensitymatWrappedTensorCallback_t':
    cudensitymatTensorCallback_t callback
    cudensitymatCallbackDevice_t device
    void* wrapper

ctypedef struct cudensitymatWrappedScalarGradientCallback_t 'cudensitymatWrappedScalarGradientCallback_t':
    cudensitymatScalarGradientCallback_t callback
    cudensitymatCallbackDevice_t device
    void* wrapper
    cudensitymatDifferentiationDir_t direction

ctypedef struct cudensitymatWrappedTensorGradientCallback_t 'cudensitymatWrappedTensorGradientCallback_t':
    cudensitymatTensorGradientCallback_t callback
    cudensitymatCallbackDevice_t device
    void* wrapper
    cudensitymatDifferentiationDir_t direction    


###############################################################################
# Functions
###############################################################################

cdef size_t cudensitymatGetVersion() except?0 nogil
cdef cudensitymatStatus_t cudensitymatCreate(cudensitymatHandle_t* handle) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatDestroy(cudensitymatHandle_t handle) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatResetDistributedConfiguration(cudensitymatHandle_t handle, cudensitymatDistributedProvider_t provider, const void* commPtr, size_t commSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatGetNumRanks(const cudensitymatHandle_t handle, int32_t* numRanks) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatGetProcRank(const cudensitymatHandle_t handle, int32_t* procRank) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatResetRandomSeed(cudensitymatHandle_t handle, int32_t randomSeed) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatCreateState(const cudensitymatHandle_t handle, cudensitymatStatePurity_t purity, int32_t numSpaceModes, const int64_t spaceModeExtents[], int64_t batchSize, cudaDataType_t dataType, cudensitymatState_t* state) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatCreateStateMPS(const cudensitymatHandle_t handle, cudensitymatStatePurity_t purity, int32_t numSpaceModes, const int64_t spaceModeExtents[], cudensitymatBoundaryCondition_t boundaryCondition, const int64_t bondExtents[], cudaDataType_t dataType, int64_t batchSize, cudensitymatState_t* state) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatStateMPSSetCurrentBondExtents(const cudensitymatHandle_t handle, cudensitymatState_t state, const int64_t bondExtents[]) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatStateMPSGetCurrentBondExtents(const cudensitymatHandle_t handle, const cudensitymatState_t state, int64_t bondExtents[]) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatDestroyState(cudensitymatState_t state) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatStateGetNumComponents(const cudensitymatHandle_t handle, const cudensitymatState_t state, int32_t* numStateComponents) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatStateGetComponentStorageSize(const cudensitymatHandle_t handle, const cudensitymatState_t state, int32_t numStateComponents, size_t componentBufferSize[]) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatStateAttachComponentStorage(const cudensitymatHandle_t handle, cudensitymatState_t state, int32_t numStateComponents, void* componentBuffer[], const size_t componentBufferSize[]) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatStateGetComponentNumModes(const cudensitymatHandle_t handle, cudensitymatState_t state, int32_t stateComponentLocalId, int32_t* stateComponentGlobalId, int32_t* stateComponentNumModes, int32_t* batchModeLocation) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatStateGetComponentInfo(const cudensitymatHandle_t handle, cudensitymatState_t state, int32_t stateComponentLocalId, int32_t* stateComponentGlobalId, int32_t* stateComponentNumModes, int64_t stateComponentModeExtents[], int64_t stateComponentModeOffsets[]) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatStateInitializeZero(const cudensitymatHandle_t handle, cudensitymatState_t state, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatStateComputeScaling(const cudensitymatHandle_t handle, cudensitymatState_t state, const void* scalingCoefficients, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatStateComputeNorm(const cudensitymatHandle_t handle, const cudensitymatState_t state, void* norm, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatStateComputeTrace(const cudensitymatHandle_t handle, const cudensitymatState_t state, void* trace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatStateComputeAccumulation(const cudensitymatHandle_t handle, const cudensitymatState_t stateIn, cudensitymatState_t stateOut, const void* scalingCoefficients, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatStateComputeInnerProduct(const cudensitymatHandle_t handle, const cudensitymatState_t stateLeft, const cudensitymatState_t stateRight, void* innerProduct, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatCreateElementaryOperator(const cudensitymatHandle_t handle, int32_t numSpaceModes, const int64_t spaceModeExtents[], cudensitymatElementaryOperatorSparsity_t sparsity, int32_t numDiagonals, const int32_t diagonalOffsets[], cudaDataType_t dataType, void* tensorData, cudensitymatWrappedTensorCallback_t tensorCallback, cudensitymatWrappedTensorGradientCallback_t tensorGradientCallback, cudensitymatElementaryOperator_t* elemOperator) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatCreateElementaryOperatorBatch(const cudensitymatHandle_t handle, int32_t numSpaceModes, const int64_t spaceModeExtents[], int64_t batchSize, cudensitymatElementaryOperatorSparsity_t sparsity, int32_t numDiagonals, const int32_t diagonalOffsets[], cudaDataType_t dataType, void* tensorData, cudensitymatWrappedTensorCallback_t tensorCallback, cudensitymatWrappedTensorGradientCallback_t tensorGradientCallback, cudensitymatElementaryOperator_t* elemOperator) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatDestroyElementaryOperator(cudensitymatElementaryOperator_t elemOperator) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatCreateMatrixOperatorDenseLocal(const cudensitymatHandle_t handle, int32_t numSpaceModes, const int64_t spaceModeExtents[], cudaDataType_t dataType, void* matrixData, cudensitymatWrappedTensorCallback_t matrixCallback, cudensitymatWrappedTensorGradientCallback_t matrixGradientCallback, cudensitymatMatrixOperator_t* matrixOperator) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatCreateMatrixOperatorDenseLocalBatch(const cudensitymatHandle_t handle, int32_t numSpaceModes, const int64_t spaceModeExtents[], int64_t batchSize, cudaDataType_t dataType, void* matrixData, cudensitymatWrappedTensorCallback_t matrixCallback, cudensitymatWrappedTensorGradientCallback_t matrixGradientCallback, cudensitymatMatrixOperator_t* matrixOperator) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatDestroyMatrixOperator(cudensitymatMatrixOperator_t matrixOperator) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatCreateMatrixProductOperator(const cudensitymatHandle_t handle, int32_t numSpaceModes, const int64_t spaceModeExtents[], cudensitymatBoundaryCondition_t boundaryCondition, const int64_t bondExtents[], cudaDataType_t dataType, void* tensorData[], cudensitymatWrappedTensorCallback_t tensorCallbacks[], cudensitymatWrappedTensorGradientCallback_t tensorGradientCallbacks[], cudensitymatMatrixProductOperator_t* matrixProductOperator) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatDestroyMatrixProductOperator(cudensitymatMatrixProductOperator_t matrixProductOperator) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatCreateOperatorTerm(const cudensitymatHandle_t handle, int32_t numSpaceModes, const int64_t spaceModeExtents[], cudensitymatOperatorTerm_t* operatorTerm) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatDestroyOperatorTerm(cudensitymatOperatorTerm_t operatorTerm) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatOperatorTermAppendElementaryProduct(const cudensitymatHandle_t handle, cudensitymatOperatorTerm_t operatorTerm, int32_t numElemOperators, const cudensitymatElementaryOperator_t elemOperators[], const int32_t stateModesActedOn[], const int32_t modeActionDuality[], cuDoubleComplex coefficient, cudensitymatWrappedScalarCallback_t coefficientCallback, cudensitymatWrappedScalarGradientCallback_t coefficientGradientCallback) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatOperatorTermAppendElementaryProductBatch(const cudensitymatHandle_t handle, cudensitymatOperatorTerm_t operatorTerm, int32_t numElemOperators, const cudensitymatElementaryOperator_t elemOperators[], const int32_t stateModesActedOn[], const int32_t modeActionDuality[], int64_t batchSize, const cuDoubleComplex staticCoefficients[], cuDoubleComplex totalCoefficients[], cudensitymatWrappedScalarCallback_t coefficientCallback, cudensitymatWrappedScalarGradientCallback_t coefficientGradientCallback) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatOperatorTermAppendMatrixProduct(const cudensitymatHandle_t handle, cudensitymatOperatorTerm_t operatorTerm, int32_t numMatrixOperators, const cudensitymatMatrixOperator_t matrixOperators[], const int32_t matrixConjugation[], const int32_t actionDuality[], cuDoubleComplex coefficient, cudensitymatWrappedScalarCallback_t coefficientCallback, cudensitymatWrappedScalarGradientCallback_t coefficientGradientCallback) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatOperatorTermAppendMatrixProductBatch(const cudensitymatHandle_t handle, cudensitymatOperatorTerm_t operatorTerm, int32_t numMatrixOperators, const cudensitymatMatrixOperator_t matrixOperators[], const int32_t matrixConjugation[], const int32_t actionDuality[], int64_t batchSize, const cuDoubleComplex staticCoefficients[], cuDoubleComplex totalCoefficients[], cudensitymatWrappedScalarCallback_t coefficientCallback, cudensitymatWrappedScalarGradientCallback_t coefficientGradientCallback) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatOperatorTermAppendMPOProduct(const cudensitymatHandle_t handle, cudensitymatOperatorTerm_t operatorTerm, int32_t numMPOOperators, const cudensitymatMatrixProductOperator_t mpoOperators[], const int32_t mpoConjugation[], const int32_t stateModesActedOn[], const int32_t modeActionDuality[], cuDoubleComplex coefficient, cudensitymatWrappedScalarCallback_t coefficientCallback, cudensitymatWrappedScalarGradientCallback_t coefficientGradientCallback) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatCreateOperator(const cudensitymatHandle_t handle, int32_t numSpaceModes, const int64_t spaceModeExtents[], cudensitymatOperator_t* superoperator) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatDestroyOperator(cudensitymatOperator_t superoperator) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatOperatorAppendTerm(const cudensitymatHandle_t handle, cudensitymatOperator_t superoperator, cudensitymatOperatorTerm_t operatorTerm, int32_t duality, cuDoubleComplex coefficient, cudensitymatWrappedScalarCallback_t coefficientCallback, cudensitymatWrappedScalarGradientCallback_t coefficientGradientCallback) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatOperatorAppendTermBatch(const cudensitymatHandle_t handle, cudensitymatOperator_t superoperator, cudensitymatOperatorTerm_t operatorTerm, int32_t duality, int64_t batchSize, const cuDoubleComplex staticCoefficients[], cuDoubleComplex totalCoefficients[], cudensitymatWrappedScalarCallback_t coefficientCallback, cudensitymatWrappedScalarGradientCallback_t coefficientGradientCallback) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatAttachBatchedCoefficients(const cudensitymatHandle_t handle, cudensitymatOperator_t superoperator, int32_t numOperatorTermBatchedCoeffs, void* operatorTermBatchedCoeffsTmp[], void* operatorTermBatchedCoeffs[], int32_t numOperatorProductBatchedCoeffs, void* operatorProductBatchedCoeffsTmp[], void* operatorProductBatchedCoeffs[]) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatCreateStateFittingScopeSplitALSConfig(const cudensitymatHandle_t handle, cudensitymatStateFittingScopeSplitALSConfig_t* config) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatDestroyStateFittingScopeSplitALSConfig(cudensitymatStateFittingScopeSplitALSConfig_t config) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatStateFittingScopeSplitALSConfigSetAttribute(const cudensitymatHandle_t handle, cudensitymatStateFittingScopeSplitALSConfig_t config, cudensitymatStateFittingScopeSplitALSConfigAttribute_t attribute, const void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatStateFittingScopeSplitALSConfigGetAttribute(const cudensitymatHandle_t handle, const cudensitymatStateFittingScopeSplitALSConfig_t config, cudensitymatStateFittingScopeSplitALSConfigAttribute_t attribute, void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatCreateStateFittingApproachLinSolveConfig(const cudensitymatHandle_t handle, cudensitymatStateFittingApproachLinSolveConfig_t* config) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatDestroyStateFittingApproachLinSolveConfig(cudensitymatStateFittingApproachLinSolveConfig_t config) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatStateFittingApproachLinSolveConfigSetAttribute(const cudensitymatHandle_t handle, cudensitymatStateFittingApproachLinSolveConfig_t config, cudensitymatStateFittingApproachLinSolveConfigAttribute_t attribute, const void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatStateFittingApproachLinSolveConfigGetAttribute(const cudensitymatHandle_t handle, const cudensitymatStateFittingApproachLinSolveConfig_t config, cudensitymatStateFittingApproachLinSolveConfigAttribute_t attribute, void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatOperatorPrepareAction(const cudensitymatHandle_t handle, cudensitymatOperator_t superoperator, const cudensitymatState_t stateIn, const cudensitymatState_t stateOut, cudensitymatComputeType_t computeType, size_t workspaceSizeLimit, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatOperatorComputeAction(const cudensitymatHandle_t handle, cudensitymatOperator_t superoperator, double time, int64_t batchSize, int32_t numParams, const double* params, const cudensitymatState_t stateIn, cudensitymatState_t stateOut, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatOperatorPrepareActionBackwardDiff(const cudensitymatHandle_t handle, cudensitymatOperator_t superoperator, const cudensitymatState_t stateIn, const cudensitymatState_t stateOutAdj, cudensitymatComputeType_t computeType, size_t workspaceSizeLimit, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatOperatorComputeActionBackwardDiff(const cudensitymatHandle_t handle, cudensitymatOperator_t superoperator, double time, int64_t batchSize, int32_t numParams, const double* params, const cudensitymatState_t stateIn, const cudensitymatState_t stateOutAdj, cudensitymatState_t stateInAdj, double* paramsGrad, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatCreateOperatorAction(const cudensitymatHandle_t handle, int32_t numOperators, cudensitymatOperator_t operators[], cudensitymatStateFittingScopeKind_t scopeKind, cudensitymatStateFittingApproachKind_t approachKind, cudensitymatOperatorAction_t* operatorAction) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatDestroyOperatorAction(cudensitymatOperatorAction_t operatorAction) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatOperatorActionConfigure(const cudensitymatHandle_t handle, cudensitymatOperatorAction_t operatorAction, cudensitymatStateFittingAttribute_t attribute, const void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatOperatorActionPrepare(const cudensitymatHandle_t handle, cudensitymatOperatorAction_t operatorAction, const cudensitymatState_t stateIn[], const cudensitymatState_t stateOut, cudensitymatComputeType_t computeType, size_t workspaceSizeLimit, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatOperatorActionCompute(const cudensitymatHandle_t handle, cudensitymatOperatorAction_t operatorAction, double time, int64_t batchSize, int32_t numParams, const double* params, const cudensitymatState_t stateIn[], cudensitymatState_t stateOut, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatCreateExpectation(const cudensitymatHandle_t handle, cudensitymatOperator_t superoperator, cudensitymatExpectation_t* expectation) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatDestroyExpectation(cudensitymatExpectation_t expectation) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatExpectationPrepare(const cudensitymatHandle_t handle, cudensitymatExpectation_t expectation, const cudensitymatState_t state, cudensitymatComputeType_t computeType, size_t workspaceSizeLimit, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatExpectationCompute(const cudensitymatHandle_t handle, cudensitymatExpectation_t expectation, double time, int64_t batchSize, int32_t numParams, const double* params, const cudensitymatState_t state, void* expectationValue, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatCreateOperatorSpectrum(const cudensitymatHandle_t handle, const cudensitymatOperator_t superoperator, int32_t isHermitian, cudensitymatOperatorSpectrumKind_t spectrumKind, cudensitymatOperatorSpectrum_t* spectrum) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatDestroyOperatorSpectrum(cudensitymatOperatorSpectrum_t spectrum) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatOperatorSpectrumConfigure(const cudensitymatHandle_t handle, cudensitymatOperatorSpectrum_t spectrum, cudensitymatOperatorSpectrumConfig_t attribute, const void* attributeValue, size_t attributeValueSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatOperatorSpectrumPrepare(const cudensitymatHandle_t handle, cudensitymatOperatorSpectrum_t spectrum, int32_t maxEigenStates, const cudensitymatState_t state, cudensitymatComputeType_t computeType, size_t workspaceSizeLimit, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatOperatorSpectrumCompute(const cudensitymatHandle_t handle, cudensitymatOperatorSpectrum_t spectrum, double time, int64_t batchSize, int32_t numParams, const double* params, int32_t numEigenStates, cudensitymatState_t eigenstates[], void* eigenvalues, double* tolerances, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatCreateTimePropagationScopeSplitTDVPConfig(const cudensitymatHandle_t handle, cudensitymatTimePropagationScopeSplitTDVPConfig_t* config) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatDestroyTimePropagationScopeSplitTDVPConfig(cudensitymatTimePropagationScopeSplitTDVPConfig_t config) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatTimePropagationScopeSplitTDVPConfigSetAttribute(const cudensitymatHandle_t handle, cudensitymatTimePropagationScopeSplitTDVPConfig_t config, cudensitymatTimePropagationScopeSplitTDVPConfigAttribute_t attribute, const void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatTimePropagationScopeSplitTDVPConfigGetAttribute(const cudensitymatHandle_t handle, const cudensitymatTimePropagationScopeSplitTDVPConfig_t config, cudensitymatTimePropagationScopeSplitTDVPConfigAttribute_t attribute, void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatCreateTimePropagationApproachKrylovConfig(const cudensitymatHandle_t handle, cudensitymatTimePropagationApproachKrylovConfig_t* config) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatDestroyTimePropagationApproachKrylovConfig(cudensitymatTimePropagationApproachKrylovConfig_t config) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatTimePropagationApproachKrylovConfigSetAttribute(const cudensitymatHandle_t handle, cudensitymatTimePropagationApproachKrylovConfig_t config, cudensitymatTimePropagationApproachKrylovConfigAttribute_t attribute, const void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatTimePropagationApproachKrylovConfigGetAttribute(const cudensitymatHandle_t handle, const cudensitymatTimePropagationApproachKrylovConfig_t config, cudensitymatTimePropagationApproachKrylovConfigAttribute_t attribute, void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatCreateTimePropagation(const cudensitymatHandle_t handle, cudensitymatOperator_t superoperator, int32_t isHermitian, cudensitymatTimePropagationScopeKind_t scopeKind, cudensitymatTimePropagationApproachKind_t approachKind, cudensitymatTimePropagation_t* timePropagation) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatDestroyTimePropagation(cudensitymatTimePropagation_t timePropagation) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatTimePropagationConfigure(const cudensitymatHandle_t handle, cudensitymatTimePropagation_t timePropagation, cudensitymatTimePropagationAttribute_t attribute, const void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatTimePropagationPrepare(const cudensitymatHandle_t handle, cudensitymatTimePropagation_t timePropagation, const cudensitymatState_t stateIn, const cudensitymatState_t stateOut, cudensitymatComputeType_t computeType, size_t workspaceSizeLimit, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatTimePropagationCompute(const cudensitymatHandle_t handle, cudensitymatTimePropagation_t timePropagation, double timeStepReal, double timeStepImag, double time, int64_t batchSize, int32_t numParams, const double* params, const cudensitymatState_t stateIn, cudensitymatState_t stateOut, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatCreateSVDConfig(const cudensitymatHandle_t handle, cudensitymatSVDConfig_t* config) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatDestroySVDConfig(cudensitymatSVDConfig_t config) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatSVDConfigSetAttribute(const cudensitymatHandle_t handle, cudensitymatSVDConfig_t config, cudensitymatSVDConfigAttribute_t attribute, const void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatSVDConfigGetAttribute(const cudensitymatHandle_t handle, const cudensitymatSVDConfig_t config, cudensitymatSVDConfigAttribute_t attribute, void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatCreateEigenDecompositionScopeSplitDMRGConfig(const cudensitymatHandle_t handle, cudensitymatEigenDecompositionScopeSplitDMRGConfig_t* config) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatDestroyEigenDecompositionScopeSplitDMRGConfig(cudensitymatEigenDecompositionScopeSplitDMRGConfig_t config) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatEigenDecompositionScopeSplitDMRGConfigSetAttribute(const cudensitymatHandle_t handle, cudensitymatEigenDecompositionScopeSplitDMRGConfig_t config, cudensitymatEigenDecompositionScopeSplitDMRGConfigAttribute_t attribute, const void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatEigenDecompositionScopeSplitDMRGConfigGetAttribute(const cudensitymatHandle_t handle, const cudensitymatEigenDecompositionScopeSplitDMRGConfig_t config, cudensitymatEigenDecompositionScopeSplitDMRGConfigAttribute_t attribute, void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatCreateEigenDecompositionApproachKrylovConfig(const cudensitymatHandle_t handle, cudensitymatEigenDecompositionApproachKrylovConfig_t* config) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatDestroyEigenDecompositionApproachKrylovConfig(cudensitymatEigenDecompositionApproachKrylovConfig_t config) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatEigenDecompositionApproachKrylovConfigSetAttribute(const cudensitymatHandle_t handle, cudensitymatEigenDecompositionApproachKrylovConfig_t config, cudensitymatEigenDecompositionApproachKrylovConfigAttribute_t attribute, const void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatEigenDecompositionApproachKrylovConfigGetAttribute(const cudensitymatHandle_t handle, const cudensitymatEigenDecompositionApproachKrylovConfig_t config, cudensitymatEigenDecompositionApproachKrylovConfigAttribute_t attribute, void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatCreateEigenDecompositionApproachLinearConfig(const cudensitymatHandle_t handle, cudensitymatEigenDecompositionApproachLinearConfig_t* config) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatDestroyEigenDecompositionApproachLinearConfig(cudensitymatEigenDecompositionApproachLinearConfig_t config) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatEigenDecompositionApproachLinearConfigSetAttribute(const cudensitymatHandle_t handle, cudensitymatEigenDecompositionApproachLinearConfig_t config, cudensitymatEigenDecompositionApproachLinearConfigAttribute_t attribute, const void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatEigenDecompositionApproachLinearConfigGetAttribute(const cudensitymatHandle_t handle, const cudensitymatEigenDecompositionApproachLinearConfig_t config, cudensitymatEigenDecompositionApproachLinearConfigAttribute_t attribute, void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatCreateEigenDecomposition(const cudensitymatHandle_t handle, cudensitymatOperator_t superoperator, int32_t isHermitian, cudensitymatEigenDecompositionSpectrumKind_t spectrumKind, cudensitymatEigenDecompositionScopeKind_t scopeKind, cudensitymatEigenDecompositionApproachKind_t approachKind, cudensitymatEigenDecomposition_t* eigenDecomposition) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatDestroyEigenDecomposition(cudensitymatEigenDecomposition_t eigenDecomposition) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatEigenDecompositionConfigure(const cudensitymatHandle_t handle, cudensitymatEigenDecomposition_t eigenDecomposition, cudensitymatEigenDecompositionAttribute_t attribute, const void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatEigenDecompositionPrepare(const cudensitymatHandle_t handle, cudensitymatEigenDecomposition_t eigenDecomposition, int32_t maxEigenStates, const cudensitymatState_t state, cudensitymatComputeType_t computeType, size_t workspaceSizeLimit, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatEigenDecompositionCompute(const cudensitymatHandle_t handle, cudensitymatEigenDecomposition_t eigenDecomposition, double time, int64_t batchSize, int32_t numParams, const double* params, int32_t numEigenStates, cudensitymatState_t eigenstates[], void* eigenvalues, double* tolerances, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatCreateWorkspace(const cudensitymatHandle_t handle, cudensitymatWorkspaceDescriptor_t* workspaceDescr) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatDestroyWorkspace(cudensitymatWorkspaceDescriptor_t workspaceDescr) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatWorkspaceGetMemorySize(const cudensitymatHandle_t handle, const cudensitymatWorkspaceDescriptor_t workspaceDescr, cudensitymatMemspace_t memSpace, cudensitymatWorkspaceKind_t workspaceKind, size_t* memoryBufferSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatWorkspaceSetMemory(const cudensitymatHandle_t handle, cudensitymatWorkspaceDescriptor_t workspaceDescr, cudensitymatMemspace_t memSpace, cudensitymatWorkspaceKind_t workspaceKind, void* memoryBuffer, size_t memoryBufferSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatWorkspaceGetMemory(const cudensitymatHandle_t handle, const cudensitymatWorkspaceDescriptor_t workspaceDescr, cudensitymatMemspace_t memSpace, cudensitymatWorkspaceKind_t workspaceKind, void** memoryBuffer, size_t* memoryBufferSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatElementaryOperatorAttachBuffer(const cudensitymatHandle_t handle, cudensitymatElementaryOperator_t elemOperator, void* buffer, size_t bufferSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatMatrixOperatorDenseLocalAttachBuffer(const cudensitymatHandle_t handle, cudensitymatMatrixOperator_t matrixOperator, void* buffer, size_t bufferSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatCreateStateAccumulation(const cudensitymatHandle_t handle, cudensitymatStateAccumulation_t* accumulation) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatDestroyStateAccumulation(cudensitymatStateAccumulation_t accumulation) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatStateAccumulationConfigure(const cudensitymatHandle_t handle, cudensitymatStateAccumulation_t accumulation, cudensitymatStateFittingAttribute_t attribute, const void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatStateAccumulationPrepare(const cudensitymatHandle_t handle, cudensitymatStateAccumulation_t accumulation, const cudensitymatState_t stateIn, const cudensitymatState_t stateOut, cudensitymatComputeType_t computeType, size_t workspaceSizeLimit, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatStateAccumulationCompute(const cudensitymatHandle_t handle, cudensitymatStateAccumulation_t accumulation, const cudensitymatState_t stateIn, cudensitymatState_t stateOut, const void* scalingCoefficients, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatCreateStateNorm(const cudensitymatHandle_t handle, cudensitymatStateNorm_t* norm) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatDestroyStateNorm(cudensitymatStateNorm_t norm) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatStateNormPrepare(const cudensitymatHandle_t handle, cudensitymatStateNorm_t norm, const cudensitymatState_t state, cudensitymatComputeType_t computeType, size_t workspaceSizeLimit, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatStateNormCompute(const cudensitymatHandle_t handle, cudensitymatStateNorm_t norm, const cudensitymatState_t state, void* normValue, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatCreateStateTrace(const cudensitymatHandle_t handle, cudensitymatStateTrace_t* trace) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatDestroyStateTrace(cudensitymatStateTrace_t trace) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatStateTracePrepare(const cudensitymatHandle_t handle, cudensitymatStateTrace_t trace, const cudensitymatState_t state, cudensitymatComputeType_t computeType, size_t workspaceSizeLimit, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatStateTraceCompute(const cudensitymatHandle_t handle, cudensitymatStateTrace_t trace, const cudensitymatState_t state, void* traceValue, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatCreateStateInnerProduct(const cudensitymatHandle_t handle, cudensitymatStateInnerProduct_t* innerProduct) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatDestroyStateInnerProduct(cudensitymatStateInnerProduct_t innerProduct) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatStateInnerProductPrepare(const cudensitymatHandle_t handle, cudensitymatStateInnerProduct_t innerProduct, const cudensitymatState_t stateLeft, const cudensitymatState_t stateRight, cudensitymatComputeType_t computeType, size_t workspaceSizeLimit, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatStateInnerProductCompute(const cudensitymatHandle_t handle, cudensitymatStateInnerProduct_t innerProduct, const cudensitymatState_t stateLeft, const cudensitymatState_t stateRight, void* innerProductValue, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatCreateStateScaling(const cudensitymatHandle_t handle, cudensitymatStateScaling_t* scaling) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatDestroyStateScaling(cudensitymatStateScaling_t scaling) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatStateScalingPrepare(const cudensitymatHandle_t handle, cudensitymatStateScaling_t scaling, const cudensitymatState_t state, cudensitymatComputeType_t computeType, size_t workspaceSizeLimit, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cudensitymatStatus_t cudensitymatStateScalingCompute(const cudensitymatHandle_t handle, cudensitymatStateScaling_t scaling, cudensitymatState_t state, const void* scalingCoefficients, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil
