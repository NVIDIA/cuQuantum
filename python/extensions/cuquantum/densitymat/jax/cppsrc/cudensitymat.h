/*
 * Copyright 2024-2026 NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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
 * \brief This file contains all public declarations of the cuDensityMat library.
 */

#pragma once

#include <library_types.h>    // CUDA data types
#include <cuComplex.h>        // CUDA complex numbers
#include <cuda_runtime_api.h> // CUDA runtime API
#include <stdint.h>           // C integer types

// LIBRARY VERSION

#define CUDENSITYMAT_MAJOR 0 //!< cuDensityMat major version.
#define CUDENSITYMAT_MINOR 8 //!< cuDensityMat minor version.
#define CUDENSITYMAT_PATCH 0 //!< cuDensityMat patch version.
#define CUDENSITYMAT_VERSION (CUDENSITYMAT_MAJOR * 10000 + CUDENSITYMAT_MINOR * 100 + CUDENSITYMAT_PATCH) //!< cuDensityMat version encoded as major * 10000 + minor * 100 + patch (the encoding of the value returned by cudensitymatGetVersion()).


// MACRO CONSTANTS

/**
 * \brief Reserved: the maximal length of the name for a user-provided memory pool.
 *
 * \details No API function of this release uses this constant.
 */
#define CUDENSITYMAT_ALLOCATOR_NAME_LEN 64


#if defined(__cplusplus)
#include <cstdint>
#include <cstdio>

extern "C" {
#else
#include <stdint.h>
#include <stdio.h>

#endif // defined(__cplusplus)


// CONSTANTS AND ENUMERATIONS

/**
 * \defgroup constenums Constants and Enumerations
 * \{
 */

/**
 * \brief Return status of the library API functions.
 *
 * \details All library API functions return a status
 * which can take one of the following values.
 */
typedef enum
{
  /** The operation has completed successfully. */
  CUDENSITYMAT_STATUS_SUCCESS                   = 0,
  /** The library is not initialized. */
  CUDENSITYMAT_STATUS_NOT_INITIALIZED           = 1,
  /** Resource allocation failed inside the library. */
  CUDENSITYMAT_STATUS_ALLOC_FAILED              = 3,
  /** An invalid parameter value was passed to a function (normally indicates a user error). */
  CUDENSITYMAT_STATUS_INVALID_VALUE             = 7,
  /** The GPU device is either not ready or the target architecture is not supported. */
  CUDENSITYMAT_STATUS_ARCH_MISMATCH             = 8,
  /** The GPU program failed to execute. This is often caused by a CUDA kernel launch failure on the GPU. */
  CUDENSITYMAT_STATUS_EXECUTION_FAILED          = 13,
  /** An internal library error has occurred. */
  CUDENSITYMAT_STATUS_INTERNAL_ERROR            = 14,
  /** The requested operation is not supported. */
  CUDENSITYMAT_STATUS_NOT_SUPPORTED             = 15,
  /** An error occurred inside a user callback function. */
  CUDENSITYMAT_STATUS_CALLBACK_ERROR            = 16,
  /** A call to the cuBLAS library did not succeed. */
  CUDENSITYMAT_STATUS_CUBLAS_ERROR              = 17,
  /** An unknown CUDA error has occurred. */
  CUDENSITYMAT_STATUS_CUDA_ERROR                = 18,
  /** The provided workspace buffer is insufficient. */
  CUDENSITYMAT_STATUS_INSUFFICIENT_WORKSPACE    = 19,
  /** The CUDA driver version is insufficient. */
  CUDENSITYMAT_STATUS_INSUFFICIENT_DRIVER       = 20,
  /** An error occurred during file I/O. */
  CUDENSITYMAT_STATUS_IO_ERROR                  = 21,
  /** The dynamically linked cuTENSOR library is incompatible. */
  CUDENSITYMAT_STATUS_CUTENSOR_VERSION_MISMATCH = 22,
  /** Drawing GPU device memory from a memory pool is requested, but the memory pool has not been set. */
  CUDENSITYMAT_STATUS_NO_DEVICE_ALLOCATOR       = 23,
  /** A call to the cuTENSOR library did not succeed. */
  CUDENSITYMAT_STATUS_CUTENSOR_ERROR            = 24,
  /** A call to the cuSOLVER library did not succeed. */
  CUDENSITYMAT_STATUS_CUSOLVER_ERROR            = 25,
  /** GPU device memory pool operation failure. */
  CUDENSITYMAT_STATUS_DEVICE_ALLOCATOR_ERROR    = 26,
  /** Distributed communication service failure. */
  CUDENSITYMAT_STATUS_DISTRIBUTED_FAILURE       = 27,
  /** Operation interrupted by the user and cannot recover or complete. */
  CUDENSITYMAT_STATUS_INTERRUPTED               = 28,
  /** A call to the cuTensorNet library did not succeed. */
  CUDENSITYMAT_STATUS_CUTENSORNET_ERROR         = 29,
} cudensitymatStatus_t;

/**
 * \brief Supported compute types.
 *
 * \details The compute type passed to a Prepare function requests the precision of the tensor
 * contractions and tensor decompositions the library performs. It does not change the data type in which
 * quantum states and operators are stored. The default compute type of a data type is
 * ::CUDENSITYMAT_COMPUTE_32F for `CUDA_R_32F` and `CUDA_C_32F`, and ::CUDENSITYMAT_COMPUTE_64F for
 * `CUDA_R_64F` and `CUDA_C_64F`. A Prepare function returns ::CUDENSITYMAT_STATUS_INVALID_VALUE for a
 * compute type which is not an enumerator of this type; every enumerator is accepted for every data type,
 * and an enumerator which is not honored, as described below, is replaced by the default compute type
 * of the data type.
 *
 * A tensor contraction honors the requested compute type if it is listed below for the data type of the
 * contracted tensors and the GPU of the library handle; otherwise it uses the default compute type of that
 * data type. A reduced-precision compute type is a permission: depending on the
 * problem shape and the available workspace, a contraction may still compute at a higher precision.
 * A contraction of the action of an operator on a dense quantum state which cannot be prepared with the
 * requested compute type uses the default compute type of its data type.
 * Honored compute types per data type (minimal GPU architecture in parentheses, otherwise every supported GPU):
 * - `CUDA_R_32F`: 32F, 16F, 16BF, TF32, 3XTF32 (the last three Ampere), 9X16BF (Hopper), 4X16F (Blackwell);
 * - `CUDA_C_32F`: 32F, TF32, 3XTF32 (both Ampere), 9X16BF (Hopper), 4X16F (Blackwell);
 * - `CUDA_R_64F` and `CUDA_C_64F`: 64F, 32F, 64F_FIXEDPOINT_EMULATED (Hopper).
 *
 * Computations on matrix product states: the time propagation, the eigen-decomposition, the operator
 * action on matrix product states and the state accumulation of matrix product states. The compute type
 * governs all tensor contractions, singular value decompositions and QR decompositions of these
 * computations. They honor the requested compute type if it is listed below for the data type of the
 * matrix product states and the GPU of the library handle; otherwise they use the default compute type
 * of that data type.
 * Honored compute types per data type (minimal GPU architecture in parentheses, otherwise every supported GPU):
 * - `CUDA_R_32F` and `CUDA_C_32F`: 32F, 9X16BF (Hopper);
 * - `CUDA_R_64F` and `CUDA_C_64F`: 64F, 64F_FIXEDPOINT_EMULATED (Hopper).
 *
 * The emulated compute types (::CUDENSITYMAT_COMPUTE_9X16BF, ::CUDENSITYMAT_COMPUTE_64F_FIXEDPOINT_EMULATED)
 * permit, but do not guarantee, the use of emulation in the computations.
 * Such a computation which cannot be prepared with an honored emulated compute type (including within
 * the workspace size limit) uses the default compute type of its data type. Its emulated singular value
 * and QR decompositions may allocate device memory outside the workspace provided to the library (they
 * compute with the default compute type of the data type where that allocation fails).
 *
 * Algorithms which require double-precision arithmetic (eigen-spectrum computation,
 * eigen-decomposition) replace every compute type other than ::CUDENSITYMAT_COMPUTE_64F and
 * ::CUDENSITYMAT_COMPUTE_64F_FIXEDPOINT_EMULATED by ::CUDENSITYMAT_COMPUTE_64F.
 *
 * A successful Prepare function which does not honor the requested compute type for the data type
 * of the quantum state logs the reason and the compute type used instead at the hint level (log level 3
 * or higher, set by the environment variable `CUDENSITYMAT_LOG_LEVEL`). A computation which falls back
 * to the default compute type while it is prepared logs the reason at the same level, from the Prepare
 * function or, for the shift-invert DMRG eigen-decomposition, possibly from the Compute function.
 */
typedef enum
{
  CUDENSITYMAT_COMPUTE_16F    = (1U << 0U),  ///< floating-point: 5-bit exponent and 10-bit mantissa (aka half)
  CUDENSITYMAT_COMPUTE_32F    = (1U << 2U),  ///< floating-point: 8-bit exponent and 23-bit mantissa (aka float, single precision)
  CUDENSITYMAT_COMPUTE_64F    = (1U << 4U),  ///< floating-point: 11-bit exponent and 52-bit mantissa (aka double precision)
  CUDENSITYMAT_COMPUTE_16BF   = (1U << 10U), ///< floating-point: 8-bit exponent and 7-bit mantissa (aka bfloat16)
  CUDENSITYMAT_COMPUTE_TF32   = (1U << 12U), ///< floating-point: 8-bit exponent and 10-bit mantissa (aka tensor-float-32)
  CUDENSITYMAT_COMPUTE_3XTF32 = (1U << 13U), ///< floating-point: more precise than TF32, but less precise than float
  CUDENSITYMAT_COMPUTE_9X16BF = (1U << 14U), ///< floating-point: emulated with three bfloat16 values for a total of 23 mantissa bits
  CUDENSITYMAT_COMPUTE_64F_FIXEDPOINT_EMULATED = (1U << 15U), ///< floating-point based on fixed-point emulation up to 79 mantissa bits. The number of retained mantissa bits is computed at runtime to ensure the same or better accuracy than the native floating point representation.
  CUDENSITYMAT_COMPUTE_4X16F  = (1U << 16U), ///< floating-point: emulated with two half-precision values for a total of 23 mantissa bits
} cudensitymatComputeType_t;

/**
 * \brief Supported providers of the distributed communication service.
 */
typedef enum
{
  CUDENSITYMAT_DISTRIBUTED_PROVIDER_NONE    = 0,  ///< No communication service provider (single-GPU execution)
  CUDENSITYMAT_DISTRIBUTED_PROVIDER_MPI     = 1,  ///< MPI communication service
  CUDENSITYMAT_DISTRIBUTED_PROVIDER_NCCL    = 2,  ///< NCCL communication service (experimental)
//CUDENSITYMAT_DISTRIBUTED_PROVIDER_NVSHMEM = 3,  ///< NVSHMEM communication service
} cudensitymatDistributedProvider_t;

/**
 * \brief Supported target devices for user-defined callbacks. 
 */
typedef enum
{
  CUDENSITYMAT_CALLBACK_DEVICE_CPU,  ///< CPU-side callback function
  CUDENSITYMAT_CALLBACK_DEVICE_GPU   ///< GPU-side callback function
} cudensitymatCallbackDevice_t;

/**
 * \brief Supported differentiation directions.
 */
typedef enum
{
//CUDENSITYMAT_DIFFERENTIATION_DIR_FORWARD  = 0,  ///< Forward differentiation
  CUDENSITYMAT_DIFFERENTIATION_DIR_BACKWARD = 1   ///< Backward differentiation
} cudensitymatDifferentiationDir_t;

/**
 * \brief Quantum state purity (pure or mixed state).
 */
typedef enum
{
  CUDENSITYMAT_STATE_PURITY_PURE,  ///< Pure quantum state (aka state-vector)
  CUDENSITYMAT_STATE_PURITY_MIXED  ///< Mixed quantum state (aka density matrix)
} cudensitymatStatePurity_t;

/**
 * \brief Elementary operator sparsity kind.
 */
typedef enum
{
  CUDENSITYMAT_OPERATOR_SPARSITY_NONE          = 0,  ///< No sparsity (dense tensor)
  CUDENSITYMAT_OPERATOR_SPARSITY_MULTIDIAGONAL = 1,  ///< Multi-diagonal sparsity (one or multiple non-zero diagonals)
} cudensitymatElementaryOperatorSparsity_t;

/**
 * \brief Kinds of the operator extreme eigen-spectrum computation.
 */
typedef enum
{
  CUDENSITYMAT_OPERATOR_SPECTRUM_LARGEST = 0,       ///< Compute the largest by magnitude eigen-values of the operator (not supported: cudensitymatCreateOperatorSpectrum() returns CUDENSITYMAT_STATUS_NOT_SUPPORTED)
  CUDENSITYMAT_OPERATOR_SPECTRUM_SMALLEST = 1,      ///< Compute the smallest by magnitude eigen-values of the operator (not supported: cudensitymatCreateOperatorSpectrum() returns CUDENSITYMAT_STATUS_NOT_SUPPORTED)
  CUDENSITYMAT_OPERATOR_SPECTRUM_LARGEST_REAL = 2,  ///< Compute the largest by the real part eigen-values of the operator
  CUDENSITYMAT_OPERATOR_SPECTRUM_SMALLEST_REAL = 3, ///< Compute the smallest by the real part eigen-values of the operator
} cudensitymatOperatorSpectrumKind_t;

/**
 * \brief Configuration options for the operator extreme eigen-spectrum computation.
 *
 * \details All values are `int32_t` (`attributeValueSize = sizeof(int32_t)`); an out-of-range value or a wrong
 * size returns ::CUDENSITYMAT_STATUS_INVALID_VALUE at cudensitymatOperatorSpectrumConfigure().
 */
typedef enum
{
  CUDENSITYMAT_OPERATOR_SPECTRUM_CONFIG_MAX_EXPANSION = 0,  ///< int32_t (> 1): Configures the max ratio of the number of Krylov subspace blocks to the number of requested eigen-pairs (defaults to 5)
  CUDENSITYMAT_OPERATOR_SPECTRUM_CONFIG_MAX_RESTARTS = 1,   ///< int32_t (>= 0): Configures the max number of restarted iterations of the block Krylov algorithm (defaults to 19)
  CUDENSITYMAT_OPERATOR_SPECTRUM_CONFIG_MIN_BLOCK_SIZE = 2, ///< int32_t (> 0): Configures the min block size of the block Krylov algorithm (defaults to 1); the number of eigen-states requested at Compute must be at least this value
} cudensitymatOperatorSpectrumConfig_t;

/**
 * \brief This enum lists supported boundary conditions for supported state factorizations.
 */
typedef enum
{
  CUDENSITYMAT_BOUNDARY_CONDITION_OPEN = 0,     ///< Open boundary condition
//CUDENSITYMAT_BOUNDARY_CONDITION_PERIODIC = 1  ///< Periodic boundary condition
} cudensitymatBoundaryCondition_t;

/**
 * \brief Time propagation scope (full vs split evolution).
 *
 * \details Only the split scope is available: time propagation is supported only for pure quantum states
 * in the matrix product state (MPS) form, through the TDVP split kind.
 */
typedef enum
{
//CUDENSITYMAT_PROPAGATION_SCOPE_FULL = 0,  ///< Full propagation in a single scope
  CUDENSITYMAT_PROPAGATION_SCOPE_SPLIT = 1, ///< Split propagation (e.g., operator splitting)
} cudensitymatTimePropagationScopeKind_t;

/**
 * \brief Eigensolver scope (full vs split decomposition).
 */
typedef enum
{
  CUDENSITYMAT_EIGEN_SCOPE_FULL = 0,  ///< Full-state eigensolver (not supported: cudensitymatEigenDecompositionPrepare() returns CUDENSITYMAT_STATUS_NOT_SUPPORTED)
  CUDENSITYMAT_EIGEN_SCOPE_SPLIT = 1, ///< Split-state eigensolver (e.g., MPS-DMRG)
} cudensitymatEigenDecompositionScopeKind_t;

// /**
//  * \brief Full-scope kind for time propagation.
//  */
// typedef enum
// {
//   CUDENSITYMAT_PROPAGATION_SCOPE_FULL_EXACT = 0, ///< Exact (full) propagation (default for dense states)
// } cudensitymatTimePropagationScopeFullKind_t;

// /**
//  * \brief Full-scope kind for eigen decomposition.
//  */
// typedef enum
// {
//   CUDENSITYMAT_EIGEN_SCOPE_FULL_EXACT = 0, ///< Exact (full) decomposition (default for dense states)
// } cudensitymatEigenDecompositionScopeFullKind_t;

/**
 * \brief Split kind for split-scope propagation.
 */
typedef enum
{
  CUDENSITYMAT_PROPAGATION_SCOPE_SPLIT_TDVP = 0, ///< TDVP-based split propagation (default)
} cudensitymatTimePropagationScopeSplitKind_t;

/**
 * \brief Split kind for split-scope decomposition.
 */
typedef enum
{
  CUDENSITYMAT_EIGEN_SCOPE_SPLIT_DMRG = 0,              ///< DMRG-based split decomposition (default)
  CUDENSITYMAT_EIGEN_SCOPE_SPLIT_SHIFT_INVERT_DMRG = 1, ///< Shift-invert DMRG split decomposition (eigenpair nearest a target energy)
} cudensitymatEigenDecompositionScopeSplitKind_t;

/**
 * \brief Time propagation approach (time integration / exponentiation method).
 */
typedef enum
{
  CUDENSITYMAT_PROPAGATION_APPROACH_KRYLOV = 0,      ///< Krylov subspace method
} cudensitymatTimePropagationApproachKind_t;

/**
 * \brief Eigensolver approach (iterative solver methods).
 */
typedef enum
{
  CUDENSITYMAT_EIGEN_APPROACH_KRYLOV = 0, ///< Krylov subspace (block-Lanczos) eigensolver
  CUDENSITYMAT_EIGEN_APPROACH_LINEAR = 1, ///< Iterative linear solver (currently MINRES)
//CUDENSITYMAT_EIGEN_APPROACH_DAVIDSON = 2, ///< Davidson method
} cudensitymatEigenDecompositionApproachKind_t;

/**
 * \brief Time propagation configuration attributes.
 */
typedef enum
{
  CUDENSITYMAT_PROPAGATION_SPLIT_SCOPE_KIND = 0,        ///< int32_t (cudensitymatTimePropagationScopeSplitKind_t): Split kind
//CUDENSITYMAT_PROPAGATION_FULL_SCOPE_KIND = 1,         ///< int32_t (cudensitymatTimePropagationScopeFullKind_t): Full-scope kind
//CUDENSITYMAT_PROPAGATION_FULL_SCOPE_EXACT_CONFIG = 2, ///< cudensitymatTimePropagationScopeFullExactConfig_t: Full exact-scope configuration
  CUDENSITYMAT_PROPAGATION_SPLIT_SCOPE_TDVP_CONFIG = 3, ///< cudensitymatTimePropagationScopeSplitTDVPConfig_t: TDVP split configuration
  CUDENSITYMAT_PROPAGATION_APPROACH_KRYLOV_CONFIG = 10, ///< cudensitymatTimePropagationApproachKrylovConfig_t: Krylov approach configuration
} cudensitymatTimePropagationAttribute_t;

/**
 * \brief Eigensolver configuration attributes.
 */
typedef enum
{
  CUDENSITYMAT_EIGEN_SPLIT_SCOPE_KIND = 0,           ///< int32_t (cudensitymatEigenDecompositionScopeSplitKind_t): Split kind
//CUDENSITYMAT_EIGEN_FULL_SCOPE_KIND = 1,            ///< int32_t (cudensitymatEigenDecompositionScopeFullKind_t): Full-scope kind
//CUDENSITYMAT_EIGEN_FULL_SCOPE_EXACT_CONFIG = 2,    ///< cudensitymatEigenDecompositionScopeFullExactConfig_t: Full exact-scope configuration
  CUDENSITYMAT_EIGEN_SPLIT_SCOPE_DMRG_CONFIG = 3,    ///< cudensitymatEigenDecompositionScopeSplitDMRGConfig_t: DMRG split configuration (shared by the DMRG and shift-invert DMRG split kinds)
  CUDENSITYMAT_EIGEN_APPROACH_KRYLOV_CONFIG = 10,    ///< cudensitymatEigenDecompositionApproachKrylovConfig_t: Krylov approach configuration
  CUDENSITYMAT_EIGEN_APPROACH_LINEAR_CONFIG = 11,    ///< cudensitymatEigenDecompositionApproachLinearConfig_t: Linear-solver approach configuration
} cudensitymatEigenDecompositionAttribute_t;

// /**
//  * \brief Configuration attributes for full exact-scope propagation.
//  */
// typedef enum
// {
// } cudensitymatTimePropagationScopeFullExactConfigAttribute_t;

// /**
//  * \brief Configuration attributes for full exact-scope eigensolver.
//  */
// typedef enum
// {
// } cudensitymatEigenDecompositionScopeFullExactConfigAttribute_t;

/**
 * \brief Configuration attributes for Krylov-subspace time propagation method.
 *
 * \details `attributeSize` must equal the size of the attribute type; an out-of-range value or a wrong
 * size returns ::CUDENSITYMAT_STATUS_INVALID_VALUE at cudensitymatTimePropagationApproachKrylovConfigSetAttribute().
 */
typedef enum
{
  CUDENSITYMAT_PROPAGATION_APPROACH_KRYLOV_TOLERANCE = 0,         ///< double (>= 0): Convergence tolerance on the Krylov error estimate of each local exponential (default: 0, which means the machine epsilon of the quantum state data type)
  CUDENSITYMAT_PROPAGATION_APPROACH_KRYLOV_MAX_DIM = 1,           ///< int32_t (> 0): Maximum Krylov subspace dimension (default: 30)
  CUDENSITYMAT_PROPAGATION_APPROACH_KRYLOV_MIN_BETA = 2,
  ///< double (>= 0): Minimum threshold for off-diagonal Hessenberg element h_{m+1,m}
  ///< before Krylov residual normalization; values below this indicate linear
  ///< dependence or numerical breakdown. The effective threshold is the largest of
  ///< the configured value, the machine epsilon of the state data type, and 1e-10
  ///< (default: 0).
  CUDENSITYMAT_PROPAGATION_APPROACH_KRYLOV_ADAPTIVE_STEP_SIZE = 3 ///< int32_t (0 or 1): Enable adaptive step size control (0=disabled, 1=enabled, default: 1). When enabled, a local exponential whose Krylov error estimate exceeds the tolerance is computed in smaller sub-steps (the sub-step is halved until the estimate meets the tolerance) which together cover the requested time step. When disabled, each local exponential is computed in one step; an error estimate above the tolerance does not fail the call and is reported at log level 3 (`CUDENSITYMAT_LOG_LEVEL`).
} cudensitymatTimePropagationApproachKrylovConfigAttribute_t;

/**
 * \brief Configuration attributes for Krylov-subspace eigensolver method.
 *
 * \note CUDENSITYMAT_EIGEN_APPROACH_KRYLOV_MAX_DIM is a blocks-to-eigenpairs ratio (default 5), not an absolute subspace dim like the same-named time-propagation attribute (default 30).
 *
 * \note All values are `int32_t` (`attributeSize = sizeof(int32_t)`); an out-of-range value or a wrong size returns
 * ::CUDENSITYMAT_STATUS_INVALID_VALUE at cudensitymatEigenDecompositionApproachKrylovConfigSetAttribute().
 */
typedef enum
{
  CUDENSITYMAT_EIGEN_APPROACH_KRYLOV_MAX_DIM = 0,                ///< int32_t (> 1): Configures the max ratio of the number of Krylov subspace blocks to the number of requested eigen-pairs (default: 5)
  CUDENSITYMAT_EIGEN_APPROACH_KRYLOV_MAX_RESTARTS = 1,           ///< int32_t (>= 0): Configures the max number of restarted iterations of the block Krylov algorithm (default: 19)
  CUDENSITYMAT_EIGEN_APPROACH_KRYLOV_MIN_BLOCK_SIZE = 2,         ///< int32_t (> 0): Configures the min block size of the block Krylov algorithm (default: 1)
} cudensitymatEigenDecompositionApproachKrylovConfigAttribute_t;

/**
 * \brief Configuration attributes for TDVP time propagation method.
 *
 * \details `attributeSize` must equal the size of the attribute type (::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise).
 */
typedef enum
{
  CUDENSITYMAT_PROPAGATION_SPLIT_SCOPE_TDVP_ORDER = 0,                    ///< int32_t: Order of TDVP sweeps. Only order 2 is currently supported (default: 2); cudensitymatTimePropagationScopeSplitTDVPConfigSetAttribute() accepts any value, and cudensitymatTimePropagationPrepare() returns CUDENSITYMAT_STATUS_NOT_SUPPORTED for other values.
  CUDENSITYMAT_PROPAGATION_SPLIT_SCOPE_TDVP_NUM_SITES = 1,                ///< int32_t: Number of neighboring sites updated together (1 or 2; default: 1). At SetAttribute, values >= 3 return CUDENSITYMAT_STATUS_NOT_SUPPORTED and non-positive values return CUDENSITYMAT_STATUS_INVALID_VALUE.
  CUDENSITYMAT_PROPAGATION_SPLIT_SCOPE_TDVP_SVD_CONFIG = 2,               ///< cudensitymatSVDConfig_t: SVD truncation configuration, passed as a pointer to a variable holding a valid SVD configuration handle (`attributeSize = sizeof(cudensitymatSVDConfig_t)`) and copied by value. Used only by two-site updates (NUM_SITES = 2). It cannot be read back: cudensitymatTimePropagationScopeSplitTDVPConfigGetAttribute() returns CUDENSITYMAT_STATUS_INVALID_VALUE for it.
} cudensitymatTimePropagationScopeSplitTDVPConfigAttribute_t;

/**
 * \brief Configuration attributes for DMRG eigensolver method.
 *
 * \details `attributeSize` must equal the size of the attribute type; an out-of-range value or a wrong
 * size returns ::CUDENSITYMAT_STATUS_INVALID_VALUE at cudensitymatEigenDecompositionScopeSplitDMRGConfigSetAttribute(),
 * unless stated otherwise.
 */
typedef enum
{
  CUDENSITYMAT_EIGEN_SPLIT_SCOPE_DMRG_NUM_SITES = 0,                       ///< int32_t: Number of neighboring MPS sites updated in each local solve (1 or 2; default: 1). SetAttribute returns CUDENSITYMAT_STATUS_INVALID_VALUE for values <= 0 and CUDENSITYMAT_STATUS_NOT_SUPPORTED for values > 2.
  CUDENSITYMAT_EIGEN_SPLIT_SCOPE_DMRG_SVD_CONFIG = 1,                      ///< cudensitymatSVDConfig_t: SVD truncation configuration for 2-site updates, passed as a pointer to a variable holding a valid SVD configuration handle (`attributeSize = sizeof(cudensitymatSVDConfig_t)`) and copied by value
  CUDENSITYMAT_EIGEN_SPLIT_SCOPE_DMRG_MAX_SWEEPS = 2,                      ///< int32_t (> 0): Maximum number of full L-R-L sweeps (default: 20); for shift-invert, the number of fitting sweeps for each inverse application
  CUDENSITYMAT_EIGEN_SPLIT_SCOPE_DMRG_ENERGY_TOLERANCE = 3,                ///< double (finite, >= 0): Convergence threshold on the change in energy between consecutive sweeps for ground-state DMRG or on the change of the Rayleigh quotient between consecutive outer power iterations for shift-invert DMRG (default: 1e-10)
  CUDENSITYMAT_EIGEN_SPLIT_SCOPE_DMRG_MAX_POWER_ITERATIONS = 4,            ///< int32_t (> 0): Maximum number of outer power iterations on (H - sigma)^{-1} for the shift-invert DMRG split kind; ignored by the ground-state DMRG split kind (default: 10)
} cudensitymatEigenDecompositionScopeSplitDMRGConfigAttribute_t;

/**
 * \brief Configuration attributes for the iterative linear solver (currently MINRES).
 */
typedef enum
{
  CUDENSITYMAT_EIGEN_APPROACH_LINEAR_MAX_ITERATIONS = 0, ///< int32_t (> 0, `attributeSize = sizeof(int32_t)`): Maximum number of iterations for the local linear solve (default: 200). The per-site solve convergence tolerance is supplied at Compute time via the in/out tolerances[] argument, not as a config attribute.
} cudensitymatEigenDecompositionApproachLinearConfigAttribute_t;

/**
 * \brief State-fitting scope (full vs split fitting).
 */
typedef enum
{
  CUDENSITYMAT_FITTING_SCOPE_FULL  = 0, ///< Full-state fitting (default for dense states)
  CUDENSITYMAT_FITTING_SCOPE_SPLIT = 1, ///< Split-state fitting (e.g., MPS)
} cudensitymatStateFittingScopeKind_t;

// /**
//  * \brief Full-scope kind for state fitting.
//  */
// typedef enum
// {
//   CUDENSITYMAT_FITTING_SCOPE_FULL_EXACT = 0, ///< Exact (full) fitting (default for dense states)
// } cudensitymatStateFittingScopeFullKind_t;

/**
 * \brief Split kind for split-scope state fitting.
 */
typedef enum
{
  CUDENSITYMAT_FITTING_SCOPE_SPLIT_ALS   = 0, ///< Variational ALS fitting (default)
//CUDENSITYMAT_FITTING_SCOPE_SPLIT_ZIPUP = 1, ///< Zip-up (not implemented)
} cudensitymatStateFittingScopeSplitKind_t;

/**
 * \brief State-fitting approach.
 */
typedef enum
{
  CUDENSITYMAT_FITTING_APPROACH_LINSOLVE = 0, ///< LinSolve approach (default)
} cudensitymatStateFittingApproachKind_t;

/**
 * \brief State-fitting configuration attributes.
 */
typedef enum
{
  CUDENSITYMAT_FITTING_SPLIT_SCOPE_KIND = 0,             ///< int32_t (cudensitymatStateFittingScopeSplitKind_t): Split kind
//CUDENSITYMAT_FITTING_FULL_SCOPE_KIND = 1,              ///< int32_t (cudensitymatStateFittingScopeFullKind_t): Full-scope kind
//CUDENSITYMAT_FITTING_FULL_SCOPE_EXACT_CONFIG = 2,      ///< cudensitymatStateFittingScopeFullExactConfig_t: Full exact-scope configuration
  CUDENSITYMAT_FITTING_SPLIT_SCOPE_ALS_CONFIG = 3,       ///< cudensitymatStateFittingScopeSplitALSConfig_t: ALS state-fitting split-scope configuration
  CUDENSITYMAT_FITTING_APPROACH_LINSOLVE_CONFIG = 10,   ///< cudensitymatStateFittingApproachLinSolveConfig_t: LinSolve state-fitting approach configuration
} cudensitymatStateFittingAttribute_t;

/**
 * \brief Configuration attributes for the variational ALS split-scope state-fitting configuration.
 *
 * \details DMRG-style sweep-to-sweep convergence. The fitting minimizes the squared residual norm
 * `||target - stateOut||^2`. Its stop criterion is the relative change of the squared norm `n(k)` of the fitted
 * output state between consecutive sweeps: the fitting stops after the first sweep k >= 2 with
 * `|n(k) - n(k-1)| / max(n(k-1), eps) < tolerance` (eps being the machine epsilon of double precision), or after
 * the maximum number of sweeps; reaching the maximum number of sweeps is not an error.
 * In this release, the ALS fitting updates one site at a time. `attributeSize` must equal the size of the
 * attribute type; an out-of-range value or a wrong size returns ::CUDENSITYMAT_STATUS_INVALID_VALUE at
 * cudensitymatStateFittingScopeSplitALSConfigSetAttribute().
 */
typedef enum
{
  CUDENSITYMAT_FITTING_SPLIT_SCOPE_ALS_NUM_SITES  = 0,   ///< int32_t (> 0): Number of sites jointly updated per local solve (default: 1). Split-scope operator actions and state accumulations of MPS states currently support only 1; other values are rejected at Prepare with CUDENSITYMAT_STATUS_NOT_SUPPORTED.
  CUDENSITYMAT_FITTING_SPLIT_SCOPE_ALS_SVD_CONFIG = 1,   ///< cudensitymatSVDConfig_t: SVD truncation configuration, passed as a pointer to a variable holding a valid SVD configuration handle (`attributeSize = sizeof(cudensitymatSVDConfig_t)`; default: cudensitymatSVDConfig_t defaults). Copied by value; see \ref svdConfigAPI. Reserved for multi-site updates: it is not consulted by the one-site fitting of this release.
  CUDENSITYMAT_FITTING_SPLIT_SCOPE_ALS_MAX_SWEEPS = 2,   ///< int32_t (> 0): Maximum number of full forward+backward sweeps (default: 20)
  CUDENSITYMAT_FITTING_SPLIT_SCOPE_ALS_TOLERANCE  = 3,   ///< double (finite, >= 0): Tolerance on the relative sweep-to-sweep change of the squared norm of the fitted state (see above; default: 1e-10). A negative value returns CUDENSITYMAT_STATUS_INVALID_VALUE at SetAttribute; a non-finite value is rejected with CUDENSITYMAT_STATUS_INVALID_VALUE by cudensitymatStateAccumulationConfigure(), whereas the split-scope operator action currently rejects only NaN (at cudensitymatOperatorActionPrepare() or cudensitymatOperatorActionCompute()) and accepts +Inf.
} cudensitymatStateFittingScopeSplitALSConfigAttribute_t;

/**
 * \brief Configuration attributes for the LinSolve state-fitting approach.
 *
 * \details Approach-level knobs that control canonical-form (gauge) management
 * during variational state fitting; independent of split-vs-full scope and of
 * the chosen split-kind algorithm. The LinSolve configuration is accepted only by
 * cudensitymatOperatorActionConfigure(); its attribute currently has no effect.
 */
typedef enum
{
  CUDENSITYMAT_FITTING_APPROACH_LINSOLVE_TOLERANCE = 0, ///< double (>= 0, `attributeSize = sizeof(double)`): Orthonormality residual tolerance for canonicalized site tensors (default: 0, which means the machine epsilon of double precision). Reserved: the value is currently validated and stored but has no effect on any computation.
} cudensitymatStateFittingApproachLinSolveConfigAttribute_t;

// /**
//  * \brief Post-compute info attributes for time propagation.
//  *
//  * \details Returned by `cudensitymatTimePropagationGetInfo` after a successful
//  * `cudensitymatTimePropagationCompute`. Reflect diagnostics from the most
//  * recent compute call.
//  */
// typedef enum
// {
//   CUDENSITYMAT_PROPAGATION_LAST_KRYLOV_DIM = 0, 
// } cudensitymatTimePropagationInfoAttribute_t;

// /**
//  * \brief Post-compute info attributes for eigen-decomposition.
//  *
//  * \details Returned by `cudensitymatEigenDecompositionGetInfo` after a
//  * successful `cudensitymatEigenDecompositionCompute`. Reflect diagnostics
//  * from the most recent compute call.
//  */
// typedef enum
// {
//   CUDENSITYMAT_EIGEN_NUM_RESTARTS = 0, 
//   CUDENSITYMAT_EIGEN_KRYLOV_DIM = 1,
// } cudensitymatEigenDecompositionInfoAttribute_t;

/**
 * \brief SVD configuration attributes.
 *
 * \details `attributeSize` must equal the size of the attribute type; an out-of-range value or a wrong size
 * returns ::CUDENSITYMAT_STATUS_INVALID_VALUE at cudensitymatSVDConfigSetAttribute().
 */
typedef enum
{
  CUDENSITYMAT_SVD_CONFIG_ABS_CUTOFF = 0,              ///< double (finite, >= 0): Absolute singular value cutoff (default: 1e-16)
  CUDENSITYMAT_SVD_CONFIG_REL_CUTOFF = 1,              ///< double (finite, >= 0): Relative singular value cutoff (default: 1e-14)
  CUDENSITYMAT_SVD_CONFIG_DISCARDED_WEIGHT_CUTOFF = 2, ///< double (finite, >= 0): Maximum cumulative discarded weight (default: 0.0)
  CUDENSITYMAT_SVD_CONFIG_MAX_EXTENT = 3,              ///< int64_t (>= 0): Upper bound on the number of singular values retained, applied alongside the cutoff thresholds; the most restrictive criterion wins (default: 0 = no count limit). For two-site TDVP and two-site ground-state DMRG, a nonzero value must be at least every current bond extent of the MPS state (cudensitymatTimePropagationPrepare() and cudensitymatEigenDecompositionPrepare() return CUDENSITYMAT_STATUS_INVALID_VALUE otherwise).
} cudensitymatSVDConfigAttribute_t;

/**
 * \brief Kinds of the operator eigen-spectrum computation.
 */
typedef enum
{
  CUDENSITYMAT_EIGEN_SPECTRUM_LARGEST = 0,       ///< Compute the largest by magnitude eigen-values of the operator
  CUDENSITYMAT_EIGEN_SPECTRUM_SMALLEST = 1,      ///< Compute the smallest by magnitude eigenvalues; for shift-invert DMRG, select the smallest |E - sigma| using the Compute target
  CUDENSITYMAT_EIGEN_SPECTRUM_LARGEST_REAL = 2,  ///< Compute the largest by the real part eigen-values of the operator
  CUDENSITYMAT_EIGEN_SPECTRUM_SMALLEST_REAL = 3, ///< Compute the smallest by the real part eigen-values of the operator
} cudensitymatEigenDecompositionSpectrumKind_t;

/** 
 * \brief Memory spaces for workspace buffer allocation.
 */
typedef enum
{
  CUDENSITYMAT_MEMSPACE_DEVICE = 0,  ///< Device memory space (GPU)
  CUDENSITYMAT_MEMSPACE_HOST   = 1,  ///< Host memory space (CPU)
} cudensitymatMemspace_t;

/**
 * \brief Kinds of workspace memory buffers.
 */
typedef enum
{
  CUDENSITYMAT_WORKSPACE_SCRATCH = 0,  ///< Scratch workspace memory
//CUDENSITYMAT_WORKSPACE_CACHE   = 1,  ///< Cache workspace memory (must stay valid with unmodified content until all referencing operations are completed)
} cudensitymatWorkspaceKind_t;

/** \} end constenums */


// TYPES AND STRUCTURES

/**
 * \defgroup typestructs Types and Data Structures
 * \{
 */

/**
 * \brief Opaque data structure holding the library context (context handle).
 *
 * \details Context handle holds the library context (device properties, system information, etc.).
 * A context handle must be initialized prior and destroyed after any other library API call
 * using the `cudensitymatCreate` and `cudensitymatDestroy` API functions, respectively.
 */
typedef void * cudensitymatHandle_t;

/**
 * \brief Opaque data structure holding the quantum state representation.
 *
 * \details A quantum state is defined by its purity (pure or mixed),
 * shape (specification of all quantum degrees of freedom), numerical
 * representation (dense tensor or sparse tensor), structural
 * compression (full or factorized tensor), forced symmetries (if any), etc.
 *
 * \note Each quantum degree of freedom is represented by a vector space
 * of some dimension. The full quantum state lives in a tensor product space
 * constructed from the vector spaces associated with the given quantum
 * degrees of freedom.
 */
typedef void * cudensitymatState_t;

/**
 * \brief Opaque data structure representing an elementary tensor operator
 * (or their batch) acting on a single or multiple quantum degrees of freedom.
 */
typedef void * cudensitymatElementaryOperator_t;

/**
 * \brief Opaque data structure representing a full operator matrix
 * (or their batch) acting on all quantum degrees of freedom.
 */
typedef void * cudensitymatMatrixOperator_t;

/**
 * \brief Opaque data structure representing a matrix product operator (MPO)
 * acting on a subset of quantum degrees of freedom (MPOs cannot be batched).
 */
typedef void * cudensitymatMatrixProductOperator_t;

/**
 * \brief Opaque data structure representing an operator term acting on
 * quantum degrees of freedom from either side (for a mixed quantum state
 * it can act either from the ket side or from the bra side whereas
 * for a pure quantum state it can only act from one side).
 *
 * \details Generally, an operator term is defined as a sum of components,
 * where each component is either a product of elementary tensor operators
 * or a full matrix operator, with some scalar coefficient. The sum may
 * contain one or more such components. Each product of elementary tensor
 * operators may consist of one or more elementary tensor operators, or
 * contain no elementary tensor operators at all, representing an identity.
 */
typedef void * cudensitymatOperatorTerm_t;

/**
 * \brief Opaque data structure representing a composite operator (collection
 * of operator terms with some scalar coefficients) acting on quantum degrees
 * of freedom from either side.
 */
typedef void * cudensitymatOperator_t;

/**
 * \brief Opaque data structure representing a collective r.h.s. action of a given
 * number of composite operators on the corresponding number of input quantum states,
 * producing an update to a single output quantum state (when the actual computation
 * is performed).
 *
 * \details This data structure allows specification of a collective operator action
 * where both the operators and the input quantum states may be different in each
 * operator action pair. The action pair is defined as an operator acting on an input
 * quantum state, producing an update to a given output quantum state for all action pairs.
 */
typedef void * cudensitymatOperatorAction_t;

/**
 * \brief Opaque data structure representing a prepared accumulation of a quantum state
 * into another quantum state of the same representation: stateOut = stateOut + alpha * stateIn.
 *
 * \details The state accumulation object holds its configuration and, after a successful
 * preparation, the description of the prepared quantum states. Unlike the workspace-free
 * `cudensitymatStateComputeAccumulation`, it also accumulates quantum states represented
 * as matrix product states (MPS).
 */
typedef void * cudensitymatStateAccumulation_t;

/**
 * \brief Opaque data structure specifying the operator expectation value computation.
 *
 * \details This data structure encapsulates the desired operator for which it
 * will be able to compute the expectation value over a specified quantum state.
 */
typedef void * cudensitymatExpectation_t;

/**
 * \brief Opaque data structure specifying the operator eigen-spectrum computation.
 *
 * \details This data structure encapsulates the desired operator for which it
 * will be able to compute its extreme eigen-spectrum.
 */
typedef void * cudensitymatOperatorSpectrum_t;

/**
 * \brief Opaque data structure representing a prepared computation of the squared norm of a quantum state.
 *
 * \details The state norm object holds, after a successful preparation, the description of the prepared
 * quantum state. Unlike the workspace-free `cudensitymatStateComputeNorm`, it also computes the squared
 * norm of quantum states represented as matrix product states (MPS).
 */
typedef void * cudensitymatStateNorm_t;

/**
 * \brief Opaque data structure representing a prepared computation of the trace of a quantum state.
 *
 * \details The state trace object holds, after a successful preparation, the description of the prepared
 * quantum state. Unlike the workspace-free `cudensitymatStateComputeTrace`, it also computes the trace
 * of quantum states represented as matrix product states (MPS).
 */
typedef void * cudensitymatStateTrace_t;

/**
 * \brief Opaque data structure representing a prepared computation of the inner product of two quantum states.
 *
 * \details The state inner product object holds, after a successful preparation, the description of the
 * prepared quantum states. Unlike the workspace-free `cudensitymatStateComputeInnerProduct`, it also computes
 * the inner product of quantum states represented as matrix product states (MPS).
 */
typedef void * cudensitymatStateInnerProduct_t;

/**
 * \brief Opaque data structure representing a prepared multiplication of a quantum state by a scalar.
 *
 * \details The state scaling object holds, after a successful preparation, the description of the prepared
 * quantum state. Unlike the workspace-free `cudensitymatStateComputeScaling`, it also scales quantum states
 * represented as matrix product states (MPS).
 */
typedef void * cudensitymatStateScaling_t;

/**
 * \brief Opaque data structure describing a workspace memory buffer.
 */
typedef void * cudensitymatWorkspaceDescriptor_t;

/**
 * \brief Opaque data structure representing time propagation
 * of a quantum state under the action of a super-linear map.
 */
typedef void * cudensitymatTimePropagation_t;

/**
 * \brief Opaque data structure representing eigen-decomposition
 * of a super-linear map.
 */
typedef void * cudensitymatEigenDecomposition_t;

/**
 * \brief Opaque data structure holding Krylov-subspace propagation configuration.
 *
 * \details This configuration object controls the Krylov subspace expansion
 * used for computing matrix exponential action during time propagation.
 */
typedef void * cudensitymatTimePropagationApproachKrylovConfig_t;

/**
 * \brief Opaque data structure holding Krylov-subspace eigensolver configuration.
 *
 * \details This configuration object controls the Krylov subspace expansion
 * used for computing the eigen-spectrum during eigensolve.
 */
typedef void * cudensitymatEigenDecompositionApproachKrylovConfig_t;

// /**
//  * \brief Opaque data structure holding Full-scope propagation configuration.
//  */
// typedef void * cudensitymatTimePropagationScopeFullExactConfig_t;

// /**
//  * \brief Opaque data structure holding Full-scope eigensolver configuration.
//  */
// typedef void * cudensitymatEigenDecompositionScopeFullExactConfig_t;

/**
 * \brief Opaque data structure holding TDVP propagation configuration.
 *
 * \details This configuration object controls the TDVP time propagation
 * method and its associated configuration.
 */
typedef void * cudensitymatTimePropagationScopeSplitTDVPConfig_t;

/**
 * \brief Opaque data structure holding DMRG eigensolver configuration.
 *
 * \details This configuration object controls the DMRG eigensolver method
 * and its associated configuration.
 */
typedef void * cudensitymatEigenDecompositionScopeSplitDMRGConfig_t;

/**
 * \brief Opaque data structure holding the iterative linear-solver configuration.
 *
 * \details This configuration object stores the iteration cap for the iterative
 * linear solver; the solve tolerance is supplied to Compute.
 */
typedef void * cudensitymatEigenDecompositionApproachLinearConfig_t;

/**
 * \brief Opaque data structure holding variational ALS configuration
 * for split-scope state fitting on a factorized (e.g., MPS) quantum state.
 *
 * \details This configuration object controls the variational ALS fitting
 * algorithm used to fit a target factorized quantum state. The same object
 * can be attached to any API surface that performs split-scope state fitting
 * via ALS through the `CUDENSITYMAT_FITTING_SPLIT_SCOPE_ALS_CONFIG`
 * attribute slot.
 */
typedef void * cudensitymatStateFittingScopeSplitALSConfig_t;

/**
 * \brief Opaque data structure holding LinSolve state-fitting
 * approach configuration.
 *
 * \details Approach-level configuration that controls canonical-form (gauge)
 * management during variational state fitting. Independent of split-vs-full
 * scope and of the chosen split-kind algorithm; attached via the
 * `CUDENSITYMAT_FITTING_APPROACH_LINSOLVE_CONFIG` attribute slot of
 * cudensitymatOperatorActionConfigure() (cudensitymatStateAccumulationConfigure() does not accept it).
 * Its attribute currently has no effect on any computation.
 */
typedef void * cudensitymatStateFittingApproachLinSolveConfig_t;

/**
 * \brief Opaque data structure holding SVD truncation configuration.
 *
 * \details This configuration object controls SVD truncation parameters
 * used by algorithms that decompose tensors via SVD (two-site TDVP and
 * two-site DMRG). Algorithm-agnostic: a single instance
 * can be attached to a TDVP configuration, a DMRG configuration, or a state-fitting
 * split-scope ALS configuration (where it is not consulted by the one-site fitting of
 * this release) via the corresponding SVD-config attribute slot.
 */
typedef void * cudensitymatSVDConfig_t;

// /**
//  * \brief Explicit data structure specifying a given time interval or time range.
//  *
//  * \details The time interval bounds are specified by two doubles,
//  * timeStart and timeFinish. The explicit time range, that is, the
//  * sequence of time points within the requested time interval can be
//  * generated by either setting a time step or providing explicit
//  * time points manually via a C array of doubles.
//  *
//  * \note Providing explicit time points (numPoints > 0)
//  * overrides the timeStep value.
//  */
// typedef struct
// {
//   double timeStart;       ///< Start time
//   double timeFinish;      ///< Finish time
//   double timeStep;        ///< Time step (zero value means undefined)
//   int64_t numPoints;      ///< (Optional) Number of explicit time points inside the [timeStart:timeFinish] interval, 0 otherwise
//   const double * points;  ///< (Optional) Ordered array with explicit time points inside the [timeStart:timeFinish] interval, NULL otherwise
// } cudensitymatTimeRange_t;

/**
 * \brief Explicit data structure for storing an inter-process communicator in a type-erased form.
 *
 * \details The library passes this structure to the entries of the distributed communication service
 * plugin (see ::cudensitymatDistributedInterface_t). It holds the library's copy of the communicator object
 * passed to cudensitymatResetDistributedConfiguration().
 */
typedef struct {
  void * commPtr;   ///< pointer to the communicator object (`MPI_Comm` for the MPI plugin, `ncclComm_t` for the NCCL plugin)
  size_t commSize;  ///< size of the communicator object in bytes
} cudensitymatDistributedCommunicator_t;

/**
 * \brief Opaque handle of a distributed communication request, created and owned by the distributed
 * communication service plugin (see ::cudensitymatDistributedInterface_t).
 */
typedef void * cudensitymatDistributedRequest_t;

/** \} end typestructs */


// USER-DEFINED FUNCTION SIGNATURES

/**
 * \brief External CPU/GPU callback function returning a batch of scalar
 * coefficients, including a special case of batch size one (single scalar).
 *
 * \details An external user-provided scalar callback function can be
 * registered with the library for deferred invocation at a given point
 * of time: Given the time value and a (batched) array of real parameter values,
 * which parameterize a (batched) quantum operator, it will fill in a batch
 * of scalar coefficients used for defining the (batched) quantum operator.
 * Batch size one corresponds to a single instance (no batching).
 *
 * Invocation contract (common to all callback types):
 * - Callbacks are invoked by the Compute functions which evaluate the operator (operator action, aggregate
 *   operator action, backward differentiation of the operator action, expectation value, eigen-spectrum,
 *   time propagation, eigen-decomposition), at the time
 *   value passed to Compute, on every call (also when the time and the parameters are unchanged). Prepare
 *   functions never invoke callbacks. A tensor callback is invoked once per Compute call for each elementary
 *   operator, full matrix operator, or MPO site tensor it is attached to; a coefficient callback is invoked
 *   once per occurrence of its operator product or operator term in the computed operator(s) (for example,
 *   twice if the same operator term is appended twice).
 * - A CPU callback (::CUDENSITYMAT_CALLBACK_DEVICE_CPU) receives host pointers to library-owned temporary
 *   copies of `params` and of the output storage, which are valid only during the call; the library
 *   synchronizes the CUDA stream to make these copies and transfers the output back after the call.
 *   A Compute call which invokes a CPU callback therefore blocks the host.
 * - A GPU callback (::CUDENSITYMAT_CALLBACK_DEVICE_GPU) receives the user-provided GPU-accessible `params`
 *   and GPU-accessible output storage, and must enqueue all of its GPU work on `stream`; the library orders
 *   its subsequent work after it on `stream` without synchronizing.
 * - The callback returns 0 on success. A nonzero return value makes the Compute call return
 *   ::CUDENSITYMAT_STATUS_CALLBACK_ERROR.
 *
 * A scalar callback of a non-batched coefficient receives `batchSize` = 1 (`params` still points to the
 * beginning of the full `params[numParams, batchSize]` array, so only its first column is meaningful);
 * for such a coefficient, a GPU callback is followed by a synchronization of `stream` because the library
 * reads the value back to the host. The callback writes `batchSize` complex values of data type `CUDA_C_64F`
 * (`cuDoubleComplex`). The total coefficient is the product of the static coefficient and the callback value;
 * for a real data type of the quantum state, the imaginary parts of the static coefficient and of the callback
 * value are ignored (the total coefficient is the product of their real parts).
 *
 * \param[in] time Time value.
 * \param[in] batchSize User-defined batch size (>=1).
 * \param[in] numParams Number of external real parameters the full operator depends on.
 * \param[in] params F-ordered 2d-array of user-defined real parameter values: `params[numParams, batchSize]`
 * (a host pointer for a CPU callback, the user-provided GPU-accessible pointer for a GPU callback).
 * \param[in] dataType Data type of the returned scalar(s), which is always `CUDA_C_64F`.
 * \param[out] scalarStorage Pointer to the array storage of length `batchSize` (a host pointer for a CPU
 * callback, a GPU-accessible pointer for a GPU callback).
 * \param[in] stream CUDA stream.
 * \return int32_t Error code (0 on success).
 */
typedef int32_t (*cudensitymatScalarCallback_t) (double time,
                                                 int64_t batchSize,
                                                 int32_t numParams,
                                                 const double * params,
                                                 cudaDataType_t dataType,
                                                 void * scalarStorage,
                                                 cudaStream_t stream);

/**
 * \brief External CPU/GPU callback function returning a batch of tensors,
 * including a special case of batch size one (single tensor).
 *
 * \details An external user-provided tensor callback function can be
 * registered with the library for deferred invocation at a given point
 * of time: Given the time value and a (batched) array of real parameter values,
 * which parameterize a (batched) quantum operator, it will fill in a batch
 * of tensors used for representing the (batched) quantum operator.
 * Batch size one corresponds to a single instance (no batching).
 *
 * \note A tensor callback function fills in a (batched) dense array
 * which represents a (batched) elementary tensor operator with its
 * specific sparsity kind:
 *  - CUDENSITYMAT_OPERATOR_SPARSITY_NONE:
 *      The returned dense array has exactly the same shape
 *      as the elementary tensor operator itself;
 *  - CUDENSITYMAT_OPERATOR_SPARSITY_MULTIDIAGONAL:
 *      The returned dense array has shape [N,M],
 *      where N is the dimension of the matrix of the elementary tensor operator,
 *      while M is the number of non-zero diagonals of that matrix,
 *      padded with trailing zeros to the full matrix dimension.
 *  In both cases, the batch mode is appended at the end (most senior mode).
 *
 * \details The invocation contract of ::cudensitymatScalarCallback_t applies. A tensor callback of a
 * non-batched elementary operator, full matrix operator, or MPO site tensor receives `batchSize` = 1 (only
 * the first column of `params` is meaningful to it). The callback receives the data type of the operator and
 * overwrites the whole tensor storage: for a GPU callback, the storage is the operator's own GPU buffer;
 * for a CPU callback, it is a host copy of that buffer which the library copies back to the GPU buffer
 * after the call.
 *
 * \param[in] sparsity Elementary tensor operator sparsity kind.
 * \param[in] numModes Number of modes in the returned tensor (without the batch mode).
 * Only even-rank tensors are supported, where the first half of the modes
 * are the ket modes, and the second half are the bra modes.
 * \param[in] modeExtents Mode extents of the returned tensor (without the batch mode).
 * \param[in] diagonalOffsets For CUDENSITYMAT_OPERATOR_SPARSITY_MULTIDIAGONAL,
 * offsets of the stored non-zero diagonals of the elementary tensor operator
 * matrix: The main diagonal has offset zero, the below-main diagonals have
 * negative offsets, the above-main diagonals have positive offsets.
 * For CUDENSITYMAT_OPERATOR_SPARSITY_NONE, this argument has no meaning
 * and can be set to NULL.
 * \param[in] time Time value.
 * \param[in] batchSize User-defined batch size (>=1).
 * \param[in] numParams Number of external real parameters the full operator depends on.
 * \param[in] params F-ordered 2d-array of user-defined real parameter values: `params[numParams, batchSize]`
 * (a host pointer for a CPU callback, the user-provided GPU-accessible pointer for a GPU callback).
 * \param[in] dataType Data type of the returned (potentially batched) tensor, which is the data type of the operator.
 * \param[out] tensorStorage Pointer to the tensor elements storage (array data) of length `batchSize`
 * (times the tensor shape): a host pointer for a CPU callback, a GPU-accessible pointer for a GPU callback.
 * \param[in] stream CUDA stream.
 * \return int32_t Error code (0 on success).
 */
typedef int32_t (*cudensitymatTensorCallback_t) (cudensitymatElementaryOperatorSparsity_t sparsity,
                                                 int32_t numModes,
                                                 const int64_t modeExtents[],
                                                 const int32_t diagonalOffsets[],
                                                 double time,
                                                 int64_t batchSize,
                                                 int32_t numParams,
                                                 const double * params,
                                                 cudaDataType_t dataType,
                                                 void * tensorStorage,
                                                 cudaStream_t stream);

/**
 * \brief Scalar callback wrapper data structure.
 *
 * \details A wrapped struct containing the scalar callback and the scalar callback wrapper.
 * The callback wrapper is only used when the library is used from Python and stores a Python
 * callback function. It should be set to `NULL` when the library is used from C and stores
 * a C callback function.
 */
typedef struct
{
  cudensitymatScalarCallback_t callback;  ///< Scalar callback function.
  cudensitymatCallbackDevice_t device;    ///< Device type for the stored callback function (CPU or GPU).
  void * wrapper;                         ///< Wrapper for a scalar callback, should be set to `NULL` when used from C.
} cudensitymatWrappedScalarCallback_t;

/** \brief Empty scalar callback (NULL callback and wrapper), to be passed where no scalar callback is used. */
const cudensitymatWrappedScalarCallback_t cudensitymatScalarCallbackNone = {NULL};

/** 
 * \brief Tensor callback wrapper data structure.
 *
 * \details A wrapped struct containing the tensor callback and the tensor callback wrapper.
 * The callback wrapper is only used when the library is used from Python and stores a Python
 * callback function. It should be set to `NULL` when the library is used from C and stores
 * a C callback function.
 */
typedef struct
{
  cudensitymatTensorCallback_t callback;  ///< Tensor callback function.
  cudensitymatCallbackDevice_t device;    ///< Device type for the stored callback function (CPU or GPU).
  void * wrapper;                         ///< Wrapper for a tensor callback, should be set to `NULL` when used from C.
} cudensitymatWrappedTensorCallback_t;

/** \brief Empty tensor callback (NULL callback and wrapper), to be passed where no tensor callback is used. */
const cudensitymatWrappedTensorCallback_t cudensitymatTensorCallbackNone = {NULL};

/**
 * \brief External scalar gradient CPU/GPU callback function returning
 * gradients with respect to the passed user-provided real parameter values.
 *
 * \details This callback function signature supports differentiation
 * in both directions:
 *  - Forward differentiation (not supported yet):
 *      The callback function takes a seed of the parameters gradient
 *      and returns the gradient of the (potentially batched) scalar
 *      coefficient with respect to the chosen parameters gradient seed.
 *  - Backward differentiation:
 *      The callback function takes the adjoint of the (potentially batched)
 *      scalar coefficient and returns the contribution to the gradient of
 *      the total cost function with respect to the user-provided real parameter
 *      values that originates from that scalar coefficient.
 *
 * \note In case of backward differentiation, argument `scalarGrad[batchSize]`,
 * which is the adjoint of the (potentially batched) complex scalar coefficient
 * parameterizing a user-defined operator, is in general a complex vector of
 * size `batchSize`. Since we always assume a real total cost function which
 * we want to differentiate with respect to the user-provided real parameter values,
 * the scalar gradient callback function is supposed to implement the following:
 *   1. Compute the vector-Jacobian product (VJP) of the passed adjoint of the
 *      (potentially batched) scalar coefficient with the Jacobian of that
 *      (potentially batched) scalar coefficient with respect to all user-provided
 *      real parameter values, which will produce a generally complex tensor
 *      of shape `[numParams, batchSize]`, specifically:
 *        `Gradient[i,j] = scalarGrad[j] * dCoefficient[j]/dParams[i,j]`,
 *        for all `i` in `[0, numParams-1]` and `j` in `[0, batchSize-1]`,
 *        where `scalarGrad[j]` is the passed adjoint and `Coefficient[j]` is the value
 *        the corresponding scalar callback function returns (no complex conjugation is applied)
 *        such that `dCoefficient[j]/dParams[i,j]` is the Jacobian of the coefficient
 *        with respect to the i-th parameter for the j-th instance of the batch.
 *   2. Take the real part of the resulting complex tensor, multiply it by 2,
 *      and accumulate it into the `paramsGrad[numParams, batchSize]` array.
 *      Thus, `paramsGrad` must be initialized to zero externally by the user
 *      before the backward differentiation is started. During the backward
 *      differentiation pass, `paramsGrad` will accumulate all partial derivatives
 *      of all explicitly differentiated quantities with respect to the user-provided
 *      real parameter values (for all instances of the batch).
 *
 * \details Gradient callbacks are invoked by cudensitymatOperatorComputeActionBackwardDiff() after the library
 * has waited on the host for the completion of the backward differentiation work previously submitted on
 * `stream` (that function blocks the host also when it invokes no gradient callback). The CPU/GPU pointer rules,
 * the return-value rule, and the requirement to enqueue GPU work on `stream` of ::cudensitymatScalarCallback_t
 * apply. A gradient callback receives the batch size of the quantum states: when the quantum states are
 * batched, the passed adjoint is batched (one value per instance of the batch) also for a non-batched scalar
 * coefficient, and `params` and `paramsGrad` are the full `[numParams, batchSize]` arrays. The gradient
 * callback of an operator product coefficient is invoked once per occurrence of the product; the gradient
 * callback of an operator term coefficient is invoked once for each operator product of each occurrence of
 * the term, each time with the adjoint contribution of that product (the contributions add up in `paramsGrad`).
 *
 * \param[in] time Time value.
 * \param[in] batchSize User-defined batch size (>=1).
 * \param[in] numParams Number of external real parameters the full operator depends on.
 * \param[in] params F-ordered 2d-array of user-defined real parameter values: `params[numParams, batchSize]`
 * (a host pointer for a CPU callback, the user-provided GPU-accessible pointer for a GPU callback).
 * \param[in] dataType Data type of the passed (potentially batched) scalar.
 * \param[in] scalarGrad Pointer to the (potentially batched) scalar adjoint array of length `batchSize`
 * (backward differentiation): a host pointer for a CPU callback, a GPU-accessible pointer for a GPU callback.
 * \param[inout] paramsGrad F-ordered 2d-array of the parameters gradients of shape
 * `paramsGrad[numParams, batchSize]`, into which the callback accumulates (backward differentiation):
 * a host pointer for a CPU callback (copied back after the call), the user-provided GPU-accessible pointer
 * for a GPU callback.
 * \param[in] stream CUDA stream.
 * \return int32_t Error code (0 on success).
 */
typedef int32_t (*cudensitymatScalarGradientCallback_t) (double time,
                                                         int64_t batchSize,
                                                         int32_t numParams,
                                                         const double * params,
                                                         cudaDataType_t dataType,
                                                         void * scalarGrad,
                                                         double * paramsGrad,
                                                         cudaStream_t stream);

/**
 * \brief External tensor gradient CPU/GPU callback function returning
 * gradients with respect to the passed user-provided real parameter values.
 *
 * \details This callback function signature supports differentiation
 * in both directions:
 *  - Forward differentiation (not supported yet):
 *      The callback function takes a seed of the parameters gradient
 *      and returns the gradient of the (potentially batched) tensor
 *      with respect to the chosen parameters gradient seed.
 *  - Backward differentiation:
 *      The callback function takes the adjoint of the (potentially batched)
 *      tensor and returns the contribution to the gradient of the total cost function
 *      with respect to the user-provided real parameter values that originates from
 *      that tensor.
 *
 * \note In case of backward differentiation, argument `tensorGrad[{tensorShape}, batchSize]`
 * is the adjoint of the (potentially batched) elementary operator tensor inside a user-defined
 * operator. Since we always assume a real total cost function which we want to differentiate
 * with respect to the user-provided real parameter values, the tensor gradient callback function
 * is supposed to implement the following:
 *   1. Compute the vector-Jacobian product (VJP) of the passed adjoint of the
 *      (potentially batched) elementary operator tensor with the Jacobian of that
 *      (potentially batched) elementary operator tensor with respect to all user-provided
 *      real parameter values, which will produce a generally complex tensor
 *      of shape `[numParams, batchSize]`, specifically:
 *        `Gradient[i,j] = Sum_{shape} tensorGrad[{shape},j] * dTensor[{shape},j]/dParams[i,j]`,
 *        for all `i` in `[0, numParams-1]` and `j` in `[0, batchSize-1]`,
 *        where `{shape}` includes all tensor indices (except the batch index)
 *        that we are summing over in the summation, `tensorGrad` is the passed adjoint,
 *        and `Tensor` is the tensor the corresponding tensor callback returns
 *        (no complex conjugation is applied).
 *   2. Take the real part of the resulting complex tensor, multiply it by 2,
 *      and accumulate it into the `paramsGrad[numParams, batchSize]` array.
 *      Thus, `paramsGrad` must be initialized to zero externally by the user
 *      before the backward differentiation is started. During the backward
 *      differentiation pass, `paramsGrad` will accumulate all partial derivatives
 *      of all explicitly differentiated quantities with respect to the user-provided
 *      real parameter values (for all instances of the batch).
 *
 * \details The invocation contract of ::cudensitymatScalarGradientCallback_t applies. When the quantum
 * states are batched, the passed adjoint is batched also for a non-batched elementary or full matrix
 * operator. A tensor gradient callback is invoked once per occurrence of its operator in the operator
 * products of the operator.
 *
 * \param[in] sparsity Elementary tensor operator sparsity kind.
 * \param[in] numModes Number of modes in the returned tensor (without the batch mode).
 * Only even-rank tensors are supported, where the first half of the modes
 * are the ket modes, and the second half are the bra modes.
 * \param[in] modeExtents Mode extents of the returned tensor (without the batch mode).
 * \param[in] diagonalOffsets For CUDENSITYMAT_OPERATOR_SPARSITY_MULTIDIAGONAL,
 * offsets of the stored non-zero diagonals of the elementary tensor operator
 * matrix: The main diagonal has offset zero, the below-main diagonals have
 * negative offsets, the above-main diagonals have positive offsets.
 * For CUDENSITYMAT_OPERATOR_SPARSITY_NONE, this argument has no meaning
 * and can be set to NULL.
 * \param[in] time Time value.
 * \param[in] batchSize User-defined batch size (>=1).
 * \param[in] numParams Number of external real parameters the full operator depends on.
 * \param[in] params F-ordered 2d-array of user-defined real parameter values: `params[numParams, batchSize]`
 * (a host pointer for a CPU callback, the user-provided GPU-accessible pointer for a GPU callback).
 * \param[in] dataType Data type of the passed (potentially batched) tensor.
 * \param[in] tensorGrad Pointer to the (potentially batched) tensor adjoint array of length `batchSize`
 * times the tensor shape (backward differentiation): a host pointer for a CPU callback, a GPU-accessible
 * pointer for a GPU callback.
 * \param[inout] paramsGrad F-ordered 2d-array of the parameters gradients of shape
 * `paramsGrad[numParams, batchSize]`, into which the callback accumulates (backward differentiation):
 * a host pointer for a CPU callback (copied back after the call), the user-provided GPU-accessible pointer
 * for a GPU callback.
 * \param[in] stream CUDA stream.
 * \return int32_t Error code (0 on success).
 */
typedef int32_t (*cudensitymatTensorGradientCallback_t) (cudensitymatElementaryOperatorSparsity_t sparsity,
                                                         int32_t numModes,
                                                         const int64_t modeExtents[],
                                                         const int32_t diagonalOffsets[],
                                                         double time,
                                                         int64_t batchSize,
                                                         int32_t numParams,
                                                         const double * params,
                                                         cudaDataType_t dataType,
                                                         void * tensorGrad,
                                                         double * paramsGrad,
                                                         cudaStream_t stream);

/**
* \brief Scalar gradient callback wrapper data structure.
*
* \details A wrapped struct containing the scalar gradient callback and the scalar gradient callback wrapper.
* The callback `wrapper` is only used when the library is used from Python and stores a Python
* callback function. It should be set to `NULL` when the library is used from C and stores
* a C callback function.
*/
typedef struct
{
  cudensitymatScalarGradientCallback_t callback;  ///< Scalar gradient callback function.
  cudensitymatCallbackDevice_t device;            ///< Device type for the stored callback function (CPU or GPU).
  void * wrapper;                                 ///< Wrapper for a scalar gradient callback, should be set to `NULL` when used from C.
  cudensitymatDifferentiationDir_t direction;     ///< Differentiation direction.
} cudensitymatWrappedScalarGradientCallback_t;

/** \brief Empty scalar gradient callback (NULL callback and wrapper), to be passed where no scalar gradient callback is used. */
const cudensitymatWrappedScalarGradientCallback_t cudensitymatScalarGradientCallbackNone = {NULL};

/** 
* \brief Tensor gradient callback wrapper data structure.
*
* \details A wrapped struct containing the tensor gradient callback and the tensor gradient callback wrapper.
* The callback `wrapper` is only used when the library is used from Python and stores a Python
* callback function. It should be set to `NULL` when the library is used from C and stores
* a C callback function.
*/
typedef struct
{
  cudensitymatTensorGradientCallback_t callback;  ///< Tensor gradient callback function.
  cudensitymatCallbackDevice_t device;            ///< Device type for the stored callback function (CPU or GPU).
  void * wrapper;                                 ///< Wrapper for a tensor gradient callback, should be set to `NULL` when used from C.
  cudensitymatDifferentiationDir_t direction;     ///< Differentiation direction.
} cudensitymatWrappedTensorGradientCallback_t;

/** \brief Empty tensor gradient callback (NULL callback and wrapper), to be passed where no tensor gradient callback is used. */
const cudensitymatWrappedTensorGradientCallback_t cudensitymatTensorGradientCallbackNone = {NULL};

/**
 * \typedef cudensitymatLoggerCallback_t
 * \brief Reserved: a callback function pointer type for logging APIs. No API function of this release takes it;
 * logging is controlled by the environment variable `CUDENSITYMAT_LOG_LEVEL`.
 * \param[in] logLevel Logging level.
 * \param[in] functionName Name of the API that logged this message.
 * \param[in] message Log message.
 */
typedef void (*cudensitymatLoggerCallback_t)(int32_t logLevel,
                                             const char * functionName,
                                             const char * message);

/**
 * \typedef cudensitymatLoggerCallbackData_t
 * \brief Reserved: a callback function pointer type for logging APIs, with user data. No API function of this release
 * takes it; logging is controlled by the environment variable `CUDENSITYMAT_LOG_LEVEL`.
 * \param[in] logLevel Logging level.
 * \param[in] functionName Name of the API that logged this message.
 * \param[in] message Log message.
 * \param[in] userData User's data to be used by the callback.
 */
typedef void (*cudensitymatLoggerCallbackData_t)(int32_t logLevel,
                                                 const char * functionName,
                                                 const char * message,
                                                 void * userData);


// API FUNCTIONS

/**
 * \defgroup contextAPI Library Initialization and Management API
 * \{
 */

/**
 * \brief Returns the semantic version number of the cuDensityMat library.
 *
 * \details The version is encoded as major * 10000 + minor * 100 + patch (see ::CUDENSITYMAT_VERSION).
 */
size_t cudensitymatGetVersion();

/**
 * \brief Creates and initializes the library context.
 *
 * \details The library context is bound to the CUDA device which is current when it is created (this function
 * does not change the current device). Creation returns ::CUDENSITYMAT_STATUS_NOT_SUPPORTED if the dynamically
 * linked cuTENSOR library is older than 2.9.0 or has a major version other than 2, or if the dynamically linked
 * cuTensorNet library is older than 2.16.0 or has a major version other than 2.
 *
 * The library provides no error-string function: to diagnose a returned status, enable logging with the
 * environment variable `CUDENSITYMAT_LOG_LEVEL` (e.g., `CUDENSITYMAT_LOG_LEVEL=1` logs the errors). A failure
 * of a host memory allocation inside the library returns ::CUDENSITYMAT_STATUS_INTERNAL_ERROR.
 *
 * Host blocking: unless documented otherwise, API functions which take a CUDA stream are stream ordered and
 * generally asynchronous with respect to the host. The functions documented as potentially blocking the host
 * (e.g., computations on a distributed library context, the backward differentiation of the operator action, the
 * eigen-spectrum computation, the time propagation, the eigen-decomposition, the operator action and state
 * accumulation on MPS states, and computations invoking CPU callbacks) generally synchronize the CUDA stream,
 * so they cannot be called while the stream is being captured into a CUDA graph.
 * 
 * \param[out] handle Library handle.
 * \return cudensitymatStatus_t 
 *
 * \note The library is not thread-safe. Calls using one library handle, or objects created from that handle,
 * must not be made concurrently from multiple host threads.
 */
cudensitymatStatus_t cudensitymatCreate(cudensitymatHandle_t * handle);

/**
 * \brief Destroys the library context.
 * 
 * \param[in] handle Library handle.
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatDestroy(cudensitymatHandle_t handle);

/**
 * \brief Resets the current distributed execution configuration
 * associated with the given library context by importing a user-provided
 * inter-process communicator (e.g., MPI_Comm).
 *
 * \details Accepts and stores a copy of the provided inter-process communicator
 * which will be used for distributing numerical operations across all involved
 * distributed processes.
 *
 * Before the first call with a non-NULL communicator, the environment variable `CUDENSITYMAT_COMM_LIB` must name
 * the distributed communication service plugin library (the MPI or NCCL plugin shipped with the library, or a
 * custom plugin, see ::cudensitymatDistributedInterface_t). The plugin is loaded once per process, by the first
 * call which finds it, and is process-wide, as is the provider: `provider` must name the provider of the plugin
 * (this is not checked).
 * If `CUDENSITYMAT_COMM_LIB` is unset or the plugin cannot be opened, the call prints a warning and succeeds
 * for a NULL `commPtr`, whereas a non-NULL `commPtr` returns ::CUDENSITYMAT_STATUS_DISTRIBUTED_FAILURE.
 *
 * The call is collective over the processes of the previous and of the new communicator. `commSize` bytes at
 * `commPtr` (the address of an `MPI_Comm` for the MPI plugin, of an `ncclComm_t` for the NCCL plugin) are
 * copied; the communicator itself must stay valid while the library context uses it. A NULL `commPtr` returns
 * the library context to single-process execution. The number of processes of the communicator must be a power
 * of two. ::CUDENSITYMAT_STATUS_DISTRIBUTED_FAILURE is returned when the plugin is missing or cannot be opened
 * while `commPtr` is non-NULL, when the plugin does not export a binding table of the expected interface version
 * (::CUDENSITYMAT_DISTRIBUTED_INTERFACE_VERSION), when the number of processes is not a power of two, and when
 * a communication call fails. A non-NULL `commPtr` with a zero `commSize` returns
 * ::CUDENSITYMAT_STATUS_INVALID_VALUE. Currently, a call which fails after it accepted the new communicator
 * (e.g., because the number of processes is not a power of two) does not restore the previous configuration,
 * and a call with ::CUDENSITYMAT_DISTRIBUTED_PROVIDER_NONE on a distributed library context returns
 * ::CUDENSITYMAT_STATUS_INTERNAL_ERROR.
 *
 * Quantum states keep the distribution they were created with: create them after this call.
 * The NCCL provider is experimental. A communication failure reported by the plugin during a computation
 * currently returns ::CUDENSITYMAT_STATUS_INTERNAL_ERROR, and failures of process synchronizations within
 * computations are currently not reported.
 *
 * \param[inout] handle Library handle.
 * \param[in] provider Communication service provider.
 * \param[in] commPtr Pointer to the communicator in a type-erased form, or NULL.
 * \param[in] commSize Size of the communicator in bytes, which must equal the size of the communicator object
 * (`sizeof(MPI_Comm)` or `sizeof(ncclComm_t)`); the MPI plugin shipped with the library currently terminates the
 * process otherwise.
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatResetDistributedConfiguration(
                    cudensitymatHandle_t handle,
                    cudensitymatDistributedProvider_t provider,
                    const void * commPtr,
                    size_t commSize);

/**
 * \brief Returns the total number of distributed processes
 * associated with the given library context in its current
 * distributed execution configuration.
 * 
 * \param[in] handle Library handle.
 * \param[out] numRanks Number of distributed processes.
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatGetNumRanks(
                    const cudensitymatHandle_t handle,
                    int32_t * numRanks);

/**
 * \brief Returns the rank of the current process in the distributed
 * execution configuration associated with the given library context.
 * 
 * \param[in] handle Library handle.
 * \param[out] procRank Rank of the current distributed process.
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatGetProcRank(
                    const cudensitymatHandle_t handle,
                    int32_t * procRank);

/**
 * \brief Resets the context-level random seed used by the random
 * number generator inside the library context.
 *
 * \details The seed is used to generate a random replacement for a Krylov subspace block which turns out to be
 * linearly dependent, in the Krylov-subspace solvers of the eigen-spectrum computation, of the DMRG local
 * eigensolves, and of the time propagation. It does not affect the starting block,
 * which is given by the user-provided quantum states. The seed value 0 (the initial value) selects the default
 * seed.
 * 
 * \param[inout] handle Library handle.
 * \param[in] randomSeed Random seed value.
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatResetRandomSeed(
                    cudensitymatHandle_t handle,
                    int32_t randomSeed);

/** \} end contextAPI */

/**
 * \defgroup stateAPI Quantum State Definition API
 * \{
 */

/**
 * \brief Defines an empty dense quantum state of a given purity and shape,
 * or a batch of such dense quantum states.
 *
 * \details The number of space modes defining the state space is always the
 * number of quantum degrees of freedom used to define the corresponding
 * composite tensor-product space. With that, the number of modes in a
 * pure-state tensor equals the number of the space modes (quantum degrees of freedom).
 * The number of modes in a mixed-state tensor equals twice the number of the space modes,
 * consisting of a set of the ket modes and a set of the bra modes, which are identical in terms
 * of their extents between the two sets, with the ket modes preceding the bra modes, for example:
 * S[i0, i1, j0, j1] tensor represents a mixed quantum state with two degrees of freedom,
 * where modes {i0, i1} form the ket set, and modes {j0, j1} form the bra set such that
 * ket mode i0 corresponds to the bra mode j0, and ket mode i1 corresponds to the bra mode j1.
 * In contrast, a pure quantum state with two degrees of freedom is represented by the tensor
 * S[i0, i1] with only the ket modes (no bra modes). Furthermore, batched pure/mixed states
 * introduce one additional (batch) mode to their dense tensor representation, namely:
 * S[i0, i1, b] for the batched pure state, and S[i0, i1, j0, j1, b] for the batched
 * mixed state, where b is the size of the batch (batch size or extent of the batch mode).
 * The state tensor is stored in the generalized column-major (Fortran) order of these modes,
 * that is, with the first ket mode fastest and the batch mode last (most significant).
 *
 * Supported data types: `CUDA_R_32F`, `CUDA_R_64F`, `CUDA_C_32F`, `CUDA_C_64F`. Other data types and a
 * purity value which is not an enumerator of ::cudensitymatStatePurity_t currently return
 * ::CUDENSITYMAT_STATUS_INTERNAL_ERROR.
 *
 * On a distributed library context (see cudensitymatResetDistributedConfiguration()), the state tensor is
 * sliced across all processes, whose number is a power of two; a quantum state too small to be split across
 * all processes returns ::CUDENSITYMAT_STATUS_NOT_SUPPORTED. The quantum state is distributed over the
 * processes of the library context at the time of its creation. The storage size of a local component
 * (cudensitymatStateGetComponentStorageSize()) may exceed the size of its local slice
 * (cudensitymatStateGetComponentInfo()).
 *
 * \param[in] handle Library handle.
 * \param[in] purity Desired quantum state purity.
 * \param[in] numSpaceModes Number of space modes (number of quantum degrees of freedom).
 * \param[in] spaceModeExtents Extents of the space modes (dimensions of the quantum degrees of freedom).
 * \param[in] batchSize Batch size (number of equally-shaped quantum states in the batch), which must be
 * at least 1 (1 means no batching). A batch size of zero is currently accepted but not supported.
 * \param[in] dataType Numerical representation data type (type of tensor elements).
 * \param[out] state Empty dense quantum state (or a batch of such quantum states).
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatCreateState(
                    const cudensitymatHandle_t handle,
                    cudensitymatStatePurity_t purity,
                    int32_t numSpaceModes,
                    const int64_t spaceModeExtents[],
                    int64_t batchSize,
                    cudaDataType_t dataType,
                    cudensitymatState_t * state);

/**
 * \brief Defines an empty quantum state of a given purity and shape
 * in the Matrix Product State (MPS) factorized form.
 *
 * The MPS consists of `numSpaceModes` site tensors (components), one per site,
 * indexed from 0 to `numSpaceModes - 1`. For open boundary conditions the site
 * tensor mode ordering is:
 *   - Site 0 (leftmost):           [physical, right_bond]
 *   - Sites 1 .. N-2 (interior):   [left_bond, physical, right_bond]
 *   - Site N-1 (rightmost):        [left_bond, physical]
 *
 * where `physical` has extent `spaceModeExtents[i]`, `left_bond` has extent
 * `bondExtents[i-1]`, and `right_bond` has extent `bondExtents[i]`.
 * Each site tensor is stored in the generalized column-major (Fortran) order of its modes, sized by these
 * maximum (buffer) bond extents. When the current bond extents (cudensitymatStateMPSSetCurrentBondExtents())
 * are smaller than the maximum ones, the valid elements of a site tensor form its leading sub-block of the
 * current extents, addressed with the strides of the maximum extents (the buffer is not compacted).
 *
 * \param[in] handle Library handle.
 * \param[in] purity Desired quantum state purity, which must be `CUDENSITYMAT_STATE_PURITY_PURE`.
 * \param[in] numSpaceModes Number of space modes (number of quantum degrees of freedom).
 * \param[in] spaceModeExtents Extents of the space modes (dimensions of the quantum degrees of freedom).
 * \param[in] boundaryCondition Boundary condition, which must be `CUDENSITYMAT_BOUNDARY_CONDITION_OPEN`.
 * \param[in] bondExtents Extents of the bond modes (positive). The length of the array must be equal to
 * the number of space modes minus one, where `bondExtents[i]` is the bond dimension
 * between site `i` and site `i+1`. The pointer must not be NULL, also for a single-site MPS
 * (::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise).
 * \param[in] dataType Quantum state data type.
 * \param[in] batchSize Batch size, which must be 1 (no batching) or 0.
 * Note that setting the batch size to zero is the same as setting it to 1.
 * \param[out] state Empty quantum state in the MPS factorized form.
 * \return cudensitymatStatus_t
 *
 * \note In this release, the MPS factorization supports only pure quantum states with open boundary conditions
 * and a batch size of 1. A batch size greater than 1 returns `CUDENSITYMAT_STATUS_NOT_SUPPORTED`,
 * whereas a negative batch size, a boundary condition other than `CUDENSITYMAT_BOUNDARY_CONDITION_OPEN`,
 * or a purity other than `CUDENSITYMAT_STATE_PURITY_PURE` returns `CUDENSITYMAT_STATUS_INVALID_VALUE`.
 * A rejected call creates no quantum state.
 *
 * \note The maximum bond extents must themselves satisfy the local limit
 * `bondExtents[i] <= spaceModeExtents[i] * bondExtents[i-1]` and
 * `bondExtents[i] <= spaceModeExtents[i+1] * bondExtents[i+1]`, where a bond beyond a chain end counts as 1
 * (for example, `{2, 4, 2}` but not `{4, 4, 4}` for four qubits): creation does not check this, but the Prepare
 * functions of the MPS state accumulation, the split-scope operator action, the time propagation, and the
 * eigen-decomposition currently return `CUDENSITYMAT_STATUS_CUTENSORNET_ERROR` for an MPS state whose maximum bond
 * extents exceed this limit, even if its current bond extents satisfy it.
 */
cudensitymatStatus_t cudensitymatCreateStateMPS(
                    const cudensitymatHandle_t handle,
                    cudensitymatStatePurity_t purity,
                    int32_t numSpaceModes,
                    const int64_t spaceModeExtents[],
                    cudensitymatBoundaryCondition_t boundaryCondition,
                    const int64_t bondExtents[],
                    cudaDataType_t dataType,
                    int64_t batchSize,
                    cudensitymatState_t * state);

/**
 * \brief Records the current (valid) bond extents of a matrix-product-state quantum state.
 *
 * Metadata only: records the per-bond current (valid) extents without allocating, moving, or
 * modifying any tensor storage. Each current extent must satisfy
 * `0 < bondExtents[i] <= maximum[i]`, where the maximum (buffer) extents are exactly the
 * `bondExtents` passed to ::cudensitymatCreateStateMPS (::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise).
 * Immediately after creation the current extents equal the maximum extents. The valid elements of each
 * site tensor then form its leading sub-block of the current extents (see cudensitymatCreateStateMPS()).
 * This call also notifies the library of a change of the state storage for the computations listed in
 * cudensitymatStateAttachComponentStorage(), except the initial-guess rule of a state set to zero, which
 * requires attaching the storage again.
 *
 * \param[in] handle Library handle.
 * \param[in] state Matrix-product-state quantum state.
 * \param[in] bondExtents Current (valid) bond extents. The array length equals the number of bonds
 * (number of space modes minus one for open boundary condition). May be `NULL` for a single-site
 * state, which has no bonds.
 * \return cudensitymatStatus_t
 *
 * \note The maximum (buffer) bond extents are fixed at state creation and need no separate getter.
 */
cudensitymatStatus_t cudensitymatStateMPSSetCurrentBondExtents(
                    const cudensitymatHandle_t handle,
                    cudensitymatState_t state,
                    const int64_t bondExtents[]);

/**
 * \brief Retrieves the current (valid) bond extents of a matrix-product-state quantum state.
 *
 * The current extents may differ from the maximum (buffer) extents after truncating updates.
 *
 * \param[in] handle Library handle.
 * \param[in] state Matrix-product-state quantum state.
 * \param[out] bondExtents Output array for the current (valid) bond extents. The array length
 * equals the number of bonds (number of space modes minus one for open boundary condition). May be
 * `NULL` for a single-site state, which has no bonds.
 * \return cudensitymatStatus_t
 */
cudensitymatStatus_t cudensitymatStateMPSGetCurrentBondExtents(
                    const cudensitymatHandle_t handle,
                    const cudensitymatState_t state,
                    int64_t bondExtents[]);

/**
 * \brief Destroys the quantum state.
 * 
 * \param[in] state Quantum state (or a batch of quantum states).
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatDestroyState(cudensitymatState_t state);

/**
 * \brief Queries the number of components (tensors) constituting
 * the chosen quantum state representation (on the current process
 * in multi-process runs).
 *
 * \details Quantum state representation may include one or more
 * components (tensors) distributed over one or more parallel
 * processes (in distributed multi-GPU runs). The plain state vector
 * or density matrix representations consist of only one component,
 * the full state tensor, which can be sliced and distributed over
 * all parallel processes (in distributed multi-GPU runs).
 * Factorized quantum state representations include more than one
 * component, and these components (tensors) are generally distributed
 * over all parallel processes (in distributed multi-GPU runs).
 *
 * \note In multi-process runs, this function returns the number
 * of locally stored components which, in general, can be smaller
 * than the total number of components stored across all parallel
 * processes. One can use API function `cudensitymatStateGetComponentInfo`
 * to obtain more information on a given local component by providing
 * its local id.
 *
 * \note Batching does not add new components to the quantum state
 * representation, it just makes all existing components batched.
 * The corresponding tensors acquire one additional (most significant)
 * mode which represents the batch dimension. Note, however, that
 * the batch dimension of a locally stored component may have a
 * smaller extent than the total batch size due to potential slicing.
 *
 * \param[in] handle Library handle.
 * \param[in] state Quantum state (or a batch of quantum states).
 * \param[out] numStateComponents Number of components (tensors)
 * in the quantum state representation (on the current process).
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatStateGetNumComponents(
                    const cudensitymatHandle_t handle,
                    const cudensitymatState_t state,
                    int32_t * numStateComponents);

/**
 * \brief Queries the storage size (in bytes) for each
 * component (tensor) constituting the quantum state representation
 * (on the current process in multi-process runs).
 *
 * \param[in] handle Library handle.
 * \param[in] state Quantum state (or a batch of quantum states).
 * \param[in] numStateComponents Number of components (tensors)
 * in the quantum state representation (on the current process).
 * \param[out] componentBufferSize Storage size (bytes) for each
 * component (tensor) constituting the quantum state representation
 * (on the current process).
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatStateGetComponentStorageSize(
                    const cudensitymatHandle_t handle,
                    const cudensitymatState_t state,
                    int32_t numStateComponents,
                    size_t componentBufferSize[]);

/**
 * \brief Attaches a user-owned GPU-accessible storage buffer for each
 * component (tensor) constituting the quantum state representation
 * (on the current process in multi-process runs).
 *
 * \details The provided user-owned GPU-accessible storage buffers
 * will be used for storing components (tensors) constituting
 * the quantum state representation (on the current process
 * in multi-process runs). The initial value of the provided
 * storage buffers will be respected by the library,
 * thus providing a mechanism for specifying any initial value
 * of the quantum state in its chosen representation form.
 * In multi-process runs, API function `cudensitymatStateGetComponentInfo`
 * can be used for retrieving the information on which slice of the
 * requested component (tensor) is stored on the current process.
 *
 * \param[in] handle Library handle.
 * \param[inout] state Quantum state (or a batch of quantum states)
 * \param[in] numStateComponents Number of components (tensors)
 * in the quantum state representation (on the current process).
 * The number of components can be retrieved by calling the API
 * function `cudensitymatStateGetNumComponents`.
 * \param[in] componentBuffer Pointers to user-owned GPU-accessible
 * storage buffers for all components (tensors) constituting
 * the quantum state representation (on the current process).
 * \param[in] componentBufferSize Sizes of the provided storage
 * buffers for all components (tensors) constituting the quantum
 * state representation (on the current process).
 * \return cudensitymatStatus_t 
 *
 * \note The sizes of the provided storage buffers must be equal or larger
 * than the required sizes retrieved via `cudensitymatStateGetComponentStorageSize`.
 *
 * \note After modifying attached MPS storage through a pointer retained by the user, notify the library by calling
 * this function again, calling `cudensitymatStateMPSSetCurrentBondExtents`, or re-initializing the state, before
 * calling `cudensitymatStateNormCompute` or `cudensitymatStateTraceCompute` on that state, using that state as both
 * operands of `cudensitymatStateInnerProductCompute`, or using it as the initial state of a two-site shift-invert
 * DMRG eigen-decomposition (`cudensitymatEigenDecompositionCompute`). Without the notification, these calls rely
 * on the canonical form the library last established for the state and may return wrong results. In addition,
 * after writing to the storage of an MPS state set to zero by `cudensitymatStateInitializeZero`, call this function
 * again before using the state as the output of an MPS state accumulation or of a split-scope operator action:
 * otherwise, the fitting starts from a library-generated initial guess instead of the written content.
 */
cudensitymatStatus_t cudensitymatStateAttachComponentStorage(
                    const cudensitymatHandle_t handle,
                    cudensitymatState_t state,
                    int32_t numStateComponents,
                    void * componentBuffer[],
                    const size_t componentBufferSize[]);

/**
 * \brief Queries the number of modes in a local component tensor
 * (on the current process in multi-process runs).
 *
 * \param[in] handle Library handle.
 * \param[in] state Quantum state (or a batch of quantum states).
 * \param[in] stateComponentLocalId Component local id (on the current parallel process).
 * \param[out] stateComponentGlobalId Component global id (across all parallel processes).
 * \param[out] stateComponentNumModes Number of modes in the queried component tensor.
 * \param[out] batchModeLocation Location of the batch mode (or -1 if the batch mode is absent).
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatStateGetComponentNumModes(
                    const cudensitymatHandle_t handle,
                    cudensitymatState_t state,
                    int32_t stateComponentLocalId,
                    int32_t * stateComponentGlobalId,
                    int32_t * stateComponentNumModes,
                    int32_t * batchModeLocation);

/**
 * \brief Queries information for a locally stored component
 * tensor which represents either the full component or its slice
 * (on the current process in multi-process runs).
 *
 * \details This API function queries the global component id
 * (across all parallel processes), the number of tensor modes
 * (including the batch mode, if present), the extents of all modes,
 * and the base offsets for all modes which can be different from
 * zero if the locally stored component tensor represents a slice
 * of the full component tensor (a base offset of a sliced mode is
 * the starting index value of that mode inside the full tensor mode).
 *
 * \param[in] handle Library handle.
 * \param[in] state Quantum state (or a batch of quantum states).
 * \param[in] stateComponentLocalId Component local id (on the current parallel process).
 * \param[out] stateComponentGlobalId Component global id (across all parallel processes).
 * \param[out] stateComponentNumModes Number of modes in the queried component tensor.
 * \param[out] stateComponentModeExtents Component tensor mode extents
 * (the size of the array must be sufficient, see `cudensitymatStateGetComponentNumModes`)
 * \param[out] stateComponentModeOffsets Component tensor mode offsets defining the locally
 * stored slice (the size of the array must be sufficient, see `cudensitymatStateGetComponentNumModes`)
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatStateGetComponentInfo(
                    const cudensitymatHandle_t handle,
                    cudensitymatState_t state,
                    int32_t stateComponentLocalId,
                    int32_t * stateComponentGlobalId,
                    int32_t * stateComponentNumModes,
                    int64_t stateComponentModeExtents[],
                    int64_t stateComponentModeOffsets[]);

/**
 * \brief Initializes the quantum state to zero (null state).
 *
 * \note This API function is typically used for initializing
 * the output quantum state to true zero before accumulating
 * in it the action of an operator on some input quantum state.
 *
 * \details Dense and MPS quantum states are supported (an MPS state must have storage attached,
 * ::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise). On a distributed library context, the call is collective
 * (every process must make it) and blocks the host.
 *
 * \param[in] handle Library handle.
 * \param[inout] state Quantum state (or a batch of quantum states).
 * \param[in] stream CUDA stream.
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatStateInitializeZero(
                    const cudensitymatHandle_t handle,
                    cudensitymatState_t state,
                    cudaStream_t stream);

/*
 * \brief Initializes the quantum state to a random value.
 * 
 * \param[in] handle Library handle.
 * \param[inout] state Quantum state (or a batch of quantum states).
 * \param[in] stream CUDA stream.
 * \return cudensitymatStatus_t 
 */
/*cudensitymatStatus_t cudensitymatStateInitializeRandom(
                    const cudensitymatHandle_t handle,
                    cudensitymatState_t state,
                    cudaStream_t stream);
*/

/**
 * \brief Multiplies the quantum state(s) by a scalar factor(s).
 *
 * \param[in] handle Library handle.
 * \param[inout] state Quantum state (or a batch of quantum states).
 * \param[in] scalingCoefficients Array of scaling coefficient(s) of dimension
 * equal to the batch size in the GPU-accessible RAM (same data type
 * as used by the quantum state).
 * \param[in] stream CUDA stream.
 * \return cudensitymatStatus_t 
 *
 * \note Quantum states represented as matrix product states (MPS) return `CUDENSITYMAT_STATUS_NOT_SUPPORTED`;
 * use the state scaling object (`cudensitymatCreateStateScaling`) to scale them.
 *
 * \note On a distributed library context, the call is collective (every process must make it) and blocks the host.
 */
cudensitymatStatus_t cudensitymatStateComputeScaling(
                    const cudensitymatHandle_t handle,
                    cudensitymatState_t state,
                    const void * scalingCoefficients,
                    cudaStream_t stream);

/**
 * \brief Computes the squared Frobenius norm(s) of the quantum state(s).
 *
 * \details The result is generally a vector of dimension
 * equal to the quantum state batch size.
 *
 * \note For quantum states represented by complex data types,
 * the actual data type of the returned norm is float for cuFloatComplex
 * and double for cuDoubleComplex, respectively.
 *
 * \param[in] handle Library handle.
 * \param[in] state Quantum state (or a batch of quantum states).
 * \param[out] norm Pointer to the squared Frobenius norm(s) vector storage
 * in the GPU-accessible RAM (float or double real data type).
 * \param[in] stream CUDA stream.
 * \return cudensitymatStatus_t 
 *
 * \note For quantum states represented by FP32 complex numbers
 * the norm type is float; For quantum states represented by
 * FP64 complex numbers the norm type is double.
 *
 * \note Quantum states represented as matrix product states (MPS) return `CUDENSITYMAT_STATUS_NOT_SUPPORTED`;
 * use the state norm object (`cudensitymatCreateStateNorm`) for them. On a distributed library context, the call
 * is collective (every process must make it) and blocks the host.
 */
cudensitymatStatus_t cudensitymatStateComputeNorm(
                    const cudensitymatHandle_t handle,
                    const cudensitymatState_t state,
                    void * norm,
                    cudaStream_t stream);

/**
 * \brief Computes the trace(s) of the quantum state(s).
 *
 * \details Trace of a pure quantum state is defined to be its squared norm.
 * Trace of a mixed quantum state is equal to the trace of its density matrix.
 * The result is generally a vector of dimension equal to the quantum state
 * batch size.
 *
 * \param[in] handle Library handle.
 * \param[in] state Quantum state (or a batch of quantum states).
 * \param[out] trace Pointer to the trace(s) vector storage
 * in the GPU-accessible RAM (same data type as used by the quantum state).
 * \param[in] stream CUDA stream.
 * \return cudensitymatStatus_t 
 *
 * \note Quantum states represented as matrix product states (MPS) return `CUDENSITYMAT_STATUS_NOT_SUPPORTED`;
 * use the state trace object (`cudensitymatCreateStateTrace`) for them. On a distributed library context, the
 * call is collective (every process must make it) and blocks the host.
 */
cudensitymatStatus_t cudensitymatStateComputeTrace(
                    const cudensitymatHandle_t handle,
                    const cudensitymatState_t state,
                    void * trace,
                    cudaStream_t stream);

/**
 * \brief Computes accumulation of a quantum state(s)
 * into another quantum state(s) of compatible shape.
 *
 * \details stateOut = stateOut + alpha * stateIn, with one scaling coefficient alpha per instance of the batch.
 * The two quantum states must be congruent: equal space mode extents, purity, batch size, and data type
 * (::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise). Quantum states represented as matrix product states (MPS)
 * return `CUDENSITYMAT_STATUS_NOT_SUPPORTED`; use the state accumulation object
 * (`cudensitymatCreateStateAccumulation`) for them. On a distributed library context, the call is collective
 * (every process must make it) and blocks the host.
 * 
 * \param[in] handle Library handle.
 * \param[in] stateIn Accumulated quantum state (or a batch of quantum states).
 * \param[inout] stateOut Accumulating quantum state (or a batch of quantum states).
 * \param[in] scalingCoefficients Array of scaling coefficient(s) of dimension
 * equal to the batch size in the GPU-accessible RAM (same data type
 * as used by the quantum state).
 * \param[in] stream CUDA stream.
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatStateComputeAccumulation(
                    const cudensitymatHandle_t handle,
                    const cudensitymatState_t stateIn,
                    cudensitymatState_t stateOut,
                    const void * scalingCoefficients,
                    cudaStream_t stream);

/**
 * \brief Creates a state accumulation object, which accumulates a quantum state (or a batch
 * of quantum states) into another quantum state of the same representation:
 * stateOut = stateOut + alpha * stateIn.
 *
 * \details The state accumulation object goes through the lifecycle Create, Configure (optional),
 * Prepare, Compute, and Destroy. It is associated with the library context of the handle used
 * to create it, and every later call on the object must pass the same handle. No quantum state
 * is attached at creation: Prepare selects the accumulation path from the representation of the
 * quantum states (dense or MPS), and Compute never prepares the object implicitly.
 * Unlike the workspace-free `cudensitymatStateComputeAccumulation`, the state accumulation
 * object also accumulates MPS states, by one-site variational ALS fitting.
 *
 * \param[in] handle Library handle.
 * \param[out] accumulation State accumulation object.
 * \return cudensitymatStatus_t
 */
cudensitymatStatus_t cudensitymatCreateStateAccumulation(
                    const cudensitymatHandle_t handle,
                    cudensitymatStateAccumulation_t * accumulation);

/**
 * \brief Destroys the state accumulation object.
 *
 * \details Destroying a NULL object succeeds. Destruction does not synchronize the device.
 *
 * \param[in] accumulation State accumulation object.
 * \return cudensitymatStatus_t
 *
 * \note All work previously submitted through the state accumulation object must have completed
 * before it is destroyed, and no other call on the object may run concurrently with its destruction.
 */
cudensitymatStatus_t cudensitymatDestroyStateAccumulation(
                    cudensitymatStateAccumulation_t accumulation);

/**
 * \brief Configures the state accumulation object with a state-fitting configuration attribute.
 *
 * \details Two attributes are accepted. `CUDENSITYMAT_FITTING_SPLIT_SCOPE_KIND` takes an `int32_t`
 * holding a `cudensitymatStateFittingScopeSplitKind_t` value, where `CUDENSITYMAT_FITTING_SCOPE_SPLIT_ALS`
 * is the default and the only accepted value. `CUDENSITYMAT_FITTING_SPLIT_SCOPE_ALS_CONFIG` takes
 * a pointer to a `cudensitymatStateFittingScopeSplitALSConfig_t` variable holding a valid ALS configuration
 * handle (passing the handle itself as the attribute value is invalid, with undefined behavior); attaching
 * an ALS configuration also selects the ALS split kind. Any other attribute, a wrong attribute size,
 * a split kind other than ALS, a NULL ALS configuration handle, or an ALS configuration with a negative
 * or non-finite tolerance or with fewer than one sweep returns `CUDENSITYMAT_STATUS_INVALID_VALUE`.
 *
 * Each call updates only the configuration slot its attribute addresses (the split kind, or the ALS
 * configuration together with the ALS selection) and takes effect atomically: a successful call
 * invalidates any prior preparation, so Prepare must be called again before the next Compute, whereas
 * a failed call leaves both the configuration and the preparation unchanged. Configure may be called
 * before or after Prepare, and it does not inspect any quantum state. A valid configuration affects only
 * MPS states: without an attached ALS configuration, MPS accumulation updates one site at a time with at
 * most 20 sweeps and a relative sweep-to-sweep tolerance of 1e-10. Preparing MPS states with an ALS
 * configuration updating more than one site at a time returns `CUDENSITYMAT_STATUS_NOT_SUPPORTED`, and
 * the SVD configuration nested in the ALS configuration is not consulted by one-site fitting.
 *
 * \param[in] handle Library handle.
 * \param[inout] accumulation State accumulation object.
 * \param[in] attribute Attribute to set.
 * \param[in] attributeValue Pointer to the attribute value.
 * \param[in] attributeSize Size of the attribute value in bytes.
 * \return cudensitymatStatus_t
 *
 * \note The ALS configuration and its nested SVD configuration are captured by value: the user may
 * modify or destroy them as soon as the Configure call returns.
 *
 * \note All work previously submitted through the state accumulation object must have completed
 * before it is configured.
 */
cudensitymatStatus_t cudensitymatStateAccumulationConfigure(
                    const cudensitymatHandle_t handle,
                    cudensitymatStateAccumulation_t accumulation,
                    cudensitymatStateFittingAttribute_t attribute,
                    const void * attributeValue,
                    size_t attributeSize);

/**
 * \brief Prepares the state accumulation for the given input and output quantum states.
 *
 * \details Prepare first invalidates any prior preparation of the object. Both quantum states must be
 * congruent (equal space shape, batch size, purity, and data type) and share one representation:
 * a mixed quantum state paired with an MPS state returns `CUDENSITYMAT_STATUS_INVALID_VALUE`, whereas
 * a congruent pair of a dense pure quantum state and an MPS state returns
 * `CUDENSITYMAT_STATUS_NOT_SUPPORTED`. Dense quantum states (pure or mixed, batched or not, distributed
 * or not) are accumulated as by `cudensitymatStateComputeAccumulation`, the configuration is ignored
 * for them, and they require no workspace: the reported device scratch size is zero. MPS states are
 * accumulated by one-site variational ALS fitting; both MPS states must have equal maximum bond extents
 * and must be distinct quantum states whose attached storage buffers do not overlap
 * (`CUDENSITYMAT_STATUS_INVALID_VALUE` otherwise). Prepare fixes the current bond extents of both
 * MPS states. A current bond extent of stateOut above the physical extent times a neighbouring bond extent
 * (a chain end counting as 1) is not supported: Prepare then returns `CUDENSITYMAT_STATUS_NOT_SUPPORTED`,
 * leaves the object unprepared, and changes neither state. The maximum bond extents of the MPS states must also
 * satisfy the limit stated in cudensitymatCreateStateMPS(). On success, the workspace descriptor holds the required
 * workspace sizes; on failure, the object is left unprepared.
 *
 * \param[in] handle Library handle.
 * \param[inout] accumulation State accumulation object.
 * \param[in] stateIn Input quantum state (or a batch of quantum states).
 * \param[in] stateOut Output quantum state (or a batch of quantum states) which will accumulate
 * the input quantum state.
 * \param[in] computeType Requested compute type (see ::cudensitymatComputeType_t): every compute type is
 * accepted for every data type. Dense quantum states are accumulated with the default compute type of their data
 * type (::CUDENSITYMAT_COMPUTE_32F for `CUDA_R_32F` and `CUDA_C_32F`, ::CUDENSITYMAT_COMPUTE_64F for `CUDA_R_64F`
 * and `CUDA_C_64F`). The ALS fitting of MPS states honors the compute type as documented for the computations on
 * matrix product states in ::cudensitymatComputeType_t (with the default compute type of the data type as
 * fallback).
 * \param[in] workspaceSizeLimit Workspace buffer size limit (bytes), which must be positive. It is an
 * inclusive limit on the device scratch size: a minimum device scratch size above it returns
 * `CUDENSITYMAT_STATUS_INSUFFICIENT_WORKSPACE`. On success, the reported workspace sizes may exceed this limit when
 * an equivalent computation has already been prepared on the same library context with a larger limit. A nonzero
 * workspace size reported by the workspace descriptor includes an alignment headroom of 256 bytes in addition to
 * the device scratch size this limit bounds.
 * \param[inout] workspace Workspace descriptor (must not be NULL), reset by Prepare.
 * The workspace size required for the computation will be set on exit.
 * \param[in] stream CUDA stream.
 * \return cudensitymatStatus_t
 *
 * \note In this release, Prepare of congruent MPS states with equal maximum bond extents returns
 * `CUDENSITYMAT_STATUS_NOT_SUPPORTED` when any of the following conditions is met
 * (non-congruent states return `CUDENSITYMAT_STATUS_INVALID_VALUE`):
 * (a) the library context is distributed;
 * (b) the MPS states have fewer than two sites;
 * (c) the ALS configuration updates more than one site at a time
 * (`CUDENSITYMAT_FITTING_SPLIT_SCOPE_ALS_NUM_SITES` other than 1).
 *
 * \note The library context and the quantum states supplied to a successful Prepare must outlive
 * the state accumulation object.
 *
 * \note All work previously submitted through the state accumulation object must have completed
 * before it is prepared.
 */
cudensitymatStatus_t cudensitymatStateAccumulationPrepare(
                    const cudensitymatHandle_t handle,
                    cudensitymatStateAccumulation_t accumulation,
                    const cudensitymatState_t stateIn,
                    const cudensitymatState_t stateOut,
                    cudensitymatComputeType_t computeType,
                    size_t workspaceSizeLimit,
                    cudensitymatWorkspaceDescriptor_t workspace,
                    cudaStream_t stream);

/**
 * \brief Computes the prepared state accumulation: stateOut = stateOut + alpha * stateIn.
 *
 * \details The quantum states must match the ones the object was prepared for in every property Prepare
 * fixed: representation, space shape, purity, data type, batch size, storage layout, whether stateIn and
 * stateOut are the same quantum state, and, for MPS states, the current bond extents. Other quantum states
 * matching these properties may be supplied; a mismatch returns `CUDENSITYMAT_STATUS_INVALID_VALUE`
 * without modifying stateOut. The workspace descriptor must hold the full workspace sizes reported by Prepare,
 * alignment headroom included. Missing workspace memory, or less than the computation requires, returns
 * `CUDENSITYMAT_STATUS_INSUFFICIENT_WORKSPACE` without modifying stateOut. For MPS states, the scaling coefficient must
 * not overlap the output state's storage, and the workspace scratch buffers must not overlap either state's storage
 * or the scaling coefficient. Violations return `CUDENSITYMAT_STATUS_INVALID_VALUE` without modifying stateOut.
 *
 * For dense quantum states, Compute behaves like `cudensitymatStateComputeAccumulation`:
 * it consumes one scaling coefficient per instance of the batch
 * and is asynchronous and stream ordered, except that on a distributed library context it synchronizes the
 * stream and all parallel processes. For MPS states, Compute reads one scaling coefficient before returning, so its
 * storage may be reused when the call returns. For MPS states, Compute always synchronizes the supplied stream (it
 * blocks the host), also while fitting the result, which keeps the current bond extents of stateOut. A zero scaling coefficient is supported and follows the
 * normal fitting path. A GPU execution failure keeps the object prepared: stateOut is unchanged when the
 * failure occurs before the computation first modifies it, and otherwise holds unspecified values, MPS states
 * keeping their current bond extents.
 *
 * \param[in] handle Library handle.
 * \param[inout] accumulation State accumulation object.
 * \param[in] stateIn Input quantum state (or a batch of quantum states).
 * \param[inout] stateOut Output quantum state (or a batch of quantum states) accumulating
 * the input quantum state.
 * \param[in] scalingCoefficients Pointer to the scaling coefficient(s) alpha in the GPU-accessible RAM
 * (same data type as used by the quantum states): for dense quantum states, an array of scaling coefficients of
 * dimension equal to the batch size, one scaling coefficient per instance of the batch; for MPS states, one scaling
 * coefficient.
 * \param[in] workspace Allocated workspace descriptor.
 * \param[in] stream CUDA stream.
 * \return cudensitymatStatus_t
 *
 * \note Compute calls made with the same library handle for quantum states with matching properties (those listed
 * above) must not execute concurrently on different CUDA streams: before issuing such a call on another stream, wait
 * for the completion of the work previously submitted on the first stream.
 *
 * \note The quantum states, their storage, and the workspace supplied to Compute must remain valid until the
 * submitted work has completed.
 */
cudensitymatStatus_t cudensitymatStateAccumulationCompute(
                    const cudensitymatHandle_t handle,
                    cudensitymatStateAccumulation_t accumulation,
                    const cudensitymatState_t stateIn,
                    cudensitymatState_t stateOut,
                    const void * scalingCoefficients,
                    cudensitymatWorkspaceDescriptor_t workspace,
                    cudaStream_t stream);

/**
 * \brief Computes the inner product(s) between the left quantum state(s)
 * and the right quantum state(s): < state(s)Left | state(s)Right >
 *
 * \details For pure quantum states, this function computes the regular
 * Hilbert-space inner product. For mixed quantum states, it computes
 * the matrix inner product induced by the Frobenius matrix norm:
 * The sum of regular Hilbert-space inner products for all columns
 * of two density matrices.
 *
 * \details The result is generally a vector of dimension
 * equal to the batch size of both quantum states, which must be the same.
 * The participating quantum states must be congruent: equal space mode extents, purity, batch size, and
 * data type (::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise). Quantum states represented as matrix product
 * states (MPS) return `CUDENSITYMAT_STATUS_NOT_SUPPORTED`; use the state inner product object
 * (`cudensitymatCreateStateInnerProduct`) for them. On a distributed library context, the call is collective
 * (every process must make it) and blocks the host.
 *
 * \param[in] handle Library handle.
 * \param[in] stateLeft Left quantum state (or a batch of quantum states).
 * \param[in] stateRight Right quantum state (or a batch of quantum states).
 * \param[out] innerProduct Pointer to the inner product(s) vector storage
 * in the GPU-accessible RAM (same data type as the one used by the quantum states).
 * \param[in] stream CUDA stream.
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatStateComputeInnerProduct(
                    const cudensitymatHandle_t handle,
                    const cudensitymatState_t stateLeft,
                    const cudensitymatState_t stateRight,
                    void * innerProduct,
                    cudaStream_t stream);

/**
 * \brief Creates a state norm object, which computes the squared norm < state | state > of a quantum state
 * (or of every instance of a batch of quantum states).
 *
 * \details The state norm object goes through the lifecycle Create, Prepare, Compute, and Destroy. It is
 * associated with the library context of the handle used to create it, and every later call on the object must
 * pass the same handle. No quantum state is attached at creation: Prepare selects the computation from the
 * representation of the quantum state (dense or MPS), and Compute never prepares the object implicitly.
 * Unlike the workspace-free `cudensitymatStateComputeNorm`, the state norm object also computes the squared
 * norm of MPS states.
 *
 * \param[in] handle Library handle.
 * \param[out] norm State norm object.
 * \return cudensitymatStatus_t
 */
cudensitymatStatus_t cudensitymatCreateStateNorm(
                    const cudensitymatHandle_t handle,
                    cudensitymatStateNorm_t * norm);

/**
 * \brief Destroys the state norm object.
 *
 * \details Destroying a NULL object succeeds. Destruction does not synchronize the device.
 *
 * \param[in] norm State norm object.
 * \return cudensitymatStatus_t
 *
 * \note All work previously submitted through the state norm object must have completed
 * before it is destroyed, and no other call on the object may run concurrently with its destruction.
 */
cudensitymatStatus_t cudensitymatDestroyStateNorm(
                    cudensitymatStateNorm_t norm);

/**
 * \brief Prepares the state norm object for the given quantum state.
 *
 * \details Prepare first invalidates any prior preparation of the object. A dense quantum state (pure or mixed,
 * batched or not, distributed or not) must have storage attached (`CUDENSITYMAT_STATUS_INVALID_VALUE` otherwise);
 * for it, the object computes the same values as `cudensitymatStateComputeNorm` and requires no workspace: the
 * reported device scratch size is zero. An MPS state must have storage attached, with non-overlapping site buffers
 * (`CUDENSITYMAT_STATUS_INVALID_VALUE` otherwise), and Prepare fixes its current bond extents. On success, the
 * workspace descriptor holds the required workspace sizes; on failure, the object is left unprepared.
 *
 * \param[in] handle Library handle.
 * \param[inout] norm State norm object.
 * \param[in] state Quantum state (or a batch of quantum states).
 * \param[in] computeType Requested compute type (see ::cudensitymatComputeType_t), accepted for every data type.
 * The tensor network contractions of an MPS state honor it as documented for ::cudensitymatComputeType_t (with
 * the default compute type of the data type as fallback), whereas a dense quantum state is reduced with the default
 * compute type of its data type.
 * \param[in] workspaceSizeLimit Workspace buffer size limit (bytes), which must be positive. It is an
 * inclusive limit on the device scratch size: a minimum device scratch size above it returns
 * `CUDENSITYMAT_STATUS_INSUFFICIENT_WORKSPACE`. On success, the reported workspace sizes may exceed this limit when
 * an equivalent computation has already been prepared on the same library context with a larger limit. A nonzero
 * workspace size reported by the workspace descriptor includes an alignment headroom of 256 bytes in addition to
 * the device scratch size this limit bounds.
 * \param[inout] workspace Workspace descriptor (must not be NULL), reset by Prepare.
 * The workspace size required for the computation will be set on exit.
 * \param[in] stream CUDA stream.
 * \return cudensitymatStatus_t
 *
 * \note In this release, Prepare of an MPS state returns `CUDENSITYMAT_STATUS_NOT_SUPPORTED` when the library
 * context is distributed.
 *
 * \note The library context and the quantum state supplied to a successful Prepare must outlive
 * the state norm object.
 *
 * \note All work previously submitted through the state norm object must have completed
 * before it is prepared.
 */
cudensitymatStatus_t cudensitymatStateNormPrepare(
                    const cudensitymatHandle_t handle,
                    cudensitymatStateNorm_t norm,
                    const cudensitymatState_t state,
                    cudensitymatComputeType_t computeType,
                    size_t workspaceSizeLimit,
                    cudensitymatWorkspaceDescriptor_t workspace,
                    cudaStream_t stream);

/**
 * \brief Computes the prepared squared norm < state | state > of the quantum state.
 *
 * \details The quantum state must match the one the object was prepared for in every property Prepare fixed:
 * representation, space shape, purity, data type, batch size, storage layout, and, for MPS states, the current
 * bond extents. Another quantum state matching these properties may be supplied; a mismatch returns
 * `CUDENSITYMAT_STATUS_INVALID_VALUE` without writing the result. Any workspace descriptor holding the full
 * workspace sizes reported by Prepare, alignment headroom included, is accepted; missing workspace memory,
 * or less than the computation requires, returns `CUDENSITYMAT_STATUS_INSUFFICIENT_WORKSPACE` without writing
 * the result. For MPS states, the result must not overlap the storage of the quantum state, and the workspace
 * must overlap neither (`CUDENSITYMAT_STATUS_INVALID_VALUE` otherwise). The result overwrites the user-provided
 * GPU-accessible storage, which needs no initialization. Compute is stream ordered and generally asynchronous
 * with respect to the host. For dense quantum states on a distributed library context, it synchronizes the stream
 * and all parallel processes, as `cudensitymatStateComputeNorm` does. For MPS states, Compute does not synchronize
 * the supplied CUDA stream, but CUDA may write a result in pageable host memory synchronously with respect to the
 * host on systems with HMM or ATS, where the GPU can access that memory. Compute never modifies the quantum state;
 * a GPU execution failure keeps the object prepared, and the result is unspecified once the
 * computation may have started writing it.
 *
 * \param[in] handle Library handle.
 * \param[inout] norm State norm object.
 * \param[in] state Quantum state (or a batch of quantum states).
 * \param[out] normValue Pointer to the squared norm(s) in the GPU-accessible RAM, in the real component type of
 * the quantum state (float for FP32 data types and double for FP64 data types, complex data types included):
 * one value per instance of the batch for dense quantum states, one value for MPS states.
 * \param[in] workspace Allocated workspace descriptor.
 * \param[in] stream CUDA stream.
 * \return cudensitymatStatus_t
 *
 * \note Compute calls made with the same library handle for quantum states with matching properties (those listed
 * above) must not execute concurrently on different CUDA streams: before issuing such a call on another stream, wait
 * for the completion of the work previously submitted on the first stream.
 *
 * \note The quantum state, its storage, the workspace, and the result storage supplied to Compute
 * must remain valid until the submitted work has completed.
 *
 * \note After external writes to the MPS storage, follow the notification requirements in
 * `cudensitymatStateAttachComponentStorage` before calling this function.
 */
cudensitymatStatus_t cudensitymatStateNormCompute(
                    const cudensitymatHandle_t handle,
                    cudensitymatStateNorm_t norm,
                    const cudensitymatState_t state,
                    void * normValue,
                    cudensitymatWorkspaceDescriptor_t workspace,
                    cudaStream_t stream);

/**
 * \brief Creates a state trace object, which computes the trace of a quantum state (or of every instance
 * of a batch of quantum states).
 *
 * \details The trace of a pure quantum state is its squared norm < state | state >; the trace of a mixed
 * quantum state is the trace of its density matrix. The state trace object goes through the lifecycle Create,
 * Prepare, Compute, and Destroy. It is associated with the library context of the handle used to create it,
 * and every later call on the object must pass the same handle. No quantum state is attached at creation:
 * Prepare selects the computation from the representation of the quantum state (dense or MPS), and Compute
 * never prepares the object implicitly. Unlike the workspace-free `cudensitymatStateComputeTrace`, the state
 * trace object also computes the trace of MPS states.
 *
 * \param[in] handle Library handle.
 * \param[out] trace State trace object.
 * \return cudensitymatStatus_t
 */
cudensitymatStatus_t cudensitymatCreateStateTrace(
                    const cudensitymatHandle_t handle,
                    cudensitymatStateTrace_t * trace);

/**
 * \brief Destroys the state trace object.
 *
 * \details Destroying a NULL object succeeds. Destruction does not synchronize the device.
 *
 * \param[in] trace State trace object.
 * \return cudensitymatStatus_t
 *
 * \note All work previously submitted through the state trace object must have completed
 * before it is destroyed, and no other call on the object may run concurrently with its destruction.
 */
cudensitymatStatus_t cudensitymatDestroyStateTrace(
                    cudensitymatStateTrace_t trace);

/**
 * \brief Prepares the state trace object for the given quantum state.
 *
 * \details Prepare first invalidates any prior preparation of the object. A dense quantum state (pure or mixed,
 * batched or not, distributed or not) must have storage attached (`CUDENSITYMAT_STATUS_INVALID_VALUE` otherwise);
 * for it, the object computes the same values as `cudensitymatStateComputeTrace` and requires no workspace: the
 * reported device scratch size is zero. An MPS state must have storage attached, with non-overlapping site buffers
 * (`CUDENSITYMAT_STATUS_INVALID_VALUE` otherwise), and Prepare fixes its current bond extents. On success, the
 * workspace descriptor holds the required workspace sizes; on failure, the object is left unprepared.
 *
 * \param[in] handle Library handle.
 * \param[inout] trace State trace object.
 * \param[in] state Quantum state (or a batch of quantum states).
 * \param[in] computeType Requested compute type (see ::cudensitymatComputeType_t), accepted for every data type.
 * The tensor network contractions of an MPS state honor it as documented for ::cudensitymatComputeType_t (with
 * the default compute type of the data type as fallback), whereas a dense quantum state is reduced with the default
 * compute type of its data type.
 * \param[in] workspaceSizeLimit Workspace buffer size limit (bytes), which must be positive. It is an
 * inclusive limit on the device scratch size: a minimum device scratch size above it returns
 * `CUDENSITYMAT_STATUS_INSUFFICIENT_WORKSPACE`. On success, the reported workspace sizes may exceed this limit when
 * an equivalent computation has already been prepared on the same library context with a larger limit. A nonzero
 * workspace size reported by the workspace descriptor includes an alignment headroom of 256 bytes in addition to
 * the device scratch size this limit bounds.
 * \param[inout] workspace Workspace descriptor (must not be NULL), reset by Prepare.
 * The workspace size required for the computation will be set on exit.
 * \param[in] stream CUDA stream.
 * \return cudensitymatStatus_t
 *
 * \note In this release, Prepare of an MPS state returns `CUDENSITYMAT_STATUS_NOT_SUPPORTED` when the library
 * context is distributed.
 *
 * \note The library context and the quantum state supplied to a successful Prepare must outlive
 * the state trace object.
 *
 * \note All work previously submitted through the state trace object must have completed
 * before it is prepared.
 */
cudensitymatStatus_t cudensitymatStateTracePrepare(
                    const cudensitymatHandle_t handle,
                    cudensitymatStateTrace_t trace,
                    const cudensitymatState_t state,
                    cudensitymatComputeType_t computeType,
                    size_t workspaceSizeLimit,
                    cudensitymatWorkspaceDescriptor_t workspace,
                    cudaStream_t stream);

/**
 * \brief Computes the prepared trace of the quantum state.
 *
 * \details The trace of a pure quantum state is its squared norm < state | state > (no square root is taken);
 * the trace of a mixed quantum state is the trace of its density matrix, as computed by
 * `cudensitymatStateComputeTrace`. The quantum state must match the one the object was prepared for in every
 * property Prepare fixed: representation, space shape, purity, data type, batch size, storage layout, and, for MPS
 * states, the current bond extents. Another quantum state matching these properties may be supplied; a mismatch
 * returns `CUDENSITYMAT_STATUS_INVALID_VALUE` without writing the result. Any workspace descriptor holding the
 * full workspace sizes reported by Prepare, alignment headroom included, is accepted; missing workspace memory,
 * or less than the computation requires, returns `CUDENSITYMAT_STATUS_INSUFFICIENT_WORKSPACE` without writing
 * the result. For MPS states, the result must not overlap the storage of the quantum state, and the workspace
 * must overlap neither (`CUDENSITYMAT_STATUS_INVALID_VALUE` otherwise). The result overwrites the user-provided
 * GPU-accessible storage, which needs no initialization. Compute is stream ordered and generally asynchronous
 * with respect to the host. For dense quantum states on a distributed library context, it synchronizes the stream
 * and all parallel processes, as `cudensitymatStateComputeTrace` does. For MPS states, Compute does not synchronize
 * the supplied CUDA stream, but CUDA may write a result in pageable host memory synchronously with respect to the
 * host on systems with HMM or ATS, where the GPU can access that memory. Compute never modifies the quantum state;
 * a GPU execution failure keeps the object prepared, and the result is unspecified once the
 * computation may have started writing it.
 *
 * \param[in] handle Library handle.
 * \param[inout] trace State trace object.
 * \param[in] state Quantum state (or a batch of quantum states).
 * \param[out] traceValue Pointer to the trace(s) in the GPU-accessible RAM, in the data type of the quantum state:
 * one value per instance of the batch for dense quantum states, one value for MPS states. The trace of a complex
 * MPS state has an exactly zero imaginary part.
 * \param[in] workspace Allocated workspace descriptor.
 * \param[in] stream CUDA stream.
 * \return cudensitymatStatus_t
 *
 * \note Compute calls made with the same library handle for quantum states with matching properties (those listed
 * above) must not execute concurrently on different CUDA streams: before issuing such a call on another stream, wait
 * for the completion of the work previously submitted on the first stream.
 *
 * \note The quantum state, its storage, the workspace, and the result storage supplied to Compute
 * must remain valid until the submitted work has completed.
 *
 * \note After external writes to the MPS storage, follow the notification requirements in
 * `cudensitymatStateAttachComponentStorage` before calling this function.
 */
cudensitymatStatus_t cudensitymatStateTraceCompute(
                    const cudensitymatHandle_t handle,
                    cudensitymatStateTrace_t trace,
                    const cudensitymatState_t state,
                    void * traceValue,
                    cudensitymatWorkspaceDescriptor_t workspace,
                    cudaStream_t stream);

/**
 * \brief Creates a state inner product object, which computes the inner product < stateLeft | stateRight >
 * of two quantum states (or of every pair of corresponding instances of two batches of quantum states).
 *
 * \details The state inner product object goes through the lifecycle Create, Prepare, Compute, and Destroy.
 * It is associated with the library context of the handle used to create it, and every later call on the object
 * must pass the same handle. No quantum state is attached at creation: Prepare selects the computation from the
 * representation of the quantum states (dense or MPS), and Compute never prepares the object implicitly.
 * Unlike the workspace-free `cudensitymatStateComputeInnerProduct`, the state inner product object also computes
 * the inner product of MPS states.
 *
 * \param[in] handle Library handle.
 * \param[out] innerProduct State inner product object.
 * \return cudensitymatStatus_t
 */
cudensitymatStatus_t cudensitymatCreateStateInnerProduct(
                    const cudensitymatHandle_t handle,
                    cudensitymatStateInnerProduct_t * innerProduct);

/**
 * \brief Destroys the state inner product object.
 *
 * \details Destroying a NULL object succeeds. Destruction does not synchronize the device.
 *
 * \param[in] innerProduct State inner product object.
 * \return cudensitymatStatus_t
 *
 * \note All work previously submitted through the state inner product object must have completed
 * before it is destroyed, and no other call on the object may run concurrently with its destruction.
 */
cudensitymatStatus_t cudensitymatDestroyStateInnerProduct(
                    cudensitymatStateInnerProduct_t innerProduct);

/**
 * \brief Prepares the state inner product object for the given left and right quantum states.
 *
 * \details Prepare first invalidates any prior preparation of the object. Both quantum states must be congruent
 * (equal space shape, batch size, purity, and data type) and share one representation: a mixed quantum state
 * paired with an MPS state returns `CUDENSITYMAT_STATUS_INVALID_VALUE`, whereas a congruent pair of a dense pure
 * quantum state and an MPS state returns `CUDENSITYMAT_STATUS_NOT_SUPPORTED`. The left and right quantum states
 * may be two distinct quantum states or the same quantum state passed twice. Dense quantum states (pure or mixed,
 * batched or not, distributed or not) must each have storage attached (`CUDENSITYMAT_STATUS_INVALID_VALUE`
 * otherwise); for them, the object computes the same values as `cudensitymatStateComputeInnerProduct` and requires
 * no workspace: the reported device scratch size is zero. MPS states must each have storage attached, with
 * non-overlapping site buffers (`CUDENSITYMAT_STATUS_INVALID_VALUE` otherwise); two distinct MPS states may differ
 * in their maximum and current bond extents and may share storage buffers. Prepare fixes the current bond extents
 * of both MPS states. On success, the workspace descriptor holds the required workspace sizes; on failure, the
 * object is left unprepared.
 *
 * \param[in] handle Library handle.
 * \param[inout] innerProduct State inner product object.
 * \param[in] stateLeft Left quantum state (or a batch of quantum states), which is conjugated.
 * \param[in] stateRight Right quantum state (or a batch of quantum states).
 * \param[in] computeType Requested compute type (see ::cudensitymatComputeType_t), accepted for every data type.
 * The tensor network contractions of MPS states honor it as documented for ::cudensitymatComputeType_t (with
 * the default compute type of the data type as fallback), whereas dense quantum states are reduced with the default
 * compute type of their data type.
 * \param[in] workspaceSizeLimit Workspace buffer size limit (bytes), which must be positive. It is an
 * inclusive limit on the device scratch size: a minimum device scratch size above it returns
 * `CUDENSITYMAT_STATUS_INSUFFICIENT_WORKSPACE`. On success, the reported workspace sizes may exceed this limit when
 * an equivalent computation has already been prepared on the same library context with a larger limit. A nonzero
 * workspace size reported by the workspace descriptor includes an alignment headroom of 256 bytes in addition to
 * the device scratch size this limit bounds.
 * \param[inout] workspace Workspace descriptor (must not be NULL), reset by Prepare.
 * The workspace size required for the computation will be set on exit.
 * \param[in] stream CUDA stream.
 * \return cudensitymatStatus_t
 *
 * \note In this release, Prepare of congruent MPS states returns `CUDENSITYMAT_STATUS_NOT_SUPPORTED` when the library
 * context is distributed (non-congruent states return `CUDENSITYMAT_STATUS_INVALID_VALUE`).
 *
 * \note The library context and the quantum states supplied to a successful Prepare must outlive
 * the state inner product object.
 *
 * \note All work previously submitted through the state inner product object must have completed
 * before it is prepared.
 */
cudensitymatStatus_t cudensitymatStateInnerProductPrepare(
                    const cudensitymatHandle_t handle,
                    cudensitymatStateInnerProduct_t innerProduct,
                    const cudensitymatState_t stateLeft,
                    const cudensitymatState_t stateRight,
                    cudensitymatComputeType_t computeType,
                    size_t workspaceSizeLimit,
                    cudensitymatWorkspaceDescriptor_t workspace,
                    cudaStream_t stream);

/**
 * \brief Computes the prepared inner product < stateLeft | stateRight > of two quantum states.
 *
 * \details The left quantum state is conjugated, as in `cudensitymatStateComputeInnerProduct`. The quantum states
 * must match the ones the object was prepared for in every property Prepare fixed: representation, space shape,
 * purity, data type, batch size, storage layout, whether stateLeft and stateRight are the same quantum state, and,
 * for MPS states, the current bond extents. Other quantum states matching these properties may be supplied;
 * a mismatch returns `CUDENSITYMAT_STATUS_INVALID_VALUE` without writing the result. Any workspace descriptor
 * holding the full workspace sizes reported by Prepare, alignment headroom included, is accepted; missing workspace
 * memory, or less than the computation requires, returns `CUDENSITYMAT_STATUS_INSUFFICIENT_WORKSPACE` without
 * writing the result. For MPS states, the result must not overlap the storage of either quantum state, and the
 * workspace must overlap neither the storage nor the result (`CUDENSITYMAT_STATUS_INVALID_VALUE` otherwise),
 * whereas two distinct MPS states may share storage buffers. The result overwrites the user-provided GPU-accessible
 * storage, which needs no initialization. Compute is stream ordered and generally asynchronous with respect to
 * the host. For dense quantum states on a distributed library context, it synchronizes the stream and all parallel
 * processes, as `cudensitymatStateComputeInnerProduct` does. For MPS states, Compute does not synchronize the supplied
 * CUDA stream, but CUDA may write a result in pageable host memory synchronously with respect to the host on
 * systems with HMM or ATS, where the GPU can access that memory. Compute never modifies the quantum states;
 * a GPU execution failure keeps the object prepared, and the result is unspecified once the
 * computation may have started writing it.
 *
 * \param[in] handle Library handle.
 * \param[inout] innerProduct State inner product object.
 * \param[in] stateLeft Left quantum state (or a batch of quantum states), which is conjugated.
 * \param[in] stateRight Right quantum state (or a batch of quantum states).
 * \param[out] innerProductValue Pointer to the inner product(s) in the GPU-accessible RAM, in the data type of the
 * quantum states: one value per pair of instances of the batches for dense quantum states, one value for MPS
 * states.
 * \param[in] workspace Allocated workspace descriptor.
 * \param[in] stream CUDA stream.
 * \return cudensitymatStatus_t
 *
 * \note Compute calls made with the same library handle for quantum states with matching properties (those listed
 * above) must not execute concurrently on different CUDA streams: before issuing such a call on another stream, wait
 * for the completion of the work previously submitted on the first stream.
 *
 * \note The quantum states, their storage, the workspace, and the result storage supplied to Compute
 * must remain valid until the submitted work has completed.
 *
 * \note When both operands are the same MPS state, follow the notification requirements in
 * `cudensitymatStateAttachComponentStorage` after external writes to its storage and before calling this function.
 */
cudensitymatStatus_t cudensitymatStateInnerProductCompute(
                    const cudensitymatHandle_t handle,
                    cudensitymatStateInnerProduct_t innerProduct,
                    const cudensitymatState_t stateLeft,
                    const cudensitymatState_t stateRight,
                    void * innerProductValue,
                    cudensitymatWorkspaceDescriptor_t workspace,
                    cudaStream_t stream);

/**
 * \brief Creates a state scaling object, which multiplies a quantum state (or every instance of a batch
 * of quantum states) by a scalar: state = alpha * state.
 *
 * \details The state scaling object goes through the lifecycle Create, Prepare, Compute, and Destroy. It is
 * associated with the library context of the handle used to create it, and every later call on the object must
 * pass the same handle. No quantum state is attached at creation: Prepare selects the computation from the
 * representation of the quantum state (dense or MPS), and Compute never prepares the object implicitly.
 * Unlike the workspace-free `cudensitymatStateComputeScaling`, the state scaling object also scales MPS states.
 *
 * \param[in] handle Library handle.
 * \param[out] scaling State scaling object.
 * \return cudensitymatStatus_t
 */
cudensitymatStatus_t cudensitymatCreateStateScaling(
                    const cudensitymatHandle_t handle,
                    cudensitymatStateScaling_t * scaling);

/**
 * \brief Destroys the state scaling object.
 *
 * \details Destroying a NULL object succeeds. Destruction does not synchronize the device.
 *
 * \param[in] scaling State scaling object.
 * \return cudensitymatStatus_t
 *
 * \note All work previously submitted through the state scaling object must have completed
 * before it is destroyed, and no other call on the object may run concurrently with its destruction.
 */
cudensitymatStatus_t cudensitymatDestroyStateScaling(
                    cudensitymatStateScaling_t scaling);

/**
 * \brief Prepares the state scaling object for the given quantum state.
 *
 * \details Prepare first invalidates any prior preparation of the object. A dense quantum state (pure or mixed,
 * batched or not, distributed or not) must have storage attached (`CUDENSITYMAT_STATUS_INVALID_VALUE` otherwise);
 * for it, the object computes the same values as `cudensitymatStateComputeScaling` and requires no workspace: the
 * reported device scratch size is zero. An MPS state must have storage attached, with non-overlapping site buffers
 * (`CUDENSITYMAT_STATUS_INVALID_VALUE` otherwise), and Prepare fixes its current bond extents; it requires no
 * workspace either. On success, the workspace descriptor holds the required workspace sizes; on failure, the object
 * is left unprepared.
 *
 * \param[in] handle Library handle.
 * \param[inout] scaling State scaling object.
 * \param[in] state Quantum state (or a batch of quantum states).
 * \param[in] computeType Requested compute type (see ::cudensitymatComputeType_t), accepted for every data type.
 * Dense and MPS quantum states are always scaled in the precision of the data type of the quantum state.
 * \param[in] workspaceSizeLimit Workspace buffer size limit (bytes), which must be positive. It is an
 * inclusive limit on the device scratch size: a minimum device scratch size above it returns
 * `CUDENSITYMAT_STATUS_INSUFFICIENT_WORKSPACE`.
 * \param[inout] workspace Workspace descriptor (must not be NULL), reset by Prepare.
 * The workspace size required for the computation will be set on exit.
 * \param[in] stream CUDA stream.
 * \return cudensitymatStatus_t
 *
 * \note In this release, Prepare of an MPS state returns `CUDENSITYMAT_STATUS_NOT_SUPPORTED` when the library
 * context is distributed.
 *
 * \note The library context and the quantum state supplied to a successful Prepare must outlive
 * the state scaling object.
 *
 * \note All work previously submitted through the state scaling object must have completed
 * before it is prepared.
 */
cudensitymatStatus_t cudensitymatStateScalingPrepare(
                    const cudensitymatHandle_t handle,
                    cudensitymatStateScaling_t scaling,
                    const cudensitymatState_t state,
                    cudensitymatComputeType_t computeType,
                    size_t workspaceSizeLimit,
                    cudensitymatWorkspaceDescriptor_t workspace,
                    cudaStream_t stream);

/**
 * \brief Computes the prepared scaling of the quantum state(s) by scalar factor(s): state = alpha * state.
 *
 * \details The quantum state must match the one the object was prepared for in every property Prepare fixed:
 * representation, space shape, purity, data type, batch size, storage layout, and, for MPS states, the current
 * bond extents. Another quantum state matching these properties may be supplied; a mismatch returns
 * `CUDENSITYMAT_STATUS_INVALID_VALUE` without modifying the state. The workspace descriptor must hold the full
 * workspace sizes reported by Prepare, alignment headroom included.
 *
 * For dense quantum states, Compute behaves like `cudensitymatStateComputeScaling`: it consumes one scaling coefficient
 * per instance of the batch and is asynchronous and stream ordered, except that on a distributed library context
 * it synchronizes the stream and all parallel processes, so every process must call it, and a process whose call
 * is rejected leaves the others waiting. For MPS states, Compute multiplies exactly one site
 * tensor, chosen by the library, by the scaling coefficient, which the GPU reads in stream order; no other site tensor is
 * written, and Compute does not synchronize the host. For MPS states, the scaling coefficient must be aligned to the size
 * of its data type and must not overlap the storage of the quantum state, and the workspace buffers must overlap
 * neither the storage of the quantum state nor the scaling coefficient (`CUDENSITYMAT_STATUS_INVALID_VALUE` otherwise);
 * pageable host memory is not accepted.
 *
 * \param[in] handle Library handle.
 * \param[inout] scaling State scaling object.
 * \param[inout] state Quantum state (or a batch of quantum states).
 * \param[in] scalingCoefficients Pointer to the scaling coefficient(s) alpha in the GPU-accessible RAM
 * (same data type as used by the quantum state): for dense quantum states, an array of scaling coefficients of
 * dimension equal to the batch size, one scaling coefficient per instance of the batch; for MPS states, one scaling
 * coefficient.
 * \param[in] workspace Allocated workspace descriptor.
 * \param[in] stream CUDA stream.
 * \return cudensitymatStatus_t
 *
 * \note Compute calls made with the same library handle for quantum states with matching properties (those listed
 * above) must not execute concurrently on different CUDA streams: before issuing such a call on another stream, wait
 * for the completion of the work previously submitted on the first stream.
 *
 * \note The quantum state, its storage, the scaling coefficient(s), and the workspace supplied to Compute must
 * remain valid until the submitted work has completed; the scaling coefficient(s) may be written again only after
 * that work has completed.
 *
 */
cudensitymatStatus_t cudensitymatStateScalingCompute(
                    const cudensitymatHandle_t handle,
                    cudensitymatStateScaling_t scaling,
                    cudensitymatState_t state,
                    const void * scalingCoefficients,
                    cudensitymatWorkspaceDescriptor_t workspace,
                    cudaStream_t stream);

/** \} end stateAPI */

/**
 * \defgroup operatorAPI Quantum Many-Body Operator API
 * \{
 */

/**
 * \brief Creates an elementary tensor operator acting on
 * a given number of quantum state modes (aka space modes).
 *
 * \details An elementary tensor operator is a single tensor operator
 * acting on a specific set of space modes (quantum degrees of freedom).
 * A tensor operator is composed of a set of the ket modes and a set of the
 * corresponding bra modes of matching extents, where both sets have the same
 * number of modes and the ket modes precede the bra modes, both in the same order.
 * For example, T[i0, i1, j0, j1] is a 2-body tensor operator in which modes {i0, i1}
 * form a set of the ket modes while modes {j0, j1} form the corresponding set of
 * the bra modes, where the ket mode i0 corresponds to the bra mode j0, and the ket mode
 * i1 corresponds to the bra mode j1 (the modes are always paired this way). Only one mode
 * in each pair of the corresponding modes is contracted with the quantum state tensor,
 * either from the left or from the right. For example, either the bra mode j0 is
 * contracted with a specific ket mode of the quantum state, representing an operator
 * action from the left, or the ket mode i0 is contracted with a specific bra mode
 * of the quantum state, representing an operator action from the right. Then,
 * the corresponding remaining uncontracted mode replaces the contracted mode
 * of the quantum state.
 *
 * \details Storage of tensor elements in memory:
 * - CUDENSITYMAT_OPERATOR_SPARSITY_NONE:
 *     Dense tensor stored using the generalized column-wise layout.
 * - CUDENSITYMAT_OPERATOR_SPARSITY_MULTIDIAGONAL:
 *     The full non-zero diagonals are stored in a concatenated form,
 *     following the order how they appear in the `diagonalOffsets` argument.
 *     The length of each stored diagonal is equal to the full matrix dimension,
 *     padded with trailing zeros for non-main diagonals. Each non-zero diagonal
 *     is stored exactly once, hence all diagonal offsets must be unique.
 *     The matrix element M[i, i + offset] of the diagonal with a given offset
 *     (positive or negative) is stored at position min(i, i + offset) of that
 *     diagonal, so the valid elements of every diagonal occupy its leading
 *     `dimension - |offset|` positions.
 *
 * \note Currently the multi-diagonal storage format is only supported
 * by 1-body elementary tensor operators (restriction subject to lifting in future):
 * multi-body multi-diagonal operators return ::CUDENSITYMAT_STATUS_NOT_SUPPORTED. A multi-diagonal
 * operator supports at most 2048 diagonals (::CUDENSITYMAT_STATUS_NOT_SUPPORTED otherwise) and at most
 * 2 * dimension - 1 diagonals (::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise), and it cannot have a
 * tensor gradient callback (::CUDENSITYMAT_STATUS_NOT_SUPPORTED).
 *
 * \note The tensor storage is referenced, not copied: it must stay valid while the elementary tensor
 * operator is used, and cudensitymatElementaryOperatorAttachBuffer() can replace it.
 *
 * \warning Different elementary tensor operators must not use the same
 * or overlapping GPU storage buffers, otherwise it will cause an undefined behavior.
 *
 * \param[in] handle Library handle.
 * \param[in] numSpaceModes Number of the (state) space modes acted on.
 * \param[in] spaceModeExtents Extents of the (state) space modes acted on.
 * \param[in] sparsity Tensor operator sparsity defining the storage scheme.
 * \param[in] numDiagonals For multi-diagonal tensor operator matrices,
 * specifies the total number of non-zero diagonals (>= 1), otherwise ignored.
 * \param[in] diagonalOffsets For multi-diagonal tensor operator matrices, these are
 * the offsets of the non-zero diagonals (for example, the main diagonal has offset 0,
 * the diagonal right above the main diagonal has offset +1, the diagonal right below
 * the main diagonal has offset -1, and so on). The diagonal offsets must be unique
 * (each non-zero diagonal is specified and stored exactly once); repeated offsets
 * are rejected.
 * \param[in] dataType Tensor operator data type.
 * \param[in] tensorData GPU-accessible pointer to the tensor operator elements storage.
 * \param[in] tensorCallback Optional user-defined tensor callback function
 * which can be called later to fill in the tensor elements in the provided storage, or NULL.
 * \param[in] tensorGradientCallback Optional user-defined tensor gradient callback function
 * which can be called later to compute the Vector-Jacobian Product (VJP) for the tensor operator,
 * to produce gradients with respect to the user-defined real parameters, or NULL.
 * For a dense elementary operator, a tensor gradient callback requires a tensor callback
 * (::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise).
 * \param[out] elemOperator Elementary tensor operator.
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatCreateElementaryOperator(
                    const cudensitymatHandle_t handle,
                    int32_t numSpaceModes,
                    const int64_t spaceModeExtents[],
                    cudensitymatElementaryOperatorSparsity_t sparsity,
                    int32_t numDiagonals,
                    const int32_t diagonalOffsets[],
                    cudaDataType_t dataType,
                    void * tensorData,
                    cudensitymatWrappedTensorCallback_t tensorCallback,
                    cudensitymatWrappedTensorGradientCallback_t tensorGradientCallback,
                    cudensitymatElementaryOperator_t * elemOperator);

/**
 * \brief Creates a batch of elementary tensor operators acting on
 * a given number of quantum state modes (aka space modes). This is
 * a batched version of the `cudensitymatCreateElementaryOperator` API function.
 *
 * \details This API function is used to create a batch of elementary tensor operators
 * of the same shape stored contiguously in memory, where the batch size must match
 * the batch size of the quantum state acted on. An elementary tensor operator is a single
 * tensor operator acting on a specific set of space modes (quantum degrees of freedom).
 * A tensor operator is composed of a set of the ket modes and a set of the
 * corresponding bra modes of matching extents, where both sets have the same
 * number of modes and the ket modes precede the bra modes, both in the same order.
 * For example, T[i0, i1, j0, j1] is a 2-body tensor operator in which modes {i0, i1}
 * form a set of the ket modes while modes {j0, j1} form the corresponding set of
 * the bra modes, where the ket mode i0 corresponds to the bra mode j0, and the ket mode
 * i1 corresponds to the bra mode j1 (the modes are always paired this way). Only one mode
 * in each pair of the corresponding modes is contracted with the quantum state tensor,
 * either from the left or from the right. For example, either the bra mode j0 is
 * contracted with a specific ket mode of the quantum state, representing an operator
 * action from the left, or the ket mode i0 is contracted with a specific bra mode
 * of the quantum state, representing an operator action from the right. Then,
 * the corresponding remaining uncontracted mode replaces the contracted mode
 * of the quantum state.
 *
 * \details Storage of tensor elements in memory:
 * - CUDENSITYMAT_OPERATOR_SPARSITY_NONE:
 *     Dense tensor stored using the generalized column-wise layout.
 * - CUDENSITYMAT_OPERATOR_SPARSITY_MULTIDIAGONAL:
 *     The full non-zero diagonals are stored in a concatenated form,
 *     following the order how they appear in the `diagonalOffsets` argument.
 *     The length of each stored diagonal is equal to the full matrix dimension,
 *     padded with trailing zeros for non-main diagonals. Each non-zero diagonal
 *     is stored exactly once, hence all diagonal offsets must be unique.
 *     The matrix element M[i, i + offset] of the diagonal with a given offset
 *     (positive or negative) is stored at position min(i, i + offset) of that
 *     diagonal, so the valid elements of every diagonal occupy its leading
 *     `dimension - |offset|` positions.
 *
 * \note Currently the multi-diagonal storage format is only supported
 * by 1-body elementary tensor operators (restriction subject to lifting in future).
 * Furthermore, all elementary tensor operators within the batch are assumed to
 * have the same sparse structure in terms of which matrix diagonals are stored,
 * that is, the same `diagonalOffsets`. The limits on the number of diagonals and
 * on gradient callbacks of cudensitymatCreateElementaryOperator() apply.
 *
 * \note The tensor storage is referenced, not copied: it must stay valid while the elementary tensor
 * operator is used, and cudensitymatElementaryOperatorAttachBuffer() can replace it.
 *
 * \warning Different elementary tensor operators must not use the same
 * or overlapping GPU storage buffers, otherwise it will cause an undefined behavior.
 *
 * \param[in] handle Library handle.
 * \param[in] numSpaceModes Number of the (state) space modes acted on.
 * \param[in] spaceModeExtents Extents of the (state) space modes acted on.
 * \param[in] batchSize Batch size (>= 1).
 * \param[in] sparsity Tensor operator sparsity defining the storage scheme.
 * \param[in] numDiagonals For multi-diagonal tensor operator matrices,
 * specifies the total number of non-zero diagonals (>= 1).
 * \param[in] diagonalOffsets Offsets of the non-zero diagonals (for example,
 * the main diagonal has offset 0, the diagonal right above the main diagonal
 * has offset +1, the diagonal right below the main diagonal has offset -1, and so on).
 * The diagonal offsets must be unique (each non-zero diagonal is specified and
 * stored exactly once); repeated offsets are rejected.
 * \param[in] dataType Tensor operator data type.
 * \param[in] tensorData GPU-accessible pointer to the tensor operator elements storage,
 * where all elementary tensor operators within the batch are stored contiguously in memory.
 * \param[in] tensorCallback Optional user-defined batched tensor callback function which can
 * be called later to fill in the tensor elements in the provided batched storage, or NULL.
 * Note that the provided batched tensor callback function is expected to fill in all tensor
 * instances within the batch in one call.
 * \param[in] tensorGradientCallback Optional user-defined batched tensor gradient callback function
 * which can be called later to compute the Vector-Jacobian Product (VJP) for the batched tensor operator,
 * to produce gradients with respect to the batched user-defined real parameters, or NULL.
 * For a dense elementary operator, a tensor gradient callback requires a tensor callback
 * (::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise).
 * \param[out] elemOperator Batched elementary tensor operator (a batch of individual
 * elementary tensor operators stored contiguously in memory).
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatCreateElementaryOperatorBatch(
                    const cudensitymatHandle_t handle,
                    int32_t numSpaceModes,
                    const int64_t spaceModeExtents[],
                    int64_t batchSize,
                    cudensitymatElementaryOperatorSparsity_t sparsity,
                    int32_t numDiagonals,
                    const int32_t diagonalOffsets[],
                    cudaDataType_t dataType,
                    void * tensorData,
                    cudensitymatWrappedTensorCallback_t tensorCallback,
                    cudensitymatWrappedTensorGradientCallback_t tensorGradientCallback,
                    cudensitymatElementaryOperator_t * elemOperator);

/**
 * \brief Destroys an elementary tensor operator (simple or batched).
 * 
 * \param[in] elemOperator Elementary tensor operator.
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatDestroyElementaryOperator(cudensitymatElementaryOperator_t elemOperator);

/**
 * \brief Creates a full matrix operator acting on all quantum state
 * modes (aka space modes) from a dense matrix stored (replicated)
 * locally on each process.
 *
 * \details A full matrix operator is a single tensor operator
 * represented by its square matrix acting in the full Hilbert space.
 * The dimension of the matrix is equal to the product of the extents
 * of all space modes. The elements of the provided dense matrix are
 * expected to be stored exactly in the same way as if the matrix operator
 * was defined as an elementary tensor operator acting in the full space
 * (acting on all space modes), please see description of the
 * `cudensitymatCreateElementaryOperator` API function.
 *
 * \param[in] handle Library handle.
 * \param[in] numSpaceModes Number of the (state) space modes acted on.
 * It must coincide with the total number of space modes in the Hilbert space.
 * \param[in] spaceModeExtents Extents of the (state) space modes acted on.
 * \param[in] dataType Matrix operator data type.
 * \param[in] matrixData GPU-accessible pointer to the matrix operator elements storage.
 * \param[in] matrixCallback Optional user-defined tensor callback function which can be
 * called later to fill in the matrix elements in the provided storage, or NULL.
 * \param[in] matrixGradientCallback Optional user-defined tensor gradient callback function
 * which can be called later to compute the Vector-Jacobian Product (VJP) for the matrix operator,
 * to produce gradients with respect to the user-defined real parameters, or NULL.
 * A gradient callback requires a matrix callback (::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise).
 * \param[out] matrixOperator Full matrix operator.
 * \return cudensitymatStatus_t 
 *
 * \note The matrix storage is referenced, not copied: it must stay valid while the full matrix operator
 * is used, and cudensitymatMatrixOperatorDenseLocalAttachBuffer() can replace it.
 *
 * \note The optional matrix callback function is still expected to take the actual
 * tensor shape of the defined full matrix operator, namely, the tensor shape induced
 * by the provided array of the space mode extents.
 */
cudensitymatStatus_t cudensitymatCreateMatrixOperatorDenseLocal(
                    const cudensitymatHandle_t handle,
                    int32_t numSpaceModes,
                    const int64_t spaceModeExtents[],
                    cudaDataType_t dataType,
                    void * matrixData,
                    cudensitymatWrappedTensorCallback_t matrixCallback,
                    cudensitymatWrappedTensorGradientCallback_t matrixGradientCallback,
                    cudensitymatMatrixOperator_t * matrixOperator);

/**
 * \brief Creates a batch of full matrix operators acting on all quantum
 * state modes (aka space modes) from an array of dense matrices stored
 * (replicated) locally on each process. This is a batched version of the
 * `cudensitymatCreateMatrixOperatorDenseLocal` API function.
 *
 * \details This API function is used to create a batch of full matrix operators
 * stored contiguously in memory, where the batch size must match the batch size
 * of the quantum state acted on. A full matrix operator is a single tensor operator
 * represented by its square matrix acting in the full Hilbert space.
 * The dimension of the matrix is equal to the product of the extents
 * of all space modes. The elements of the provided dense matrix are
 * expected to be stored exactly in the same way as if the matrix operator
 * was defined as an elementary tensor operator acting in the full space
 * (acting on all space modes), please see description of the
 * `cudensitymatCreateElementaryOperatorBatch` API function.
 *
 * \param[in] handle Library handle.
 * \param[in] numSpaceModes Number of the (state) space modes acted on.
 * It must coincide with the total number of space modes in the Hilbert space.
 * \param[in] spaceModeExtents Extents of the (state) space modes acted on.
 * \param[in] batchSize Batch size (>= 1).
 * \param[in] dataType Matrix operator data type.
 * \param[in] matrixData GPU-accessible pointer to the matrix operator elements storage
 * where all matrix operator instances within the batch are stored contiguously in memory.
 * \param[in] matrixCallback Optional user-defined batched tensor callback function which can
 * be called later to fill in the matrix elements in the provided batched storage, or NULL.
 * Note that the provided batched tensor callback function is expected to fill in all matrix
 * instances within the batch in one call.
 * \param[in] matrixGradientCallback Optional user-defined batched tensor gradient callback function
 * which can be called later to compute the Vector-Jacobian Product (VJP) for the batched matrix operator,
 * to produce gradients with respect to the batched user-defined real parameters, or NULL.
 * A gradient callback requires a matrix callback (::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise).
 * \param[out] matrixOperator Batched full matrix operator (a batch of full matrix operators).
 * \return cudensitymatStatus_t 
 *
 * \note The matrix storage is referenced, not copied: it must stay valid while the full matrix operator
 * is used, and cudensitymatMatrixOperatorDenseLocalAttachBuffer() can replace it.
 *
 * \note The optional batched matrix callback function is still expected to take the actual
 * tensor shape of the defined full matrix operator, namely, the tensor shape induced
 * by the provided array of the space mode extents and the corresponding batch size (last mode).
 */
cudensitymatStatus_t cudensitymatCreateMatrixOperatorDenseLocalBatch(
                    const cudensitymatHandle_t handle,
                    int32_t numSpaceModes,
                    const int64_t spaceModeExtents[],
                    int64_t batchSize,
                    cudaDataType_t dataType,
                    void * matrixData,
                    cudensitymatWrappedTensorCallback_t matrixCallback,
                    cudensitymatWrappedTensorGradientCallback_t matrixGradientCallback,
                    cudensitymatMatrixOperator_t * matrixOperator);

/**
 * \brief Destroys a full matrix operator (simple or batched).
 * 
 * \param[in] matrixOperator Full matrix operator.
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatDestroyMatrixOperator(cudensitymatMatrixOperator_t matrixOperator);

/**
 * \brief Creates a matrix product operator (MPO) acting on a subset of quantum
 * state modes (aka space modes).
 *
 * The MPO consists of `numSpaceModes` site tensors, one per site, indexed from
 * 0 to `numSpaceModes - 1`. For open boundary conditions the site tensor mode
 * ordering is:
 *   - Site 0 (leftmost):           [phys_ket, right_bond, phys_bra]
 *   - Sites 1 .. N-2 (interior):   [left_bond, phys_ket, right_bond, phys_bra]
 *   - Site N-1 (rightmost):        [left_bond, phys_ket, phys_bra]
 *
 * where `phys_ket` and `phys_bra` both have extent `spaceModeExtents[i]`,
 * `left_bond` has extent `bondExtents[i-1]`, and `right_bond` has extent
 * `bondExtents[i]`.
 *
 * When an MPO acts on an MPS state (operator action, time propagation, eigen-decomposition), the `phys_ket`
 * mode of each site tensor is contracted with the physical mode of the input MPS, and the `phys_bra` mode becomes
 * the physical mode of the result. Hence, viewed as a matrix whose row (ket) index is `phys_ket` and whose
 * column (bra) index is `phys_bra`, which is the convention of elementary tensor operators acting from the left
 * (see cudensitymatCreateElementaryOperator()), an MPO acts as the transpose of that matrix.
 *
 * MPO products can be applied to MPS states only: operators containing them return
 * ::CUDENSITYMAT_STATUS_NOT_SUPPORTED when prepared for dense quantum states. An MPO cannot be batched.
 *
 * \param[in] handle Library handle.
 * \param[in] numSpaceModes Number of the (state) space modes acted on.
 * \param[in] spaceModeExtents Extents of the (state) space modes acted on.
 * \param[in] boundaryCondition Boundary condition, which must be ::CUDENSITYMAT_BOUNDARY_CONDITION_OPEN
 * (::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise).
 * \param[in] bondExtents Extents of the bond modes. The length of the array must be equal to the number of
 * space modes minus one, where `bondExtents[i]` is the bond dimension between site `i` and site `i+1`.
 * The pointer must not be NULL, also for a single-site MPO.
 * \param[in] dataType Matrix product operator data type.
 * \param[in] tensorData GPU-accessible pointers to the elements of each site tensor
 * constituting the matrix product operator (`tensorData[i]` points to site `i`). The storage is referenced,
 * not copied: it must stay valid while the matrix product operator is used. Every `tensorData[i]` must be
 * non-NULL (this is currently not checked at creation).
 * \param[in] tensorCallbacks Optional user-defined tensor callback functions (for each MPO tensor)
 * which can be called later to fill in the matrix product operator elements in the provided storage, or NULL.
 * \param[in] tensorGradientCallbacks Tensor gradient callback functions (for each MPO tensor). Gradients with
 * respect to MPO tensors are currently not supported: the gradient callbacks are ignored, so pass NULL.
 * \param[out] matrixProductOperator Matrix product operator.
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatCreateMatrixProductOperator(
                    const cudensitymatHandle_t handle,
                    int32_t numSpaceModes,
                    const int64_t spaceModeExtents[],
                    cudensitymatBoundaryCondition_t boundaryCondition,
                    const int64_t bondExtents[],
                    cudaDataType_t dataType,
                    void * tensorData[],
                    cudensitymatWrappedTensorCallback_t tensorCallbacks[],
                    cudensitymatWrappedTensorGradientCallback_t tensorGradientCallbacks[],
                    cudensitymatMatrixProductOperator_t * matrixProductOperator);

/**
 * \brief Destroys a matrix product operator (MPO).
 * 
 * \param[in] matrixProductOperator Matrix product operator.
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatDestroyMatrixProductOperator(cudensitymatMatrixProductOperator_t matrixProductOperator);

/**
 * \brief Creates an empty operator term which is going to be a sum
 * of products of either elementary tensor operators or full matrix
 * operators. Each individual elementary tensor operator within a product
 * acts on a subset of space modes, either from the left or from the right
 * (for each mode). Each full matrix operator within a product acts on all
 * space modes, either from the left or from the right (for all modes).
 *
 * \note The created operator term will only be able to act on the quantum
 * states which reside in the same space where the operator term is set to act.
 *
 * \param[in] handle Library handle.
 * \param[in] numSpaceModes Number of modes (quantum degrees of freedom) defining
 * the primary/dual tensor product space in which the operator term will act.
 * \param[in] spaceModeExtents Extents of the modes (quantum degrees of freedom)
 * defining the primary/dual tensor product space in which the operator term will act.
 * \param[out] operatorTerm Operator term.
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatCreateOperatorTerm(
                    const cudensitymatHandle_t handle,
                    int32_t numSpaceModes,
                    const int64_t spaceModeExtents[],
                    cudensitymatOperatorTerm_t * operatorTerm);

/**
 * \brief Destroys an operator term.
 * 
 * \param[in] operatorTerm Operator term.
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatDestroyOperatorTerm(cudensitymatOperatorTerm_t operatorTerm);

/**
 * \brief Appends a product of elementary tensor operators
 * acting on quantum state modes to the operator term.
 *
 * \details The elementary tensor operators constituting the provided
 * tensor operator product are applied to the quantum state in-order,
 * each elementary tensor operator acting on a quantum state mode
 * either on the left or on the right, or both.
 *
 * \param[in] handle Library handle.
 * \param[inout] operatorTerm Operator term.
 * \param[in] numElemOperators Number of elementary tensor operators
 * in the tensor operator product.
 * \param[in] elemOperators Elementary tensor operators constituting
 * the tensor operator product.
 * \param[in] stateModesActedOn State modes acted on by the tensor operator product.
 * This is a concatenated list of the state modes acted on by all constituting elementary
 * tensor operators in the same order how they appear in the elemOperators argument.
 * Each entry must be in the range [0, numSpaceModes) of the operator term: a negative entry returns
 * ::CUDENSITYMAT_STATUS_INVALID_VALUE, whereas larger entries are currently not checked.
 * \param[in] modeActionDuality Duality status of each mode action, that is,
 * whether the action applies to a ket mode of the quantum state (value zero)
 * or a bra mode of the quantum state (positive value). Negative values return
 * ::CUDENSITYMAT_STATUS_INVALID_VALUE; a bra-mode action on a pure quantum state returns
 * ::CUDENSITYMAT_STATUS_INVALID_VALUE at Prepare.
 * \param[in] coefficient Constant (static) complex scalar coefficient
 * associated with the appended tensor operator product.
 * \param[in] coefficientCallback Optional user-defined complex scalar callback function
 * which can be called later to update the scalar coefficient associated with
 * the tensor operator product, or NULL. The total coefficient associated with
 * the tensor operator product is a product of the constant coefficient and
 * the result of the scalar callback function, if defined.
 * \param[in] coefficientGradientCallback Optional user-defined scalar gradient callback
 * function which can be called later to compute the gradients of the complex scalar coefficient
 * with respect to the user-defined real parameters, or NULL. A gradient callback requires a coefficient
 * callback (::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise).
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatOperatorTermAppendElementaryProduct(
                    const cudensitymatHandle_t handle,
                    cudensitymatOperatorTerm_t operatorTerm,
                    int32_t numElemOperators,
                    const cudensitymatElementaryOperator_t elemOperators[],
                    const int32_t stateModesActedOn[],
                    const int32_t modeActionDuality[],
                    cuDoubleComplex coefficient,
                    cudensitymatWrappedScalarCallback_t coefficientCallback,
                    cudensitymatWrappedScalarGradientCallback_t coefficientGradientCallback);

/**
 * \brief Appends a batch of elementary tensor operator products
 * acting on quantum state modes to the operator term.
 *
 * \details This is a batched version of the `cudensitymatOperatorTermAppendElementaryProduct`
 * API function in which the provided static coefficients form an array of some length given
 * by the `batchSize` argument. The provided elementary tensor operators themselves may or
 * may not be batched. If any of them is batched itself, its batch size must match the
 * `batchSize` argument. Furthermore, all non-unity batch sizes must match the batch size
 * of the quantum state acted on.
 *
 * \note The `staticCoefficients` and `totalCoefficients` arrays are referenced, not copied: they must stay
 * valid while the operator is used. For a real data type of the quantum state (`CUDA_R_32F`, `CUDA_R_64F`),
 * only the real parts of the coefficients are used; the imaginary parts of the `staticCoefficients` array (or of
 * the buffer mapped to it by cudensitymatAttachBatchedCoefficients()) are ignored.
 *
 * \param[in] handle Library handle.
 * \param[inout] operatorTerm Operator term.
 * \param[in] numElemOperators Number of elementary tensor operators
 * in the tensor operator product.
 * \param[in] elemOperators Elementary tensor operators constituting
 * the tensor operator product (each elementary tensor operator may or may not be batched).
 * \param[in] stateModesActedOn State modes acted on by the tensor operator product.
 * This is a concatenated list of the state modes acted on by all constituting elementary
 * tensor operators in the same order how they appear in the elemOperators argument.
 * \param[in] modeActionDuality Duality status of each mode action, that is,
 * whether the action applies to a ket mode of the quantum state (value zero)
 * or a bra mode of the quantum state (positive value).
 * \param[in] batchSize Batch size (>= 1).
 * \param[in] staticCoefficients GPU-accessible array of constant (static) complex scalar coefficients
 * associated with the appended batch of elementary tensor operator products (of length `batchSize`).
 * \param[out] totalCoefficients GPU-accessible storage for the array of total complex scalar coefficients
 * associated with the appended batch of elementary tensor operator products (of length `batchSize`).
 * Each coefficient will be a product of a static coefficient and a dynamic coefficient generated
 * by the provided scalar callback during the computation phase, which writes this array. It is required
 * with a scalar callback (::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise); if the scalar callback is not
 * supplied here (NULL), this argument can also be set to NULL.
 * \param[in] coefficientCallback Optional user-defined batched complex scalar callback function
 * which can be called later to update the array of dynamic scalar coefficients associated with
 * the defined batch of elementary tensor operator products, or NULL. The total coefficient
 * associated with an elementary tensor operator product is a product of the constant (static)
 * coefficient and the result of the scalar callback function, if defined.
 * \param[in] coefficientGradientCallback Optional user-defined batched scalar gradient callback function
 * which can be called later to compute the gradients of the batched complex scalar coefficients
 * with respect to the batched user-defined real parameters, or NULL. A gradient callback requires a
 * coefficient callback (::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise).
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatOperatorTermAppendElementaryProductBatch(
                    const cudensitymatHandle_t handle,
                    cudensitymatOperatorTerm_t operatorTerm,
                    int32_t numElemOperators,
                    const cudensitymatElementaryOperator_t elemOperators[],
                    const int32_t stateModesActedOn[],
                    const int32_t modeActionDuality[],
                    int64_t batchSize,
                    const cuDoubleComplex staticCoefficients[],
                    cuDoubleComplex totalCoefficients[],
                    cudensitymatWrappedScalarCallback_t coefficientCallback,
                    cudensitymatWrappedScalarGradientCallback_t coefficientGradientCallback);

/**
 * \brief Appends a product of full matrix operators, each
 * acting on all quantum state modes, to the operator term.
 *
 * \details The full matrix operators constituting the provided
 * matrix operator product are applied to the quantum state in-order,
 * either on the left or on the right, either normal or in the
 * conjugate-transposed form.
 *
 * \param[in] handle Library handle.
 * \param[inout] operatorTerm Operator term.
 * \param[in] numMatrixOperators Number of full matrix operators
 * in the matrix operator product.
 * \param[in] matrixOperators Full matrix operators constituting
 * the matrix operator product.
 * \param[in] matrixConjugation Hermitian conjugation status of each matrix
 * in the matrix operator product (zero means normal, positive integer means
 * conjugate-transposed). For real matrices, hermitean conjugation reduces
 * to a mere matrix transpose since there is no complex conjugation involved.
 * \param[in] actionDuality Duality status of each matrix operator action,
 * that is, whether it acts on all ket modes of the quantum state (value zero)
 * or on all bra modes of the quantum state (positive integer value).
 * \param[in] coefficient Constant (static) complex scalar coefficient associated
 * with the matrix operator product.
 * \param[in] coefficientCallback Optional user-defined complex scalar callback function
 * which can be called later to update the scalar coefficient associated with
 * the matrix operator product, or NULL. The total coefficient associated with
 * the matrix operator product is a product of the constant coefficient and
 * the result of the scalar callback function, if defined.
 * \param[in] coefficientGradientCallback Optional user-defined scalar gradient callback
 * function which can be called later to compute the gradients of the complex scalar coefficient
 * with respect to the user-defined real parameters, or NULL. A gradient callback requires a coefficient
 * callback (::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise).
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatOperatorTermAppendMatrixProduct(
                    const cudensitymatHandle_t handle,
                    cudensitymatOperatorTerm_t operatorTerm,
                    int32_t numMatrixOperators,
                    const cudensitymatMatrixOperator_t matrixOperators[],
                    const int32_t matrixConjugation[],
                    const int32_t actionDuality[],
                    cuDoubleComplex coefficient,
                    cudensitymatWrappedScalarCallback_t coefficientCallback,
                    cudensitymatWrappedScalarGradientCallback_t coefficientGradientCallback);

/**
 * \brief Appends a batch of full matrix operators to the operator term,
 * each full matrix operator acting on all quantum state modes. This is
 * a batched version of the `cudensitymatOperatorTermAppendMatrixProduct` API function.
 *
 * \details This is a batched version of the `cudensitymatOperatorTermAppendMatrixProduct`
 * API function in which the provided coefficients form an array of some length given by
 * the `batchSize` argument. The provided full matrix operator itself may or may not be batched.
 * If it is batched, its batch size must match the one the `batchSize` argument. If the full
 * matrix operator itself is not batched, the same matrix will be used for all batch instances
 * defined here. Furthermore, all non-unity batch sizes must match the batch size of the quantum
 * state acted on.
 *
 * \note The `staticCoefficients` and `totalCoefficients` arrays are referenced, not copied: they must stay
 * valid while the operator is used. For a real data type of the quantum state (`CUDA_R_32F`, `CUDA_R_64F`),
 * only the real parts of the coefficients are used; the imaginary parts of the `staticCoefficients` array (or of
 * the buffer mapped to it by cudensitymatAttachBatchedCoefficients()) are ignored.
 *
 * \param[in] handle Library handle.
 * \param[inout] operatorTerm Operator term.
 * \param[in] numMatrixOperators Number of full matrix operators
 * in the matrix operator product.
 * \param[in] matrixOperators Full matrix operators constituting
 * the matrix operator product (each full matrix operator may or may not be batched).
 * \param[in] matrixConjugation Hermitian conjugation status of each matrix
 * in the matrix operator product (zero means normal, positive integer means
 * conjugate-transposed). For real matrices, hermitean conjugation reduces
 * to a mere matrix transpose since there is no complex conjugation involved.
 * \param[in] actionDuality Duality status of each matrix operator action,
 * that is, whether it acts on all ket modes of the quantum state (value zero)
 * or on all bra modes of the quantum state (positive integer value).
 * \param[in] batchSize Batch size (>= 1).
 * \param[in] staticCoefficients GPU-accessible array of constant (static) complex scalar coefficients
 * associated with the appended batch of full matrix operator products (of length `batchSize`).
 * \param[out] totalCoefficients GPU-accessible storage for the array of total complex scalar coefficients
 * associated with the appended batch of full matrix operator products (of length `batchSize`).
 * Each coefficient will be a product of a static coefficient and a dynamic coefficient generated
 * by the provided scalar callback during the computation phase, which writes this array. It is required
 * with a scalar callback (::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise); if the scalar callback is not
 * supplied here (NULL), this argument can also be set to NULL.
 * \param[in] coefficientCallback Optional user-defined batched complex scalar callback function
 * which can be called later to update the array of dynamic scalar coefficients associated with
 * the defined batch of full matrix operator products, or NULL. The total coefficient
 * associated with an elementary tensor operator product is a product of the constant
 * (static) coefficient and the result of the scalar callback function, if defined.
 * \param[in] coefficientGradientCallback Optional user-defined batched scalar gradient callback function
 * which can be called later to compute the gradients of the batched complex scalar coefficients
 * with respect to the batched user-defined real parameters, or NULL. A gradient callback requires a
 * coefficient callback (::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise).
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatOperatorTermAppendMatrixProductBatch(
                    const cudensitymatHandle_t handle,
                    cudensitymatOperatorTerm_t operatorTerm,
                    int32_t numMatrixOperators,
                    const cudensitymatMatrixOperator_t matrixOperators[],
                    const int32_t matrixConjugation[],
                    const int32_t actionDuality[],
                    int64_t batchSize,
                    const cuDoubleComplex staticCoefficients[],
                    cuDoubleComplex totalCoefficients[],
                    cudensitymatWrappedScalarCallback_t coefficientCallback,
                    cudensitymatWrappedScalarGradientCallback_t coefficientGradientCallback);

/**
 * \brief Appends a product of matrix product operators (MPOs) to the operator term.
 *
 * \details MPO products act on MPS states only: an operator containing an MPO product returns
 * ::CUDENSITYMAT_STATUS_NOT_SUPPORTED when it is prepared for dense quantum states. For MPS states, the
 * MPO product must act on the ket modes: `modeActionDuality` and the duality of the operator term in the
 * operator (cudensitymatOperatorAppendTerm()) must be zero. Nonzero values are not supported. Currently, a nonzero
 * `modeActionDuality` is not checked (it is treated as zero) except by the shift-invert DMRG eigen-decomposition,
 * which returns ::CUDENSITYMAT_STATUS_NOT_SUPPORTED; a nonzero operator term duality is treated as zero by the
 * operator action on MPS states and returns ::CUDENSITYMAT_STATUS_INTERNAL_ERROR in the time propagation and the
 * ground-state DMRG eigen-decomposition (::CUDENSITYMAT_STATUS_NOT_SUPPORTED in the shift-invert one).
 *
 * \param[in] handle Library handle.
 * \param[inout] operatorTerm Operator term.
 * \param[in] numMPOOperators Number of MPO operators in the MPO product.
 * \param[in] mpoOperators MPO operators constituting the MPO product.
 * \param[in] mpoConjugation Hermitian conjugation status of each MPO in the MPO product
 * (zero means normal, positive integer means conjugate-transposed), or NULL (no conjugation).
 * \param[in] stateModesActedOn State modes acted on by the product of matrix product operators.
 * This is a concatenated list of the state modes acted on by all constituting MPO operators
 * in the same order how they appear in the mpoOperators argument.
 * \param[in] modeActionDuality Duality status of each mode action, that is,
 * whether the action applies to a ket mode of the quantum state (value zero)
 * or a bra mode of the quantum state (positive value), which must be zero for MPS states.
 * \param[in] coefficient Constant (static) complex scalar coefficient associated
 * with the MPO product.
 * \param[in] coefficientCallback Optional user-defined complex scalar callback function
 * which can be called later to update the scalar coefficient associated with
 * the MPO product, or NULL. The total coefficient associated with the MPO product
 * is a product of the constant coefficient and the result of the scalar callback function, if defined.
 * \param[in] coefficientGradientCallback Optional user-defined scalar gradient callback
 * function which can be called later to compute the gradients of the complex scalar coefficient
 * with respect to the user-defined real parameters, or NULL. A gradient callback requires a coefficient
 * callback (::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise).
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatOperatorTermAppendMPOProduct(
                    const cudensitymatHandle_t handle,
                    cudensitymatOperatorTerm_t operatorTerm,
                    int32_t numMPOOperators,
                    const cudensitymatMatrixProductOperator_t mpoOperators[],
                    const int32_t mpoConjugation[],
                    const int32_t stateModesActedOn[],
                    const int32_t modeActionDuality[],
                    cuDoubleComplex coefficient,
                    cudensitymatWrappedScalarCallback_t coefficientCallback,
                    cudensitymatWrappedScalarGradientCallback_t coefficientGradientCallback);

/**
 * \brief Creates an empty operator which is going to be
 * a collection of operator terms with some coefficients.
 *
 * \details If the operator is expected to act on a pure quantum state,
 * it is just a regular operator that will act on the pure state vector
 * from one side. If the operator is expected to act on a mixed quantum state,
 * its action can become more complicated where it may act on both sides
 * of the density matrix representing the mixed quantum state. In this case,
 * the operator is specifically called the super-operator. However, one
 * should note that in both cases this is still a mathematical operator,
 * just acting on a different kind of mathematical vector.
 *
 * \note The created operator will only be able to act on the quantum states
 * which reside in the same space where the operator is set to act.
 *
 * \param[in] handle Library handle.
 * \param[in] numSpaceModes Number of modes (degrees of freedom) defining
 * the primary/dual tensor product space in which the operator term will act.
 * \param[in] spaceModeExtents Extents of the modes (degrees of freedom) defining
 * the primary/dual tensor product space in which the operator term will act.
 * \param[out] superoperator Operator.
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatCreateOperator(
                    const cudensitymatHandle_t handle,
                    int32_t numSpaceModes,
                    const int64_t spaceModeExtents[],
                    cudensitymatOperator_t * superoperator);

/**
 * \brief Destroys an operator.
 * 
 * \param[in] superoperator Operator.
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatDestroyOperator(cudensitymatOperator_t superoperator);
                    
/**
 * \brief Appends an operator term to the operator.
 * 
 * \param[in] handle Library handle.
 * \param[inout] superoperator Operator.
 * \param[in] operatorTerm Operator term.
 * \param[in] duality Duality status of the operator term action as a whole.
 * If not zero, the duality status of each mode action inside the operator
 * term will be flipped, that is, action from the left will be replaced by
 * action from the right, and vice versa.
 * \param[in] coefficient Constant (static) complex scalar coefficient
 * associated with the operator term.
 * \param[in] coefficientCallback Optional user-defined complex scalar callback function
 * which can be called later to update the scalar coefficient associated with
 * the operator term, or NULL. The total coefficient associated with
 * the operator term is a product of the constant coefficient and
 * the result of the scalar callback function, if defined.
 * \param[in] coefficientGradientCallback Optional user-defined scalar gradient callback
 * function which can be called later to compute the gradients of the complex scalar coefficient
 * with respect to the user-defined real parameters, or NULL. A gradient callback requires a coefficient
 * callback (::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise).
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatOperatorAppendTerm(
                    const cudensitymatHandle_t handle,
                    cudensitymatOperator_t superoperator,
                    cudensitymatOperatorTerm_t operatorTerm,
                    int32_t duality,
                    cuDoubleComplex coefficient,
                    cudensitymatWrappedScalarCallback_t coefficientCallback,
                    cudensitymatWrappedScalarGradientCallback_t coefficientGradientCallback);

/**
 * \brief Appends a batch of operator terms to the operator.
 *
 * \details This is a batched version of the `cudensitymatOperatorAppendTerm`
 * API function in which the provided coefficients form an array of some length
 * given by the `batchSize` argument. The operator term itself may or may not be
 * batched, that is, it may or may not contain batched components (batched
 * elementary tensor operator products or batched full matrix operator products).
 * If any of its components is batched, the batch sizes must match. They also
 * must match the batch size of the quantum state acted on. If any of the operator
 * terms or elementary tensor operators or full matrix operators inside any operator
 * term is not batched, its value will be replicated along the batch dimension.
 *
 * \note The `staticCoefficients` and `totalCoefficients` arrays are referenced, not copied: they must stay
 * valid while the operator is used. For a real data type of the quantum state (`CUDA_R_32F`, `CUDA_R_64F`),
 * only the real parts of the coefficients are used; the imaginary parts of the `staticCoefficients` array (or of
 * the buffer mapped to it by cudensitymatAttachBatchedCoefficients()) are ignored.
 *
 * \param[in] handle Library handle.
 * \param[inout] superoperator Operator.
 * \param[in] operatorTerm Operator term.
 * \param[in] duality Duality status of the operator term action as a whole.
 * If not zero, the duality status of each mode action inside the operator
 * term will be flipped, that is, action from the left will be replaced by
 * action from the right, and vice versa.
 * \param[in] batchSize Batch size (>= 1).
 * \param[in] staticCoefficients GPU-accessible array of constant (static) complex scalar
 * coefficients associated with the appended batch of operator terms (of length `batchSize`).
 * \param[out] totalCoefficients GPU-accessible storage for the array of total complex scalar
 * coefficients associated with the appended batch of operator terms (of length `batchSize`).
 * Each coefficient will be a product of a static coefficient and a dynamic coefficient
 * generated by the coefficient callback during the computation phase, which writes this array.
 * It is required with a coefficient callback (::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise); if the
 * scalar callback is not supplied here (NULL), this argument can also be set to NULL.
 * \param[in] coefficientCallback Optional user-defined batched complex scalar callback
 * function which can be called later to update the array of scalar coefficients
 * associated with the defined batch of operator terms, or NULL. The total coefficient
 * associated with an operator term is a product of the constant (static) coefficient
 * and the result of the scalar callback function, if defined.
 * \param[in] coefficientGradientCallback Optional user-defined batched scalar gradient callback
 * function which can be called later to compute the gradients of the batched complex scalar coefficients
 * with respect to the batched user-defined real parameters, or NULL. A gradient callback requires a
 * coefficient callback (::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise).
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatOperatorAppendTermBatch(
                    const cudensitymatHandle_t handle,
                    cudensitymatOperator_t superoperator,
                    cudensitymatOperatorTerm_t operatorTerm,
                    int32_t duality,
                    int64_t batchSize,
                    const cuDoubleComplex staticCoefficients[],
                    cuDoubleComplex totalCoefficients[],
                    cudensitymatWrappedScalarCallback_t coefficientCallback,
                    cudensitymatWrappedScalarGradientCallback_t coefficientGradientCallback);

/**
 * \brief Attaches batched coefficients to the operator's term and product coefficients.
 *
 * \details This function is used to attach batched coefficients to the operator's term and product coefficients.
 * This is used when the batched coefficients are unavailable during the preparation phase, but are available during the action phase.
 * A temporary buffer is used as a placeholder for the batched coefficients until the operator is prepared for action.
 * This API function maps the temporary buffer to the actual batched coefficients buffer and will be used during the action phase.
 *
 * A placeholder is a pointer with an odd address, passed as the `staticCoefficients` or `totalCoefficients`
 * argument of a batched append function (cudensitymatOperatorTermAppendElementaryProductBatch(),
 * cudensitymatOperatorTermAppendMatrixProductBatch(), cudensitymatOperatorAppendTermBatch()); Prepare functions
 * never access it. Each call replaces the previous mapping of the operator as a whole; the operator term and
 * operator product pairs are merged into one mapping, and placeholders which do not occur in the operator are
 * ignored. The mapping must cover every placeholder of the operator before the first Compute call which uses
 * the operator (a placeholder without a mapping currently returns ::CUDENSITYMAT_STATUS_INTERNAL_ERROR at
 * Compute), and it can be replaced between Compute calls. The actual buffers are referenced, not copied:
 * they must stay valid while the mapping is used. A NULL array or entry, a negative count, or an empty
 * mapping returns ::CUDENSITYMAT_STATUS_INVALID_VALUE.
 *
 * \param[in] handle Library handle.
 * \param[inout] superoperator Operator.
 * \param[in] numOperatorTermBatchedCoeffs Number of batched coefficients in the operator term. 
 * \param[in] operatorTermBatchedCoeffsTmp Temporary buffer for the batched coefficients in the operator term.
 * \param[in] operatorTermBatchedCoeffs Actual buffer for the batched coefficients in the operator term.
 * \param[in] numOperatorProductBatchedCoeffs Number of batched coefficients in the operator product. 
 * \param[in] operatorProductBatchedCoeffsTmp Temporary buffer for the batched coefficients in the operator product.
 * \param[in] operatorProductBatchedCoeffs Actual buffer for the batched coefficients in the operator product.
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatAttachBatchedCoefficients(
                      const cudensitymatHandle_t handle,
                      cudensitymatOperator_t superoperator,
                      int32_t numOperatorTermBatchedCoeffs,
                      void * operatorTermBatchedCoeffsTmp[],
                      void * operatorTermBatchedCoeffs[],
                      int32_t numOperatorProductBatchedCoeffs,
                      void * operatorProductBatchedCoeffsTmp[],
                      void * operatorProductBatchedCoeffs[]);

// ============================================================================
// State-Fitting Split-Scope ALS Configuration API
// ============================================================================

/**
 * \brief Creates a variational ALS split-scope state-fitting configuration object with default settings.
 *
 * \param[in] handle Library handle.
 * \param[out] config ALS split-scope state-fitting configuration object.
 * \return cudensitymatStatus_t
 */
cudensitymatStatus_t cudensitymatCreateStateFittingScopeSplitALSConfig(
                    const cudensitymatHandle_t handle,
                    cudensitymatStateFittingScopeSplitALSConfig_t * config);

/**
 * \brief Destroys a variational ALS split-scope state-fitting configuration object.
 *
 * \param[in] config ALS split-scope state-fitting configuration object.
 * \return cudensitymatStatus_t
 */
cudensitymatStatus_t cudensitymatDestroyStateFittingScopeSplitALSConfig(cudensitymatStateFittingScopeSplitALSConfig_t config);

/**
 * \brief Sets an attribute of the variational ALS split-scope state-fitting configuration.
 *
 * \param[in] handle Library handle.
 * \param[inout] config ALS split-scope state-fitting configuration object.
 * \param[in] attribute Attribute to set.
 * \param[in] attributeValue Pointer to the attribute value.
 * \param[in] attributeSize Size of the attribute value in bytes.
 * \return cudensitymatStatus_t
 *
 * \note The library captures the attribute by value at this call; the caller
 * retains ownership of `attributeValue` (and of any nested sub-config handles
 * it points to) and may destroy the source as soon as the call returns.
 */
cudensitymatStatus_t cudensitymatStateFittingScopeSplitALSConfigSetAttribute(
                    const cudensitymatHandle_t handle,
                    cudensitymatStateFittingScopeSplitALSConfig_t config,
                    cudensitymatStateFittingScopeSplitALSConfigAttribute_t attribute,
                    const void * attributeValue,
                    size_t attributeSize);

/**
 * \brief Gets an attribute of the variational ALS split-scope state-fitting configuration.
 *
 * \param[in] handle Library handle.
 * \param[in] config ALS split-scope state-fitting configuration object.
 * \param[in] attribute Attribute to get.
 * \param[out] attributeValue Pointer to store the attribute value.
 * \param[in] attributeSize Size of the buffer in bytes.
 * \return cudensitymatStatus_t
 *
 * \note The destination at `attributeValue` is caller-owned: scalar attributes
 * are written directly into the supplied storage; sub-config-handle attributes
 * (where applicable) require the caller to first allocate the destination via
 * the corresponding `cudensitymatCreate*Config` call, after which the bound
 * sub-configuration is copied into it by value.
 */
cudensitymatStatus_t cudensitymatStateFittingScopeSplitALSConfigGetAttribute(
                    const cudensitymatHandle_t handle,
                    const cudensitymatStateFittingScopeSplitALSConfig_t config,
                    cudensitymatStateFittingScopeSplitALSConfigAttribute_t attribute,
                    void * attributeValue,
                    size_t attributeSize);

// ============================================================================
// State-Fitting Approach LinSolve Configuration API
// ============================================================================

/**
 * \brief Creates a LinSolve state-fitting approach configuration object with default settings.
 *
 * \param[in] handle Library handle.
 * \param[out] config LinSolve state-fitting approach configuration object.
 * \return cudensitymatStatus_t
 */
cudensitymatStatus_t cudensitymatCreateStateFittingApproachLinSolveConfig(
                    const cudensitymatHandle_t handle,
                    cudensitymatStateFittingApproachLinSolveConfig_t * config);

/**
 * \brief Destroys a LinSolve state-fitting approach configuration object.
 *
 * \param[in] config LinSolve state-fitting approach configuration object.
 * \return cudensitymatStatus_t
 */
cudensitymatStatus_t cudensitymatDestroyStateFittingApproachLinSolveConfig(cudensitymatStateFittingApproachLinSolveConfig_t config);

/**
 * \brief Sets an attribute of the LinSolve state-fitting approach configuration.
 *
 * \param[in] handle Library handle.
 * \param[inout] config LinSolve state-fitting approach configuration object.
 * \param[in] attribute Attribute to set.
 * \param[in] attributeValue Pointer to the attribute value.
 * \param[in] attributeSize Size of the attribute value in bytes.
 * \return cudensitymatStatus_t
 *
 * \note The library captures the attribute by value at this call; the caller
 * retains ownership of `attributeValue` (and of any nested sub-config handles
 * it points to) and may destroy the source as soon as the call returns.
 */
cudensitymatStatus_t cudensitymatStateFittingApproachLinSolveConfigSetAttribute(
                    const cudensitymatHandle_t handle,
                    cudensitymatStateFittingApproachLinSolveConfig_t config,
                    cudensitymatStateFittingApproachLinSolveConfigAttribute_t attribute,
                    const void * attributeValue,
                    size_t attributeSize);

/**
 * \brief Gets an attribute of the LinSolve state-fitting approach configuration.
 *
 * \param[in] handle Library handle.
 * \param[in] config LinSolve state-fitting approach configuration object.
 * \param[in] attribute Attribute to get.
 * \param[out] attributeValue Pointer to store the attribute value.
 * \param[in] attributeSize Size of the buffer in bytes.
 * \return cudensitymatStatus_t
 *
 * \note The destination at `attributeValue` is caller-owned: scalar attributes
 * are written directly into the supplied storage; sub-config-handle attributes
 * (where applicable) require the caller to first allocate the destination via
 * the corresponding `cudensitymatCreate*Config` call, after which the bound
 * sub-configuration is copied into it by value.
 */
cudensitymatStatus_t cudensitymatStateFittingApproachLinSolveConfigGetAttribute(
                    const cudensitymatHandle_t handle,
                    const cudensitymatStateFittingApproachLinSolveConfig_t config,
                    cudensitymatStateFittingApproachLinSolveConfigAttribute_t attribute,
                    void * attributeValue,
                    size_t attributeSize);

/**
 * \brief Prepares the operator for an action on a quantum state.
 *
 * \details In general, before the operator action on a specific
 * quantum state(s) can be computed, it needs to be prepared
 * for computation first, which is the purpose of this API function.
 * Preparing with one compute type does not affect the operator action, expectation value, or
 * eigen-spectrum objects prepared for the same operator with another compute type.
 * ::cudensitymatOperatorComputeAction uses the compute type of the last successful call of this function
 * for the same operator and quantum states of the same kind, shape, and structure.
 *
 * Supported quantum states: dense pure and dense mixed quantum states, batched or not, on a single-process
 * or distributed library context. MPS states return ::CUDENSITYMAT_STATUS_NOT_SUPPORTED (use an operator
 * action object created with the split scope instead, see cudensitymatCreateOperatorAction()), and so does
 * an operator containing MPO products. The input and output quantum states must be congruent (same space
 * mode extents, purity, batch size, and data type), and the batch size of a batched operator must equal
 * the batch size of the quantum states (::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise).
 *
 * \param[in] handle Library handle.
 * \param[inout] superoperator Operator.
 * \param[in] stateIn Representative input quantum state on which the operator
 * is supposed to act. The actual quantum state acted on during computation
 * may be different, but it has to be of the same shape, kind,
 * and factorization structure (topology, bond dimensions, etc).
 * \param[in] stateOut Representative output quantum state produced by the action
 * of the operator on the input quantum state. The actual quantum state acted on
 * during computation may be different, but it has to be of the same shape,
 * kind, and factorization structure (topology, bond dimensions, etc).
 * \param[in] computeType Requested compute type (see ::cudensitymatComputeType_t).
 * \param[in] workspaceSizeLimit Workspace buffer size limit (bytes), which must be positive. A limit too small
 * for the computation returns ::CUDENSITYMAT_STATUS_INSUFFICIENT_WORKSPACE, or ::CUDENSITYMAT_STATUS_INVALID_VALUE
 * when it cannot hold the intermediate data of the computation; on a distributed library context, the processes
 * whose own preparation succeeded return ::CUDENSITYMAT_STATUS_DISTRIBUTED_FAILURE in that case.
 * \param[inout] workspace Workspace descriptor, reset by Prepare.
 * The workspace size required for the computation will be set on exit.
 * \param[in] stream CUDA stream.
 * \return cudensitymatStatus_t 
 *
 * \note The required size of the workspace buffer returned inside
 * the workspace descriptor may sometimes be zero, in which case
 * there is no need to allocate a workspace buffer.
 *
 * \note The elementary operators of the operator must have the same data type as the dense
 * quantum states, otherwise ::CUDENSITYMAT_STATUS_INVALID_VALUE is returned.
 *
 * \note The operator, including its operator terms, elementary operators, full matrix operators, and
 * coefficient arrays, must stay alive and must not be modified (e.g., by appending an operator term)
 * between this call and the Compute calls which use the preparation; after a modification, Prepare
 * must be called again (::cudensitymatOperatorComputeAction returns ::CUDENSITYMAT_STATUS_INVALID_VALUE
 * otherwise).
 */
cudensitymatStatus_t cudensitymatOperatorPrepareAction(
                    const cudensitymatHandle_t handle,
                    cudensitymatOperator_t superoperator,
                    const cudensitymatState_t stateIn,
                    const cudensitymatState_t stateOut,
                    cudensitymatComputeType_t computeType,
                    size_t workspaceSizeLimit,
                    cudensitymatWorkspaceDescriptor_t workspace,
                    cudaStream_t stream);

/**
 * \brief Computes the action of the operator on a given input quantum state,
 * accumulating the result in the output quantum state (accumulative action).
 *
 * \details The action is added to the content of the output quantum state, which is not zeroed:
 * stateOut += Operator(time, params) * stateIn (initialize stateOut with
 * cudensitymatStateInitializeZero() to obtain the action alone). Compute is stream ordered; it blocks
 * the host when it invokes a CPU callback or the GPU callback of a non-batched coefficient (see
 * ::cudensitymatScalarCallback_t), and it may also synchronize the stream, e.g., when it is called on another
 * CUDA stream than the previous Compute or with a workspace buffer smaller than the reported size. On a
 * distributed library context, the call is collective and
 * blocks the host, and the storage of the input quantum state is used as scratch memory during the
 * call: its content is restored when the call succeeds and is undefined after a failure.
 *
 * \note The provided input and output quantum states must be of the same
 * kind, shape, and structure as the quantum states provided during
 * the preceding preparation phase.
 *
 * \note The operator action must have been prepared by ::cudensitymatOperatorPrepareAction
 * for quantum states of the same kind, shape, and structure. The computation uses the compute
 * type of the last successful preparation. Without such a preparation, Compute invokes no callback
 * and returns ::CUDENSITYMAT_STATUS_INVALID_VALUE, or the status the preparation would return for
 * the quantum states (e.g., ::CUDENSITYMAT_STATUS_NOT_SUPPORTED for a pure dense quantum state paired
 * with an MPS state).
 * 
 * \param[in] handle Library handle.
 * \param[inout] superoperator Operator.
 * \param[in] time Time value.
 * \param[in] batchSize Batch size (>=1), which must equal the batch size of every batched component
 * (coefficient or operator) of the operator (::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise).
 * \param[in] numParams Number of variable parameters defined by the user.
 * \param[in] params GPU-accessible pointer to an F-order 2d-array
 * of user-defined real parameter values: params[numParams, batchSize].
 * \param[in] stateIn Input quantum state (or a batch of input quantum states).
 * \param[inout] stateOut Updated resulting quantum state which
 * accumulates operator action on the input quantum state.
 * \param[in] workspace Allocated workspace descriptor.
 * \param[in] stream CUDA stream.
 * \return cudensitymatStatus_t 
 *
 * \warning The output quantum state cannot coincide with the input quantum state (this is not checked).
 */
cudensitymatStatus_t cudensitymatOperatorComputeAction(
                    const cudensitymatHandle_t handle,
                    cudensitymatOperator_t superoperator,
                    double time,
                    int64_t batchSize,
                    int32_t numParams,
                    const double * params,
                    const cudensitymatState_t stateIn,
                    cudensitymatState_t stateOut,
                    cudensitymatWorkspaceDescriptor_t workspace,
                    cudaStream_t stream);

/**
 * \brief Prepares backward differentiation of the operator action on a quantum state.
 *
 * \details In general, before the backward differentiation of the operator
 * action on a specific quantum state(s) can be computed, it needs to be prepared
 * for computation first, which is the purpose of this API function.
 * It requires a prior successful ::cudensitymatOperatorPrepareAction of the same operator for quantum
 * states of the same kind and shape with the same compute type (::CUDENSITYMAT_STATUS_INVALID_VALUE
 * otherwise). Supported quantum states: dense pure and dense mixed quantum states, batched or not, on a
 * single-process library context. MPS states and a distributed library context return
 * ::CUDENSITYMAT_STATUS_NOT_SUPPORTED.
 *
 * \param[in] handle Library handle.
 * \param[inout] superoperator Operator.
 * \param[in] stateIn Representative input quantum state on which the operator
 * is supposed to act. The actual quantum state acted on during computation
 * may be different, but it has to be of the same shape, kind,
 * and factorization structure (topology, bond dimensions, etc).
 * \param[in] stateOutAdj Representative adjoint of the output quantum state
 * produced by the action of the operator on the input quantum state. The actual
 * output quantum state acted on during computation may be different, but it has to be
 * of the same shape, kind, and factorization structure (topology, bond dimensions, etc).
 * \param[in] computeType Requested compute type (see ::cudensitymatComputeType_t).
 * The backward differentiation is prepared on the operator action prepared with this compute type
 * for quantum states of the same kind, shape, and structure. If ::cudensitymatOperatorPrepareAction
 * prepared the operator action for such quantum states, the compute type must be the one of its last
 * successful call (otherwise ::CUDENSITYMAT_STATUS_INVALID_VALUE is returned).
 * \param[in] workspaceSizeLimit Workspace buffer size limit (bytes), which must be positive.
 * \param[inout] workspace Workspace descriptor, reset by Prepare.
 * The workspace size required for the computation will be set on exit.
 * \param[in] stream CUDA stream.
 * \return cudensitymatStatus_t
 *
 * \note The required size of the workspace buffer returned inside
 * the workspace descriptor may sometimes be zero, in which case
 * there is no need to allocate a workspace buffer.
 */
cudensitymatStatus_t cudensitymatOperatorPrepareActionBackwardDiff(
                    const cudensitymatHandle_t handle,
                    cudensitymatOperator_t superoperator,
                    const cudensitymatState_t stateIn,
                    const cudensitymatState_t stateOutAdj,
                    cudensitymatComputeType_t computeType,
                    size_t workspaceSizeLimit,
                    cudensitymatWorkspaceDescriptor_t workspace,
                    cudaStream_t stream);

/**
 * \brief Computes backward differentiation of the operator action on a given quantum state.
 *
 * \details In general, an operator can be parameterized by a set of user-defined real parameters
 * which parameterize elementary tensor operators, matrix operators, and coefficients
 * which are used to define the operator. This function computes the partial derivatives
 * of the operator action on a quantum state with respect to the user-defined real parameters.
 * Specifically, the function computes the Vector-Jacobian Product (VJP) of the operator action
 * on the quantum state with respect to the user-defined real parameters. That is, given the adjoint
 * of the output quantum state, the function computes the following quantities:
 *   - partial derivatives of the cost function with respect to the user-defined real parameters
 *     which parameterize the operator (explicit derivatives).
 *   - adjoint of the input quantum state (implicit derivatives).
 * Symbolically, this can be expressed as follows:
 *
 *   Operator action:
 *     y[i] += A(p)[i,j] * x[j]
 *   where A(p) is the operator parameterized by N user-defined real parameters p[n], 1 <= n <= N,
 *   y is the output quantum state, and x is the input quantum state.
 *
 *   Forward derivatives:
 *     dy[i] = A[i,j] * dx[j] + dA[i,k] * x[k]
 *
 *   Backward derivatives (these two are computed by the current API function):
 *     Input quantum state adjoint: dc/dx[j] = dc/dy[i] * A[i,j]
 *     Partial operator derivatives: dc/dp[n] = dc/dy[i] * (dA[i,k] * x[k])/dp[n]
 *
 *     Given the above two quantities, the full operator action derivatives can be constructed as:
 *     Full operator action derivatives: dc/dp[n] = dc/dx[j] * dx[j]/dp[n] +
 *                                                  (dc/dy[i] * (dA[i,k] * x[k])/dp[n])
 *
 * When computing the partial operator derivatives, the term (dA[i,k] * x[k])/dp[n]
 * is computed as a sum of contributions over all differentiable elementary tensor
 * operators, matrix operators, and complex scalar coefficients which parameterize
 * the operator, as follows:
 *   dc/dp[n] = (dA[i,k] * x[k])/dp[n] = sum_j (dA[i,k] * x[k])/dQ[j] * dQ[j]/dp[n]
 * where Q[j] is a specific differentiable quantity (elementary tensor operator, matrix operator,
 * or complex scalar coefficient) which parameterizes the operator, and dQ[j]/dp[n]
 * is the partial derivative of Q[j] with respect to the n-th user-defined real parameter p[n].
 * Each dQ[j]/dp[n] is specified by a user-provided scalar/tensor gradient callback function
 * which takes the adjoint of the corresponding quantity Q[j] as an input argument (`scalarGrad`
 * or `tensorGrad`), multiplies it by the dQ[j]/dp[n] Jacobian, and accumulates the REAL part
 * of the result multiplied by TWO (since the total cost function is always real) in the output array
 * of partial derivatives with respect to the user-defined real parameters (argument `paramsGrad`).
 * If the state/operator is batched, the partial derivatives are computed for the entire batch,
 * in which case the `paramsGrad` array must have shape [numParams, batchSize] in the F-order.
 * The gradient callback functions are invoked with the batch size of the quantum states: when the
 * quantum states are batched, the `scalarGrad` and `tensorGrad` arrays passed to them are batched
 * (one adjoint per instance of the batch) also for a non-batched quantity Q[j], and the `params` and
 * `paramsGrad` arrays are the full [numParams, batchSize] arrays.
 *
 * Compute always blocks the host: the library waits on the host for the completion of the backward
 * differentiation work (before it invokes the gradient callbacks, and also when there are none), so the call
 * cannot be made while the stream is being captured into a CUDA graph.
 * 
 * \param[in] handle Library handle.
 * \param[inout] superoperator Operator.
 * \param[in] time Time value.
 * \param[in] batchSize Batch size (>=1), which must equal the batch size of the quantum states
 * (::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise).
 * \param[in] numParams Number of variable real parameters defined by the user.
 * \param[in] params GPU-accessible pointer to an F-order 2d-array
 * of user-defined real parameter values: params[numParams, batchSize].
 * \param[in] stateIn Input quantum state (or a batch).
 * \param[in] stateOutAdj Adjoint of the output quantum state (or a batch).
 * \param[inout] stateInAdj Adjoint of the input quantum state (or a batch).
 * Note that this array will not be zeroed out on entrance, it will be accumulated into.
 * \param[inout] paramsGrad GPU-accessible pointer where the partial derivatives with respect
 * to the user-defined real parameters will be accumulated (same shape as params).
 * Note that this array will not be zeroed out on entrance, it will be accumulated into.
 * \param[in] workspace Allocated workspace descriptor.
 * \param[in] stream CUDA stream.
 * \return cudensitymatStatus_t 
 *
 * \note The backward differentiation must have been prepared by
 * ::cudensitymatOperatorPrepareActionBackwardDiff for quantum states of the same kind,
 * shape, and structure. The computation uses the compute type of the last successful
 * preparation, regardless of later preparations of the operator action. Without such a
 * preparation, Compute invokes no callback and returns ::CUDENSITYMAT_STATUS_INVALID_VALUE, or the
 * status the preparation would return for the quantum states (e.g., ::CUDENSITYMAT_STATUS_NOT_SUPPORTED
 * for matrix product states).
 */
cudensitymatStatus_t cudensitymatOperatorComputeActionBackwardDiff(
                    const cudensitymatHandle_t handle,
                    cudensitymatOperator_t superoperator,
                    double time,
                    int64_t batchSize,
                    int32_t numParams,
                    const double * params,
                    const cudensitymatState_t stateIn,
                    const cudensitymatState_t stateOutAdj,
                    cudensitymatState_t stateInAdj,
                    double * paramsGrad,
                    cudensitymatWorkspaceDescriptor_t workspace,
                    cudaStream_t stream);

/**
 * \brief Creates an action descriptor for one or more operators,
 * thus defining an aggregate action of the operator(s) on a set
 * of input quantum states compliant with the operator domains,
 * where all input quantum states can also be batched.
 *
 * \details Specification of an operator itself is generally insufficient
 * for specifying the r.h.s. of the desired ordinary differential equation (ODE)
 * defining the evolution of the quantum state in time. In general,
 * the ODE r.h.s. specification requires specifying the action of one or more
 * operators on one or more (batched) quantum states (normally, density matrices).
 * The abstraction of the `OperatorAction` serves exactly this purpose.
 * When the aggregate operator action is computed, each provided operator
 * will act on its own input quantum state producing a contribution
 * to the same output quantum state.
 *
 * \note Sometimes one needs to solve a coupled system of ordinary
 * differential equations where a number of quantum states are
 * simultaneously evolved in time. In such a case, not all quantum
 * states have to affect the evolution of a given one of them.
 * To handle such cases, some of the operator-state products,
 * which do not contribute, can be set to zero by setting the
 * corresponding entry of the operators[] argument to NULL.
 *
 * \note The full scope (::CUDENSITYMAT_FITTING_SCOPE_FULL) applies to dense pure and dense mixed
 * quantum states, batched or not, on a single-process or distributed library context; MPS states
 * return ::CUDENSITYMAT_STATUS_NOT_SUPPORTED at Prepare. The split scope (::CUDENSITYMAT_FITTING_SCOPE_SPLIT)
 * applies to MPS states and approximates the action by variational ALS fitting; it has the following
 * restrictions in this release:
 * - each non-NULL operator must consist of MPO products only, with exactly one MPO product, containing
 *   exactly one MPO, across all its operator terms (::CUDENSITYMAT_STATUS_NOT_SUPPORTED at Create
 *   otherwise), and that MPO must act on all sites of the MPS (::CUDENSITYMAT_STATUS_INVALID_VALUE at
 *   Prepare otherwise); an operator term without operator products in addition to the one holding the
 *   MPO product is not supported (::CUDENSITYMAT_STATUS_NOT_SUPPORTED at Create, and at Prepare for a
 *   term appended to the operator after Create);
 * - the input and output quantum states must be MPS states with the open boundary
 *   condition and at least two sites; they must have equal space mode extents, data type, and maximum bond
 *   extents (::CUDENSITYMAT_STATUS_INVALID_VALUE at Prepare otherwise), and the output quantum state must
 *   have storage attached at Prepare (::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise);
 * - the library context must not be distributed;
 * - the ALS configuration must update one site at a time (::CUDENSITYMAT_FITTING_SPLIT_SCOPE_ALS_NUM_SITES = 1);
 * - the operator term duality and the mode action duality of the MPO product are currently not checked
 *   and are treated as zero (action on the ket modes); nonzero values are not supported.
 * Violations of these restrictions return ::CUDENSITYMAT_STATUS_NOT_SUPPORTED at Prepare unless stated
 * otherwise; dense quantum states return ::CUDENSITYMAT_STATUS_NOT_SUPPORTED at Prepare.
 *
 * \note The operators must stay alive during the lifetime of the created operator action object.
 * 
 * \param[in] handle Library handle.
 * \param[in] numOperators Number of operators involved (number of operator-state products).
 * \param[in] operators Constituting operator(s) with the same domain of action.
 * Some of the operators may be set to NULL to represent zero action on a specific
 * input quantum state.
 * \param[in] scopeKind Operator action scope (full or split). State-fitting enum
 * `cudensitymatStateFittingScopeKind_t`; selects the dense (FULL) or factorized
 * (SPLIT, e.g. MPS) state-fitting code path used when applying the operator(s).
 * \param[in] approachKind Operator action approach. State-fitting enum
 * `cudensitymatStateFittingApproachKind_t`; selects the gauge/orthogonalization
 * strategy used to keep the output state representable in the chosen scope.
 * \param[out] operatorAction Operator action.
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatCreateOperatorAction(
                    const cudensitymatHandle_t handle,
                    int32_t numOperators,
                    cudensitymatOperator_t operators[],
                    cudensitymatStateFittingScopeKind_t scopeKind,
                    cudensitymatStateFittingApproachKind_t approachKind,
                    cudensitymatOperatorAction_t * operatorAction);

/**
 * \brief Destroys the operator action descriptor.
 * 
 * \param[in] operatorAction Operator action.
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatDestroyOperatorAction(cudensitymatOperatorAction_t operatorAction);

/**
 * \brief Configures the operator action object with a configuration attribute.
 *
 * \details Configure should be called between Create and Prepare. If called
 * after Prepare, the user must invoke Prepare again before the next Compute.
 *
 * Three attributes are accepted:
 * - ::CUDENSITYMAT_FITTING_SPLIT_SCOPE_KIND: an `int32_t` holding a ::cudensitymatStateFittingScopeSplitKind_t
 *   value (::CUDENSITYMAT_FITTING_SCOPE_SPLIT_ALS is the only split kind), `attributeSize = sizeof(int32_t)`;
 * - ::CUDENSITYMAT_FITTING_SPLIT_SCOPE_ALS_CONFIG: a pointer to a variable holding a valid
 *   ::cudensitymatStateFittingScopeSplitALSConfig_t handle,
 *   `attributeSize = sizeof(cudensitymatStateFittingScopeSplitALSConfig_t)`;
 * - ::CUDENSITYMAT_FITTING_APPROACH_LINSOLVE_CONFIG: a pointer to a variable holding a valid
 *   ::cudensitymatStateFittingApproachLinSolveConfig_t handle,
 *   `attributeSize = sizeof(cudensitymatStateFittingApproachLinSolveConfig_t)` (this function is the only one
 *   which accepts the LinSolve configuration).
 * Passing the handle itself as the attribute value is invalid, with undefined behavior. A NULL attribute value,
 * any other attribute, a wrong attribute size, or a NULL configuration handle returns
 * ::CUDENSITYMAT_STATUS_INVALID_VALUE. The configurations are accepted for both scopes but affect only the
 * split-scope action on MPS states.
 *
 * \param[in] handle Library handle.
 * \param[inout] operatorAction Operator action object.
 * \param[in] attribute Attribute to set.
 * \param[in] attributeValue Pointer to the attribute value.
 * \param[in] attributeSize Size of the attribute value in bytes.
 * \return cudensitymatStatus_t
 *
 * \note The configuration and its sub-configurations are captured by value at attach time; the user may
 * destroy the configuration object as soon as the corresponding `Configure`
 * call returns.
 */
cudensitymatStatus_t cudensitymatOperatorActionConfigure(
                    const cudensitymatHandle_t handle,
                    cudensitymatOperatorAction_t operatorAction,
                    cudensitymatStateFittingAttribute_t attribute,
                    const void * attributeValue,
                    size_t attributeSize);

/**
 * \brief Prepares the (aggregate) operator(s) action for computation.
 *
 * \details In general, before the (aggregate) operator(s) action
 * on specific quantum states can be computed, it needs to be prepared
 * for computation first, which is the purpose of this API function.
 * The supported quantum states and the restrictions of each scope are listed in
 * cudensitymatCreateOperatorAction(). For MPS states (split scope), Prepare fixes the current bond extents
 * of the input and output quantum states: after they change, Prepare must be called again
 * (::cudensitymatOperatorActionCompute returns ::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise).
 * For an MPS output state updated one site at a time, a current bond extent above the physical extent times a
 * neighbouring bond extent (a chain end counting as 1) is not supported: Prepare returns
 * `CUDENSITYMAT_STATUS_NOT_SUPPORTED` and changes no state. The maximum bond extents of the MPS states must also
 * satisfy the limit stated in cudensitymatCreateStateMPS().
 *
 * \param[in] handle Library handle.
 * \param[inout] operatorAction Operator(s) action specification.
 * \param[in] stateIn Input quantum state(s) for all operator(s)
 * defining the current Operator Action. Each input quantum state
 * can be a batch of quantum states itself (with the same batch size).
 * \param[in] stateOut Updated output quantum state (or a batch) which
 * accumulates the (aggregate) operator(s) action on all input quantum state(s).
 * \param[in] computeType Requested compute type (see ::cudensitymatComputeType_t). The fitting of the
 * action on MPS states honors it as documented for the computations on matrix product states in
 * ::cudensitymatComputeType_t. Preparing another object with a different compute type does not affect
 * this object.
 * \param[in] workspaceSizeLimit Workspace buffer size limit (bytes), which must be positive.
 * For MPS states, the limit is currently not enforced: the reported workspace size may exceed it, and a limit
 * too small for the computation returns ::CUDENSITYMAT_STATUS_INVALID_VALUE (or
 * ::CUDENSITYMAT_STATUS_CUTENSORNET_ERROR), not ::CUDENSITYMAT_STATUS_INSUFFICIENT_WORKSPACE as in
 * cudensitymatStateAccumulationPrepare(), which enforces its limit.
 * \param[inout] workspace Workspace descriptor, reset by Prepare.
 * The workspace size required for the computation will be set on exit.
 * \param[in] stream CUDA stream.
 * \return cudensitymatStatus_t 
 *
 * \note The required size of the workspace buffer returned inside
 * the workspace descriptor may sometimes be zero, in which case
 * there is no need to allocate a workspace buffer. For MPS states, a nonzero host workspace size
 * (::CUDENSITYMAT_MEMSPACE_HOST) may also be reported (see cudensitymatWorkspaceGetMemorySize()).
 *
 * \note The operators must not be modified after Prepare (e.g., by appending an operator term) unless
 * Prepare is called again (::cudensitymatOperatorActionCompute returns ::CUDENSITYMAT_STATUS_INVALID_VALUE
 * otherwise).
 */
cudensitymatStatus_t cudensitymatOperatorActionPrepare(
                    const cudensitymatHandle_t handle,
                    cudensitymatOperatorAction_t operatorAction,
                    const cudensitymatState_t stateIn[],
                    const cudensitymatState_t stateOut,
                    cudensitymatComputeType_t computeType,
                    size_t workspaceSizeLimit,
                    cudensitymatWorkspaceDescriptor_t workspace,
                    cudaStream_t stream);

/**
 * \brief Executes the action of one or more operators constituting
 * the aggregate operator(s) action on the same number of input
 * quantum states, accumulating the results into a single output
 * quantum state.
 *
 * \details For dense quantum states (full scope), Compute behaves like ::cudensitymatOperatorComputeAction
 * for each non-NULL operator: the actions are added to the content of the output quantum state, which is
 * not zeroed, and the host blocking and distributed rules of ::cudensitymatOperatorComputeAction apply.
 *
 * For MPS states (split scope), the result stateOut + sum_i Operator_i(time, params) * stateIn[i] is
 * approximated by variational ALS fitting within the current bond extents of the output quantum state,
 * which Compute keeps; the operator term and MPO product coefficients are applied. The incoming content of
 * the output quantum state is both accumulated into and used as the initial guess of the fitting, so it
 * affects the result (an output quantum state set to zero by cudensitymatStateInitializeZero() is fitted
 * from a library-generated initial guess). The fitting synchronizes the stream, so Compute blocks the host.
 *
 * \param[in] handle Library handle.
 * \param[inout] operatorAction Operator(s) action.
 * \param[in] time Time value.
 * \param[in] batchSize Batch size (>=1).
 * \param[in] numParams Number of variable parameters defined by the user.
 * \param[in] params GPU-accessible pointer to an F-order 2d-array
 * of user-defined real parameter values: params[numParams, batchSize].
 * \param[in] stateIn Input quantum state(s). Each input quantum state
 * can be a batch of quantum states, in general.
 * \param[inout] stateOut Updated output quantum state which
 * accumulates operator action(s) on all input quantum state(s).
 * \param[in] workspace Allocated workspace descriptor.
 * \param[in] stream CUDA stream.
 * \return cudensitymatStatus_t
 *
 * \note The output quantum state cannot be one of the input quantum states (this is not checked).
 *
 * \note The computation uses the compute type of the last successful ::cudensitymatOperatorActionPrepare
 * call on the operator action object. Without one, Compute returns ::CUDENSITYMAT_STATUS_INVALID_VALUE
 * (::CUDENSITYMAT_STATUS_INVALID_VALUE also for incompatible quantum states, and
 * ::CUDENSITYMAT_STATUS_NOT_SUPPORTED for an unsupported pairing of representations, e.g., a pure dense
 * quantum state paired with an MPS state). No callback of the operators is invoked if the operator action
 * has not been prepared for the given quantum states or if the operators were modified after the last
 * successful Prepare: Compute is rejected before the callbacks run.
 */
cudensitymatStatus_t cudensitymatOperatorActionCompute(
                    const cudensitymatHandle_t handle,
                    cudensitymatOperatorAction_t operatorAction,
                    double time,
                    int64_t batchSize,
                    int32_t numParams,
                    const double * params,
                    const cudensitymatState_t stateIn[],
                    cudensitymatState_t stateOut,
                    cudensitymatWorkspaceDescriptor_t workspace,
                    cudaStream_t stream);

/** \} end operatorAPI */

/**
 * \defgroup expectationAPI Operator expectation value API
 * \{
 */

/**
 * \brief Creates the operator expectation value computation object.
 *
 * \details Supported quantum states: dense pure and dense mixed quantum states, batched or not, on a
 * single-process or distributed library context. MPS states and operators containing MPO products return
 * ::CUDENSITYMAT_STATUS_NOT_SUPPORTED at Prepare.
 *
 * \note The unnormalized expectation value will be produced
 * during the computation. If the quantum state is not normalized,
 * one will need to additionally compute the state norm or trace
 * in order to obtain the normalized operator expectation value.
 *
 * \param[in] handle Library handle.
 * \param[in] superoperator Operator.
 * \param[out] expectation Expectation value computation object.
 * \return cudensitymatStatus_t 
 * 
 * \note The operator must stay alive during the lifetime of the created expectation object.
 */
cudensitymatStatus_t cudensitymatCreateExpectation(
                    const cudensitymatHandle_t handle,
                    cudensitymatOperator_t superoperator,
                    cudensitymatExpectation_t * expectation);

/**
 * \brief Destroys an expectation value computation object.
 * 
 * \param[in] expectation Expectation value computation object.
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatDestroyExpectation(cudensitymatExpectation_t expectation);

/**
 * \brief Prepares the expectation value object for computation.
 *
 * \details In general, before the expectation value can be computed,
 * it needs to be prepared for computation first, which is the purpose
 * of this API function.
 * 
 * \param[in] handle Library handle.
 * \param[inout] expectation Expectation value object.
 * \param[in] state Representative quantum state (or a batch of quantum states).
 * \param[in] computeType Requested compute type (see ::cudensitymatComputeType_t).
 * \param[in] workspaceSizeLimit Workspace buffer size limit (bytes), which must be positive. A required workspace
 * size above it returns ::CUDENSITYMAT_STATUS_INSUFFICIENT_WORKSPACE.
 * \param[inout] workspace Workspace descriptor, reset by Prepare.
 * The workspace size required for the computation will be set on exit.
 * \param[in] stream CUDA stream.
 * \return cudensitymatStatus_t 
 *
 * \note The required workspace size is never zero (it includes the storage of an intermediate quantum
 * state): ::cudensitymatExpectationCompute requires a workspace buffer of at least the reported size
 * attached to the workspace descriptor (::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise).
 *
 * \note The operator must not be modified after Prepare (e.g., by appending an operator term) unless
 * Prepare is called again (::cudensitymatExpectationCompute returns ::CUDENSITYMAT_STATUS_INVALID_VALUE
 * otherwise).
 */
cudensitymatStatus_t cudensitymatExpectationPrepare(
                    const cudensitymatHandle_t handle,
                    cudensitymatExpectation_t expectation,
                    const cudensitymatState_t state,
                    cudensitymatComputeType_t computeType,
                    size_t workspaceSizeLimit,
                    cudensitymatWorkspaceDescriptor_t workspace,
                    cudaStream_t stream);

/**
 * \brief Computes the operator expectation value(s) with respect to the given quantum state(s).
 * 
 * \details The result is generally a vector of dimension equal to the state batch size.
 * It overwrites the user-provided storage. Compute without a successful Prepare returns
 * ::CUDENSITYMAT_STATUS_INVALID_VALUE. Compute is stream ordered; it blocks the host when it invokes a CPU
 * callback or the GPU callback of a non-batched coefficient (see ::cudensitymatScalarCallback_t), and it may
 * also synchronize the stream, e.g., when it is called on another CUDA stream than the previous Compute.
 * The quantum state is not modified; on a distributed library context, the call is collective and blocks
 * the host, and the storage of the quantum state is used as scratch memory during the call (its content is
 * restored when the call succeeds and is undefined after a failure).
 * 
 * \param[in] handle Library handle.
 * \param[inout] expectation Expectation value object.
 * \param[in] time Specified time.
 * \param[in] batchSize Batch size (>=1).
 * \param[in] numParams Number of variable parameters defined by the user.
 * \param[in] params GPU-accessible pointer to an F-order 2d-array
 * of user-defined real parameter values: params[numParams, batchSize].
 * \param[in] state Quantum state (or a batch of quantum states).
 * \param[out] expectationValue Pointer to the expectation value(s) vector storage
 * in GPU-accessible RAM of the same data type as used by the state and operator.
 * \param[in] workspace Allocated workspace descriptor.
 * \param[in] stream CUDA stream.
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatExpectationCompute(
                    const cudensitymatHandle_t handle,
                    cudensitymatExpectation_t expectation,
                    double time,
                    int64_t batchSize,
                    int32_t numParams,
                    const double * params,
                    const cudensitymatState_t state,
                    void * expectationValue,
                    cudensitymatWorkspaceDescriptor_t workspace,
                    cudaStream_t stream);

/** \} end expectationAPI */

/**
 * \defgroup spectrumAPI Operator eigen-spectrum API
 * \{
 */

/**
 * \brief Creates the eigen-spectrum computation object for a given operator.
 *
 * \details The eigen-spectrum computation is supported for Hermitian, non-batched operators acting on
 * dense pure quantum states stored in double precision (see cudensitymatOperatorSpectrumPrepare()).
 * The spectrum kinds ::CUDENSITYMAT_OPERATOR_SPECTRUM_LARGEST and ::CUDENSITYMAT_OPERATOR_SPECTRUM_SMALLEST,
 * a non-Hermitian operator (`isHermitian == 0`), and a batched operator return
 * ::CUDENSITYMAT_STATUS_NOT_SUPPORTED. The library does not verify the Hermiticity of the operator.
 *
 * \param[in] handle Library handle.
 * \param[in] superoperator Operator (cannot be batched).
 * \param[in] isHermitian Specifies whether the operator is Hermitian (!=0) or not (0).
 * Only Hermitian operators are supported.
 * \param[in] spectrumKind Requested kind of the eigen-spectrum computation:
 * ::CUDENSITYMAT_OPERATOR_SPECTRUM_LARGEST_REAL or ::CUDENSITYMAT_OPERATOR_SPECTRUM_SMALLEST_REAL.
 * \param[out] spectrum Eigen-spectrum computation object.
 * \return cudensitymatStatus_t
 *
 * \note The operator must stay alive during the lifetime of the created eigen-spectrum object.
 */
cudensitymatStatus_t cudensitymatCreateOperatorSpectrum(
                    const cudensitymatHandle_t handle,
                    const cudensitymatOperator_t superoperator,
                    int32_t isHermitian,
                    cudensitymatOperatorSpectrumKind_t spectrumKind,
                    cudensitymatOperatorSpectrum_t * spectrum);

/**
* \brief Destroys an eigen-spectrum computation object.
* 
* \param[in] spectrum Eigen-spectrum computation object.
* \return cudensitymatStatus_t 
*/
cudensitymatStatus_t cudensitymatDestroyOperatorSpectrum(cudensitymatOperatorSpectrum_t spectrum);

/**
 * \brief Configures the eigen-spectrum computation object.
 * 
 * \param[in] handle Library handle.
 * \param[inout] spectrum Eigen-spectrum computation object.
 * \param[in] attribute Attribute to configure.
 * \param[in] attributeValue CPU-accessible pointer to the attribute value.
 * \param[in] attributeValueSize Size of the attribute value in bytes.
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatOperatorSpectrumConfigure(
                    const cudensitymatHandle_t handle,
                    cudensitymatOperatorSpectrum_t spectrum,
                    cudensitymatOperatorSpectrumConfig_t attribute,
                    const void * attributeValue,
                    size_t attributeValueSize);

/**
* \brief Prepares the eigen-spectrum object for computation.
*
* \details In general, before the eigen-spectrum can be computed,
* it needs to be prepared for computation first (once), which is
* the purpose of this API function.
* The eigen-spectrum computation supports only dense pure quantum states stored in double precision
* (`CUDA_R_64F` or `CUDA_C_64F`) and not batched: Prepare returns ::CUDENSITYMAT_STATUS_NOT_SUPPORTED for
* mixed quantum states, MPS states, and other data types, and ::CUDENSITYMAT_STATUS_INVALID_VALUE for a
* batched quantum state.
*
* \param[in] handle Library handle.
* \param[inout] spectrum Eigen-spectrum computation object.
* \param[in] maxEigenStates Maximum number of eigen-pairs to compute (positive).
* \param[in] state Representative quantum state (cannot be batched).
* \param[in] computeType Requested compute type (see ::cudensitymatComputeType_t).
* \param[in] workspaceSizeLimit Workspace buffer size limit (bytes), which must be positive. A required
* workspace size above it returns ::CUDENSITYMAT_STATUS_INVALID_VALUE.
* \param[inout] workspace Workspace descriptor, reset by Prepare.
* The workspace buffer sizes required for the computation will be set on return.
* \param[in] stream CUDA stream.
* \return cudensitymatStatus_t
*
* \note Modifying the operator after Prepare (e.g., appending a term) requires a new Prepare:
* cudensitymatOperatorSpectrumCompute() returns ::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise.
*/
cudensitymatStatus_t cudensitymatOperatorSpectrumPrepare(
  const cudensitymatHandle_t handle,
  cudensitymatOperatorSpectrum_t spectrum,
  int32_t maxEigenStates,
  const cudensitymatState_t state,
  cudensitymatComputeType_t computeType,
  size_t workspaceSizeLimit,
  cudensitymatWorkspaceDescriptor_t workspace,
  cudaStream_t stream);

/**
* \brief Computes the eigen-spectrum of an operator.
*
* \details Computes a requested number of eigen-pairs of the operator
* encapsulated inside the eigen-spectrum computation object.
*
* \param[in] handle Library handle.
* \param[inout] spectrum Eigen-spectrum computation object.
* \param[in] time Specified time.
* \param[in] batchSize Batch size (==1).
* \param[in] numParams Number of variable parameters defined by the user.
* \param[in] params GPU-accessible pointer to an F-order 2d-array
* of user-defined real parameter values: params[numParams, batchSize].
* \param[in] numEigenStates Actual number of eigenstates to compute,
* which must not exceed the value of the `maxEigenStates` parameter
* provided during the preparation of the eigen-spectrum computation object, must not exceed the
* Hilbert-space dimension, and must be at least the minimal block size
* (::CUDENSITYMAT_OPERATOR_SPECTRUM_CONFIG_MIN_BLOCK_SIZE); ::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise.
* \param[inout] eigenstates Quantum eigenstates (cannot be batched), mutually congruent and of the data type
* of the prepared quantum state (::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise).
* The initial values of the provided quantum states will be used
* as the initial guesses for the first Krylov subspace block (if the block
* size is smaller than the number of requested eigenstates, only the leading
* quantum states will be used).
* \param[out] eigenvalues Pointer to the eigenvalues storage (F-order array
* of shape [numEigenStates, batchSize]) in GPU-accessible RAM (same data type
* as used by the quantum state and operator).
* \param[inout] tolerances Pointer to an F-order array of shape [numEigenStates, batchSize]
* in CPU-accessible RAM. On input, the requested convergence tolerances on the eigenpair residual
* norms ||H x - E x|| for all eigen-states; on output, the achieved eigenpair residual norms (which
* may differ from the requested values in either direction). Reaching the maximal number of restarts
* without convergence is not an error: the output tolerances then exceed the requested ones.
* \param[in] workspace Allocated workspace descriptor.
* \param[in] stream CUDA stream.
* \return cudensitymatStatus_t
*
* \note The initial quantum states passed via the `eigenstates` parameter
* must form a linearly independent set (but it does not have to be orthonormal).
*
* \note Compute synchronizes the stream: it blocks the host.
*/
cudensitymatStatus_t cudensitymatOperatorSpectrumCompute(
  const cudensitymatHandle_t handle,
  cudensitymatOperatorSpectrum_t spectrum,
  double time,
  int64_t batchSize,
  int32_t numParams,
  const double * params,
  int32_t numEigenStates,
  cudensitymatState_t eigenstates[],
  void * eigenvalues,
  double * tolerances,
  cudensitymatWorkspaceDescriptor_t workspace,
  cudaStream_t stream);

/** \} end spectrumAPI */

/**
 * \defgroup propagatorAPI Time propagation API
 * \{
 */

/*
// ============================================================================
// Full Exact Configuration API
// ============================================================================

cudensitymatStatus_t cudensitymatCreateTimePropagationScopeFullExactConfig(
                    const cudensitymatHandle_t handle,
                    cudensitymatTimePropagationScopeFullExactConfig_t * config);

cudensitymatStatus_t cudensitymatDestroyTimePropagationScopeFullExactConfig(cudensitymatTimePropagationScopeFullExactConfig_t config);

cudensitymatStatus_t cudensitymatTimePropagationScopeFullExactConfigSetAttribute(
                    const cudensitymatHandle_t handle,
                    cudensitymatTimePropagationScopeFullExactConfig_t config,
                    cudensitymatTimePropagationScopeFullExactConfigAttribute_t attribute,
                    const void * attributeValue,
                    size_t attributeSize);

cudensitymatStatus_t cudensitymatTimePropagationScopeFullExactConfigGetAttribute(
                    const cudensitymatHandle_t handle,
                    const cudensitymatTimePropagationScopeFullExactConfig_t config,
                    cudensitymatTimePropagationScopeFullExactConfigAttribute_t attribute,
                    void * attributeValue,
                    size_t attributeSize);
*/

// ============================================================================
// TDVP Configuration API
// ============================================================================

/**
 * \brief Creates a TDVP configuration object with default settings.
 *
 * \param[in] handle Library handle.
 * \param[out] config TDVP configuration object.
 * \return cudensitymatStatus_t
 */
cudensitymatStatus_t cudensitymatCreateTimePropagationScopeSplitTDVPConfig(
                    const cudensitymatHandle_t handle,
                    cudensitymatTimePropagationScopeSplitTDVPConfig_t * config);

/**
 * \brief Destroys a TDVP configuration object.
 *
 * \param[in] config TDVP configuration object.
 * \return cudensitymatStatus_t
 */
cudensitymatStatus_t cudensitymatDestroyTimePropagationScopeSplitTDVPConfig(cudensitymatTimePropagationScopeSplitTDVPConfig_t config);

/**
 * \brief Sets an attribute of the TDVP configuration.
 *
 * \param[in] handle Library handle.
 * \param[inout] config TDVP configuration object.
 * \param[in] attribute Attribute to set.
 * \param[in] attributeValue Pointer to the attribute value.
 * \param[in] attributeSize Size of the attribute value in bytes.
 * \return cudensitymatStatus_t
 *
 * \note The library captures the attribute by value at this call; the caller
 * retains ownership of `attributeValue` (and of any nested sub-config handles
 * it points to) and may destroy the source as soon as the call returns.
 */
cudensitymatStatus_t cudensitymatTimePropagationScopeSplitTDVPConfigSetAttribute(
                    const cudensitymatHandle_t handle,
                    cudensitymatTimePropagationScopeSplitTDVPConfig_t config,
                    cudensitymatTimePropagationScopeSplitTDVPConfigAttribute_t attribute,
                    const void * attributeValue,
                    size_t attributeSize);

/**
 * \brief Gets an attribute of the TDVP configuration.
 *
 * \param[in] handle Library handle.
 * \param[in] config TDVP configuration object.
 * \param[in] attribute Attribute to get.
 * \param[out] attributeValue Pointer to store the attribute value.
 * \param[in] attributeSize Size of the buffer in bytes.
 * \return cudensitymatStatus_t
 *
 * \note The destination at `attributeValue` is caller-owned: scalar attributes
 * are written directly into the supplied storage; sub-config-handle attributes
 * (where applicable) require the caller to first allocate the destination via
 * the corresponding `cudensitymatCreate*Config` call, after which the bound
 * sub-configuration is copied into it by value.
 */
cudensitymatStatus_t cudensitymatTimePropagationScopeSplitTDVPConfigGetAttribute(
                    const cudensitymatHandle_t handle,
                    const cudensitymatTimePropagationScopeSplitTDVPConfig_t config,
                    cudensitymatTimePropagationScopeSplitTDVPConfigAttribute_t attribute,
                    void * attributeValue,
                    size_t attributeSize);

// ============================================================================
// Krylov Configuration API (time propagation)
// ============================================================================

/**
 * \brief Creates a Krylov-subspace time propagation configuration object with default settings.
 *
 * \param[in] handle Library handle.
 * \param[out] config Krylov-subspace time propagation configuration object.
 * \return cudensitymatStatus_t
 */
cudensitymatStatus_t cudensitymatCreateTimePropagationApproachKrylovConfig(
                    const cudensitymatHandle_t handle,
                    cudensitymatTimePropagationApproachKrylovConfig_t * config);

/**
 * \brief Destroys a Krylov-subspace time propagation configuration object.
 *
 * \param[in] config Krylov-subspace time propagation configuration object.
 * \return cudensitymatStatus_t
 */
cudensitymatStatus_t cudensitymatDestroyTimePropagationApproachKrylovConfig(cudensitymatTimePropagationApproachKrylovConfig_t config);

/**
 * \brief Sets an attribute of the Krylov-subspace time propagation configuration.
 *
 * \param[in] handle Library handle.
 * \param[inout] config Krylov-subspace time propagation configuration object.
 * \param[in] attribute Attribute to set.
 * \param[in] attributeValue Pointer to the attribute value.
 * \param[in] attributeSize Size of the attribute value in bytes.
 * \return cudensitymatStatus_t
 *
 * \note The library captures the attribute by value at this call; the caller
 * retains ownership of `attributeValue` (and of any nested sub-config handles
 * it points to) and may destroy the source as soon as the call returns.
 */
cudensitymatStatus_t cudensitymatTimePropagationApproachKrylovConfigSetAttribute(
                    const cudensitymatHandle_t handle,
                    cudensitymatTimePropagationApproachKrylovConfig_t config,
                    cudensitymatTimePropagationApproachKrylovConfigAttribute_t attribute,
                    const void * attributeValue,
                    size_t attributeSize);

/**
 * \brief Gets an attribute of the Krylov-subspace time propagation configuration.
 *
 * \param[in] handle Library handle.
 * \param[in] config Krylov-subspace time propagation configuration object.
 * \param[in] attribute Attribute to get.
 * \param[out] attributeValue Pointer to store the attribute value.
 * \param[in] attributeSize Size of the buffer in bytes.
 * \return cudensitymatStatus_t
 *
 * \note The destination at `attributeValue` is caller-owned: scalar attributes
 * are written directly into the supplied storage; sub-config-handle attributes
 * (where applicable) require the caller to first allocate the destination via
 * the corresponding `cudensitymatCreate*Config` call, after which the bound
 * sub-configuration is copied into it by value.
 */
cudensitymatStatus_t cudensitymatTimePropagationApproachKrylovConfigGetAttribute(
                    const cudensitymatHandle_t handle,
                    const cudensitymatTimePropagationApproachKrylovConfig_t config,
                    cudensitymatTimePropagationApproachKrylovConfigAttribute_t attribute,
                    void * attributeValue,
                    size_t attributeSize);

// ============================================================================
// Time Propagation API
// ============================================================================

/**
 * \brief Creates a time propagation object for a given operator.
 *
 * \details Time propagation is supported only for pure quantum states in the MPS form
 * (cudensitymatCreateStateMPS()) with the split scope (::CUDENSITYMAT_PROPAGATION_SCOPE_SPLIT),
 * the TDVP split kind, and the Krylov approach.
 * Only Hermitian operators are supported: the operator is always propagated as a Hermitian operator,
 * and `isHermitian == 0` is rejected (see the note below).
 *
 * \param[in] handle Library handle.
 * \param[in] superoperator Operator.
 * \param[in] isHermitian Specifies whether the operator is Hermitian (!=0) or not (0).
 * Only Hermitian operators are supported: 0 returns ::CUDENSITYMAT_STATUS_NOT_SUPPORTED.
 * \param[in] scopeKind Requested propagation scope.
 * \param[in] approachKind Requested propagation approach.
 * \param[out] timePropagation Time propagation object.
 * \return cudensitymatStatus_t
 *
 * \note `isHermitian == 0` is currently rejected at Create with
 * `CUDENSITYMAT_STATUS_NOT_SUPPORTED`; only Hermitian operators are
 * supported in this release. The library trusts the caller's flag and does
 * not verify Hermiticity of the operator.
 *
 * \note TDVP supports sums of MPO products containing one to four MPO factors
 * each.
 *
 * \note The operator must stay alive during the lifetime of the created time propagation object.
 */
cudensitymatStatus_t cudensitymatCreateTimePropagation(
                    const cudensitymatHandle_t handle,
                    cudensitymatOperator_t superoperator,
                    int32_t isHermitian,
                    cudensitymatTimePropagationScopeKind_t scopeKind,
                    cudensitymatTimePropagationApproachKind_t approachKind,
                    cudensitymatTimePropagation_t * timePropagation);

/**
 * \brief Destroys a time propagation object.
 *
 * \param[in] timePropagation Time propagation object.
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatDestroyTimePropagation(cudensitymatTimePropagation_t timePropagation);

/**
 * \brief Configures the time propagation object with a configuration attribute.
 *
 * \details Configure should be called between Create and Prepare. If called
 * after Prepare, the user must invoke Prepare again before the next Compute
 * (::cudensitymatTimePropagationCompute returns ::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise).
 *
 * Three attributes are accepted:
 * - ::CUDENSITYMAT_PROPAGATION_SPLIT_SCOPE_KIND: an `int32_t` holding a ::cudensitymatTimePropagationScopeSplitKind_t
 *   value, `attributeSize = sizeof(int32_t)`;
 * - ::CUDENSITYMAT_PROPAGATION_SPLIT_SCOPE_TDVP_CONFIG: a pointer to a variable holding a valid
 *   ::cudensitymatTimePropagationScopeSplitTDVPConfig_t handle,
 *   `attributeSize = sizeof(cudensitymatTimePropagationScopeSplitTDVPConfig_t)`;
 * - ::CUDENSITYMAT_PROPAGATION_APPROACH_KRYLOV_CONFIG: a pointer to a variable holding a valid
 *   ::cudensitymatTimePropagationApproachKrylovConfig_t handle,
 *   `attributeSize = sizeof(cudensitymatTimePropagationApproachKrylovConfig_t)`.
 * Passing the handle itself as the attribute value is invalid, with undefined behavior. A NULL attribute value,
 * any other attribute, a wrong attribute size, or a NULL configuration handle returns
 * ::CUDENSITYMAT_STATUS_INVALID_VALUE. A configuration which does not match the scope or approach of the
 * object is not rejected by Configure; an unsupported combination is rejected by Prepare.
 *
 * \param[in] handle Library handle.
 * \param[inout] timePropagation Time propagation object.
 * \param[in] attribute Attribute to set.
 * \param[in] attributeValue Pointer to the attribute value.
 * \param[in] attributeSize Size of the attribute value in bytes.
 * \return cudensitymatStatus_t
 *
 * \note The configuration and its sub-configurations are captured by value at attach time; the user may
 * destroy the configuration object as soon as the corresponding `Configure`
 * call returns.
 */
cudensitymatStatus_t cudensitymatTimePropagationConfigure(
                    const cudensitymatHandle_t handle,
                    cudensitymatTimePropagation_t timePropagation,
                    cudensitymatTimePropagationAttribute_t attribute,
                    const void * attributeValue,
                    size_t attributeSize);

/**
 * \brief Prepares the time propagation object for computation.
 *
 * \details In general, before the time propagation can be computed,
 * it needs to be prepared for computation first, which is the 
 * purpose of this API function.
 * For an MPS state propagated with one-site updates at a time, a current bond extent above the physical extent times a
 * neighbouring bond extent (a chain end counting as 1) is not supported: Prepare returns
 * `CUDENSITYMAT_STATUS_NOT_SUPPORTED` and changes no state. The maximum bond extents of the MPS states must also
 * satisfy the limit stated in cudensitymatCreateStateMPS() (for one-site and two-site TDVP).
 *
 * Supported quantum states: pure MPS states (never batched) with at least two sites and data type `CUDA_C_32F` or
 * `CUDA_C_64F`; two-site TDVP (::CUDENSITYMAT_PROPAGATION_SPLIT_SCOPE_TDVP_NUM_SITES = 2) requires `CUDA_C_64F`.
 * Prepare returns ::CUDENSITYMAT_STATUS_NOT_SUPPORTED for dense (pure or mixed) quantum states, a single-site MPS,
 * other data types, a TDVP order other than 2, and a batched operator. The output quantum state must be an MPS
 * with the same space mode extents, data type, and maximum bond extents as the input quantum state
 * (::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise). For two-site TDVP, a nonzero
 * ::CUDENSITYMAT_SVD_CONFIG_MAX_EXTENT below a current bond extent of the input quantum state returns
 * ::CUDENSITYMAT_STATUS_INVALID_VALUE.
 *
 * Supported operators: sums of products of MPOs acting on the ket modes of the MPS (no operator term duality,
 * no mode action duality). An operator term containing a product of elementary tensor operators or full matrix
 * operators, or appended with a nonzero duality, is not supported and returns
 * ::CUDENSITYMAT_STATUS_NOT_SUPPORTED; a nonzero mode action duality of an MPO product is currently not checked.
 *
 * A distributed (multi-process) library context is not supported; this is currently not checked.
 *
 * \param[in] handle Library handle.
 * \param[inout] timePropagation Time propagation object.
 * \param[in] stateIn Representative input quantum state for the time propagation.
 * \param[in] stateOut Representative output quantum state for the time propagation.
 * \param[in] computeType Requested compute type (see ::cudensitymatComputeType_t). The time propagation
 * of MPS states honors it as documented for the computations on matrix product states in
 * ::cudensitymatComputeType_t. Preparing another time propagation object with a different compute type does
 * not affect this object. ::cudensitymatTimePropagationCompute uses the compute type of the last call of this
 * function for the time propagation object. A failed call (including one rejecting its arguments)
 * leaves the time propagation object unprepared: ::cudensitymatTimePropagationCompute then returns
 * `CUDENSITYMAT_STATUS_INVALID_VALUE` until the next successful call of this function.
 * \param[in] workspaceSizeLimit Workspace buffer size limit (bytes), which must be positive
 * (::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise). A limit too small for the computation returns
 * ::CUDENSITYMAT_STATUS_INSUFFICIENT_WORKSPACE.
 * \param[inout] workspace Workspace descriptor, reset by Prepare.
 * The workspace size required for the computation will be set on exit. A nonzero host workspace size
 * (::CUDENSITYMAT_MEMSPACE_HOST) may also be reported (see cudensitymatWorkspaceGetMemorySize()).
 * \param[in] stream CUDA stream.
 * \return cudensitymatStatus_t 
 *
 * \note TDVP returns `CUDENSITYMAT_STATUS_NOT_SUPPORTED` at Prepare when an
 * MPO product is empty or contains more than four MPO factors.
 *
 * \note The operator must not be modified after Prepare (e.g., by appending an operator term) unless
 * Prepare is called again (::cudensitymatTimePropagationCompute returns ::CUDENSITYMAT_STATUS_INVALID_VALUE
 * otherwise).
 *
 * \note Use one time propagation object per operator, quantum-state shape, and compute type.
 *
 * \note For MPS TDVP, Prepare returns `CUDENSITYMAT_STATUS_NOT_SUPPORTED`
 * when any operator term has nonzero term duality or contains an
 * elementary-operator product.
 */
cudensitymatStatus_t cudensitymatTimePropagationPrepare(
                    const cudensitymatHandle_t handle,
                    cudensitymatTimePropagation_t timePropagation,
                    const cudensitymatState_t stateIn,
                    const cudensitymatState_t stateOut,
                    cudensitymatComputeType_t computeType,
                    size_t workspaceSizeLimit,
                    cudensitymatWorkspaceDescriptor_t workspace,
                    cudaStream_t stream);

/**
 * \brief Computes the time propagation of a quantum state under the action of the operator.
 *
 * \details The propagation advances pure states according to the Schrödinger
 * equation \f$ \frac{d}{dt} \psi = -i\,H\,\psi \f$, producing
 * \f$ \psi(t + \Delta t) \f$ from \f$ \psi(t) \f$, where
 * \f$ \Delta t = \Delta t_r + i\,\Delta t_i \f$ with
 * \f$ \Delta t_r \f$ and \f$ \Delta t_i \f$ given by
 * `timeStepReal` and `timeStepImag`.
 * The propagated quantum state overwrites the output quantum state;
 * the output quantum state may be the input quantum state (in-place propagation). Two-site TDVP may change
 * the current bond extents of the output quantum state (up to its maximum bond extents, subject to the
 * SVD truncation configuration); one-site TDVP keeps the current bond extents of the input quantum state.
 * The quantum states must match the ones the object was prepared for in their space mode extents, data type,
 * and maximum bond extents. The result is written to the output quantum state passed to this call. Compute
 * synchronizes the stream: it blocks the host.
 *
 * \param[in] handle Library handle.
 * \param[inout] timePropagation Time propagation object.
 * \param[in] timeStepReal Real part of time step for propagation, which must be finite.
 * \param[in] timeStepImag Imaginary part of time step for propagation, which must be finite.
 * \param[in] time Time value, which must be finite (::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise).
 * \param[in] batchSize Batch size, which must be 1.
 * \param[in] numParams Number of variable parameters defined by the user.
 * \param[in] params GPU-accessible pointer to an F-order 2d-array
 * of user-defined real parameter values: params[numParams, batchSize].
 * \param[in] stateIn Input quantum state (an MPS state, not batched).
 * \param[inout] stateOut Time propagated output quantum state (an MPS state, not batched), which may be
 * the same quantum state as `stateIn`.
 * \param[in] workspace Allocated workspace descriptor.
 * \param[in] stream CUDA stream.
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatTimePropagationCompute(
                    const cudensitymatHandle_t handle,
                    cudensitymatTimePropagation_t timePropagation,
                    double timeStepReal,
                    double timeStepImag,
                    double time,
                    int64_t batchSize,
                    int32_t numParams,
                    const double * params,
                    const cudensitymatState_t stateIn,
                    cudensitymatState_t stateOut,
                    cudensitymatWorkspaceDescriptor_t workspace,
                    cudaStream_t stream);

// /**
//  * \brief Queries post-compute info from the time propagation object.
//  *
//  * \details Returns a diagnostic value from the most recent successful
//  * `cudensitymatTimePropagationCompute` call. The returned value is undefined
//  * if no Compute has been performed on this object yet.
//  *
//  * \param[in] handle Library handle.
//  * \param[in] timePropagation Time propagation object.
//  * \param[in] attribute Info attribute to query.
//  * \param[out] attributeValue CPU-accessible pointer to store the attribute value.
//  * \param[in] attributeSize Size of the destination buffer in bytes.
//  * \return cudensitymatStatus_t
//  */
// cudensitymatStatus_t cudensitymatTimePropagationGetInfo(
//                     const cudensitymatHandle_t handle,
//                     const cudensitymatTimePropagation_t timePropagation,
//                     cudensitymatTimePropagationInfoAttribute_t attribute,
//                     void * attributeValue,
//                     size_t attributeSize);

/** \} end propagatorAPI */

/**
 * \defgroup svdConfigAPI SVD truncation configuration API
 * \{
 *
 * \details The SVD configuration object is algorithm-agnostic: a single
 * instance can be attached to a `cudensitymatTimePropagation_t`, a
 * `cudensitymatEigenDecomposition_t`, or a `cudensitymatOperatorAction_t` via
 * the corresponding split-scope SVD-config attribute
 * (`CUDENSITYMAT_PROPAGATION_SPLIT_SCOPE_TDVP_SVD_CONFIG`,
 * `CUDENSITYMAT_EIGEN_SPLIT_SCOPE_DMRG_SVD_CONFIG`, or
 * `CUDENSITYMAT_FITTING_SPLIT_SCOPE_ALS_SVD_CONFIG`).
 *
 * \note The configuration is copied by value during the `SetAttribute` call
 * that attaches it (`cudensitymatTimePropagationScopeSplitTDVPConfigSetAttribute`,
 * `cudensitymatEigenDecompositionScopeSplitDMRGConfigSetAttribute`, or
 * `cudensitymatStateFittingScopeSplitALSConfigSetAttribute`). The source handle
 * must be non-NULL; the caller may destroy it as soon as `SetAttribute` returns,
 * and later changes to it do not affect the attached copy. The DMRG and ALS
 * `GetAttribute` functions copy the stored settings into a caller-created,
 * non-NULL SVD configuration object.
 */

/**
 * \brief Creates an SVD truncation configuration object with default settings.
 *
 * \param[in] handle Library handle.
 * \param[out] config SVD configuration object.
 * \return cudensitymatStatus_t
 */
cudensitymatStatus_t cudensitymatCreateSVDConfig(
                    const cudensitymatHandle_t handle,
                    cudensitymatSVDConfig_t * config);

/**
 * \brief Destroys an SVD configuration object.
 *
 * \param[in] config SVD configuration object.
 * \return cudensitymatStatus_t
 */
cudensitymatStatus_t cudensitymatDestroySVDConfig(cudensitymatSVDConfig_t config);

/**
 * \brief Sets an attribute of the SVD configuration.
 *
 * \param[in] handle Library handle.
 * \param[inout] config SVD configuration object.
 * \param[in] attribute Attribute to set.
 * \param[in] attributeValue Pointer to the attribute value.
 * \param[in] attributeSize Size of the attribute value in bytes.
 * \return cudensitymatStatus_t
 *
 * \note The library captures the attribute by value at this call; the caller
 * retains ownership of `attributeValue` (and of any nested sub-config handles
 * it points to) and may destroy the source as soon as the call returns.
 */
cudensitymatStatus_t cudensitymatSVDConfigSetAttribute(
                    const cudensitymatHandle_t handle,
                    cudensitymatSVDConfig_t config,
                    cudensitymatSVDConfigAttribute_t attribute,
                    const void * attributeValue,
                    size_t attributeSize);

/**
 * \brief Gets an attribute of the SVD configuration.
 *
 * \param[in] handle Library handle.
 * \param[in] config SVD configuration object.
 * \param[in] attribute Attribute to get.
 * \param[out] attributeValue Pointer to store the attribute value.
 * \param[in] attributeSize Size of the buffer in bytes.
 * \return cudensitymatStatus_t
 *
 * \note The destination at `attributeValue` is caller-owned: scalar attributes
 * are written directly into the supplied storage; sub-config-handle attributes
 * (where applicable) require the caller to first allocate the destination via
 * the corresponding `cudensitymatCreate*Config` call, after which the bound
 * sub-configuration is copied into it by value.
 */
cudensitymatStatus_t cudensitymatSVDConfigGetAttribute(
                    const cudensitymatHandle_t handle,
                    const cudensitymatSVDConfig_t config,
                    cudensitymatSVDConfigAttribute_t attribute,
                    void * attributeValue,
                    size_t attributeSize);

/** \} end svdConfigAPI */

/**
 * \defgroup eigenDecompositionAPI Operator eigen-decomposition API
 * \{
 */

// ============================================================================
// DMRG Configuration API
// ============================================================================

/**
 * \brief Creates a DMRG configuration object with default settings.
 *
 * \param[in] handle Library handle.
 * \param[out] config DMRG configuration object.
 * \return cudensitymatStatus_t
 */
cudensitymatStatus_t cudensitymatCreateEigenDecompositionScopeSplitDMRGConfig(
                    const cudensitymatHandle_t handle,
                    cudensitymatEigenDecompositionScopeSplitDMRGConfig_t * config);

/**
 * \brief Destroys a DMRG configuration object.
 *
 * \param[in] config DMRG configuration object.
 * \return cudensitymatStatus_t
 */
cudensitymatStatus_t cudensitymatDestroyEigenDecompositionScopeSplitDMRGConfig(cudensitymatEigenDecompositionScopeSplitDMRGConfig_t config);

/**
 * \brief Sets an attribute of the DMRG configuration.
 *
 * \param[in] handle Library handle.
 * \param[inout] config DMRG configuration object.
 * \param[in] attribute Attribute to set.
 * \param[in] attributeValue Pointer to the attribute value.
 * \param[in] attributeSize Size of the attribute value in bytes.
 * \return cudensitymatStatus_t
 *
 * \note The library captures the attribute by value at this call; the caller
 * retains ownership of `attributeValue` (and of any nested sub-config handles
 * it points to) and may destroy the source as soon as the call returns.
 */
cudensitymatStatus_t cudensitymatEigenDecompositionScopeSplitDMRGConfigSetAttribute(
                    const cudensitymatHandle_t handle,
                    cudensitymatEigenDecompositionScopeSplitDMRGConfig_t config,
                    cudensitymatEigenDecompositionScopeSplitDMRGConfigAttribute_t attribute,
                    const void * attributeValue,
                    size_t attributeSize);

/**
 * \brief Gets an attribute of the DMRG configuration.
 *
 * \param[in] handle Library handle.
 * \param[in] config DMRG configuration object.
 * \param[in] attribute Attribute to get.
 * \param[out] attributeValue Pointer to store the attribute value.
 * \param[in] attributeSize Size of the buffer in bytes.
 * \return cudensitymatStatus_t
 *
 * \note The destination at `attributeValue` is caller-owned: scalar attributes
 * are written directly into the supplied storage; sub-config-handle attributes
 * (where applicable) require the caller to first allocate the destination via
 * the corresponding `cudensitymatCreate*Config` call, after which the bound
 * sub-configuration is copied into it by value.
 */
cudensitymatStatus_t cudensitymatEigenDecompositionScopeSplitDMRGConfigGetAttribute(
                    const cudensitymatHandle_t handle,
                    const cudensitymatEigenDecompositionScopeSplitDMRGConfig_t config,
                    cudensitymatEigenDecompositionScopeSplitDMRGConfigAttribute_t attribute,
                    void * attributeValue,
                    size_t attributeSize);

// ============================================================================
// Krylov Configuration API (eigensolver)
// ============================================================================

/**
 * \brief Creates a Krylov-subspace eigensolver configuration object with default settings.
 *
 * \param[in] handle Library handle.
 * \param[out] config Krylov-subspace eigensolver configuration object.
 * \return cudensitymatStatus_t
 */
cudensitymatStatus_t cudensitymatCreateEigenDecompositionApproachKrylovConfig(
                    const cudensitymatHandle_t handle,
                    cudensitymatEigenDecompositionApproachKrylovConfig_t * config);

/**
 * \brief Destroys a Krylov-subspace eigensolver configuration object.
 *
 * \param[in] config Krylov-subspace eigensolver configuration object.
 * \return cudensitymatStatus_t
 */
cudensitymatStatus_t cudensitymatDestroyEigenDecompositionApproachKrylovConfig(cudensitymatEigenDecompositionApproachKrylovConfig_t config);

/**
 * \brief Sets an attribute of the Krylov-subspace eigensolver configuration.
 *
 * \param[in] handle Library handle.
 * \param[inout] config Krylov-subspace eigensolver configuration object.
 * \param[in] attribute Attribute to set.
 * \param[in] attributeValue Pointer to the attribute value.
 * \param[in] attributeSize Size of the attribute value in bytes.
 * \return cudensitymatStatus_t
 *
 * \note The library captures the attribute by value at this call; the caller
 * retains ownership of `attributeValue` (and of any nested sub-config handles
 * it points to) and may destroy the source as soon as the call returns.
 */
cudensitymatStatus_t cudensitymatEigenDecompositionApproachKrylovConfigSetAttribute(
                    const cudensitymatHandle_t handle,
                    cudensitymatEigenDecompositionApproachKrylovConfig_t config,
                    cudensitymatEigenDecompositionApproachKrylovConfigAttribute_t attribute,
                    const void * attributeValue,
                    size_t attributeSize);

/**
 * \brief Gets an attribute of the Krylov-subspace eigensolver configuration.
 *
 * \param[in] handle Library handle.
 * \param[in] config Krylov-subspace eigensolver configuration object.
 * \param[in] attribute Attribute to get.
 * \param[out] attributeValue Pointer to store the attribute value.
 * \param[in] attributeSize Size of the buffer in bytes.
 * \return cudensitymatStatus_t
 *
 * \note The destination at `attributeValue` is caller-owned: scalar attributes
 * are written directly into the supplied storage; sub-config-handle attributes
 * (where applicable) require the caller to first allocate the destination via
 * the corresponding `cudensitymatCreate*Config` call, after which the bound
 * sub-configuration is copied into it by value.
 */
cudensitymatStatus_t cudensitymatEigenDecompositionApproachKrylovConfigGetAttribute(
                    const cudensitymatHandle_t handle,
                    const cudensitymatEigenDecompositionApproachKrylovConfig_t config,
                    cudensitymatEigenDecompositionApproachKrylovConfigAttribute_t attribute,
                    void * attributeValue,
                    size_t attributeSize);

// ============================================================================
// Linear-Solver Configuration API (eigensolver)
// ============================================================================

/**
 * \brief Creates an eigen-decomposition iterative linear-solver approach
 * configuration object with default settings.
 *
 * \param[in] handle Library handle.
 * \param[out] config Linear-solver configuration object.
 * \return cudensitymatStatus_t
 */
cudensitymatStatus_t cudensitymatCreateEigenDecompositionApproachLinearConfig(
                    const cudensitymatHandle_t handle,
                    cudensitymatEigenDecompositionApproachLinearConfig_t * config);

/**
 * \brief Destroys an eigen-decomposition iterative linear-solver approach
 * configuration object.
 *
 * \param[in] config Linear-solver configuration object.
 * \return cudensitymatStatus_t
 */
cudensitymatStatus_t cudensitymatDestroyEigenDecompositionApproachLinearConfig(cudensitymatEigenDecompositionApproachLinearConfig_t config);

/**
 * \brief Sets an attribute of the eigen-decomposition iterative linear-solver
 * approach configuration.
 *
 * \param[in] handle Library handle.
 * \param[inout] config Linear-solver configuration object.
 * \param[in] attribute Attribute to set.
 * \param[in] attributeValue Pointer to the attribute value.
 * \param[in] attributeSize Size of the attribute value in bytes.
 * \return cudensitymatStatus_t
 *
 * \note The library captures the attribute by value at this call; the caller
 * retains ownership of `attributeValue` and may destroy the source as soon as
 * the call returns.
 */
cudensitymatStatus_t cudensitymatEigenDecompositionApproachLinearConfigSetAttribute(
                    const cudensitymatHandle_t handle,
                    cudensitymatEigenDecompositionApproachLinearConfig_t config,
                    cudensitymatEigenDecompositionApproachLinearConfigAttribute_t attribute,
                    const void * attributeValue,
                    size_t attributeSize);

/**
 * \brief Gets an attribute of the eigen-decomposition iterative linear-solver
 * approach configuration.
 *
 * \param[in] handle Library handle.
 * \param[in] config Linear-solver configuration object.
 * \param[in] attribute Attribute to get.
 * \param[out] attributeValue Pointer to store the attribute value.
 * \param[in] attributeSize Size of the buffer in bytes.
 * \return cudensitymatStatus_t
 */
cudensitymatStatus_t cudensitymatEigenDecompositionApproachLinearConfigGetAttribute(
                    const cudensitymatHandle_t handle,
                    const cudensitymatEigenDecompositionApproachLinearConfig_t config,
                    cudensitymatEigenDecompositionApproachLinearConfigAttribute_t attribute,
                    void * attributeValue,
                    size_t attributeSize);

// ============================================================================
// Eigen Decomposition API
// ============================================================================

/**
 * \brief Creates the eigen-decomposition computation object for a given operator.
 *
 * \details The eigen-decomposition is supported only for pure quantum states in the MPS form
 * (cudensitymatCreateStateMPS()) with at least two sites and data type `CUDA_R_64F`
 * or `CUDA_C_64F`, on a single-process library context, with the split scope (::CUDENSITYMAT_EIGEN_SCOPE_SPLIT)
 * and one of two combinations: the DMRG split kind with the Krylov approach and the spectrum kind
 * ::CUDENSITYMAT_EIGEN_SPECTRUM_SMALLEST_REAL (ground state), or the shift-invert DMRG split kind with the linear
 * approach and the spectrum kind ::CUDENSITYMAT_EIGEN_SPECTRUM_SMALLEST (eigenpair nearest a target energy).
 * Use the operator eigen-spectrum API (cudensitymatCreateOperatorSpectrum()) for dense quantum states.
 * Unsupported combinations are rejected by cudensitymatEigenDecompositionPrepare().
 *
 * \param[in] handle Library handle.
 * \param[in] superoperator Operator.
 * \param[in] isHermitian Specifies whether the operator is Hermitian (!=0) or not (0).
 * \param[in] spectrumKind Requested kind of the eigen-spectrum computation.
 * \param[in] scopeKind Requested decomposition scope (full vs split).
 * \param[in] approachKind Requested decomposition approach (e.g., Krylov or
 * iterative linear solve).
 * \param[out] eigenDecomposition Eigen-decomposition computation object.
 * \return cudensitymatStatus_t
 *
 * \note The operator must stay alive during the lifetime of the created
 * eigen-decomposition object.
 *
 * \note `isHermitian == 0` is currently rejected at Create with
 * `CUDENSITYMAT_STATUS_NOT_SUPPORTED`; only Hermitian operators are
 * supported in this release. The library trusts the caller's flag and does
 * not verify Hermiticity of the operator.
 *
 * \note Ground-state DMRG supports sums of MPO products containing one to four
 * MPOs each. Shift-invert DMRG supports sums of MPO products containing one
 * or two MPO factors each. The MPO products must act on the ket modes (see
 * cudensitymatOperatorTermAppendMPOProduct()).
 */
cudensitymatStatus_t cudensitymatCreateEigenDecomposition(
                    const cudensitymatHandle_t handle,
                    cudensitymatOperator_t superoperator,
                    int32_t isHermitian,
                    cudensitymatEigenDecompositionSpectrumKind_t spectrumKind,
                    cudensitymatEigenDecompositionScopeKind_t scopeKind,
                    cudensitymatEigenDecompositionApproachKind_t approachKind,
                    cudensitymatEigenDecomposition_t * eigenDecomposition);

/**
 * \brief Destroys an eigen-decomposition computation object.
 *
 * \param[in] eigenDecomposition Eigen-decomposition computation object.
 * \return cudensitymatStatus_t
 */
cudensitymatStatus_t cudensitymatDestroyEigenDecomposition(cudensitymatEigenDecomposition_t eigenDecomposition);

/**
 * \brief Configures the eigen-decomposition object with a configuration attribute.
 *
 * \details Configure should be called between Create and Prepare. If called
 * after Prepare, the user must invoke Prepare again before the next Compute
 * (::cudensitymatEigenDecompositionCompute returns ::CUDENSITYMAT_STATUS_NOT_SUPPORTED otherwise).
 *
 * Four attributes are accepted:
 * - ::CUDENSITYMAT_EIGEN_SPLIT_SCOPE_KIND: an `int32_t` holding ::CUDENSITYMAT_EIGEN_SCOPE_SPLIT_DMRG or
 *   ::CUDENSITYMAT_EIGEN_SCOPE_SPLIT_SHIFT_INVERT_DMRG, `attributeSize = sizeof(int32_t)`;
 * - ::CUDENSITYMAT_EIGEN_SPLIT_SCOPE_DMRG_CONFIG: a pointer to a variable holding a valid
 *   ::cudensitymatEigenDecompositionScopeSplitDMRGConfig_t handle,
 *   `attributeSize = sizeof(cudensitymatEigenDecompositionScopeSplitDMRGConfig_t)`;
 * - ::CUDENSITYMAT_EIGEN_APPROACH_KRYLOV_CONFIG: a pointer to a variable holding a valid
 *   ::cudensitymatEigenDecompositionApproachKrylovConfig_t handle,
 *   `attributeSize = sizeof(cudensitymatEigenDecompositionApproachKrylovConfig_t)`;
 * - ::CUDENSITYMAT_EIGEN_APPROACH_LINEAR_CONFIG: a pointer to a variable holding a valid
 *   ::cudensitymatEigenDecompositionApproachLinearConfig_t handle,
 *   `attributeSize = sizeof(cudensitymatEigenDecompositionApproachLinearConfig_t)`.
 * Passing the handle itself as the attribute value is invalid, with undefined behavior. A configuration which
 * does not match the object returns ::CUDENSITYMAT_STATUS_NOT_SUPPORTED: the DMRG configuration on an object
 * created with the full scope, the Krylov configuration on an object whose approach is not Krylov, and the
 * linear-solver configuration on an object whose approach is not linear. A NULL attribute value, any other
 * attribute, a wrong attribute size, a NULL configuration handle, or another split kind returns
 * ::CUDENSITYMAT_STATUS_INVALID_VALUE.
 *
 * \param[in] handle Library handle.
 * \param[inout] eigenDecomposition Eigen-decomposition computation object.
 * \param[in] attribute Attribute to configure.
 * \param[in] attributeValue Pointer to the attribute value.
 * \param[in] attributeSize Size of the attribute value in bytes.
 * \return cudensitymatStatus_t
 *
 * \note The configuration and its sub-configurations are captured by value at attach time; the user may
 * destroy the configuration object as soon as the corresponding `Configure`
 * call returns.
 */
cudensitymatStatus_t cudensitymatEigenDecompositionConfigure(
                    const cudensitymatHandle_t handle,
                    cudensitymatEigenDecomposition_t eigenDecomposition,
                    cudensitymatEigenDecompositionAttribute_t attribute,
                    const void * attributeValue,
                    size_t attributeSize);

/**
 * \brief Prepares the eigen-decomposition object for computation.
 *
 * \details In general, before the eigen-decomposition can be computed,
 * it needs to be prepared for computation first (once), which is the
 * purpose of this API function.
 * For an MPS state optimized with one-site DMRG or shift-invert DMRG updates at a time, a current bond extent above the physical extent times a
 * neighbouring bond extent (a chain end counting as 1) is not supported: Prepare returns
 * `CUDENSITYMAT_STATUS_NOT_SUPPORTED` and changes no state. The maximum bond extents of the MPS state must also
 * satisfy the limit stated in cudensitymatCreateStateMPS().
 *
 * \param[in] handle Library handle.
 * \param[inout] eigenDecomposition Eigen-decomposition computation object.
 * \param[in] maxEigenStates Maximum number of eigen-pairs to compute.
 * \param[in] state Representative quantum state (cannot be batched). A dense quantum state returns
 * ::CUDENSITYMAT_STATUS_INVALID_VALUE.
 * \param[in] computeType Requested compute type (see ::cudensitymatComputeType_t).
 * \param[in] workspaceSizeLimit Workspace buffer size limit (bytes), which must be positive
 * (::CUDENSITYMAT_STATUS_INVALID_VALUE otherwise). A limit too small for the computation returns
 * ::CUDENSITYMAT_STATUS_INVALID_VALUE (or ::CUDENSITYMAT_STATUS_CUTENSORNET_ERROR), not
 * ::CUDENSITYMAT_STATUS_INSUFFICIENT_WORKSPACE.
 * \param[inout] workspace Workspace descriptor, reset by a successful Prepare.
 * The workspace buffer sizes required for the computation will be set on return. A nonzero host
 * workspace size (::CUDENSITYMAT_MEMSPACE_HOST) may also be reported (see cudensitymatWorkspaceGetMemorySize()).
 * \param[in] stream CUDA stream.
 * \return cudensitymatStatus_t
 *
 * \note A failed Prepare without an intervening successful Configure keeps the previous successful preparation
 * of the object usable, together with its workspace requirements, provided the operator, the shape of the
 * quantum state, and the distributed configuration of the library context are unchanged. A successful
 * Configure invalidates the preparation, so a subsequent failed Prepare leaves the object unprepared.
 * Preparing another eigen-decomposition object, also with a different compute type, does not affect this object.
 *
 * \note The operator terms must consist of MPO products acting on the ket modes. For the ground-state DMRG
 * split kind, an operator term containing a product of elementary tensor operators or full matrix operators,
 * or appended with a nonzero duality, is not supported and returns ::CUDENSITYMAT_STATUS_NOT_SUPPORTED
 * (as does the shift-invert DMRG split kind). A distributed (multi-process)
 * library context is not supported; this is currently not checked.
 *
 * \note For the two-site ground-state DMRG, a nonzero ::CUDENSITYMAT_SVD_CONFIG_MAX_EXTENT below a current bond
 * extent of the quantum state returns ::CUDENSITYMAT_STATUS_INVALID_VALUE.
 *
 * \note In this release, Prepare returns `CUDENSITYMAT_STATUS_NOT_SUPPORTED`
 * when any of the following conditions is met:
 * (a) the `scopeKind` provided at Create is `CUDENSITYMAT_EIGEN_SCOPE_FULL`;
 * (b) the bound DMRG configuration has `CUDENSITYMAT_EIGEN_SPLIT_SCOPE_DMRG_NUM_SITES`
 * not in `{1, 2}` (only 1-site and 2-site DMRG are supported in this release);
 * (c) `maxEigenStates != 1` (only a single eigen-pair is supported in this release);
 * (d) the selected split/approach/spectrum combination is neither
 * `SPLIT_DMRG + KRYLOV + SMALLEST_REAL` nor
 * `SPLIT_SHIFT_INVERT_DMRG + LINEAR + SMALLEST`;
 * (e) the representative `state` is a single-site (1-mode) MPS (an MPS
 * with at least two sites is required);
 * (f) the state data type is not `CUDA_R_64F` or `CUDA_C_64F`;
 * (g) a shift-invert MPO product is empty, contains more than two MPOs, or
 * acts on bra modes;
 * (h) a ground-state DMRG MPO product is empty or contains more than four
 * MPOs.
 * (i) a ground-state DMRG operator term has nonzero term duality or contains
 * an elementary-operator product.
 *
 * \note The eigen-decomposition requires double-precision arithmetic: it replaces
 * every compute type other than ::CUDENSITYMAT_COMPUTE_64F and ::CUDENSITYMAT_COMPUTE_64F_FIXEDPOINT_EMULATED
 * by ::CUDENSITYMAT_COMPUTE_64F. Its (DMRG) computations on matrix product states honor the
 * resulting compute type as documented for the computations on matrix product states in
 * ::cudensitymatComputeType_t (a resulting ::CUDENSITYMAT_COMPUTE_64F_FIXEDPOINT_EMULATED is honored from Hopper on
 * and replaced by ::CUDENSITYMAT_COMPUTE_64F on older GPUs).
 */
cudensitymatStatus_t cudensitymatEigenDecompositionPrepare(
                    const cudensitymatHandle_t handle,
                    cudensitymatEigenDecomposition_t eigenDecomposition,
                    int32_t maxEigenStates,
                    const cudensitymatState_t state,
                    cudensitymatComputeType_t computeType,
                    size_t workspaceSizeLimit,
                    cudensitymatWorkspaceDescriptor_t workspace,
                    cudaStream_t stream);

/**
 * \brief Computes the eigen-decomposition of an operator.
 *
 * \details Computes a requested number of eigen-pairs of the operator
 * encapsulated inside the eigen-decomposition computation object.
 * The operator is evaluated once, at `time` (its callbacks are invoked once per Compute call).
 * The computed eigenstate overwrites the provided quantum state. Compute without a successful Prepare, or
 * after a successful Configure without a new Prepare, returns ::CUDENSITYMAT_STATUS_NOT_SUPPORTED.
 * Compute synchronizes the stream: it blocks the host.
 *
 * \param[in] handle Library handle.
 * \param[inout] eigenDecomposition Eigen-decomposition computation object.
 * \param[in] time Specified time.
 * \param[in] batchSize Batch size (must be 1 in this release; >1 returns
 * `CUDENSITYMAT_STATUS_NOT_SUPPORTED` at Compute).
 * \param[in] numParams Number of variable parameters defined by the user.
 * \param[in] params GPU-accessible pointer to an F-order 2d-array
 * of user-defined real parameter values: params[numParams, batchSize].
 * \param[in] numEigenStates Actual number of eigenstates to compute,
 * which must not exceed the value of the `maxEigenStates` parameter
 * provided during the preparation of the eigen-decomposition computation object.
 * \param[inout] eigenstates Quantum eigenstates.
 * The initial values of the provided quantum states will be used as the
 * initial guesses for the iterative solver.
 * \param[inout] eigenvalues Pointer to the eigenvalues storage (F-order array
 * of shape [numEigenStates, batchSize]) in GPU-accessible RAM (same data type
 * as used by the quantum state and operator). For the shift-invert DMRG split kind,
 * the input value is the target energy sigma (the returned eigenpair is the one whose
 * eigenvalue is nearest sigma), which must be finite and real (a non-finite value or a nonzero
 * imaginary part returns ::CUDENSITYMAT_STATUS_INVALID_VALUE at Compute); it is ignored on input by
 * other split kinds/approaches. On output, holds the computed eigenvalue(s).
 * \param[inout] tolerances Pointer to an F-order array of shape [numEigenStates, batchSize]
 * in CPU-accessible RAM. These values characterize the convergence of the local (per-site) solves,
 * not the global residual ||H|psi> - E|psi>|| and not the representation error of the returned state.
 * For the ground-state DMRG split kind, the input value is the residual tolerance of each local Krylov
 * eigensolve, and the output value is the residual of the last local eigensolve; the sweeps stop when the
 * energy changes by less than ::CUDENSITYMAT_EIGEN_SPLIT_SCOPE_DMRG_ENERGY_TOLERANCE between consecutive sweeps
 * or after ::CUDENSITYMAT_EIGEN_SPLIT_SCOPE_DMRG_MAX_SWEEPS sweeps.
 * For shift-invert DMRG, the input value is the requested per-site
 * relative normal-equation tolerance. On output it is the maximum achieved absolute
 * post-insertion (and, for 2-site updates, post-truncation) local normal-equation
 * residual over every region in the final complete fitting sweep of the final outer
 * iteration. It is not the achieved outer energy-difference metric; the outer power iterations stop when
 * the Rayleigh quotient changes by less than ::CUDENSITYMAT_EIGEN_SPLIT_SCOPE_DMRG_ENERGY_TOLERANCE or after
 * ::CUDENSITYMAT_EIGEN_SPLIT_SCOPE_DMRG_MAX_POWER_ITERATIONS iterations.
 * \param[in] workspace Allocated workspace descriptor.
 * \param[in] stream CUDA stream.
 * \return cudensitymatStatus_t
 *
 * \note The initial quantum states passed via the `eigenstates` parameter
 * must form a linearly independent set (but it does not have to be orthonormal).
 *
 * \note `numEigenStates != 1` returns `CUDENSITYMAT_STATUS_NOT_SUPPORTED`
 * in this release; only a single eigen-pair is supported.
 *
 * \note `batchSize < 1` returns `CUDENSITYMAT_STATUS_INVALID_VALUE`;
 * `batchSize > 1` returns `CUDENSITYMAT_STATUS_NOT_SUPPORTED`.
 *
 * \note `handle` and its distributed configuration must match the last
 * successful Prepare. After changing either, call Prepare again before Compute.
 *
 * \note The eigenvalue has the data type of the quantum state: `double` for `CUDA_R_64F`, and
 * `cuDoubleComplex` with a zero imaginary part for `CUDA_C_64F`.
 *
 * \note Shift-invert convergence requires finite real sigma, d1 > 0, and
 * d1 < d2, where d1 and d2 are the nearest distinct-eigenvalue distances.
 * A degenerate nearest eigenspace is allowed; exact and equidistant targets
 * are not detected or detuned. For shift-invert DMRG, an initial quantum state with a zero or non-finite
 * norm returns ::CUDENSITYMAT_STATUS_INVALID_VALUE.
 *
 * \note Cap exhaustion returns `CUDENSITYMAT_STATUS_SUCCESS` with the final
 * normalized approximation, Rayleigh quotient, and final-sweep local residual;
 * these outputs do not certify outer or global convergence.
 *
 * \note The input `eigenstates` are used as initial guesses for the iterative
 * solver. The library does not canonicalize them; the caller is responsible
 * for providing a linearly-independent (and ideally well-conditioned) set.
 */
cudensitymatStatus_t cudensitymatEigenDecompositionCompute(
                    const cudensitymatHandle_t handle,
                    cudensitymatEigenDecomposition_t eigenDecomposition,
                    double time,
                    int64_t batchSize,
                    int32_t numParams,
                    const double * params,
                    int32_t numEigenStates,
                    cudensitymatState_t eigenstates[],
                    void * eigenvalues,
                    double * tolerances,
                    cudensitymatWorkspaceDescriptor_t workspace,
                    cudaStream_t stream);

// /**
//  * \brief Queries post-compute info from the eigen-decomposition object.
//  *
//  * \details Returns a diagnostic value from the most recent successful
//  * `cudensitymatEigenDecompositionCompute` call.
//  * The returned value is undefined if no Compute has been performed on this
//  * object yet.
//  *
//  * \param[in] handle Library handle.
//  * \param[in] eigenDecomposition Eigen-decomposition computation object.
//  * \param[in] attribute Info attribute to query.
//  * \param[out] attributeValue CPU-accessible pointer to store the attribute value.
//  * \param[in] attributeSize Size of the destination buffer in bytes.
//  * \return cudensitymatStatus_t
//  */
// cudensitymatStatus_t cudensitymatEigenDecompositionGetInfo(
//                     const cudensitymatHandle_t handle,
//                     const cudensitymatEigenDecomposition_t eigenDecomposition,
//                     cudensitymatEigenDecompositionInfoAttribute_t attribute,
//                     void * attributeValue,
//                     size_t attributeSize);

/** \} end eigenDecompositionAPI */

/**
 * \defgroup workspaceAPI Workspace API
 * \{
 */

/**
 * \brief Creates a workspace descriptor.
 *
 * \details A workspace descriptor carries the workspace sizes a Prepare function requires and the user-owned
 * memory buffers attached for the subsequent Compute calls. Every Prepare function resets the descriptor
 * passed to it (sizes and attached buffers; cudensitymatEigenDecompositionPrepare() only when it succeeds),
 * so memory must be attached with cudensitymatWorkspaceSetMemory() after Prepare.
 * 
 * \param[in] handle Library handle.
 * \param[out] workspaceDescr Workspace descriptor.
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatCreateWorkspace(
                    const cudensitymatHandle_t handle,
                    cudensitymatWorkspaceDescriptor_t * workspaceDescr);

/**
 * \brief Destroys a workspace descriptor.
 * 
 * \param[inout] workspaceDescr Workspace descriptor.
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatDestroyWorkspace(
                    cudensitymatWorkspaceDescriptor_t workspaceDescr);

/**
 * \brief Queries the required workspace buffer size.
 *
 * \details Returns the size set by the last Prepare function for the given memory space and workspace kind
 * (zero if none was set), or, once a buffer has been attached with cudensitymatWorkspaceSetMemory(), the size
 * of the attached buffer. A nonzero required size includes an alignment headroom of 256 bytes. Only
 * ::CUDENSITYMAT_WORKSPACE_SCRATCH is supported; another workspace kind or memory space returns
 * ::CUDENSITYMAT_STATUS_NOT_SUPPORTED.
 * 
 * \note Computations on MPS states (e.g., the time propagation and the eigen-decomposition, in particular with
 * two-site updates, and the split-scope operator action) may report a nonzero host
 * (::CUDENSITYMAT_MEMSPACE_HOST) workspace size. They can execute without caller-provided host
 * scratch even when a nonzero host workspace size is reported. If host
 * scratch is provided, its size must be at least the reported value.
 * Providing the reported host workspace is recommended for performance.
 * Device scratch requirements remain mandatory.
 *
 * \param[in] handle Library handle.
 * \param[in] workspaceDescr Workspace descriptor.
 * \param[in] memSpace Memory space.
 * \param[in] workspaceKind Workspace kind.
 * \param[out] memoryBufferSize Required workspace buffer size in bytes.
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatWorkspaceGetMemorySize(
                    const cudensitymatHandle_t handle,
                    const cudensitymatWorkspaceDescriptor_t workspaceDescr,
                    cudensitymatMemspace_t memSpace,
                    cudensitymatWorkspaceKind_t workspaceKind,
                    size_t * memoryBufferSize);

/**
 * \brief Attaches memory to a workspace buffer.
 *
 * \details The buffer replaces any buffer previously attached for the same memory space and workspace kind.
 * The buffer needs no particular alignment (the reported sizes include the alignment headroom) and its size
 * is not checked by this call: the Compute functions require at least the size reported by Prepare. A NULL
 * buffer with a positive size returns ::CUDENSITYMAT_STATUS_INVALID_VALUE; another workspace kind than
 * ::CUDENSITYMAT_WORKSPACE_SCRATCH or an unsupported memory space returns ::CUDENSITYMAT_STATUS_NOT_SUPPORTED.
 * The buffer is referenced, not copied: it must stay valid until the Compute calls which use it have
 * completed. Attach memory after Prepare, which resets the descriptor.
 * 
 * \param[in] handle Library handle.
 * \param[inout] workspaceDescr Workspace descriptor.
 * \param[in] memSpace Memory space.
 * \param[in] workspaceKind Workspace kind.
 * \param[in] memoryBuffer Pointer to a user-owned memory buffer
 * to be used by the specified workspace.
 * \param[in] memoryBufferSize Size of the provided memory buffer in bytes.
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatWorkspaceSetMemory(
                    const cudensitymatHandle_t handle,
                    cudensitymatWorkspaceDescriptor_t workspaceDescr,
                    cudensitymatMemspace_t memSpace,
                    cudensitymatWorkspaceKind_t workspaceKind,
                    void * memoryBuffer,
                    size_t memoryBufferSize);

/**
 * \brief Retrieves a workspace buffer.
 * 
 * \param[in] handle Library handle.
 * \param[in] workspaceDescr Workspace descriptor.
 * \param[in] memSpace Memory space.
 * \param[in] workspaceKind Workspace kind.
 * \param[out] memoryBuffer Pointer to a user-owned memory buffer
 * used by the specified workspace.
 * \param[out] memoryBufferSize Size of the memory buffer in bytes.
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatWorkspaceGetMemory(
                    const cudensitymatHandle_t handle,
                    const cudensitymatWorkspaceDescriptor_t workspaceDescr,
                    cudensitymatMemspace_t memSpace,
                    cudensitymatWorkspaceKind_t workspaceKind,
                    void ** memoryBuffer,
                    size_t * memoryBufferSize);

/**
 * \brief Attaches a buffer to the elementary tensor operator (either batched or non-batched).
 *
 * \details The buffer replaces the storage of the elementary tensor operator (the one passed at creation or
 * attached before) and is referenced, not copied. `bufferSize` must equal the storage size of the operator
 * (the number of stored elements of all instances of the batch, dense or multi-diagonal, times the element
 * size of the data type); a different size or a NULL buffer returns ::CUDENSITYMAT_STATUS_INVALID_VALUE.
 * 
 * \param[in] handle Library handle.
 * \param[inout] elemOperator Elementary tensor operator (either batched or non-batched).
 * \param[in] buffer GPU-accessible pointer to the tensor operator elements storage.
 * \param[in] bufferSize Size of the memory buffer in bytes.
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatElementaryOperatorAttachBuffer(
                    const cudensitymatHandle_t handle, 
                    cudensitymatElementaryOperator_t elemOperator, 
                    void * buffer, 
                    size_t bufferSize);

/**
 * \brief Attaches a buffer to the full dense local matrix operator (either batched or non-batched).
 *
 * \details The buffer replaces the storage of the full matrix operator (the one passed at creation or attached
 * before) and is referenced, not copied. `bufferSize` must equal the storage size of the operator (the number
 * of matrix elements of all instances of the batch times the element size of the data type); a different
 * size or a NULL buffer returns ::CUDENSITYMAT_STATUS_INVALID_VALUE.
 * 
 * \param[in] handle Library handle.
 * \param[inout] matrixOperator Full dense local matrix operator (either batched or non-batched).
 * \param[in] buffer GPU-accessible pointer to the matrix operator elements storage.
 * \param[in] bufferSize Size of the memory buffer in bytes.
 * \return cudensitymatStatus_t 
 */
cudensitymatStatus_t cudensitymatMatrixOperatorDenseLocalAttachBuffer(
                    const cudensitymatHandle_t handle, 
                    cudensitymatMatrixOperator_t matrixOperator, 
                    void * buffer, 
                    size_t bufferSize);
/** \} end workspaceAPI */

// LOGGER API (reserved: the following functions are not part of this release)
//
// Logging is controlled by the environment variables CUDENSITYMAT_LOG_LEVEL (log level, see the levels below;
// a level enables the messages of all lower levels), CUDENSITYMAT_LOG_MASK (log mask, see the masks below),
// and CUDENSITYMAT_LOG_FILE (log file path).

// Sets the logging callback routine (see cudensitymatLoggerCallback_t).
/*cudensitymatStatus_t cudensitymatLoggerSetCallback(cudensitymatLoggerCallback_t callback);*/

// Sets the logging callback routine, along with user data (see cudensitymatLoggerCallbackData_t).
/*cudensitymatStatus_t cudensitymatLoggerSetCallbackData(cudensitymatLoggerCallbackData_t callback,
                                                 void *userData);*/

// Sets the logging output file (an open file with write permission).
/*cudensitymatStatus_t cudensitymatLoggerSetFile(FILE *file);*/

// Opens a logging output file in the given path.
/*cudensitymatStatus_t cudensitymatLoggerOpenFile(const char *logFile);*/

// Sets the logging level:
// Level| Summary           | Long Description
// -----|-------------------|-----------------
//  "0" | Off               | logging is disabled (default)
//  "1" | Errors            | only errors will be logged
//  "2" | Performance Trace | API calls that launch CUDA kernels will log their parameters and important information
//  "3" | Performance Hints | hints that can potentially improve the application's performance
//  "4" | Heuristics Trace  | provides general information about the library execution, may contain details about heuristic status
//  "5" | API Trace         | API Trace - API calls will log their parameter and important information
/*cudensitymatStatus_t cudensitymatLoggerSetLevel(int32_t level);*/

// Sets the logging mask, a combination (bitwise OR) of the following masks:
// Mask| Description       |
// ----|-------------------|
//  "0"| Off               |
//  "1"| Errors            |
//  "2"| Performance Trace |
//  "4"| Performance Hints |
//  "8"| Heuristics Trace  |
// "16"| API Trace         |
/*cudensitymatStatus_t cudensitymatLoggerSetMask(int32_t mask);*/

// Disables logging for the entire run.
/*cudensitymatStatus_t cudensitymatLoggerForceDisable();*/

/**
 * \defgroup distrBindings Distributed Interface Bindings
 * \{
 */

/**
 * \brief Version of the distributed communication service plugin interface (::cudensitymatDistributedInterface_t).
 * A plugin must set the `version` field of its binding table to this value.
 */
#define CUDENSITYMAT_DISTRIBUTED_INTERFACE_VERSION 260512

/**
 * \brief Binding table of a distributed communication service plugin.
 *
 * \details A distributed communication service plugin is a shared library which exports a variable of this
 * type named `cudensitymatCommInterface`. The library loads the plugin named by the environment variable
 * `CUDENSITYMAT_COMM_LIB` (see cudensitymatResetDistributedConfiguration()) and rejects a plugin whose `version`
 * differs from ::CUDENSITYMAT_DISTRIBUTED_INTERFACE_VERSION. The MPI and NCCL plugins shipped with the library
 * implement this table; their sources serve as reference implementations.
 *
 * Plugin contract:
 * - Every entry returns 0 on success and a nonzero value on failure.
 * - The communicator argument holds the library's copy of the communicator object passed to
 *   cudensitymatResetDistributedConfiguration().
 * - Counts are numbers of elements of the given CUDA data type, and the reductions compute element-wise
 *   sums (or minima, where stated) over all processes. Data buffers may reside in GPU memory.
 * - Entries take no CUDA stream. Before an entry reads or writes a buffer that GPU work produces or
 *   consumes, the library has synchronized that GPU work on the host; after an asynchronous receive, the
 *   library waits for its request before it uses the received data. A library operation which invokes
 *   plugin entries therefore blocks the host.
 *
 * \note The NCCL interface is currently in an experimental state and we do not guarantee stability or performance.
 */
typedef struct {
  int version; ///< Interface version, which must equal ::CUDENSITYMAT_DISTRIBUTED_INTERFACE_VERSION
  int (*getNumRanks)(const cudensitymatDistributedCommunicator_t*, int32_t*); ///< Returns the number of processes of the communicator
  int (*getNumRanksShared)(const cudensitymatDistributedCommunicator_t*, int32_t*); ///< Returns the number of processes of the communicator which share the node of the calling process
  int (*getProcRank)(const cudensitymatDistributedCommunicator_t*, int32_t*); ///< Returns the rank of the calling process in the communicator
  int (*barrier)(const cudensitymatDistributedCommunicator_t*, void* barrierBuffer); ///< Synchronizes all processes of the communicator; `barrierBuffer` is a library-owned GPU buffer of at least one `int32_t` which a plugin may use to implement the barrier (e.g., as a reduction buffer) or ignore
  int (*createRequest)(cudensitymatDistributedRequest_t*); ///< Creates a request for one asynchronous point-to-point operation
  int (*destroyRequest)(cudensitymatDistributedRequest_t); ///< Destroys a request
  int (*waitRequest)(cudensitymatDistributedRequest_t); ///< Blocks until the operation associated with the request completes
  int (*testRequest)(cudensitymatDistributedRequest_t, int32_t*); ///< Writes a nonzero value if the operation associated with the request has completed, zero otherwise, without blocking
  int (*groupStart)(void);  /**< Begin a group of communication operations (for NCCL) */
  int (*groupEnd)(void);    /**< End a group of communication operations (for NCCL) */
  int (*send)(const cudensitymatDistributedCommunicator_t*,
              const void*, int32_t, cudaDataType_t, int32_t, int32_t); ///< Blocking send (buffer, count, data type, destination rank, tag)
  int (*sendAsync)(const cudensitymatDistributedCommunicator_t*,
                   const void*, int32_t, cudaDataType_t, int32_t, int32_t,
                   cudensitymatDistributedRequest_t); ///< Non-blocking send (buffer, count, data type, destination rank, tag, request); completion is observed with `waitRequest` or `testRequest`
  int (*receive)(const cudensitymatDistributedCommunicator_t*,
                 void*, int32_t, cudaDataType_t, int32_t, int32_t); ///< Blocking receive (buffer, count, data type, source rank, tag)
  int (*receiveAsync)(const cudensitymatDistributedCommunicator_t*,
                      void*, int32_t, cudaDataType_t, int32_t, int32_t,
                      cudensitymatDistributedRequest_t); ///< Non-blocking receive (buffer, count, data type, source rank, tag, request); completion is observed with `waitRequest` or `testRequest`
  int (*bcast)(const cudensitymatDistributedCommunicator_t*,
               void*, int32_t, cudaDataType_t, int32_t); ///< Broadcast (buffer, count, data type, root rank)
  int (*allreduce)(const cudensitymatDistributedCommunicator_t*,
                   const void*, void*, int32_t, cudaDataType_t); ///< Sum reduction to all processes (input buffer, output buffer, count, data type)
  int (*allreduceInPlace)(const cudensitymatDistributedCommunicator_t*,
                          void*, int32_t, cudaDataType_t); ///< In-place sum reduction to all processes (buffer, count, data type)
  int (*allreduceInPlaceMin)(const cudensitymatDistributedCommunicator_t*,
                             void*, int32_t, cudaDataType_t); ///< In-place minimum reduction to all processes (buffer, count, data type)
  int (*allreduceDoubleIntMinloc)(const cudensitymatDistributedCommunicator_t*,
                                  const void*, void*); ///< Minimum-location reduction to all processes of one {double value, int rank} pair (input buffer, output buffer), with the semantics of `MPI_MINLOC` on `MPI_DOUBLE_INT`
  int (*allgather)(const cudensitymatDistributedCommunicator_t*,
                   const void*, void*, int32_t, cudaDataType_t); ///< Gathers `count` elements from every process into the output buffer in rank order (input buffer, output buffer, count, data type)
} cudensitymatDistributedInterface_t;

/** \} end distrBindings */

#if defined(__cplusplus)
} // extern "C"
#endif // defined(__cplusplus)
