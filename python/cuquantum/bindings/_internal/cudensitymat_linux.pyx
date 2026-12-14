# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES
#
# SPDX-License-Identifier: BSD-3-Clause
#
# This code was automatically generated across versions from 26.06.0 to 26.12.0. Do not modify it directly.



# <<<< PREAMBLE CONTENT >>>>

from libc.stdint cimport (
    int32_t,
    int64_t,
    intptr_t,
)

cdef extern from * nogil:
    """
    #if defined(_MSC_VER) && !defined(__clang__)
        #include <intrin.h>
        static __forceinline int atomic_int_load(int *p) {
            int v = *(int volatile *)p; _ReadBarrier(); return v;
        }
        static __forceinline void atomic_int_store(int *p, int v) {
            _WriteBarrier(); *(int volatile *)p = v;
        }
    #elif defined(__cplusplus)
        /* GCC/Clang __atomic builtins work in any C++ standard without headers */
        static inline int atomic_int_load(int *p) {
            return __atomic_load_n(p, __ATOMIC_ACQUIRE);
        }
        static inline void atomic_int_store(int *p, int v) {
            __atomic_store_n(p, v, __ATOMIC_RELEASE);
        }
    #else
        #include <stdatomic.h>
        static inline int atomic_int_load(int *p) {
            return (int)atomic_load_explicit((atomic_int *)p, memory_order_acquire);
        }
        static inline void atomic_int_store(int *p, int v) {
            atomic_store_explicit((atomic_int *)p, v, memory_order_release);
        }
    #endif

    """
    cdef int _cyb_atomic_int_load "atomic_int_load"(int *p) nogil
    cdef void _cyb_atomic_int_store "atomic_int_store"(int *p, int v) nogil

cdef extern from "<dlfcn.h>":
    void* _cyb_dlsym "dlsym"(void*, const char*) nogil
    const void * _cyb_RTLD_DEFAULT "RTLD_DEFAULT"

import threading as _cyb_threading

cdef int _cyb___py_cudensitymat_init = 0
cdef dict _cyb_func_ptrs = None
cdef object _cyb_symbol_lock = _cyb_threading.Lock()

# <<<< END OF PREAMBLE CONTENT >>>>

from libc.stdint cimport uintptr_t

from .._utils import FunctionNotFoundError, NotSupportedError
from cuda.pathfinder import load_nvidia_dynamic_lib


###############################################################################
# Wrapper init
###############################################################################


cdef void* __cudensitymatGetVersion = NULL
cdef void* __cudensitymatCreate = NULL
cdef void* __cudensitymatDestroy = NULL
cdef void* __cudensitymatResetDistributedConfiguration = NULL
cdef void* __cudensitymatGetNumRanks = NULL
cdef void* __cudensitymatGetProcRank = NULL
cdef void* __cudensitymatResetRandomSeed = NULL
cdef void* __cudensitymatCreateState = NULL
cdef void* __cudensitymatCreateStateMPS = NULL
cdef void* __cudensitymatStateMPSSetCurrentBondExtents = NULL
cdef void* __cudensitymatStateMPSGetCurrentBondExtents = NULL
cdef void* __cudensitymatDestroyState = NULL
cdef void* __cudensitymatStateGetNumComponents = NULL
cdef void* __cudensitymatStateGetComponentStorageSize = NULL
cdef void* __cudensitymatStateAttachComponentStorage = NULL
cdef void* __cudensitymatStateGetComponentNumModes = NULL
cdef void* __cudensitymatStateGetComponentInfo = NULL
cdef void* __cudensitymatStateInitializeZero = NULL
cdef void* __cudensitymatStateComputeScaling = NULL
cdef void* __cudensitymatStateComputeNorm = NULL
cdef void* __cudensitymatStateComputeTrace = NULL
cdef void* __cudensitymatStateComputeAccumulation = NULL
cdef void* __cudensitymatStateComputeInnerProduct = NULL
cdef void* __cudensitymatCreateElementaryOperator = NULL
cdef void* __cudensitymatCreateElementaryOperatorBatch = NULL
cdef void* __cudensitymatDestroyElementaryOperator = NULL
cdef void* __cudensitymatCreateMatrixOperatorDenseLocal = NULL
cdef void* __cudensitymatCreateMatrixOperatorDenseLocalBatch = NULL
cdef void* __cudensitymatDestroyMatrixOperator = NULL
cdef void* __cudensitymatCreateMatrixProductOperator = NULL
cdef void* __cudensitymatDestroyMatrixProductOperator = NULL
cdef void* __cudensitymatCreateOperatorTerm = NULL
cdef void* __cudensitymatDestroyOperatorTerm = NULL
cdef void* __cudensitymatOperatorTermAppendElementaryProduct = NULL
cdef void* __cudensitymatOperatorTermAppendElementaryProductBatch = NULL
cdef void* __cudensitymatOperatorTermAppendMatrixProduct = NULL
cdef void* __cudensitymatOperatorTermAppendMatrixProductBatch = NULL
cdef void* __cudensitymatOperatorTermAppendMPOProduct = NULL
cdef void* __cudensitymatCreateOperator = NULL
cdef void* __cudensitymatDestroyOperator = NULL
cdef void* __cudensitymatOperatorAppendTerm = NULL
cdef void* __cudensitymatOperatorAppendTermBatch = NULL
cdef void* __cudensitymatAttachBatchedCoefficients = NULL
cdef void* __cudensitymatCreateStateFittingScopeSplitALSConfig = NULL
cdef void* __cudensitymatDestroyStateFittingScopeSplitALSConfig = NULL
cdef void* __cudensitymatStateFittingScopeSplitALSConfigSetAttribute = NULL
cdef void* __cudensitymatStateFittingScopeSplitALSConfigGetAttribute = NULL
cdef void* __cudensitymatCreateStateFittingApproachLinSolveConfig = NULL
cdef void* __cudensitymatDestroyStateFittingApproachLinSolveConfig = NULL
cdef void* __cudensitymatStateFittingApproachLinSolveConfigSetAttribute = NULL
cdef void* __cudensitymatStateFittingApproachLinSolveConfigGetAttribute = NULL
cdef void* __cudensitymatOperatorPrepareAction = NULL
cdef void* __cudensitymatOperatorComputeAction = NULL
cdef void* __cudensitymatOperatorPrepareActionBackwardDiff = NULL
cdef void* __cudensitymatOperatorComputeActionBackwardDiff = NULL
cdef void* __cudensitymatCreateOperatorAction = NULL
cdef void* __cudensitymatDestroyOperatorAction = NULL
cdef void* __cudensitymatOperatorActionConfigure = NULL
cdef void* __cudensitymatOperatorActionPrepare = NULL
cdef void* __cudensitymatOperatorActionCompute = NULL
cdef void* __cudensitymatCreateExpectation = NULL
cdef void* __cudensitymatDestroyExpectation = NULL
cdef void* __cudensitymatExpectationPrepare = NULL
cdef void* __cudensitymatExpectationCompute = NULL
cdef void* __cudensitymatCreateOperatorSpectrum = NULL
cdef void* __cudensitymatDestroyOperatorSpectrum = NULL
cdef void* __cudensitymatOperatorSpectrumConfigure = NULL
cdef void* __cudensitymatOperatorSpectrumPrepare = NULL
cdef void* __cudensitymatOperatorSpectrumCompute = NULL
cdef void* __cudensitymatCreateTimePropagationScopeSplitTDVPConfig = NULL
cdef void* __cudensitymatDestroyTimePropagationScopeSplitTDVPConfig = NULL
cdef void* __cudensitymatTimePropagationScopeSplitTDVPConfigSetAttribute = NULL
cdef void* __cudensitymatTimePropagationScopeSplitTDVPConfigGetAttribute = NULL
cdef void* __cudensitymatCreateTimePropagationApproachKrylovConfig = NULL
cdef void* __cudensitymatDestroyTimePropagationApproachKrylovConfig = NULL
cdef void* __cudensitymatTimePropagationApproachKrylovConfigSetAttribute = NULL
cdef void* __cudensitymatTimePropagationApproachKrylovConfigGetAttribute = NULL
cdef void* __cudensitymatCreateTimePropagation = NULL
cdef void* __cudensitymatDestroyTimePropagation = NULL
cdef void* __cudensitymatTimePropagationConfigure = NULL
cdef void* __cudensitymatTimePropagationPrepare = NULL
cdef void* __cudensitymatTimePropagationCompute = NULL
cdef void* __cudensitymatCreateSVDConfig = NULL
cdef void* __cudensitymatDestroySVDConfig = NULL
cdef void* __cudensitymatSVDConfigSetAttribute = NULL
cdef void* __cudensitymatSVDConfigGetAttribute = NULL
cdef void* __cudensitymatCreateEigenDecompositionScopeSplitDMRGConfig = NULL
cdef void* __cudensitymatDestroyEigenDecompositionScopeSplitDMRGConfig = NULL
cdef void* __cudensitymatEigenDecompositionScopeSplitDMRGConfigSetAttribute = NULL
cdef void* __cudensitymatEigenDecompositionScopeSplitDMRGConfigGetAttribute = NULL
cdef void* __cudensitymatCreateEigenDecompositionApproachKrylovConfig = NULL
cdef void* __cudensitymatDestroyEigenDecompositionApproachKrylovConfig = NULL
cdef void* __cudensitymatEigenDecompositionApproachKrylovConfigSetAttribute = NULL
cdef void* __cudensitymatEigenDecompositionApproachKrylovConfigGetAttribute = NULL
cdef void* __cudensitymatCreateEigenDecompositionApproachLinearConfig = NULL
cdef void* __cudensitymatDestroyEigenDecompositionApproachLinearConfig = NULL
cdef void* __cudensitymatEigenDecompositionApproachLinearConfigSetAttribute = NULL
cdef void* __cudensitymatEigenDecompositionApproachLinearConfigGetAttribute = NULL
cdef void* __cudensitymatCreateEigenDecomposition = NULL
cdef void* __cudensitymatDestroyEigenDecomposition = NULL
cdef void* __cudensitymatEigenDecompositionConfigure = NULL
cdef void* __cudensitymatEigenDecompositionPrepare = NULL
cdef void* __cudensitymatEigenDecompositionCompute = NULL
cdef void* __cudensitymatCreateWorkspace = NULL
cdef void* __cudensitymatDestroyWorkspace = NULL
cdef void* __cudensitymatWorkspaceGetMemorySize = NULL
cdef void* __cudensitymatWorkspaceSetMemory = NULL
cdef void* __cudensitymatWorkspaceGetMemory = NULL
cdef void* __cudensitymatElementaryOperatorAttachBuffer = NULL
cdef void* __cudensitymatMatrixOperatorDenseLocalAttachBuffer = NULL
cdef void* __cudensitymatCreateStateAccumulation = NULL
cdef void* __cudensitymatDestroyStateAccumulation = NULL
cdef void* __cudensitymatStateAccumulationConfigure = NULL
cdef void* __cudensitymatStateAccumulationPrepare = NULL
cdef void* __cudensitymatStateAccumulationCompute = NULL
cdef void* __cudensitymatCreateStateNorm = NULL
cdef void* __cudensitymatDestroyStateNorm = NULL
cdef void* __cudensitymatStateNormPrepare = NULL
cdef void* __cudensitymatStateNormCompute = NULL
cdef void* __cudensitymatCreateStateTrace = NULL
cdef void* __cudensitymatDestroyStateTrace = NULL
cdef void* __cudensitymatStateTracePrepare = NULL
cdef void* __cudensitymatStateTraceCompute = NULL
cdef void* __cudensitymatCreateStateInnerProduct = NULL
cdef void* __cudensitymatDestroyStateInnerProduct = NULL
cdef void* __cudensitymatStateInnerProductPrepare = NULL
cdef void* __cudensitymatStateInnerProductCompute = NULL
cdef void* __cudensitymatCreateStateScaling = NULL
cdef void* __cudensitymatDestroyStateScaling = NULL
cdef void* __cudensitymatStateScalingPrepare = NULL
cdef void* __cudensitymatStateScalingCompute = NULL

cdef enum: _cyb_cudensitymat_n_functions = 131
cdef void** _cyb_cudensitymat_slots[_cyb_cudensitymat_n_functions]
cdef const char* _cyb_cudensitymat_names[_cyb_cudensitymat_n_functions]
_cyb_cudensitymat_slots[0] = &__cudensitymatGetVersion; _cyb_cudensitymat_names[0] = b'cudensitymatGetVersion'
_cyb_cudensitymat_slots[1] = &__cudensitymatCreate; _cyb_cudensitymat_names[1] = b'cudensitymatCreate'
_cyb_cudensitymat_slots[2] = &__cudensitymatDestroy; _cyb_cudensitymat_names[2] = b'cudensitymatDestroy'
_cyb_cudensitymat_slots[3] = &__cudensitymatResetDistributedConfiguration; _cyb_cudensitymat_names[3] = b'cudensitymatResetDistributedConfiguration'
_cyb_cudensitymat_slots[4] = &__cudensitymatGetNumRanks; _cyb_cudensitymat_names[4] = b'cudensitymatGetNumRanks'
_cyb_cudensitymat_slots[5] = &__cudensitymatGetProcRank; _cyb_cudensitymat_names[5] = b'cudensitymatGetProcRank'
_cyb_cudensitymat_slots[6] = &__cudensitymatResetRandomSeed; _cyb_cudensitymat_names[6] = b'cudensitymatResetRandomSeed'
_cyb_cudensitymat_slots[7] = &__cudensitymatCreateState; _cyb_cudensitymat_names[7] = b'cudensitymatCreateState'
_cyb_cudensitymat_slots[8] = &__cudensitymatCreateStateMPS; _cyb_cudensitymat_names[8] = b'cudensitymatCreateStateMPS'
_cyb_cudensitymat_slots[9] = &__cudensitymatStateMPSSetCurrentBondExtents; _cyb_cudensitymat_names[9] = b'cudensitymatStateMPSSetCurrentBondExtents'
_cyb_cudensitymat_slots[10] = &__cudensitymatStateMPSGetCurrentBondExtents; _cyb_cudensitymat_names[10] = b'cudensitymatStateMPSGetCurrentBondExtents'
_cyb_cudensitymat_slots[11] = &__cudensitymatDestroyState; _cyb_cudensitymat_names[11] = b'cudensitymatDestroyState'
_cyb_cudensitymat_slots[12] = &__cudensitymatStateGetNumComponents; _cyb_cudensitymat_names[12] = b'cudensitymatStateGetNumComponents'
_cyb_cudensitymat_slots[13] = &__cudensitymatStateGetComponentStorageSize; _cyb_cudensitymat_names[13] = b'cudensitymatStateGetComponentStorageSize'
_cyb_cudensitymat_slots[14] = &__cudensitymatStateAttachComponentStorage; _cyb_cudensitymat_names[14] = b'cudensitymatStateAttachComponentStorage'
_cyb_cudensitymat_slots[15] = &__cudensitymatStateGetComponentNumModes; _cyb_cudensitymat_names[15] = b'cudensitymatStateGetComponentNumModes'
_cyb_cudensitymat_slots[16] = &__cudensitymatStateGetComponentInfo; _cyb_cudensitymat_names[16] = b'cudensitymatStateGetComponentInfo'
_cyb_cudensitymat_slots[17] = &__cudensitymatStateInitializeZero; _cyb_cudensitymat_names[17] = b'cudensitymatStateInitializeZero'
_cyb_cudensitymat_slots[18] = &__cudensitymatStateComputeScaling; _cyb_cudensitymat_names[18] = b'cudensitymatStateComputeScaling'
_cyb_cudensitymat_slots[19] = &__cudensitymatStateComputeNorm; _cyb_cudensitymat_names[19] = b'cudensitymatStateComputeNorm'
_cyb_cudensitymat_slots[20] = &__cudensitymatStateComputeTrace; _cyb_cudensitymat_names[20] = b'cudensitymatStateComputeTrace'
_cyb_cudensitymat_slots[21] = &__cudensitymatStateComputeAccumulation; _cyb_cudensitymat_names[21] = b'cudensitymatStateComputeAccumulation'
_cyb_cudensitymat_slots[22] = &__cudensitymatStateComputeInnerProduct; _cyb_cudensitymat_names[22] = b'cudensitymatStateComputeInnerProduct'
_cyb_cudensitymat_slots[23] = &__cudensitymatCreateElementaryOperator; _cyb_cudensitymat_names[23] = b'cudensitymatCreateElementaryOperator'
_cyb_cudensitymat_slots[24] = &__cudensitymatCreateElementaryOperatorBatch; _cyb_cudensitymat_names[24] = b'cudensitymatCreateElementaryOperatorBatch'
_cyb_cudensitymat_slots[25] = &__cudensitymatDestroyElementaryOperator; _cyb_cudensitymat_names[25] = b'cudensitymatDestroyElementaryOperator'
_cyb_cudensitymat_slots[26] = &__cudensitymatCreateMatrixOperatorDenseLocal; _cyb_cudensitymat_names[26] = b'cudensitymatCreateMatrixOperatorDenseLocal'
_cyb_cudensitymat_slots[27] = &__cudensitymatCreateMatrixOperatorDenseLocalBatch; _cyb_cudensitymat_names[27] = b'cudensitymatCreateMatrixOperatorDenseLocalBatch'
_cyb_cudensitymat_slots[28] = &__cudensitymatDestroyMatrixOperator; _cyb_cudensitymat_names[28] = b'cudensitymatDestroyMatrixOperator'
_cyb_cudensitymat_slots[29] = &__cudensitymatCreateMatrixProductOperator; _cyb_cudensitymat_names[29] = b'cudensitymatCreateMatrixProductOperator'
_cyb_cudensitymat_slots[30] = &__cudensitymatDestroyMatrixProductOperator; _cyb_cudensitymat_names[30] = b'cudensitymatDestroyMatrixProductOperator'
_cyb_cudensitymat_slots[31] = &__cudensitymatCreateOperatorTerm; _cyb_cudensitymat_names[31] = b'cudensitymatCreateOperatorTerm'
_cyb_cudensitymat_slots[32] = &__cudensitymatDestroyOperatorTerm; _cyb_cudensitymat_names[32] = b'cudensitymatDestroyOperatorTerm'
_cyb_cudensitymat_slots[33] = &__cudensitymatOperatorTermAppendElementaryProduct; _cyb_cudensitymat_names[33] = b'cudensitymatOperatorTermAppendElementaryProduct'
_cyb_cudensitymat_slots[34] = &__cudensitymatOperatorTermAppendElementaryProductBatch; _cyb_cudensitymat_names[34] = b'cudensitymatOperatorTermAppendElementaryProductBatch'
_cyb_cudensitymat_slots[35] = &__cudensitymatOperatorTermAppendMatrixProduct; _cyb_cudensitymat_names[35] = b'cudensitymatOperatorTermAppendMatrixProduct'
_cyb_cudensitymat_slots[36] = &__cudensitymatOperatorTermAppendMatrixProductBatch; _cyb_cudensitymat_names[36] = b'cudensitymatOperatorTermAppendMatrixProductBatch'
_cyb_cudensitymat_slots[37] = &__cudensitymatOperatorTermAppendMPOProduct; _cyb_cudensitymat_names[37] = b'cudensitymatOperatorTermAppendMPOProduct'
_cyb_cudensitymat_slots[38] = &__cudensitymatCreateOperator; _cyb_cudensitymat_names[38] = b'cudensitymatCreateOperator'
_cyb_cudensitymat_slots[39] = &__cudensitymatDestroyOperator; _cyb_cudensitymat_names[39] = b'cudensitymatDestroyOperator'
_cyb_cudensitymat_slots[40] = &__cudensitymatOperatorAppendTerm; _cyb_cudensitymat_names[40] = b'cudensitymatOperatorAppendTerm'
_cyb_cudensitymat_slots[41] = &__cudensitymatOperatorAppendTermBatch; _cyb_cudensitymat_names[41] = b'cudensitymatOperatorAppendTermBatch'
_cyb_cudensitymat_slots[42] = &__cudensitymatAttachBatchedCoefficients; _cyb_cudensitymat_names[42] = b'cudensitymatAttachBatchedCoefficients'
_cyb_cudensitymat_slots[43] = &__cudensitymatCreateStateFittingScopeSplitALSConfig; _cyb_cudensitymat_names[43] = b'cudensitymatCreateStateFittingScopeSplitALSConfig'
_cyb_cudensitymat_slots[44] = &__cudensitymatDestroyStateFittingScopeSplitALSConfig; _cyb_cudensitymat_names[44] = b'cudensitymatDestroyStateFittingScopeSplitALSConfig'
_cyb_cudensitymat_slots[45] = &__cudensitymatStateFittingScopeSplitALSConfigSetAttribute; _cyb_cudensitymat_names[45] = b'cudensitymatStateFittingScopeSplitALSConfigSetAttribute'
_cyb_cudensitymat_slots[46] = &__cudensitymatStateFittingScopeSplitALSConfigGetAttribute; _cyb_cudensitymat_names[46] = b'cudensitymatStateFittingScopeSplitALSConfigGetAttribute'
_cyb_cudensitymat_slots[47] = &__cudensitymatCreateStateFittingApproachLinSolveConfig; _cyb_cudensitymat_names[47] = b'cudensitymatCreateStateFittingApproachLinSolveConfig'
_cyb_cudensitymat_slots[48] = &__cudensitymatDestroyStateFittingApproachLinSolveConfig; _cyb_cudensitymat_names[48] = b'cudensitymatDestroyStateFittingApproachLinSolveConfig'
_cyb_cudensitymat_slots[49] = &__cudensitymatStateFittingApproachLinSolveConfigSetAttribute; _cyb_cudensitymat_names[49] = b'cudensitymatStateFittingApproachLinSolveConfigSetAttribute'
_cyb_cudensitymat_slots[50] = &__cudensitymatStateFittingApproachLinSolveConfigGetAttribute; _cyb_cudensitymat_names[50] = b'cudensitymatStateFittingApproachLinSolveConfigGetAttribute'
_cyb_cudensitymat_slots[51] = &__cudensitymatOperatorPrepareAction; _cyb_cudensitymat_names[51] = b'cudensitymatOperatorPrepareAction'
_cyb_cudensitymat_slots[52] = &__cudensitymatOperatorComputeAction; _cyb_cudensitymat_names[52] = b'cudensitymatOperatorComputeAction'
_cyb_cudensitymat_slots[53] = &__cudensitymatOperatorPrepareActionBackwardDiff; _cyb_cudensitymat_names[53] = b'cudensitymatOperatorPrepareActionBackwardDiff'
_cyb_cudensitymat_slots[54] = &__cudensitymatOperatorComputeActionBackwardDiff; _cyb_cudensitymat_names[54] = b'cudensitymatOperatorComputeActionBackwardDiff'
_cyb_cudensitymat_slots[55] = &__cudensitymatCreateOperatorAction; _cyb_cudensitymat_names[55] = b'cudensitymatCreateOperatorAction'
_cyb_cudensitymat_slots[56] = &__cudensitymatDestroyOperatorAction; _cyb_cudensitymat_names[56] = b'cudensitymatDestroyOperatorAction'
_cyb_cudensitymat_slots[57] = &__cudensitymatOperatorActionConfigure; _cyb_cudensitymat_names[57] = b'cudensitymatOperatorActionConfigure'
_cyb_cudensitymat_slots[58] = &__cudensitymatOperatorActionPrepare; _cyb_cudensitymat_names[58] = b'cudensitymatOperatorActionPrepare'
_cyb_cudensitymat_slots[59] = &__cudensitymatOperatorActionCompute; _cyb_cudensitymat_names[59] = b'cudensitymatOperatorActionCompute'
_cyb_cudensitymat_slots[60] = &__cudensitymatCreateExpectation; _cyb_cudensitymat_names[60] = b'cudensitymatCreateExpectation'
_cyb_cudensitymat_slots[61] = &__cudensitymatDestroyExpectation; _cyb_cudensitymat_names[61] = b'cudensitymatDestroyExpectation'
_cyb_cudensitymat_slots[62] = &__cudensitymatExpectationPrepare; _cyb_cudensitymat_names[62] = b'cudensitymatExpectationPrepare'
_cyb_cudensitymat_slots[63] = &__cudensitymatExpectationCompute; _cyb_cudensitymat_names[63] = b'cudensitymatExpectationCompute'
_cyb_cudensitymat_slots[64] = &__cudensitymatCreateOperatorSpectrum; _cyb_cudensitymat_names[64] = b'cudensitymatCreateOperatorSpectrum'
_cyb_cudensitymat_slots[65] = &__cudensitymatDestroyOperatorSpectrum; _cyb_cudensitymat_names[65] = b'cudensitymatDestroyOperatorSpectrum'
_cyb_cudensitymat_slots[66] = &__cudensitymatOperatorSpectrumConfigure; _cyb_cudensitymat_names[66] = b'cudensitymatOperatorSpectrumConfigure'
_cyb_cudensitymat_slots[67] = &__cudensitymatOperatorSpectrumPrepare; _cyb_cudensitymat_names[67] = b'cudensitymatOperatorSpectrumPrepare'
_cyb_cudensitymat_slots[68] = &__cudensitymatOperatorSpectrumCompute; _cyb_cudensitymat_names[68] = b'cudensitymatOperatorSpectrumCompute'
_cyb_cudensitymat_slots[69] = &__cudensitymatCreateTimePropagationScopeSplitTDVPConfig; _cyb_cudensitymat_names[69] = b'cudensitymatCreateTimePropagationScopeSplitTDVPConfig'
_cyb_cudensitymat_slots[70] = &__cudensitymatDestroyTimePropagationScopeSplitTDVPConfig; _cyb_cudensitymat_names[70] = b'cudensitymatDestroyTimePropagationScopeSplitTDVPConfig'
_cyb_cudensitymat_slots[71] = &__cudensitymatTimePropagationScopeSplitTDVPConfigSetAttribute; _cyb_cudensitymat_names[71] = b'cudensitymatTimePropagationScopeSplitTDVPConfigSetAttribute'
_cyb_cudensitymat_slots[72] = &__cudensitymatTimePropagationScopeSplitTDVPConfigGetAttribute; _cyb_cudensitymat_names[72] = b'cudensitymatTimePropagationScopeSplitTDVPConfigGetAttribute'
_cyb_cudensitymat_slots[73] = &__cudensitymatCreateTimePropagationApproachKrylovConfig; _cyb_cudensitymat_names[73] = b'cudensitymatCreateTimePropagationApproachKrylovConfig'
_cyb_cudensitymat_slots[74] = &__cudensitymatDestroyTimePropagationApproachKrylovConfig; _cyb_cudensitymat_names[74] = b'cudensitymatDestroyTimePropagationApproachKrylovConfig'
_cyb_cudensitymat_slots[75] = &__cudensitymatTimePropagationApproachKrylovConfigSetAttribute; _cyb_cudensitymat_names[75] = b'cudensitymatTimePropagationApproachKrylovConfigSetAttribute'
_cyb_cudensitymat_slots[76] = &__cudensitymatTimePropagationApproachKrylovConfigGetAttribute; _cyb_cudensitymat_names[76] = b'cudensitymatTimePropagationApproachKrylovConfigGetAttribute'
_cyb_cudensitymat_slots[77] = &__cudensitymatCreateTimePropagation; _cyb_cudensitymat_names[77] = b'cudensitymatCreateTimePropagation'
_cyb_cudensitymat_slots[78] = &__cudensitymatDestroyTimePropagation; _cyb_cudensitymat_names[78] = b'cudensitymatDestroyTimePropagation'
_cyb_cudensitymat_slots[79] = &__cudensitymatTimePropagationConfigure; _cyb_cudensitymat_names[79] = b'cudensitymatTimePropagationConfigure'
_cyb_cudensitymat_slots[80] = &__cudensitymatTimePropagationPrepare; _cyb_cudensitymat_names[80] = b'cudensitymatTimePropagationPrepare'
_cyb_cudensitymat_slots[81] = &__cudensitymatTimePropagationCompute; _cyb_cudensitymat_names[81] = b'cudensitymatTimePropagationCompute'
_cyb_cudensitymat_slots[82] = &__cudensitymatCreateSVDConfig; _cyb_cudensitymat_names[82] = b'cudensitymatCreateSVDConfig'
_cyb_cudensitymat_slots[83] = &__cudensitymatDestroySVDConfig; _cyb_cudensitymat_names[83] = b'cudensitymatDestroySVDConfig'
_cyb_cudensitymat_slots[84] = &__cudensitymatSVDConfigSetAttribute; _cyb_cudensitymat_names[84] = b'cudensitymatSVDConfigSetAttribute'
_cyb_cudensitymat_slots[85] = &__cudensitymatSVDConfigGetAttribute; _cyb_cudensitymat_names[85] = b'cudensitymatSVDConfigGetAttribute'
_cyb_cudensitymat_slots[86] = &__cudensitymatCreateEigenDecompositionScopeSplitDMRGConfig; _cyb_cudensitymat_names[86] = b'cudensitymatCreateEigenDecompositionScopeSplitDMRGConfig'
_cyb_cudensitymat_slots[87] = &__cudensitymatDestroyEigenDecompositionScopeSplitDMRGConfig; _cyb_cudensitymat_names[87] = b'cudensitymatDestroyEigenDecompositionScopeSplitDMRGConfig'
_cyb_cudensitymat_slots[88] = &__cudensitymatEigenDecompositionScopeSplitDMRGConfigSetAttribute; _cyb_cudensitymat_names[88] = b'cudensitymatEigenDecompositionScopeSplitDMRGConfigSetAttribute'
_cyb_cudensitymat_slots[89] = &__cudensitymatEigenDecompositionScopeSplitDMRGConfigGetAttribute; _cyb_cudensitymat_names[89] = b'cudensitymatEigenDecompositionScopeSplitDMRGConfigGetAttribute'
_cyb_cudensitymat_slots[90] = &__cudensitymatCreateEigenDecompositionApproachKrylovConfig; _cyb_cudensitymat_names[90] = b'cudensitymatCreateEigenDecompositionApproachKrylovConfig'
_cyb_cudensitymat_slots[91] = &__cudensitymatDestroyEigenDecompositionApproachKrylovConfig; _cyb_cudensitymat_names[91] = b'cudensitymatDestroyEigenDecompositionApproachKrylovConfig'
_cyb_cudensitymat_slots[92] = &__cudensitymatEigenDecompositionApproachKrylovConfigSetAttribute; _cyb_cudensitymat_names[92] = b'cudensitymatEigenDecompositionApproachKrylovConfigSetAttribute'
_cyb_cudensitymat_slots[93] = &__cudensitymatEigenDecompositionApproachKrylovConfigGetAttribute; _cyb_cudensitymat_names[93] = b'cudensitymatEigenDecompositionApproachKrylovConfigGetAttribute'
_cyb_cudensitymat_slots[94] = &__cudensitymatCreateEigenDecompositionApproachLinearConfig; _cyb_cudensitymat_names[94] = b'cudensitymatCreateEigenDecompositionApproachLinearConfig'
_cyb_cudensitymat_slots[95] = &__cudensitymatDestroyEigenDecompositionApproachLinearConfig; _cyb_cudensitymat_names[95] = b'cudensitymatDestroyEigenDecompositionApproachLinearConfig'
_cyb_cudensitymat_slots[96] = &__cudensitymatEigenDecompositionApproachLinearConfigSetAttribute; _cyb_cudensitymat_names[96] = b'cudensitymatEigenDecompositionApproachLinearConfigSetAttribute'
_cyb_cudensitymat_slots[97] = &__cudensitymatEigenDecompositionApproachLinearConfigGetAttribute; _cyb_cudensitymat_names[97] = b'cudensitymatEigenDecompositionApproachLinearConfigGetAttribute'
_cyb_cudensitymat_slots[98] = &__cudensitymatCreateEigenDecomposition; _cyb_cudensitymat_names[98] = b'cudensitymatCreateEigenDecomposition'
_cyb_cudensitymat_slots[99] = &__cudensitymatDestroyEigenDecomposition; _cyb_cudensitymat_names[99] = b'cudensitymatDestroyEigenDecomposition'
_cyb_cudensitymat_slots[100] = &__cudensitymatEigenDecompositionConfigure; _cyb_cudensitymat_names[100] = b'cudensitymatEigenDecompositionConfigure'
_cyb_cudensitymat_slots[101] = &__cudensitymatEigenDecompositionPrepare; _cyb_cudensitymat_names[101] = b'cudensitymatEigenDecompositionPrepare'
_cyb_cudensitymat_slots[102] = &__cudensitymatEigenDecompositionCompute; _cyb_cudensitymat_names[102] = b'cudensitymatEigenDecompositionCompute'
_cyb_cudensitymat_slots[103] = &__cudensitymatCreateWorkspace; _cyb_cudensitymat_names[103] = b'cudensitymatCreateWorkspace'
_cyb_cudensitymat_slots[104] = &__cudensitymatDestroyWorkspace; _cyb_cudensitymat_names[104] = b'cudensitymatDestroyWorkspace'
_cyb_cudensitymat_slots[105] = &__cudensitymatWorkspaceGetMemorySize; _cyb_cudensitymat_names[105] = b'cudensitymatWorkspaceGetMemorySize'
_cyb_cudensitymat_slots[106] = &__cudensitymatWorkspaceSetMemory; _cyb_cudensitymat_names[106] = b'cudensitymatWorkspaceSetMemory'
_cyb_cudensitymat_slots[107] = &__cudensitymatWorkspaceGetMemory; _cyb_cudensitymat_names[107] = b'cudensitymatWorkspaceGetMemory'
_cyb_cudensitymat_slots[108] = &__cudensitymatElementaryOperatorAttachBuffer; _cyb_cudensitymat_names[108] = b'cudensitymatElementaryOperatorAttachBuffer'
_cyb_cudensitymat_slots[109] = &__cudensitymatMatrixOperatorDenseLocalAttachBuffer; _cyb_cudensitymat_names[109] = b'cudensitymatMatrixOperatorDenseLocalAttachBuffer'
_cyb_cudensitymat_slots[110] = &__cudensitymatCreateStateAccumulation; _cyb_cudensitymat_names[110] = b'cudensitymatCreateStateAccumulation'
_cyb_cudensitymat_slots[111] = &__cudensitymatDestroyStateAccumulation; _cyb_cudensitymat_names[111] = b'cudensitymatDestroyStateAccumulation'
_cyb_cudensitymat_slots[112] = &__cudensitymatStateAccumulationConfigure; _cyb_cudensitymat_names[112] = b'cudensitymatStateAccumulationConfigure'
_cyb_cudensitymat_slots[113] = &__cudensitymatStateAccumulationPrepare; _cyb_cudensitymat_names[113] = b'cudensitymatStateAccumulationPrepare'
_cyb_cudensitymat_slots[114] = &__cudensitymatStateAccumulationCompute; _cyb_cudensitymat_names[114] = b'cudensitymatStateAccumulationCompute'
_cyb_cudensitymat_slots[115] = &__cudensitymatCreateStateNorm; _cyb_cudensitymat_names[115] = b'cudensitymatCreateStateNorm'
_cyb_cudensitymat_slots[116] = &__cudensitymatDestroyStateNorm; _cyb_cudensitymat_names[116] = b'cudensitymatDestroyStateNorm'
_cyb_cudensitymat_slots[117] = &__cudensitymatStateNormPrepare; _cyb_cudensitymat_names[117] = b'cudensitymatStateNormPrepare'
_cyb_cudensitymat_slots[118] = &__cudensitymatStateNormCompute; _cyb_cudensitymat_names[118] = b'cudensitymatStateNormCompute'
_cyb_cudensitymat_slots[119] = &__cudensitymatCreateStateTrace; _cyb_cudensitymat_names[119] = b'cudensitymatCreateStateTrace'
_cyb_cudensitymat_slots[120] = &__cudensitymatDestroyStateTrace; _cyb_cudensitymat_names[120] = b'cudensitymatDestroyStateTrace'
_cyb_cudensitymat_slots[121] = &__cudensitymatStateTracePrepare; _cyb_cudensitymat_names[121] = b'cudensitymatStateTracePrepare'
_cyb_cudensitymat_slots[122] = &__cudensitymatStateTraceCompute; _cyb_cudensitymat_names[122] = b'cudensitymatStateTraceCompute'
_cyb_cudensitymat_slots[123] = &__cudensitymatCreateStateInnerProduct; _cyb_cudensitymat_names[123] = b'cudensitymatCreateStateInnerProduct'
_cyb_cudensitymat_slots[124] = &__cudensitymatDestroyStateInnerProduct; _cyb_cudensitymat_names[124] = b'cudensitymatDestroyStateInnerProduct'
_cyb_cudensitymat_slots[125] = &__cudensitymatStateInnerProductPrepare; _cyb_cudensitymat_names[125] = b'cudensitymatStateInnerProductPrepare'
_cyb_cudensitymat_slots[126] = &__cudensitymatStateInnerProductCompute; _cyb_cudensitymat_names[126] = b'cudensitymatStateInnerProductCompute'
_cyb_cudensitymat_slots[127] = &__cudensitymatCreateStateScaling; _cyb_cudensitymat_names[127] = b'cudensitymatCreateStateScaling'
_cyb_cudensitymat_slots[128] = &__cudensitymatDestroyStateScaling; _cyb_cudensitymat_names[128] = b'cudensitymatDestroyStateScaling'
_cyb_cudensitymat_slots[129] = &__cudensitymatStateScalingPrepare; _cyb_cudensitymat_names[129] = b'cudensitymatStateScalingPrepare'
_cyb_cudensitymat_slots[130] = &__cudensitymatStateScalingCompute; _cyb_cudensitymat_names[130] = b'cudensitymatStateScalingCompute'

cdef int _init_cudensitymat() except -1 nogil:
    global _cyb___py_cudensitymat_init
    cdef void* handle = NULL
    cdef Py_ssize_t i
    with gil, _cyb_symbol_lock:
        if _cyb___py_cudensitymat_init: return 0

        for i in range(_cyb_cudensitymat_n_functions):
            _cyb_cudensitymat_slots[i][0] = _cyb_dlsym(_cyb_RTLD_DEFAULT, _cyb_cudensitymat_names[i])
            if _cyb_cudensitymat_slots[i][0] == NULL:
                if handle == NULL:
                    handle = load_library()
                _cyb_cudensitymat_slots[i][0] = _cyb_dlsym(handle, _cyb_cudensitymat_names[i])

        _cyb_atomic_int_store(<int *>&_cyb___py_cudensitymat_init, 1)
        return 0

cdef inline int _check_or_init_cudensitymat() except -1 nogil:
    if _cyb_atomic_int_load(<int *>&_cyb___py_cudensitymat_init):
        return 0

    return _init_cudensitymat()


cpdef dict _inspect_function_pointers():
    global _cyb_func_ptrs
    if _cyb_func_ptrs is not None:
        return _cyb_func_ptrs

    _check_or_init_cudensitymat()
    cdef dict data = {}
    cdef Py_ssize_t i
    for i in range(_cyb_cudensitymat_n_functions):
        data['__' + _cyb_cudensitymat_names[i].decode()] = <intptr_t>_cyb_cudensitymat_slots[i][0]
    _cyb_func_ptrs = data
    return data


cpdef _inspect_function_pointer(str name):
    global _cyb_func_ptrs
    if _cyb_func_ptrs is None:
        _cyb_func_ptrs = _inspect_function_pointers()
    return _cyb_func_ptrs[name]




cdef void* load_library() except* with gil:
    cdef uintptr_t handle = load_nvidia_dynamic_lib("cudensitymat")._handle_uint
    return <void*>handle


###############################################################################
# Wrapper functions
###############################################################################

cdef size_t _cudensitymatGetVersion() except?0 nogil:
    global __cudensitymatGetVersion
    _check_or_init_cudensitymat()
    if __cudensitymatGetVersion == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatGetVersion is not found")
    return (<size_t (*)() noexcept nogil>__cudensitymatGetVersion)(
        )


cdef cudensitymatStatus_t _cudensitymatCreate(cudensitymatHandle_t* handle) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatCreate
    _check_or_init_cudensitymat()
    if __cudensitymatCreate == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatCreate is not found")
    return (<cudensitymatStatus_t (*)(cudensitymatHandle_t*) noexcept nogil>__cudensitymatCreate)(
        handle)


cdef cudensitymatStatus_t _cudensitymatDestroy(cudensitymatHandle_t handle) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatDestroy
    _check_or_init_cudensitymat()
    if __cudensitymatDestroy == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatDestroy is not found")
    return (<cudensitymatStatus_t (*)(cudensitymatHandle_t) noexcept nogil>__cudensitymatDestroy)(
        handle)


cdef cudensitymatStatus_t _cudensitymatResetDistributedConfiguration(cudensitymatHandle_t handle, cudensitymatDistributedProvider_t provider, const void* commPtr, size_t commSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatResetDistributedConfiguration
    _check_or_init_cudensitymat()
    if __cudensitymatResetDistributedConfiguration == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatResetDistributedConfiguration is not found")
    return (<cudensitymatStatus_t (*)(cudensitymatHandle_t, cudensitymatDistributedProvider_t, const void*, size_t) noexcept nogil>__cudensitymatResetDistributedConfiguration)(
        handle, provider, commPtr, commSize)


cdef cudensitymatStatus_t _cudensitymatGetNumRanks(const cudensitymatHandle_t handle, int32_t* numRanks) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatGetNumRanks
    _check_or_init_cudensitymat()
    if __cudensitymatGetNumRanks == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatGetNumRanks is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, int32_t*) noexcept nogil>__cudensitymatGetNumRanks)(
        handle, numRanks)


cdef cudensitymatStatus_t _cudensitymatGetProcRank(const cudensitymatHandle_t handle, int32_t* procRank) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatGetProcRank
    _check_or_init_cudensitymat()
    if __cudensitymatGetProcRank == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatGetProcRank is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, int32_t*) noexcept nogil>__cudensitymatGetProcRank)(
        handle, procRank)


cdef cudensitymatStatus_t _cudensitymatResetRandomSeed(cudensitymatHandle_t handle, int32_t randomSeed) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatResetRandomSeed
    _check_or_init_cudensitymat()
    if __cudensitymatResetRandomSeed == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatResetRandomSeed is not found")
    return (<cudensitymatStatus_t (*)(cudensitymatHandle_t, int32_t) noexcept nogil>__cudensitymatResetRandomSeed)(
        handle, randomSeed)


cdef cudensitymatStatus_t _cudensitymatCreateState(const cudensitymatHandle_t handle, cudensitymatStatePurity_t purity, int32_t numSpaceModes, const int64_t spaceModeExtents[], int64_t batchSize, cudaDataType_t dataType, cudensitymatState_t* state) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatCreateState
    _check_or_init_cudensitymat()
    if __cudensitymatCreateState == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatCreateState is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatStatePurity_t, int32_t, const int64_t*, int64_t, cudaDataType_t, cudensitymatState_t*) noexcept nogil>__cudensitymatCreateState)(
        handle, purity, numSpaceModes, spaceModeExtents, batchSize, dataType, state)


cdef cudensitymatStatus_t _cudensitymatCreateStateMPS(const cudensitymatHandle_t handle, cudensitymatStatePurity_t purity, int32_t numSpaceModes, const int64_t spaceModeExtents[], cudensitymatBoundaryCondition_t boundaryCondition, const int64_t bondExtents[], cudaDataType_t dataType, int64_t batchSize, cudensitymatState_t* state) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatCreateStateMPS
    _check_or_init_cudensitymat()
    if __cudensitymatCreateStateMPS == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatCreateStateMPS is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatStatePurity_t, int32_t, const int64_t*, cudensitymatBoundaryCondition_t, const int64_t*, cudaDataType_t, int64_t, cudensitymatState_t*) noexcept nogil>__cudensitymatCreateStateMPS)(
        handle, purity, numSpaceModes, spaceModeExtents, boundaryCondition, bondExtents, dataType, batchSize, state)


cdef cudensitymatStatus_t _cudensitymatStateMPSSetCurrentBondExtents(const cudensitymatHandle_t handle, cudensitymatState_t state, const int64_t bondExtents[]) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatStateMPSSetCurrentBondExtents
    _check_or_init_cudensitymat()
    if __cudensitymatStateMPSSetCurrentBondExtents == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatStateMPSSetCurrentBondExtents is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatState_t, const int64_t*) noexcept nogil>__cudensitymatStateMPSSetCurrentBondExtents)(
        handle, state, bondExtents)


cdef cudensitymatStatus_t _cudensitymatStateMPSGetCurrentBondExtents(const cudensitymatHandle_t handle, const cudensitymatState_t state, int64_t bondExtents[]) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatStateMPSGetCurrentBondExtents
    _check_or_init_cudensitymat()
    if __cudensitymatStateMPSGetCurrentBondExtents == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatStateMPSGetCurrentBondExtents is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, const cudensitymatState_t, int64_t*) noexcept nogil>__cudensitymatStateMPSGetCurrentBondExtents)(
        handle, state, bondExtents)


cdef cudensitymatStatus_t _cudensitymatDestroyState(cudensitymatState_t state) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatDestroyState
    _check_or_init_cudensitymat()
    if __cudensitymatDestroyState == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatDestroyState is not found")
    return (<cudensitymatStatus_t (*)(cudensitymatState_t) noexcept nogil>__cudensitymatDestroyState)(
        state)


cdef cudensitymatStatus_t _cudensitymatStateGetNumComponents(const cudensitymatHandle_t handle, const cudensitymatState_t state, int32_t* numStateComponents) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatStateGetNumComponents
    _check_or_init_cudensitymat()
    if __cudensitymatStateGetNumComponents == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatStateGetNumComponents is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, const cudensitymatState_t, int32_t*) noexcept nogil>__cudensitymatStateGetNumComponents)(
        handle, state, numStateComponents)


cdef cudensitymatStatus_t _cudensitymatStateGetComponentStorageSize(const cudensitymatHandle_t handle, const cudensitymatState_t state, int32_t numStateComponents, size_t componentBufferSize[]) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatStateGetComponentStorageSize
    _check_or_init_cudensitymat()
    if __cudensitymatStateGetComponentStorageSize == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatStateGetComponentStorageSize is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, const cudensitymatState_t, int32_t, size_t*) noexcept nogil>__cudensitymatStateGetComponentStorageSize)(
        handle, state, numStateComponents, componentBufferSize)


cdef cudensitymatStatus_t _cudensitymatStateAttachComponentStorage(const cudensitymatHandle_t handle, cudensitymatState_t state, int32_t numStateComponents, void* componentBuffer[], const size_t componentBufferSize[]) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatStateAttachComponentStorage
    _check_or_init_cudensitymat()
    if __cudensitymatStateAttachComponentStorage == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatStateAttachComponentStorage is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatState_t, int32_t, void**, const size_t*) noexcept nogil>__cudensitymatStateAttachComponentStorage)(
        handle, state, numStateComponents, componentBuffer, componentBufferSize)


cdef cudensitymatStatus_t _cudensitymatStateGetComponentNumModes(const cudensitymatHandle_t handle, cudensitymatState_t state, int32_t stateComponentLocalId, int32_t* stateComponentGlobalId, int32_t* stateComponentNumModes, int32_t* batchModeLocation) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatStateGetComponentNumModes
    _check_or_init_cudensitymat()
    if __cudensitymatStateGetComponentNumModes == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatStateGetComponentNumModes is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatState_t, int32_t, int32_t*, int32_t*, int32_t*) noexcept nogil>__cudensitymatStateGetComponentNumModes)(
        handle, state, stateComponentLocalId, stateComponentGlobalId, stateComponentNumModes, batchModeLocation)


cdef cudensitymatStatus_t _cudensitymatStateGetComponentInfo(const cudensitymatHandle_t handle, cudensitymatState_t state, int32_t stateComponentLocalId, int32_t* stateComponentGlobalId, int32_t* stateComponentNumModes, int64_t stateComponentModeExtents[], int64_t stateComponentModeOffsets[]) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatStateGetComponentInfo
    _check_or_init_cudensitymat()
    if __cudensitymatStateGetComponentInfo == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatStateGetComponentInfo is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatState_t, int32_t, int32_t*, int32_t*, int64_t*, int64_t*) noexcept nogil>__cudensitymatStateGetComponentInfo)(
        handle, state, stateComponentLocalId, stateComponentGlobalId, stateComponentNumModes, stateComponentModeExtents, stateComponentModeOffsets)


cdef cudensitymatStatus_t _cudensitymatStateInitializeZero(const cudensitymatHandle_t handle, cudensitymatState_t state, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatStateInitializeZero
    _check_or_init_cudensitymat()
    if __cudensitymatStateInitializeZero == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatStateInitializeZero is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatState_t, cudaStream_t) noexcept nogil>__cudensitymatStateInitializeZero)(
        handle, state, stream)


cdef cudensitymatStatus_t _cudensitymatStateComputeScaling(const cudensitymatHandle_t handle, cudensitymatState_t state, const void* scalingCoefficients, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatStateComputeScaling
    _check_or_init_cudensitymat()
    if __cudensitymatStateComputeScaling == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatStateComputeScaling is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatState_t, const void*, cudaStream_t) noexcept nogil>__cudensitymatStateComputeScaling)(
        handle, state, scalingCoefficients, stream)


cdef cudensitymatStatus_t _cudensitymatStateComputeNorm(const cudensitymatHandle_t handle, const cudensitymatState_t state, void* norm, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatStateComputeNorm
    _check_or_init_cudensitymat()
    if __cudensitymatStateComputeNorm == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatStateComputeNorm is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, const cudensitymatState_t, void*, cudaStream_t) noexcept nogil>__cudensitymatStateComputeNorm)(
        handle, state, norm, stream)


cdef cudensitymatStatus_t _cudensitymatStateComputeTrace(const cudensitymatHandle_t handle, const cudensitymatState_t state, void* trace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatStateComputeTrace
    _check_or_init_cudensitymat()
    if __cudensitymatStateComputeTrace == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatStateComputeTrace is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, const cudensitymatState_t, void*, cudaStream_t) noexcept nogil>__cudensitymatStateComputeTrace)(
        handle, state, trace, stream)


cdef cudensitymatStatus_t _cudensitymatStateComputeAccumulation(const cudensitymatHandle_t handle, const cudensitymatState_t stateIn, cudensitymatState_t stateOut, const void* scalingCoefficients, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatStateComputeAccumulation
    _check_or_init_cudensitymat()
    if __cudensitymatStateComputeAccumulation == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatStateComputeAccumulation is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, const cudensitymatState_t, cudensitymatState_t, const void*, cudaStream_t) noexcept nogil>__cudensitymatStateComputeAccumulation)(
        handle, stateIn, stateOut, scalingCoefficients, stream)


cdef cudensitymatStatus_t _cudensitymatStateComputeInnerProduct(const cudensitymatHandle_t handle, const cudensitymatState_t stateLeft, const cudensitymatState_t stateRight, void* innerProduct, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatStateComputeInnerProduct
    _check_or_init_cudensitymat()
    if __cudensitymatStateComputeInnerProduct == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatStateComputeInnerProduct is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, const cudensitymatState_t, const cudensitymatState_t, void*, cudaStream_t) noexcept nogil>__cudensitymatStateComputeInnerProduct)(
        handle, stateLeft, stateRight, innerProduct, stream)


cdef cudensitymatStatus_t _cudensitymatCreateElementaryOperator(const cudensitymatHandle_t handle, int32_t numSpaceModes, const int64_t spaceModeExtents[], cudensitymatElementaryOperatorSparsity_t sparsity, int32_t numDiagonals, const int32_t diagonalOffsets[], cudaDataType_t dataType, void* tensorData, cudensitymatWrappedTensorCallback_t tensorCallback, cudensitymatWrappedTensorGradientCallback_t tensorGradientCallback, cudensitymatElementaryOperator_t* elemOperator) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatCreateElementaryOperator
    _check_or_init_cudensitymat()
    if __cudensitymatCreateElementaryOperator == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatCreateElementaryOperator is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, int32_t, const int64_t*, cudensitymatElementaryOperatorSparsity_t, int32_t, const int32_t*, cudaDataType_t, void*, cudensitymatWrappedTensorCallback_t, cudensitymatWrappedTensorGradientCallback_t, cudensitymatElementaryOperator_t*) noexcept nogil>__cudensitymatCreateElementaryOperator)(
        handle, numSpaceModes, spaceModeExtents, sparsity, numDiagonals, diagonalOffsets, dataType, tensorData, tensorCallback, tensorGradientCallback, elemOperator)


cdef cudensitymatStatus_t _cudensitymatCreateElementaryOperatorBatch(const cudensitymatHandle_t handle, int32_t numSpaceModes, const int64_t spaceModeExtents[], int64_t batchSize, cudensitymatElementaryOperatorSparsity_t sparsity, int32_t numDiagonals, const int32_t diagonalOffsets[], cudaDataType_t dataType, void* tensorData, cudensitymatWrappedTensorCallback_t tensorCallback, cudensitymatWrappedTensorGradientCallback_t tensorGradientCallback, cudensitymatElementaryOperator_t* elemOperator) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatCreateElementaryOperatorBatch
    _check_or_init_cudensitymat()
    if __cudensitymatCreateElementaryOperatorBatch == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatCreateElementaryOperatorBatch is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, int32_t, const int64_t*, int64_t, cudensitymatElementaryOperatorSparsity_t, int32_t, const int32_t*, cudaDataType_t, void*, cudensitymatWrappedTensorCallback_t, cudensitymatWrappedTensorGradientCallback_t, cudensitymatElementaryOperator_t*) noexcept nogil>__cudensitymatCreateElementaryOperatorBatch)(
        handle, numSpaceModes, spaceModeExtents, batchSize, sparsity, numDiagonals, diagonalOffsets, dataType, tensorData, tensorCallback, tensorGradientCallback, elemOperator)


cdef cudensitymatStatus_t _cudensitymatDestroyElementaryOperator(cudensitymatElementaryOperator_t elemOperator) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatDestroyElementaryOperator
    _check_or_init_cudensitymat()
    if __cudensitymatDestroyElementaryOperator == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatDestroyElementaryOperator is not found")
    return (<cudensitymatStatus_t (*)(cudensitymatElementaryOperator_t) noexcept nogil>__cudensitymatDestroyElementaryOperator)(
        elemOperator)


cdef cudensitymatStatus_t _cudensitymatCreateMatrixOperatorDenseLocal(const cudensitymatHandle_t handle, int32_t numSpaceModes, const int64_t spaceModeExtents[], cudaDataType_t dataType, void* matrixData, cudensitymatWrappedTensorCallback_t matrixCallback, cudensitymatWrappedTensorGradientCallback_t matrixGradientCallback, cudensitymatMatrixOperator_t* matrixOperator) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatCreateMatrixOperatorDenseLocal
    _check_or_init_cudensitymat()
    if __cudensitymatCreateMatrixOperatorDenseLocal == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatCreateMatrixOperatorDenseLocal is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, int32_t, const int64_t*, cudaDataType_t, void*, cudensitymatWrappedTensorCallback_t, cudensitymatWrappedTensorGradientCallback_t, cudensitymatMatrixOperator_t*) noexcept nogil>__cudensitymatCreateMatrixOperatorDenseLocal)(
        handle, numSpaceModes, spaceModeExtents, dataType, matrixData, matrixCallback, matrixGradientCallback, matrixOperator)


cdef cudensitymatStatus_t _cudensitymatCreateMatrixOperatorDenseLocalBatch(const cudensitymatHandle_t handle, int32_t numSpaceModes, const int64_t spaceModeExtents[], int64_t batchSize, cudaDataType_t dataType, void* matrixData, cudensitymatWrappedTensorCallback_t matrixCallback, cudensitymatWrappedTensorGradientCallback_t matrixGradientCallback, cudensitymatMatrixOperator_t* matrixOperator) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatCreateMatrixOperatorDenseLocalBatch
    _check_or_init_cudensitymat()
    if __cudensitymatCreateMatrixOperatorDenseLocalBatch == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatCreateMatrixOperatorDenseLocalBatch is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, int32_t, const int64_t*, int64_t, cudaDataType_t, void*, cudensitymatWrappedTensorCallback_t, cudensitymatWrappedTensorGradientCallback_t, cudensitymatMatrixOperator_t*) noexcept nogil>__cudensitymatCreateMatrixOperatorDenseLocalBatch)(
        handle, numSpaceModes, spaceModeExtents, batchSize, dataType, matrixData, matrixCallback, matrixGradientCallback, matrixOperator)


cdef cudensitymatStatus_t _cudensitymatDestroyMatrixOperator(cudensitymatMatrixOperator_t matrixOperator) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatDestroyMatrixOperator
    _check_or_init_cudensitymat()
    if __cudensitymatDestroyMatrixOperator == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatDestroyMatrixOperator is not found")
    return (<cudensitymatStatus_t (*)(cudensitymatMatrixOperator_t) noexcept nogil>__cudensitymatDestroyMatrixOperator)(
        matrixOperator)


cdef cudensitymatStatus_t _cudensitymatCreateMatrixProductOperator(const cudensitymatHandle_t handle, int32_t numSpaceModes, const int64_t spaceModeExtents[], cudensitymatBoundaryCondition_t boundaryCondition, const int64_t bondExtents[], cudaDataType_t dataType, void* tensorData[], cudensitymatWrappedTensorCallback_t tensorCallbacks[], cudensitymatWrappedTensorGradientCallback_t tensorGradientCallbacks[], cudensitymatMatrixProductOperator_t* matrixProductOperator) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatCreateMatrixProductOperator
    _check_or_init_cudensitymat()
    if __cudensitymatCreateMatrixProductOperator == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatCreateMatrixProductOperator is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, int32_t, const int64_t*, cudensitymatBoundaryCondition_t, const int64_t*, cudaDataType_t, void**, cudensitymatWrappedTensorCallback_t*, cudensitymatWrappedTensorGradientCallback_t*, cudensitymatMatrixProductOperator_t*) noexcept nogil>__cudensitymatCreateMatrixProductOperator)(
        handle, numSpaceModes, spaceModeExtents, boundaryCondition, bondExtents, dataType, tensorData, tensorCallbacks, tensorGradientCallbacks, matrixProductOperator)


cdef cudensitymatStatus_t _cudensitymatDestroyMatrixProductOperator(cudensitymatMatrixProductOperator_t matrixProductOperator) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatDestroyMatrixProductOperator
    _check_or_init_cudensitymat()
    if __cudensitymatDestroyMatrixProductOperator == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatDestroyMatrixProductOperator is not found")
    return (<cudensitymatStatus_t (*)(cudensitymatMatrixProductOperator_t) noexcept nogil>__cudensitymatDestroyMatrixProductOperator)(
        matrixProductOperator)


cdef cudensitymatStatus_t _cudensitymatCreateOperatorTerm(const cudensitymatHandle_t handle, int32_t numSpaceModes, const int64_t spaceModeExtents[], cudensitymatOperatorTerm_t* operatorTerm) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatCreateOperatorTerm
    _check_or_init_cudensitymat()
    if __cudensitymatCreateOperatorTerm == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatCreateOperatorTerm is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, int32_t, const int64_t*, cudensitymatOperatorTerm_t*) noexcept nogil>__cudensitymatCreateOperatorTerm)(
        handle, numSpaceModes, spaceModeExtents, operatorTerm)


cdef cudensitymatStatus_t _cudensitymatDestroyOperatorTerm(cudensitymatOperatorTerm_t operatorTerm) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatDestroyOperatorTerm
    _check_or_init_cudensitymat()
    if __cudensitymatDestroyOperatorTerm == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatDestroyOperatorTerm is not found")
    return (<cudensitymatStatus_t (*)(cudensitymatOperatorTerm_t) noexcept nogil>__cudensitymatDestroyOperatorTerm)(
        operatorTerm)


cdef cudensitymatStatus_t _cudensitymatOperatorTermAppendElementaryProduct(const cudensitymatHandle_t handle, cudensitymatOperatorTerm_t operatorTerm, int32_t numElemOperators, const cudensitymatElementaryOperator_t elemOperators[], const int32_t stateModesActedOn[], const int32_t modeActionDuality[], cuDoubleComplex coefficient, cudensitymatWrappedScalarCallback_t coefficientCallback, cudensitymatWrappedScalarGradientCallback_t coefficientGradientCallback) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatOperatorTermAppendElementaryProduct
    _check_or_init_cudensitymat()
    if __cudensitymatOperatorTermAppendElementaryProduct == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatOperatorTermAppendElementaryProduct is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatOperatorTerm_t, int32_t, const cudensitymatElementaryOperator_t*, const int32_t*, const int32_t*, cuDoubleComplex, cudensitymatWrappedScalarCallback_t, cudensitymatWrappedScalarGradientCallback_t) noexcept nogil>__cudensitymatOperatorTermAppendElementaryProduct)(
        handle, operatorTerm, numElemOperators, elemOperators, stateModesActedOn, modeActionDuality, coefficient, coefficientCallback, coefficientGradientCallback)


cdef cudensitymatStatus_t _cudensitymatOperatorTermAppendElementaryProductBatch(const cudensitymatHandle_t handle, cudensitymatOperatorTerm_t operatorTerm, int32_t numElemOperators, const cudensitymatElementaryOperator_t elemOperators[], const int32_t stateModesActedOn[], const int32_t modeActionDuality[], int64_t batchSize, const cuDoubleComplex staticCoefficients[], cuDoubleComplex totalCoefficients[], cudensitymatWrappedScalarCallback_t coefficientCallback, cudensitymatWrappedScalarGradientCallback_t coefficientGradientCallback) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatOperatorTermAppendElementaryProductBatch
    _check_or_init_cudensitymat()
    if __cudensitymatOperatorTermAppendElementaryProductBatch == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatOperatorTermAppendElementaryProductBatch is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatOperatorTerm_t, int32_t, const cudensitymatElementaryOperator_t*, const int32_t*, const int32_t*, int64_t, const cuDoubleComplex*, cuDoubleComplex*, cudensitymatWrappedScalarCallback_t, cudensitymatWrappedScalarGradientCallback_t) noexcept nogil>__cudensitymatOperatorTermAppendElementaryProductBatch)(
        handle, operatorTerm, numElemOperators, elemOperators, stateModesActedOn, modeActionDuality, batchSize, staticCoefficients, totalCoefficients, coefficientCallback, coefficientGradientCallback)


cdef cudensitymatStatus_t _cudensitymatOperatorTermAppendMatrixProduct(const cudensitymatHandle_t handle, cudensitymatOperatorTerm_t operatorTerm, int32_t numMatrixOperators, const cudensitymatMatrixOperator_t matrixOperators[], const int32_t matrixConjugation[], const int32_t actionDuality[], cuDoubleComplex coefficient, cudensitymatWrappedScalarCallback_t coefficientCallback, cudensitymatWrappedScalarGradientCallback_t coefficientGradientCallback) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatOperatorTermAppendMatrixProduct
    _check_or_init_cudensitymat()
    if __cudensitymatOperatorTermAppendMatrixProduct == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatOperatorTermAppendMatrixProduct is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatOperatorTerm_t, int32_t, const cudensitymatMatrixOperator_t*, const int32_t*, const int32_t*, cuDoubleComplex, cudensitymatWrappedScalarCallback_t, cudensitymatWrappedScalarGradientCallback_t) noexcept nogil>__cudensitymatOperatorTermAppendMatrixProduct)(
        handle, operatorTerm, numMatrixOperators, matrixOperators, matrixConjugation, actionDuality, coefficient, coefficientCallback, coefficientGradientCallback)


cdef cudensitymatStatus_t _cudensitymatOperatorTermAppendMatrixProductBatch(const cudensitymatHandle_t handle, cudensitymatOperatorTerm_t operatorTerm, int32_t numMatrixOperators, const cudensitymatMatrixOperator_t matrixOperators[], const int32_t matrixConjugation[], const int32_t actionDuality[], int64_t batchSize, const cuDoubleComplex staticCoefficients[], cuDoubleComplex totalCoefficients[], cudensitymatWrappedScalarCallback_t coefficientCallback, cudensitymatWrappedScalarGradientCallback_t coefficientGradientCallback) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatOperatorTermAppendMatrixProductBatch
    _check_or_init_cudensitymat()
    if __cudensitymatOperatorTermAppendMatrixProductBatch == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatOperatorTermAppendMatrixProductBatch is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatOperatorTerm_t, int32_t, const cudensitymatMatrixOperator_t*, const int32_t*, const int32_t*, int64_t, const cuDoubleComplex*, cuDoubleComplex*, cudensitymatWrappedScalarCallback_t, cudensitymatWrappedScalarGradientCallback_t) noexcept nogil>__cudensitymatOperatorTermAppendMatrixProductBatch)(
        handle, operatorTerm, numMatrixOperators, matrixOperators, matrixConjugation, actionDuality, batchSize, staticCoefficients, totalCoefficients, coefficientCallback, coefficientGradientCallback)


cdef cudensitymatStatus_t _cudensitymatOperatorTermAppendMPOProduct(const cudensitymatHandle_t handle, cudensitymatOperatorTerm_t operatorTerm, int32_t numMPOOperators, const cudensitymatMatrixProductOperator_t mpoOperators[], const int32_t mpoConjugation[], const int32_t stateModesActedOn[], const int32_t modeActionDuality[], cuDoubleComplex coefficient, cudensitymatWrappedScalarCallback_t coefficientCallback, cudensitymatWrappedScalarGradientCallback_t coefficientGradientCallback) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatOperatorTermAppendMPOProduct
    _check_or_init_cudensitymat()
    if __cudensitymatOperatorTermAppendMPOProduct == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatOperatorTermAppendMPOProduct is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatOperatorTerm_t, int32_t, const cudensitymatMatrixProductOperator_t*, const int32_t*, const int32_t*, const int32_t*, cuDoubleComplex, cudensitymatWrappedScalarCallback_t, cudensitymatWrappedScalarGradientCallback_t) noexcept nogil>__cudensitymatOperatorTermAppendMPOProduct)(
        handle, operatorTerm, numMPOOperators, mpoOperators, mpoConjugation, stateModesActedOn, modeActionDuality, coefficient, coefficientCallback, coefficientGradientCallback)


cdef cudensitymatStatus_t _cudensitymatCreateOperator(const cudensitymatHandle_t handle, int32_t numSpaceModes, const int64_t spaceModeExtents[], cudensitymatOperator_t* superoperator) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatCreateOperator
    _check_or_init_cudensitymat()
    if __cudensitymatCreateOperator == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatCreateOperator is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, int32_t, const int64_t*, cudensitymatOperator_t*) noexcept nogil>__cudensitymatCreateOperator)(
        handle, numSpaceModes, spaceModeExtents, superoperator)


cdef cudensitymatStatus_t _cudensitymatDestroyOperator(cudensitymatOperator_t superoperator) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatDestroyOperator
    _check_or_init_cudensitymat()
    if __cudensitymatDestroyOperator == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatDestroyOperator is not found")
    return (<cudensitymatStatus_t (*)(cudensitymatOperator_t) noexcept nogil>__cudensitymatDestroyOperator)(
        superoperator)


cdef cudensitymatStatus_t _cudensitymatOperatorAppendTerm(const cudensitymatHandle_t handle, cudensitymatOperator_t superoperator, cudensitymatOperatorTerm_t operatorTerm, int32_t duality, cuDoubleComplex coefficient, cudensitymatWrappedScalarCallback_t coefficientCallback, cudensitymatWrappedScalarGradientCallback_t coefficientGradientCallback) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatOperatorAppendTerm
    _check_or_init_cudensitymat()
    if __cudensitymatOperatorAppendTerm == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatOperatorAppendTerm is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatOperator_t, cudensitymatOperatorTerm_t, int32_t, cuDoubleComplex, cudensitymatWrappedScalarCallback_t, cudensitymatWrappedScalarGradientCallback_t) noexcept nogil>__cudensitymatOperatorAppendTerm)(
        handle, superoperator, operatorTerm, duality, coefficient, coefficientCallback, coefficientGradientCallback)


cdef cudensitymatStatus_t _cudensitymatOperatorAppendTermBatch(const cudensitymatHandle_t handle, cudensitymatOperator_t superoperator, cudensitymatOperatorTerm_t operatorTerm, int32_t duality, int64_t batchSize, const cuDoubleComplex staticCoefficients[], cuDoubleComplex totalCoefficients[], cudensitymatWrappedScalarCallback_t coefficientCallback, cudensitymatWrappedScalarGradientCallback_t coefficientGradientCallback) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatOperatorAppendTermBatch
    _check_or_init_cudensitymat()
    if __cudensitymatOperatorAppendTermBatch == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatOperatorAppendTermBatch is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatOperator_t, cudensitymatOperatorTerm_t, int32_t, int64_t, const cuDoubleComplex*, cuDoubleComplex*, cudensitymatWrappedScalarCallback_t, cudensitymatWrappedScalarGradientCallback_t) noexcept nogil>__cudensitymatOperatorAppendTermBatch)(
        handle, superoperator, operatorTerm, duality, batchSize, staticCoefficients, totalCoefficients, coefficientCallback, coefficientGradientCallback)


cdef cudensitymatStatus_t _cudensitymatAttachBatchedCoefficients(const cudensitymatHandle_t handle, cudensitymatOperator_t superoperator, int32_t numOperatorTermBatchedCoeffs, void* operatorTermBatchedCoeffsTmp[], void* operatorTermBatchedCoeffs[], int32_t numOperatorProductBatchedCoeffs, void* operatorProductBatchedCoeffsTmp[], void* operatorProductBatchedCoeffs[]) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatAttachBatchedCoefficients
    _check_or_init_cudensitymat()
    if __cudensitymatAttachBatchedCoefficients == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatAttachBatchedCoefficients is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatOperator_t, int32_t, void**, void**, int32_t, void**, void**) noexcept nogil>__cudensitymatAttachBatchedCoefficients)(
        handle, superoperator, numOperatorTermBatchedCoeffs, operatorTermBatchedCoeffsTmp, operatorTermBatchedCoeffs, numOperatorProductBatchedCoeffs, operatorProductBatchedCoeffsTmp, operatorProductBatchedCoeffs)


cdef cudensitymatStatus_t _cudensitymatCreateStateFittingScopeSplitALSConfig(const cudensitymatHandle_t handle, cudensitymatStateFittingScopeSplitALSConfig_t* config) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatCreateStateFittingScopeSplitALSConfig
    _check_or_init_cudensitymat()
    if __cudensitymatCreateStateFittingScopeSplitALSConfig == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatCreateStateFittingScopeSplitALSConfig is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatStateFittingScopeSplitALSConfig_t*) noexcept nogil>__cudensitymatCreateStateFittingScopeSplitALSConfig)(
        handle, config)


cdef cudensitymatStatus_t _cudensitymatDestroyStateFittingScopeSplitALSConfig(cudensitymatStateFittingScopeSplitALSConfig_t config) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatDestroyStateFittingScopeSplitALSConfig
    _check_or_init_cudensitymat()
    if __cudensitymatDestroyStateFittingScopeSplitALSConfig == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatDestroyStateFittingScopeSplitALSConfig is not found")
    return (<cudensitymatStatus_t (*)(cudensitymatStateFittingScopeSplitALSConfig_t) noexcept nogil>__cudensitymatDestroyStateFittingScopeSplitALSConfig)(
        config)


cdef cudensitymatStatus_t _cudensitymatStateFittingScopeSplitALSConfigSetAttribute(const cudensitymatHandle_t handle, cudensitymatStateFittingScopeSplitALSConfig_t config, cudensitymatStateFittingScopeSplitALSConfigAttribute_t attribute, const void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatStateFittingScopeSplitALSConfigSetAttribute
    _check_or_init_cudensitymat()
    if __cudensitymatStateFittingScopeSplitALSConfigSetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatStateFittingScopeSplitALSConfigSetAttribute is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatStateFittingScopeSplitALSConfig_t, cudensitymatStateFittingScopeSplitALSConfigAttribute_t, const void*, size_t) noexcept nogil>__cudensitymatStateFittingScopeSplitALSConfigSetAttribute)(
        handle, config, attribute, attributeValue, attributeSize)


cdef cudensitymatStatus_t _cudensitymatStateFittingScopeSplitALSConfigGetAttribute(const cudensitymatHandle_t handle, const cudensitymatStateFittingScopeSplitALSConfig_t config, cudensitymatStateFittingScopeSplitALSConfigAttribute_t attribute, void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatStateFittingScopeSplitALSConfigGetAttribute
    _check_or_init_cudensitymat()
    if __cudensitymatStateFittingScopeSplitALSConfigGetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatStateFittingScopeSplitALSConfigGetAttribute is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, const cudensitymatStateFittingScopeSplitALSConfig_t, cudensitymatStateFittingScopeSplitALSConfigAttribute_t, void*, size_t) noexcept nogil>__cudensitymatStateFittingScopeSplitALSConfigGetAttribute)(
        handle, config, attribute, attributeValue, attributeSize)


cdef cudensitymatStatus_t _cudensitymatCreateStateFittingApproachLinSolveConfig(const cudensitymatHandle_t handle, cudensitymatStateFittingApproachLinSolveConfig_t* config) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatCreateStateFittingApproachLinSolveConfig
    _check_or_init_cudensitymat()
    if __cudensitymatCreateStateFittingApproachLinSolveConfig == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatCreateStateFittingApproachLinSolveConfig is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatStateFittingApproachLinSolveConfig_t*) noexcept nogil>__cudensitymatCreateStateFittingApproachLinSolveConfig)(
        handle, config)


cdef cudensitymatStatus_t _cudensitymatDestroyStateFittingApproachLinSolveConfig(cudensitymatStateFittingApproachLinSolveConfig_t config) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatDestroyStateFittingApproachLinSolveConfig
    _check_or_init_cudensitymat()
    if __cudensitymatDestroyStateFittingApproachLinSolveConfig == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatDestroyStateFittingApproachLinSolveConfig is not found")
    return (<cudensitymatStatus_t (*)(cudensitymatStateFittingApproachLinSolveConfig_t) noexcept nogil>__cudensitymatDestroyStateFittingApproachLinSolveConfig)(
        config)


cdef cudensitymatStatus_t _cudensitymatStateFittingApproachLinSolveConfigSetAttribute(const cudensitymatHandle_t handle, cudensitymatStateFittingApproachLinSolveConfig_t config, cudensitymatStateFittingApproachLinSolveConfigAttribute_t attribute, const void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatStateFittingApproachLinSolveConfigSetAttribute
    _check_or_init_cudensitymat()
    if __cudensitymatStateFittingApproachLinSolveConfigSetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatStateFittingApproachLinSolveConfigSetAttribute is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatStateFittingApproachLinSolveConfig_t, cudensitymatStateFittingApproachLinSolveConfigAttribute_t, const void*, size_t) noexcept nogil>__cudensitymatStateFittingApproachLinSolveConfigSetAttribute)(
        handle, config, attribute, attributeValue, attributeSize)


cdef cudensitymatStatus_t _cudensitymatStateFittingApproachLinSolveConfigGetAttribute(const cudensitymatHandle_t handle, const cudensitymatStateFittingApproachLinSolveConfig_t config, cudensitymatStateFittingApproachLinSolveConfigAttribute_t attribute, void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatStateFittingApproachLinSolveConfigGetAttribute
    _check_or_init_cudensitymat()
    if __cudensitymatStateFittingApproachLinSolveConfigGetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatStateFittingApproachLinSolveConfigGetAttribute is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, const cudensitymatStateFittingApproachLinSolveConfig_t, cudensitymatStateFittingApproachLinSolveConfigAttribute_t, void*, size_t) noexcept nogil>__cudensitymatStateFittingApproachLinSolveConfigGetAttribute)(
        handle, config, attribute, attributeValue, attributeSize)


cdef cudensitymatStatus_t _cudensitymatOperatorPrepareAction(const cudensitymatHandle_t handle, cudensitymatOperator_t superoperator, const cudensitymatState_t stateIn, const cudensitymatState_t stateOut, cudensitymatComputeType_t computeType, size_t workspaceSizeLimit, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatOperatorPrepareAction
    _check_or_init_cudensitymat()
    if __cudensitymatOperatorPrepareAction == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatOperatorPrepareAction is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatOperator_t, const cudensitymatState_t, const cudensitymatState_t, cudensitymatComputeType_t, size_t, cudensitymatWorkspaceDescriptor_t, cudaStream_t) noexcept nogil>__cudensitymatOperatorPrepareAction)(
        handle, superoperator, stateIn, stateOut, computeType, workspaceSizeLimit, workspace, stream)


cdef cudensitymatStatus_t _cudensitymatOperatorComputeAction(const cudensitymatHandle_t handle, cudensitymatOperator_t superoperator, double time, int64_t batchSize, int32_t numParams, const double* params, const cudensitymatState_t stateIn, cudensitymatState_t stateOut, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatOperatorComputeAction
    _check_or_init_cudensitymat()
    if __cudensitymatOperatorComputeAction == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatOperatorComputeAction is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatOperator_t, double, int64_t, int32_t, const double*, const cudensitymatState_t, cudensitymatState_t, cudensitymatWorkspaceDescriptor_t, cudaStream_t) noexcept nogil>__cudensitymatOperatorComputeAction)(
        handle, superoperator, time, batchSize, numParams, params, stateIn, stateOut, workspace, stream)


cdef cudensitymatStatus_t _cudensitymatOperatorPrepareActionBackwardDiff(const cudensitymatHandle_t handle, cudensitymatOperator_t superoperator, const cudensitymatState_t stateIn, const cudensitymatState_t stateOutAdj, cudensitymatComputeType_t computeType, size_t workspaceSizeLimit, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatOperatorPrepareActionBackwardDiff
    _check_or_init_cudensitymat()
    if __cudensitymatOperatorPrepareActionBackwardDiff == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatOperatorPrepareActionBackwardDiff is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatOperator_t, const cudensitymatState_t, const cudensitymatState_t, cudensitymatComputeType_t, size_t, cudensitymatWorkspaceDescriptor_t, cudaStream_t) noexcept nogil>__cudensitymatOperatorPrepareActionBackwardDiff)(
        handle, superoperator, stateIn, stateOutAdj, computeType, workspaceSizeLimit, workspace, stream)


cdef cudensitymatStatus_t _cudensitymatOperatorComputeActionBackwardDiff(const cudensitymatHandle_t handle, cudensitymatOperator_t superoperator, double time, int64_t batchSize, int32_t numParams, const double* params, const cudensitymatState_t stateIn, const cudensitymatState_t stateOutAdj, cudensitymatState_t stateInAdj, double* paramsGrad, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatOperatorComputeActionBackwardDiff
    _check_or_init_cudensitymat()
    if __cudensitymatOperatorComputeActionBackwardDiff == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatOperatorComputeActionBackwardDiff is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatOperator_t, double, int64_t, int32_t, const double*, const cudensitymatState_t, const cudensitymatState_t, cudensitymatState_t, double*, cudensitymatWorkspaceDescriptor_t, cudaStream_t) noexcept nogil>__cudensitymatOperatorComputeActionBackwardDiff)(
        handle, superoperator, time, batchSize, numParams, params, stateIn, stateOutAdj, stateInAdj, paramsGrad, workspace, stream)


cdef cudensitymatStatus_t _cudensitymatCreateOperatorAction(const cudensitymatHandle_t handle, int32_t numOperators, cudensitymatOperator_t operators[], cudensitymatStateFittingScopeKind_t scopeKind, cudensitymatStateFittingApproachKind_t approachKind, cudensitymatOperatorAction_t* operatorAction) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatCreateOperatorAction
    _check_or_init_cudensitymat()
    if __cudensitymatCreateOperatorAction == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatCreateOperatorAction is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, int32_t, cudensitymatOperator_t*, cudensitymatStateFittingScopeKind_t, cudensitymatStateFittingApproachKind_t, cudensitymatOperatorAction_t*) noexcept nogil>__cudensitymatCreateOperatorAction)(
        handle, numOperators, operators, scopeKind, approachKind, operatorAction)


cdef cudensitymatStatus_t _cudensitymatDestroyOperatorAction(cudensitymatOperatorAction_t operatorAction) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatDestroyOperatorAction
    _check_or_init_cudensitymat()
    if __cudensitymatDestroyOperatorAction == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatDestroyOperatorAction is not found")
    return (<cudensitymatStatus_t (*)(cudensitymatOperatorAction_t) noexcept nogil>__cudensitymatDestroyOperatorAction)(
        operatorAction)


cdef cudensitymatStatus_t _cudensitymatOperatorActionConfigure(const cudensitymatHandle_t handle, cudensitymatOperatorAction_t operatorAction, cudensitymatStateFittingAttribute_t attribute, const void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatOperatorActionConfigure
    _check_or_init_cudensitymat()
    if __cudensitymatOperatorActionConfigure == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatOperatorActionConfigure is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatOperatorAction_t, cudensitymatStateFittingAttribute_t, const void*, size_t) noexcept nogil>__cudensitymatOperatorActionConfigure)(
        handle, operatorAction, attribute, attributeValue, attributeSize)


cdef cudensitymatStatus_t _cudensitymatOperatorActionPrepare(const cudensitymatHandle_t handle, cudensitymatOperatorAction_t operatorAction, const cudensitymatState_t stateIn[], const cudensitymatState_t stateOut, cudensitymatComputeType_t computeType, size_t workspaceSizeLimit, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatOperatorActionPrepare
    _check_or_init_cudensitymat()
    if __cudensitymatOperatorActionPrepare == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatOperatorActionPrepare is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatOperatorAction_t, const cudensitymatState_t*, const cudensitymatState_t, cudensitymatComputeType_t, size_t, cudensitymatWorkspaceDescriptor_t, cudaStream_t) noexcept nogil>__cudensitymatOperatorActionPrepare)(
        handle, operatorAction, stateIn, stateOut, computeType, workspaceSizeLimit, workspace, stream)


cdef cudensitymatStatus_t _cudensitymatOperatorActionCompute(const cudensitymatHandle_t handle, cudensitymatOperatorAction_t operatorAction, double time, int64_t batchSize, int32_t numParams, const double* params, const cudensitymatState_t stateIn[], cudensitymatState_t stateOut, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatOperatorActionCompute
    _check_or_init_cudensitymat()
    if __cudensitymatOperatorActionCompute == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatOperatorActionCompute is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatOperatorAction_t, double, int64_t, int32_t, const double*, const cudensitymatState_t*, cudensitymatState_t, cudensitymatWorkspaceDescriptor_t, cudaStream_t) noexcept nogil>__cudensitymatOperatorActionCompute)(
        handle, operatorAction, time, batchSize, numParams, params, stateIn, stateOut, workspace, stream)


cdef cudensitymatStatus_t _cudensitymatCreateExpectation(const cudensitymatHandle_t handle, cudensitymatOperator_t superoperator, cudensitymatExpectation_t* expectation) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatCreateExpectation
    _check_or_init_cudensitymat()
    if __cudensitymatCreateExpectation == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatCreateExpectation is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatOperator_t, cudensitymatExpectation_t*) noexcept nogil>__cudensitymatCreateExpectation)(
        handle, superoperator, expectation)


cdef cudensitymatStatus_t _cudensitymatDestroyExpectation(cudensitymatExpectation_t expectation) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatDestroyExpectation
    _check_or_init_cudensitymat()
    if __cudensitymatDestroyExpectation == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatDestroyExpectation is not found")
    return (<cudensitymatStatus_t (*)(cudensitymatExpectation_t) noexcept nogil>__cudensitymatDestroyExpectation)(
        expectation)


cdef cudensitymatStatus_t _cudensitymatExpectationPrepare(const cudensitymatHandle_t handle, cudensitymatExpectation_t expectation, const cudensitymatState_t state, cudensitymatComputeType_t computeType, size_t workspaceSizeLimit, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatExpectationPrepare
    _check_or_init_cudensitymat()
    if __cudensitymatExpectationPrepare == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatExpectationPrepare is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatExpectation_t, const cudensitymatState_t, cudensitymatComputeType_t, size_t, cudensitymatWorkspaceDescriptor_t, cudaStream_t) noexcept nogil>__cudensitymatExpectationPrepare)(
        handle, expectation, state, computeType, workspaceSizeLimit, workspace, stream)


cdef cudensitymatStatus_t _cudensitymatExpectationCompute(const cudensitymatHandle_t handle, cudensitymatExpectation_t expectation, double time, int64_t batchSize, int32_t numParams, const double* params, const cudensitymatState_t state, void* expectationValue, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatExpectationCompute
    _check_or_init_cudensitymat()
    if __cudensitymatExpectationCompute == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatExpectationCompute is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatExpectation_t, double, int64_t, int32_t, const double*, const cudensitymatState_t, void*, cudensitymatWorkspaceDescriptor_t, cudaStream_t) noexcept nogil>__cudensitymatExpectationCompute)(
        handle, expectation, time, batchSize, numParams, params, state, expectationValue, workspace, stream)


cdef cudensitymatStatus_t _cudensitymatCreateOperatorSpectrum(const cudensitymatHandle_t handle, const cudensitymatOperator_t superoperator, int32_t isHermitian, cudensitymatOperatorSpectrumKind_t spectrumKind, cudensitymatOperatorSpectrum_t* spectrum) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatCreateOperatorSpectrum
    _check_or_init_cudensitymat()
    if __cudensitymatCreateOperatorSpectrum == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatCreateOperatorSpectrum is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, const cudensitymatOperator_t, int32_t, cudensitymatOperatorSpectrumKind_t, cudensitymatOperatorSpectrum_t*) noexcept nogil>__cudensitymatCreateOperatorSpectrum)(
        handle, superoperator, isHermitian, spectrumKind, spectrum)


cdef cudensitymatStatus_t _cudensitymatDestroyOperatorSpectrum(cudensitymatOperatorSpectrum_t spectrum) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatDestroyOperatorSpectrum
    _check_or_init_cudensitymat()
    if __cudensitymatDestroyOperatorSpectrum == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatDestroyOperatorSpectrum is not found")
    return (<cudensitymatStatus_t (*)(cudensitymatOperatorSpectrum_t) noexcept nogil>__cudensitymatDestroyOperatorSpectrum)(
        spectrum)


cdef cudensitymatStatus_t _cudensitymatOperatorSpectrumConfigure(const cudensitymatHandle_t handle, cudensitymatOperatorSpectrum_t spectrum, cudensitymatOperatorSpectrumConfig_t attribute, const void* attributeValue, size_t attributeValueSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatOperatorSpectrumConfigure
    _check_or_init_cudensitymat()
    if __cudensitymatOperatorSpectrumConfigure == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatOperatorSpectrumConfigure is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatOperatorSpectrum_t, cudensitymatOperatorSpectrumConfig_t, const void*, size_t) noexcept nogil>__cudensitymatOperatorSpectrumConfigure)(
        handle, spectrum, attribute, attributeValue, attributeValueSize)


cdef cudensitymatStatus_t _cudensitymatOperatorSpectrumPrepare(const cudensitymatHandle_t handle, cudensitymatOperatorSpectrum_t spectrum, int32_t maxEigenStates, const cudensitymatState_t state, cudensitymatComputeType_t computeType, size_t workspaceSizeLimit, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatOperatorSpectrumPrepare
    _check_or_init_cudensitymat()
    if __cudensitymatOperatorSpectrumPrepare == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatOperatorSpectrumPrepare is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatOperatorSpectrum_t, int32_t, const cudensitymatState_t, cudensitymatComputeType_t, size_t, cudensitymatWorkspaceDescriptor_t, cudaStream_t) noexcept nogil>__cudensitymatOperatorSpectrumPrepare)(
        handle, spectrum, maxEigenStates, state, computeType, workspaceSizeLimit, workspace, stream)


cdef cudensitymatStatus_t _cudensitymatOperatorSpectrumCompute(const cudensitymatHandle_t handle, cudensitymatOperatorSpectrum_t spectrum, double time, int64_t batchSize, int32_t numParams, const double* params, int32_t numEigenStates, cudensitymatState_t eigenstates[], void* eigenvalues, double* tolerances, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatOperatorSpectrumCompute
    _check_or_init_cudensitymat()
    if __cudensitymatOperatorSpectrumCompute == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatOperatorSpectrumCompute is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatOperatorSpectrum_t, double, int64_t, int32_t, const double*, int32_t, cudensitymatState_t*, void*, double*, cudensitymatWorkspaceDescriptor_t, cudaStream_t) noexcept nogil>__cudensitymatOperatorSpectrumCompute)(
        handle, spectrum, time, batchSize, numParams, params, numEigenStates, eigenstates, eigenvalues, tolerances, workspace, stream)


cdef cudensitymatStatus_t _cudensitymatCreateTimePropagationScopeSplitTDVPConfig(const cudensitymatHandle_t handle, cudensitymatTimePropagationScopeSplitTDVPConfig_t* config) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatCreateTimePropagationScopeSplitTDVPConfig
    _check_or_init_cudensitymat()
    if __cudensitymatCreateTimePropagationScopeSplitTDVPConfig == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatCreateTimePropagationScopeSplitTDVPConfig is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatTimePropagationScopeSplitTDVPConfig_t*) noexcept nogil>__cudensitymatCreateTimePropagationScopeSplitTDVPConfig)(
        handle, config)


cdef cudensitymatStatus_t _cudensitymatDestroyTimePropagationScopeSplitTDVPConfig(cudensitymatTimePropagationScopeSplitTDVPConfig_t config) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatDestroyTimePropagationScopeSplitTDVPConfig
    _check_or_init_cudensitymat()
    if __cudensitymatDestroyTimePropagationScopeSplitTDVPConfig == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatDestroyTimePropagationScopeSplitTDVPConfig is not found")
    return (<cudensitymatStatus_t (*)(cudensitymatTimePropagationScopeSplitTDVPConfig_t) noexcept nogil>__cudensitymatDestroyTimePropagationScopeSplitTDVPConfig)(
        config)


cdef cudensitymatStatus_t _cudensitymatTimePropagationScopeSplitTDVPConfigSetAttribute(const cudensitymatHandle_t handle, cudensitymatTimePropagationScopeSplitTDVPConfig_t config, cudensitymatTimePropagationScopeSplitTDVPConfigAttribute_t attribute, const void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatTimePropagationScopeSplitTDVPConfigSetAttribute
    _check_or_init_cudensitymat()
    if __cudensitymatTimePropagationScopeSplitTDVPConfigSetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatTimePropagationScopeSplitTDVPConfigSetAttribute is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatTimePropagationScopeSplitTDVPConfig_t, cudensitymatTimePropagationScopeSplitTDVPConfigAttribute_t, const void*, size_t) noexcept nogil>__cudensitymatTimePropagationScopeSplitTDVPConfigSetAttribute)(
        handle, config, attribute, attributeValue, attributeSize)


cdef cudensitymatStatus_t _cudensitymatTimePropagationScopeSplitTDVPConfigGetAttribute(const cudensitymatHandle_t handle, const cudensitymatTimePropagationScopeSplitTDVPConfig_t config, cudensitymatTimePropagationScopeSplitTDVPConfigAttribute_t attribute, void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatTimePropagationScopeSplitTDVPConfigGetAttribute
    _check_or_init_cudensitymat()
    if __cudensitymatTimePropagationScopeSplitTDVPConfigGetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatTimePropagationScopeSplitTDVPConfigGetAttribute is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, const cudensitymatTimePropagationScopeSplitTDVPConfig_t, cudensitymatTimePropagationScopeSplitTDVPConfigAttribute_t, void*, size_t) noexcept nogil>__cudensitymatTimePropagationScopeSplitTDVPConfigGetAttribute)(
        handle, config, attribute, attributeValue, attributeSize)


cdef cudensitymatStatus_t _cudensitymatCreateTimePropagationApproachKrylovConfig(const cudensitymatHandle_t handle, cudensitymatTimePropagationApproachKrylovConfig_t* config) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatCreateTimePropagationApproachKrylovConfig
    _check_or_init_cudensitymat()
    if __cudensitymatCreateTimePropagationApproachKrylovConfig == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatCreateTimePropagationApproachKrylovConfig is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatTimePropagationApproachKrylovConfig_t*) noexcept nogil>__cudensitymatCreateTimePropagationApproachKrylovConfig)(
        handle, config)


cdef cudensitymatStatus_t _cudensitymatDestroyTimePropagationApproachKrylovConfig(cudensitymatTimePropagationApproachKrylovConfig_t config) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatDestroyTimePropagationApproachKrylovConfig
    _check_or_init_cudensitymat()
    if __cudensitymatDestroyTimePropagationApproachKrylovConfig == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatDestroyTimePropagationApproachKrylovConfig is not found")
    return (<cudensitymatStatus_t (*)(cudensitymatTimePropagationApproachKrylovConfig_t) noexcept nogil>__cudensitymatDestroyTimePropagationApproachKrylovConfig)(
        config)


cdef cudensitymatStatus_t _cudensitymatTimePropagationApproachKrylovConfigSetAttribute(const cudensitymatHandle_t handle, cudensitymatTimePropagationApproachKrylovConfig_t config, cudensitymatTimePropagationApproachKrylovConfigAttribute_t attribute, const void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatTimePropagationApproachKrylovConfigSetAttribute
    _check_or_init_cudensitymat()
    if __cudensitymatTimePropagationApproachKrylovConfigSetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatTimePropagationApproachKrylovConfigSetAttribute is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatTimePropagationApproachKrylovConfig_t, cudensitymatTimePropagationApproachKrylovConfigAttribute_t, const void*, size_t) noexcept nogil>__cudensitymatTimePropagationApproachKrylovConfigSetAttribute)(
        handle, config, attribute, attributeValue, attributeSize)


cdef cudensitymatStatus_t _cudensitymatTimePropagationApproachKrylovConfigGetAttribute(const cudensitymatHandle_t handle, const cudensitymatTimePropagationApproachKrylovConfig_t config, cudensitymatTimePropagationApproachKrylovConfigAttribute_t attribute, void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatTimePropagationApproachKrylovConfigGetAttribute
    _check_or_init_cudensitymat()
    if __cudensitymatTimePropagationApproachKrylovConfigGetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatTimePropagationApproachKrylovConfigGetAttribute is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, const cudensitymatTimePropagationApproachKrylovConfig_t, cudensitymatTimePropagationApproachKrylovConfigAttribute_t, void*, size_t) noexcept nogil>__cudensitymatTimePropagationApproachKrylovConfigGetAttribute)(
        handle, config, attribute, attributeValue, attributeSize)


cdef cudensitymatStatus_t _cudensitymatCreateTimePropagation(const cudensitymatHandle_t handle, cudensitymatOperator_t superoperator, int32_t isHermitian, cudensitymatTimePropagationScopeKind_t scopeKind, cudensitymatTimePropagationApproachKind_t approachKind, cudensitymatTimePropagation_t* timePropagation) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatCreateTimePropagation
    _check_or_init_cudensitymat()
    if __cudensitymatCreateTimePropagation == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatCreateTimePropagation is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatOperator_t, int32_t, cudensitymatTimePropagationScopeKind_t, cudensitymatTimePropagationApproachKind_t, cudensitymatTimePropagation_t*) noexcept nogil>__cudensitymatCreateTimePropagation)(
        handle, superoperator, isHermitian, scopeKind, approachKind, timePropagation)


cdef cudensitymatStatus_t _cudensitymatDestroyTimePropagation(cudensitymatTimePropagation_t timePropagation) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatDestroyTimePropagation
    _check_or_init_cudensitymat()
    if __cudensitymatDestroyTimePropagation == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatDestroyTimePropagation is not found")
    return (<cudensitymatStatus_t (*)(cudensitymatTimePropagation_t) noexcept nogil>__cudensitymatDestroyTimePropagation)(
        timePropagation)


cdef cudensitymatStatus_t _cudensitymatTimePropagationConfigure(const cudensitymatHandle_t handle, cudensitymatTimePropagation_t timePropagation, cudensitymatTimePropagationAttribute_t attribute, const void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatTimePropagationConfigure
    _check_or_init_cudensitymat()
    if __cudensitymatTimePropagationConfigure == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatTimePropagationConfigure is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatTimePropagation_t, cudensitymatTimePropagationAttribute_t, const void*, size_t) noexcept nogil>__cudensitymatTimePropagationConfigure)(
        handle, timePropagation, attribute, attributeValue, attributeSize)


cdef cudensitymatStatus_t _cudensitymatTimePropagationPrepare(const cudensitymatHandle_t handle, cudensitymatTimePropagation_t timePropagation, const cudensitymatState_t stateIn, const cudensitymatState_t stateOut, cudensitymatComputeType_t computeType, size_t workspaceSizeLimit, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatTimePropagationPrepare
    _check_or_init_cudensitymat()
    if __cudensitymatTimePropagationPrepare == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatTimePropagationPrepare is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatTimePropagation_t, const cudensitymatState_t, const cudensitymatState_t, cudensitymatComputeType_t, size_t, cudensitymatWorkspaceDescriptor_t, cudaStream_t) noexcept nogil>__cudensitymatTimePropagationPrepare)(
        handle, timePropagation, stateIn, stateOut, computeType, workspaceSizeLimit, workspace, stream)


cdef cudensitymatStatus_t _cudensitymatTimePropagationCompute(const cudensitymatHandle_t handle, cudensitymatTimePropagation_t timePropagation, double timeStepReal, double timeStepImag, double time, int64_t batchSize, int32_t numParams, const double* params, const cudensitymatState_t stateIn, cudensitymatState_t stateOut, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatTimePropagationCompute
    _check_or_init_cudensitymat()
    if __cudensitymatTimePropagationCompute == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatTimePropagationCompute is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatTimePropagation_t, double, double, double, int64_t, int32_t, const double*, const cudensitymatState_t, cudensitymatState_t, cudensitymatWorkspaceDescriptor_t, cudaStream_t) noexcept nogil>__cudensitymatTimePropagationCompute)(
        handle, timePropagation, timeStepReal, timeStepImag, time, batchSize, numParams, params, stateIn, stateOut, workspace, stream)


cdef cudensitymatStatus_t _cudensitymatCreateSVDConfig(const cudensitymatHandle_t handle, cudensitymatSVDConfig_t* config) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatCreateSVDConfig
    _check_or_init_cudensitymat()
    if __cudensitymatCreateSVDConfig == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatCreateSVDConfig is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatSVDConfig_t*) noexcept nogil>__cudensitymatCreateSVDConfig)(
        handle, config)


cdef cudensitymatStatus_t _cudensitymatDestroySVDConfig(cudensitymatSVDConfig_t config) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatDestroySVDConfig
    _check_or_init_cudensitymat()
    if __cudensitymatDestroySVDConfig == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatDestroySVDConfig is not found")
    return (<cudensitymatStatus_t (*)(cudensitymatSVDConfig_t) noexcept nogil>__cudensitymatDestroySVDConfig)(
        config)


cdef cudensitymatStatus_t _cudensitymatSVDConfigSetAttribute(const cudensitymatHandle_t handle, cudensitymatSVDConfig_t config, cudensitymatSVDConfigAttribute_t attribute, const void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatSVDConfigSetAttribute
    _check_or_init_cudensitymat()
    if __cudensitymatSVDConfigSetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatSVDConfigSetAttribute is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatSVDConfig_t, cudensitymatSVDConfigAttribute_t, const void*, size_t) noexcept nogil>__cudensitymatSVDConfigSetAttribute)(
        handle, config, attribute, attributeValue, attributeSize)


cdef cudensitymatStatus_t _cudensitymatSVDConfigGetAttribute(const cudensitymatHandle_t handle, const cudensitymatSVDConfig_t config, cudensitymatSVDConfigAttribute_t attribute, void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatSVDConfigGetAttribute
    _check_or_init_cudensitymat()
    if __cudensitymatSVDConfigGetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatSVDConfigGetAttribute is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, const cudensitymatSVDConfig_t, cudensitymatSVDConfigAttribute_t, void*, size_t) noexcept nogil>__cudensitymatSVDConfigGetAttribute)(
        handle, config, attribute, attributeValue, attributeSize)


cdef cudensitymatStatus_t _cudensitymatCreateEigenDecompositionScopeSplitDMRGConfig(const cudensitymatHandle_t handle, cudensitymatEigenDecompositionScopeSplitDMRGConfig_t* config) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatCreateEigenDecompositionScopeSplitDMRGConfig
    _check_or_init_cudensitymat()
    if __cudensitymatCreateEigenDecompositionScopeSplitDMRGConfig == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatCreateEigenDecompositionScopeSplitDMRGConfig is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatEigenDecompositionScopeSplitDMRGConfig_t*) noexcept nogil>__cudensitymatCreateEigenDecompositionScopeSplitDMRGConfig)(
        handle, config)


cdef cudensitymatStatus_t _cudensitymatDestroyEigenDecompositionScopeSplitDMRGConfig(cudensitymatEigenDecompositionScopeSplitDMRGConfig_t config) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatDestroyEigenDecompositionScopeSplitDMRGConfig
    _check_or_init_cudensitymat()
    if __cudensitymatDestroyEigenDecompositionScopeSplitDMRGConfig == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatDestroyEigenDecompositionScopeSplitDMRGConfig is not found")
    return (<cudensitymatStatus_t (*)(cudensitymatEigenDecompositionScopeSplitDMRGConfig_t) noexcept nogil>__cudensitymatDestroyEigenDecompositionScopeSplitDMRGConfig)(
        config)


cdef cudensitymatStatus_t _cudensitymatEigenDecompositionScopeSplitDMRGConfigSetAttribute(const cudensitymatHandle_t handle, cudensitymatEigenDecompositionScopeSplitDMRGConfig_t config, cudensitymatEigenDecompositionScopeSplitDMRGConfigAttribute_t attribute, const void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatEigenDecompositionScopeSplitDMRGConfigSetAttribute
    _check_or_init_cudensitymat()
    if __cudensitymatEigenDecompositionScopeSplitDMRGConfigSetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatEigenDecompositionScopeSplitDMRGConfigSetAttribute is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatEigenDecompositionScopeSplitDMRGConfig_t, cudensitymatEigenDecompositionScopeSplitDMRGConfigAttribute_t, const void*, size_t) noexcept nogil>__cudensitymatEigenDecompositionScopeSplitDMRGConfigSetAttribute)(
        handle, config, attribute, attributeValue, attributeSize)


cdef cudensitymatStatus_t _cudensitymatEigenDecompositionScopeSplitDMRGConfigGetAttribute(const cudensitymatHandle_t handle, const cudensitymatEigenDecompositionScopeSplitDMRGConfig_t config, cudensitymatEigenDecompositionScopeSplitDMRGConfigAttribute_t attribute, void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatEigenDecompositionScopeSplitDMRGConfigGetAttribute
    _check_or_init_cudensitymat()
    if __cudensitymatEigenDecompositionScopeSplitDMRGConfigGetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatEigenDecompositionScopeSplitDMRGConfigGetAttribute is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, const cudensitymatEigenDecompositionScopeSplitDMRGConfig_t, cudensitymatEigenDecompositionScopeSplitDMRGConfigAttribute_t, void*, size_t) noexcept nogil>__cudensitymatEigenDecompositionScopeSplitDMRGConfigGetAttribute)(
        handle, config, attribute, attributeValue, attributeSize)


cdef cudensitymatStatus_t _cudensitymatCreateEigenDecompositionApproachKrylovConfig(const cudensitymatHandle_t handle, cudensitymatEigenDecompositionApproachKrylovConfig_t* config) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatCreateEigenDecompositionApproachKrylovConfig
    _check_or_init_cudensitymat()
    if __cudensitymatCreateEigenDecompositionApproachKrylovConfig == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatCreateEigenDecompositionApproachKrylovConfig is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatEigenDecompositionApproachKrylovConfig_t*) noexcept nogil>__cudensitymatCreateEigenDecompositionApproachKrylovConfig)(
        handle, config)


cdef cudensitymatStatus_t _cudensitymatDestroyEigenDecompositionApproachKrylovConfig(cudensitymatEigenDecompositionApproachKrylovConfig_t config) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatDestroyEigenDecompositionApproachKrylovConfig
    _check_or_init_cudensitymat()
    if __cudensitymatDestroyEigenDecompositionApproachKrylovConfig == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatDestroyEigenDecompositionApproachKrylovConfig is not found")
    return (<cudensitymatStatus_t (*)(cudensitymatEigenDecompositionApproachKrylovConfig_t) noexcept nogil>__cudensitymatDestroyEigenDecompositionApproachKrylovConfig)(
        config)


cdef cudensitymatStatus_t _cudensitymatEigenDecompositionApproachKrylovConfigSetAttribute(const cudensitymatHandle_t handle, cudensitymatEigenDecompositionApproachKrylovConfig_t config, cudensitymatEigenDecompositionApproachKrylovConfigAttribute_t attribute, const void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatEigenDecompositionApproachKrylovConfigSetAttribute
    _check_or_init_cudensitymat()
    if __cudensitymatEigenDecompositionApproachKrylovConfigSetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatEigenDecompositionApproachKrylovConfigSetAttribute is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatEigenDecompositionApproachKrylovConfig_t, cudensitymatEigenDecompositionApproachKrylovConfigAttribute_t, const void*, size_t) noexcept nogil>__cudensitymatEigenDecompositionApproachKrylovConfigSetAttribute)(
        handle, config, attribute, attributeValue, attributeSize)


cdef cudensitymatStatus_t _cudensitymatEigenDecompositionApproachKrylovConfigGetAttribute(const cudensitymatHandle_t handle, const cudensitymatEigenDecompositionApproachKrylovConfig_t config, cudensitymatEigenDecompositionApproachKrylovConfigAttribute_t attribute, void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatEigenDecompositionApproachKrylovConfigGetAttribute
    _check_or_init_cudensitymat()
    if __cudensitymatEigenDecompositionApproachKrylovConfigGetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatEigenDecompositionApproachKrylovConfigGetAttribute is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, const cudensitymatEigenDecompositionApproachKrylovConfig_t, cudensitymatEigenDecompositionApproachKrylovConfigAttribute_t, void*, size_t) noexcept nogil>__cudensitymatEigenDecompositionApproachKrylovConfigGetAttribute)(
        handle, config, attribute, attributeValue, attributeSize)


cdef cudensitymatStatus_t _cudensitymatCreateEigenDecompositionApproachLinearConfig(const cudensitymatHandle_t handle, cudensitymatEigenDecompositionApproachLinearConfig_t* config) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatCreateEigenDecompositionApproachLinearConfig
    _check_or_init_cudensitymat()
    if __cudensitymatCreateEigenDecompositionApproachLinearConfig == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatCreateEigenDecompositionApproachLinearConfig is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatEigenDecompositionApproachLinearConfig_t*) noexcept nogil>__cudensitymatCreateEigenDecompositionApproachLinearConfig)(
        handle, config)


cdef cudensitymatStatus_t _cudensitymatDestroyEigenDecompositionApproachLinearConfig(cudensitymatEigenDecompositionApproachLinearConfig_t config) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatDestroyEigenDecompositionApproachLinearConfig
    _check_or_init_cudensitymat()
    if __cudensitymatDestroyEigenDecompositionApproachLinearConfig == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatDestroyEigenDecompositionApproachLinearConfig is not found")
    return (<cudensitymatStatus_t (*)(cudensitymatEigenDecompositionApproachLinearConfig_t) noexcept nogil>__cudensitymatDestroyEigenDecompositionApproachLinearConfig)(
        config)


cdef cudensitymatStatus_t _cudensitymatEigenDecompositionApproachLinearConfigSetAttribute(const cudensitymatHandle_t handle, cudensitymatEigenDecompositionApproachLinearConfig_t config, cudensitymatEigenDecompositionApproachLinearConfigAttribute_t attribute, const void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatEigenDecompositionApproachLinearConfigSetAttribute
    _check_or_init_cudensitymat()
    if __cudensitymatEigenDecompositionApproachLinearConfigSetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatEigenDecompositionApproachLinearConfigSetAttribute is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatEigenDecompositionApproachLinearConfig_t, cudensitymatEigenDecompositionApproachLinearConfigAttribute_t, const void*, size_t) noexcept nogil>__cudensitymatEigenDecompositionApproachLinearConfigSetAttribute)(
        handle, config, attribute, attributeValue, attributeSize)


cdef cudensitymatStatus_t _cudensitymatEigenDecompositionApproachLinearConfigGetAttribute(const cudensitymatHandle_t handle, const cudensitymatEigenDecompositionApproachLinearConfig_t config, cudensitymatEigenDecompositionApproachLinearConfigAttribute_t attribute, void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatEigenDecompositionApproachLinearConfigGetAttribute
    _check_or_init_cudensitymat()
    if __cudensitymatEigenDecompositionApproachLinearConfigGetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatEigenDecompositionApproachLinearConfigGetAttribute is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, const cudensitymatEigenDecompositionApproachLinearConfig_t, cudensitymatEigenDecompositionApproachLinearConfigAttribute_t, void*, size_t) noexcept nogil>__cudensitymatEigenDecompositionApproachLinearConfigGetAttribute)(
        handle, config, attribute, attributeValue, attributeSize)


cdef cudensitymatStatus_t _cudensitymatCreateEigenDecomposition(const cudensitymatHandle_t handle, cudensitymatOperator_t superoperator, int32_t isHermitian, cudensitymatEigenDecompositionSpectrumKind_t spectrumKind, cudensitymatEigenDecompositionScopeKind_t scopeKind, cudensitymatEigenDecompositionApproachKind_t approachKind, cudensitymatEigenDecomposition_t* eigenDecomposition) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatCreateEigenDecomposition
    _check_or_init_cudensitymat()
    if __cudensitymatCreateEigenDecomposition == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatCreateEigenDecomposition is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatOperator_t, int32_t, cudensitymatEigenDecompositionSpectrumKind_t, cudensitymatEigenDecompositionScopeKind_t, cudensitymatEigenDecompositionApproachKind_t, cudensitymatEigenDecomposition_t*) noexcept nogil>__cudensitymatCreateEigenDecomposition)(
        handle, superoperator, isHermitian, spectrumKind, scopeKind, approachKind, eigenDecomposition)


cdef cudensitymatStatus_t _cudensitymatDestroyEigenDecomposition(cudensitymatEigenDecomposition_t eigenDecomposition) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatDestroyEigenDecomposition
    _check_or_init_cudensitymat()
    if __cudensitymatDestroyEigenDecomposition == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatDestroyEigenDecomposition is not found")
    return (<cudensitymatStatus_t (*)(cudensitymatEigenDecomposition_t) noexcept nogil>__cudensitymatDestroyEigenDecomposition)(
        eigenDecomposition)


cdef cudensitymatStatus_t _cudensitymatEigenDecompositionConfigure(const cudensitymatHandle_t handle, cudensitymatEigenDecomposition_t eigenDecomposition, cudensitymatEigenDecompositionAttribute_t attribute, const void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatEigenDecompositionConfigure
    _check_or_init_cudensitymat()
    if __cudensitymatEigenDecompositionConfigure == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatEigenDecompositionConfigure is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatEigenDecomposition_t, cudensitymatEigenDecompositionAttribute_t, const void*, size_t) noexcept nogil>__cudensitymatEigenDecompositionConfigure)(
        handle, eigenDecomposition, attribute, attributeValue, attributeSize)


cdef cudensitymatStatus_t _cudensitymatEigenDecompositionPrepare(const cudensitymatHandle_t handle, cudensitymatEigenDecomposition_t eigenDecomposition, int32_t maxEigenStates, const cudensitymatState_t state, cudensitymatComputeType_t computeType, size_t workspaceSizeLimit, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatEigenDecompositionPrepare
    _check_or_init_cudensitymat()
    if __cudensitymatEigenDecompositionPrepare == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatEigenDecompositionPrepare is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatEigenDecomposition_t, int32_t, const cudensitymatState_t, cudensitymatComputeType_t, size_t, cudensitymatWorkspaceDescriptor_t, cudaStream_t) noexcept nogil>__cudensitymatEigenDecompositionPrepare)(
        handle, eigenDecomposition, maxEigenStates, state, computeType, workspaceSizeLimit, workspace, stream)


cdef cudensitymatStatus_t _cudensitymatEigenDecompositionCompute(const cudensitymatHandle_t handle, cudensitymatEigenDecomposition_t eigenDecomposition, double time, int64_t batchSize, int32_t numParams, const double* params, int32_t numEigenStates, cudensitymatState_t eigenstates[], void* eigenvalues, double* tolerances, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatEigenDecompositionCompute
    _check_or_init_cudensitymat()
    if __cudensitymatEigenDecompositionCompute == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatEigenDecompositionCompute is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatEigenDecomposition_t, double, int64_t, int32_t, const double*, int32_t, cudensitymatState_t*, void*, double*, cudensitymatWorkspaceDescriptor_t, cudaStream_t) noexcept nogil>__cudensitymatEigenDecompositionCompute)(
        handle, eigenDecomposition, time, batchSize, numParams, params, numEigenStates, eigenstates, eigenvalues, tolerances, workspace, stream)


cdef cudensitymatStatus_t _cudensitymatCreateWorkspace(const cudensitymatHandle_t handle, cudensitymatWorkspaceDescriptor_t* workspaceDescr) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatCreateWorkspace
    _check_or_init_cudensitymat()
    if __cudensitymatCreateWorkspace == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatCreateWorkspace is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatWorkspaceDescriptor_t*) noexcept nogil>__cudensitymatCreateWorkspace)(
        handle, workspaceDescr)


cdef cudensitymatStatus_t _cudensitymatDestroyWorkspace(cudensitymatWorkspaceDescriptor_t workspaceDescr) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatDestroyWorkspace
    _check_or_init_cudensitymat()
    if __cudensitymatDestroyWorkspace == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatDestroyWorkspace is not found")
    return (<cudensitymatStatus_t (*)(cudensitymatWorkspaceDescriptor_t) noexcept nogil>__cudensitymatDestroyWorkspace)(
        workspaceDescr)


cdef cudensitymatStatus_t _cudensitymatWorkspaceGetMemorySize(const cudensitymatHandle_t handle, const cudensitymatWorkspaceDescriptor_t workspaceDescr, cudensitymatMemspace_t memSpace, cudensitymatWorkspaceKind_t workspaceKind, size_t* memoryBufferSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatWorkspaceGetMemorySize
    _check_or_init_cudensitymat()
    if __cudensitymatWorkspaceGetMemorySize == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatWorkspaceGetMemorySize is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, const cudensitymatWorkspaceDescriptor_t, cudensitymatMemspace_t, cudensitymatWorkspaceKind_t, size_t*) noexcept nogil>__cudensitymatWorkspaceGetMemorySize)(
        handle, workspaceDescr, memSpace, workspaceKind, memoryBufferSize)


cdef cudensitymatStatus_t _cudensitymatWorkspaceSetMemory(const cudensitymatHandle_t handle, cudensitymatWorkspaceDescriptor_t workspaceDescr, cudensitymatMemspace_t memSpace, cudensitymatWorkspaceKind_t workspaceKind, void* memoryBuffer, size_t memoryBufferSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatWorkspaceSetMemory
    _check_or_init_cudensitymat()
    if __cudensitymatWorkspaceSetMemory == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatWorkspaceSetMemory is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatWorkspaceDescriptor_t, cudensitymatMemspace_t, cudensitymatWorkspaceKind_t, void*, size_t) noexcept nogil>__cudensitymatWorkspaceSetMemory)(
        handle, workspaceDescr, memSpace, workspaceKind, memoryBuffer, memoryBufferSize)


cdef cudensitymatStatus_t _cudensitymatWorkspaceGetMemory(const cudensitymatHandle_t handle, const cudensitymatWorkspaceDescriptor_t workspaceDescr, cudensitymatMemspace_t memSpace, cudensitymatWorkspaceKind_t workspaceKind, void** memoryBuffer, size_t* memoryBufferSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatWorkspaceGetMemory
    _check_or_init_cudensitymat()
    if __cudensitymatWorkspaceGetMemory == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatWorkspaceGetMemory is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, const cudensitymatWorkspaceDescriptor_t, cudensitymatMemspace_t, cudensitymatWorkspaceKind_t, void**, size_t*) noexcept nogil>__cudensitymatWorkspaceGetMemory)(
        handle, workspaceDescr, memSpace, workspaceKind, memoryBuffer, memoryBufferSize)


cdef cudensitymatStatus_t _cudensitymatElementaryOperatorAttachBuffer(const cudensitymatHandle_t handle, cudensitymatElementaryOperator_t elemOperator, void* buffer, size_t bufferSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatElementaryOperatorAttachBuffer
    _check_or_init_cudensitymat()
    if __cudensitymatElementaryOperatorAttachBuffer == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatElementaryOperatorAttachBuffer is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatElementaryOperator_t, void*, size_t) noexcept nogil>__cudensitymatElementaryOperatorAttachBuffer)(
        handle, elemOperator, buffer, bufferSize)


cdef cudensitymatStatus_t _cudensitymatMatrixOperatorDenseLocalAttachBuffer(const cudensitymatHandle_t handle, cudensitymatMatrixOperator_t matrixOperator, void* buffer, size_t bufferSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatMatrixOperatorDenseLocalAttachBuffer
    _check_or_init_cudensitymat()
    if __cudensitymatMatrixOperatorDenseLocalAttachBuffer == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatMatrixOperatorDenseLocalAttachBuffer is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatMatrixOperator_t, void*, size_t) noexcept nogil>__cudensitymatMatrixOperatorDenseLocalAttachBuffer)(
        handle, matrixOperator, buffer, bufferSize)


cdef cudensitymatStatus_t _cudensitymatCreateStateAccumulation(const cudensitymatHandle_t handle, cudensitymatStateAccumulation_t* accumulation) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatCreateStateAccumulation
    _check_or_init_cudensitymat()
    if __cudensitymatCreateStateAccumulation == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatCreateStateAccumulation is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatStateAccumulation_t*) noexcept nogil>__cudensitymatCreateStateAccumulation)(
        handle, accumulation)


cdef cudensitymatStatus_t _cudensitymatDestroyStateAccumulation(cudensitymatStateAccumulation_t accumulation) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatDestroyStateAccumulation
    _check_or_init_cudensitymat()
    if __cudensitymatDestroyStateAccumulation == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatDestroyStateAccumulation is not found")
    return (<cudensitymatStatus_t (*)(cudensitymatStateAccumulation_t) noexcept nogil>__cudensitymatDestroyStateAccumulation)(
        accumulation)


cdef cudensitymatStatus_t _cudensitymatStateAccumulationConfigure(const cudensitymatHandle_t handle, cudensitymatStateAccumulation_t accumulation, cudensitymatStateFittingAttribute_t attribute, const void* attributeValue, size_t attributeSize) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatStateAccumulationConfigure
    _check_or_init_cudensitymat()
    if __cudensitymatStateAccumulationConfigure == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatStateAccumulationConfigure is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatStateAccumulation_t, cudensitymatStateFittingAttribute_t, const void*, size_t) noexcept nogil>__cudensitymatStateAccumulationConfigure)(
        handle, accumulation, attribute, attributeValue, attributeSize)


cdef cudensitymatStatus_t _cudensitymatStateAccumulationPrepare(const cudensitymatHandle_t handle, cudensitymatStateAccumulation_t accumulation, const cudensitymatState_t stateIn, const cudensitymatState_t stateOut, cudensitymatComputeType_t computeType, size_t workspaceSizeLimit, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatStateAccumulationPrepare
    _check_or_init_cudensitymat()
    if __cudensitymatStateAccumulationPrepare == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatStateAccumulationPrepare is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatStateAccumulation_t, const cudensitymatState_t, const cudensitymatState_t, cudensitymatComputeType_t, size_t, cudensitymatWorkspaceDescriptor_t, cudaStream_t) noexcept nogil>__cudensitymatStateAccumulationPrepare)(
        handle, accumulation, stateIn, stateOut, computeType, workspaceSizeLimit, workspace, stream)


cdef cudensitymatStatus_t _cudensitymatStateAccumulationCompute(const cudensitymatHandle_t handle, cudensitymatStateAccumulation_t accumulation, const cudensitymatState_t stateIn, cudensitymatState_t stateOut, const void* scalingCoefficients, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatStateAccumulationCompute
    _check_or_init_cudensitymat()
    if __cudensitymatStateAccumulationCompute == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatStateAccumulationCompute is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatStateAccumulation_t, const cudensitymatState_t, cudensitymatState_t, const void*, cudensitymatWorkspaceDescriptor_t, cudaStream_t) noexcept nogil>__cudensitymatStateAccumulationCompute)(
        handle, accumulation, stateIn, stateOut, scalingCoefficients, workspace, stream)


cdef cudensitymatStatus_t _cudensitymatCreateStateNorm(const cudensitymatHandle_t handle, cudensitymatStateNorm_t* norm) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatCreateStateNorm
    _check_or_init_cudensitymat()
    if __cudensitymatCreateStateNorm == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatCreateStateNorm is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatStateNorm_t*) noexcept nogil>__cudensitymatCreateStateNorm)(
        handle, norm)


cdef cudensitymatStatus_t _cudensitymatDestroyStateNorm(cudensitymatStateNorm_t norm) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatDestroyStateNorm
    _check_or_init_cudensitymat()
    if __cudensitymatDestroyStateNorm == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatDestroyStateNorm is not found")
    return (<cudensitymatStatus_t (*)(cudensitymatStateNorm_t) noexcept nogil>__cudensitymatDestroyStateNorm)(
        norm)


cdef cudensitymatStatus_t _cudensitymatStateNormPrepare(const cudensitymatHandle_t handle, cudensitymatStateNorm_t norm, const cudensitymatState_t state, cudensitymatComputeType_t computeType, size_t workspaceSizeLimit, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatStateNormPrepare
    _check_or_init_cudensitymat()
    if __cudensitymatStateNormPrepare == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatStateNormPrepare is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatStateNorm_t, const cudensitymatState_t, cudensitymatComputeType_t, size_t, cudensitymatWorkspaceDescriptor_t, cudaStream_t) noexcept nogil>__cudensitymatStateNormPrepare)(
        handle, norm, state, computeType, workspaceSizeLimit, workspace, stream)


cdef cudensitymatStatus_t _cudensitymatStateNormCompute(const cudensitymatHandle_t handle, cudensitymatStateNorm_t norm, const cudensitymatState_t state, void* normValue, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatStateNormCompute
    _check_or_init_cudensitymat()
    if __cudensitymatStateNormCompute == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatStateNormCompute is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatStateNorm_t, const cudensitymatState_t, void*, cudensitymatWorkspaceDescriptor_t, cudaStream_t) noexcept nogil>__cudensitymatStateNormCompute)(
        handle, norm, state, normValue, workspace, stream)


cdef cudensitymatStatus_t _cudensitymatCreateStateTrace(const cudensitymatHandle_t handle, cudensitymatStateTrace_t* trace) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatCreateStateTrace
    _check_or_init_cudensitymat()
    if __cudensitymatCreateStateTrace == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatCreateStateTrace is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatStateTrace_t*) noexcept nogil>__cudensitymatCreateStateTrace)(
        handle, trace)


cdef cudensitymatStatus_t _cudensitymatDestroyStateTrace(cudensitymatStateTrace_t trace) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatDestroyStateTrace
    _check_or_init_cudensitymat()
    if __cudensitymatDestroyStateTrace == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatDestroyStateTrace is not found")
    return (<cudensitymatStatus_t (*)(cudensitymatStateTrace_t) noexcept nogil>__cudensitymatDestroyStateTrace)(
        trace)


cdef cudensitymatStatus_t _cudensitymatStateTracePrepare(const cudensitymatHandle_t handle, cudensitymatStateTrace_t trace, const cudensitymatState_t state, cudensitymatComputeType_t computeType, size_t workspaceSizeLimit, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatStateTracePrepare
    _check_or_init_cudensitymat()
    if __cudensitymatStateTracePrepare == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatStateTracePrepare is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatStateTrace_t, const cudensitymatState_t, cudensitymatComputeType_t, size_t, cudensitymatWorkspaceDescriptor_t, cudaStream_t) noexcept nogil>__cudensitymatStateTracePrepare)(
        handle, trace, state, computeType, workspaceSizeLimit, workspace, stream)


cdef cudensitymatStatus_t _cudensitymatStateTraceCompute(const cudensitymatHandle_t handle, cudensitymatStateTrace_t trace, const cudensitymatState_t state, void* traceValue, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatStateTraceCompute
    _check_or_init_cudensitymat()
    if __cudensitymatStateTraceCompute == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatStateTraceCompute is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatStateTrace_t, const cudensitymatState_t, void*, cudensitymatWorkspaceDescriptor_t, cudaStream_t) noexcept nogil>__cudensitymatStateTraceCompute)(
        handle, trace, state, traceValue, workspace, stream)


cdef cudensitymatStatus_t _cudensitymatCreateStateInnerProduct(const cudensitymatHandle_t handle, cudensitymatStateInnerProduct_t* innerProduct) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatCreateStateInnerProduct
    _check_or_init_cudensitymat()
    if __cudensitymatCreateStateInnerProduct == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatCreateStateInnerProduct is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatStateInnerProduct_t*) noexcept nogil>__cudensitymatCreateStateInnerProduct)(
        handle, innerProduct)


cdef cudensitymatStatus_t _cudensitymatDestroyStateInnerProduct(cudensitymatStateInnerProduct_t innerProduct) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatDestroyStateInnerProduct
    _check_or_init_cudensitymat()
    if __cudensitymatDestroyStateInnerProduct == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatDestroyStateInnerProduct is not found")
    return (<cudensitymatStatus_t (*)(cudensitymatStateInnerProduct_t) noexcept nogil>__cudensitymatDestroyStateInnerProduct)(
        innerProduct)


cdef cudensitymatStatus_t _cudensitymatStateInnerProductPrepare(const cudensitymatHandle_t handle, cudensitymatStateInnerProduct_t innerProduct, const cudensitymatState_t stateLeft, const cudensitymatState_t stateRight, cudensitymatComputeType_t computeType, size_t workspaceSizeLimit, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatStateInnerProductPrepare
    _check_or_init_cudensitymat()
    if __cudensitymatStateInnerProductPrepare == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatStateInnerProductPrepare is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatStateInnerProduct_t, const cudensitymatState_t, const cudensitymatState_t, cudensitymatComputeType_t, size_t, cudensitymatWorkspaceDescriptor_t, cudaStream_t) noexcept nogil>__cudensitymatStateInnerProductPrepare)(
        handle, innerProduct, stateLeft, stateRight, computeType, workspaceSizeLimit, workspace, stream)


cdef cudensitymatStatus_t _cudensitymatStateInnerProductCompute(const cudensitymatHandle_t handle, cudensitymatStateInnerProduct_t innerProduct, const cudensitymatState_t stateLeft, const cudensitymatState_t stateRight, void* innerProductValue, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatStateInnerProductCompute
    _check_or_init_cudensitymat()
    if __cudensitymatStateInnerProductCompute == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatStateInnerProductCompute is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatStateInnerProduct_t, const cudensitymatState_t, const cudensitymatState_t, void*, cudensitymatWorkspaceDescriptor_t, cudaStream_t) noexcept nogil>__cudensitymatStateInnerProductCompute)(
        handle, innerProduct, stateLeft, stateRight, innerProductValue, workspace, stream)


cdef cudensitymatStatus_t _cudensitymatCreateStateScaling(const cudensitymatHandle_t handle, cudensitymatStateScaling_t* scaling) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatCreateStateScaling
    _check_or_init_cudensitymat()
    if __cudensitymatCreateStateScaling == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatCreateStateScaling is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatStateScaling_t*) noexcept nogil>__cudensitymatCreateStateScaling)(
        handle, scaling)


cdef cudensitymatStatus_t _cudensitymatDestroyStateScaling(cudensitymatStateScaling_t scaling) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatDestroyStateScaling
    _check_or_init_cudensitymat()
    if __cudensitymatDestroyStateScaling == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatDestroyStateScaling is not found")
    return (<cudensitymatStatus_t (*)(cudensitymatStateScaling_t) noexcept nogil>__cudensitymatDestroyStateScaling)(
        scaling)


cdef cudensitymatStatus_t _cudensitymatStateScalingPrepare(const cudensitymatHandle_t handle, cudensitymatStateScaling_t scaling, const cudensitymatState_t state, cudensitymatComputeType_t computeType, size_t workspaceSizeLimit, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatStateScalingPrepare
    _check_or_init_cudensitymat()
    if __cudensitymatStateScalingPrepare == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatStateScalingPrepare is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatStateScaling_t, const cudensitymatState_t, cudensitymatComputeType_t, size_t, cudensitymatWorkspaceDescriptor_t, cudaStream_t) noexcept nogil>__cudensitymatStateScalingPrepare)(
        handle, scaling, state, computeType, workspaceSizeLimit, workspace, stream)


cdef cudensitymatStatus_t _cudensitymatStateScalingCompute(const cudensitymatHandle_t handle, cudensitymatStateScaling_t scaling, cudensitymatState_t state, const void* scalingCoefficients, cudensitymatWorkspaceDescriptor_t workspace, cudaStream_t stream) except?_CUDENSITYMATSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudensitymatStateScalingCompute
    _check_or_init_cudensitymat()
    if __cudensitymatStateScalingCompute == NULL:
        with gil:
            raise FunctionNotFoundError("function cudensitymatStateScalingCompute is not found")
    return (<cudensitymatStatus_t (*)(const cudensitymatHandle_t, cudensitymatStateScaling_t, cudensitymatState_t, const void*, cudensitymatWorkspaceDescriptor_t, cudaStream_t) noexcept nogil>__cudensitymatStateScalingCompute)(
        handle, scaling, state, scalingCoefficients, workspace, stream)
