# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES.
#
# SPDX-License-Identifier: BSD-3-Clause

SHELL            := /bin/bash
CUDA_PATH        := ${CUDA_PATH}
CUTENSORNET_ROOT ?= ${CUQUANTUM_ROOT}
MPI_ROOT         := ${MPI_ROOT}
CUDA_MAJOR_VERSION := $(shell "${CUDA_PATH}/bin/"nvcc --version | egrep -o "V[0-9]+.[0-9]+.[0-9]" | cut -d. -f1 | cut -c2-)
CUDA_MINOR_VERSION := $(shell "${CUDA_PATH}/bin/"nvcc --version | egrep -o "V[0-9]+.[0-9]+.[0-9]" | cut -d. -f2)
INCLUDE_DIRS     := -I${CUTENSORNET_ROOT}/include -I${MPI_ROOT}/include
LIBRARY_DIRS     := -L${CUTENSORNET_ROOT}/lib -L${CUTENSORNET_ROOT}/lib64 
LINKER_FLAGS     := -lcutensornet

ARCH_FLAGS_SM75  = -gencode arch=compute_75,code=sm_75
ARCH_FLAGS_SM80  = -gencode arch=compute_80,code=sm_80
ARCH_FLAGS_SM86  = -gencode arch=compute_86,code=sm_86
ARCH_FLAGS_SM90  = -gencode arch=compute_90,code=sm_90   -gencode arch=compute_90,code=compute_90
ARCH_FLAGS_SM100 = -gencode arch=compute_100,code=sm_100 -gencode arch=compute_100,code=compute_100
ARCH_FLAGS_SM120 = -gencode arch=compute_120,code=sm_120

ifeq ($(shell [ $(CUDA_MAJOR_VERSION) -lt 12 ] || ( [ $(CUDA_MAJOR_VERSION) -eq 12 ] && [ $(CUDA_MINOR_VERSION) -lt 8 ] ); echo $$?),0)
	ARCH_FLAGS = $(ARCH_FLAGS_SM75) $(ARCH_FLAGS_SM80) $(ARCH_FLAGS_SM86) $(ARCH_FLAGS_SM90) 
else
	ARCH_FLAGS = $(ARCH_FLAGS_SM75) $(ARCH_FLAGS_SM80) $(ARCH_FLAGS_SM86) $(ARCH_FLAGS_SM90) \
	             $(ARCH_FLAGS_SM100) $(ARCH_FLAGS_SM120)
endif

CXX_FLAGS        = -std=c++11 $(INCLUDE_DIRS) $(LIBRARY_DIRS) $(LINKER_FLAGS) $(ARCH_FLAGS)

all: check-env
	${CUDA_PATH}/bin/nvcc tensornet_example.cu -o tensornet_example ${CXX_FLAGS}
	${CUDA_PATH}/bin/nvcc tensornet_example_mtkahypar.cu -o tensornet_example_mtkahypar ${CXX_FLAGS}
	${CUDA_PATH}/bin/nvcc tensornet_example_reuse.cu -o tensornet_example_reuse ${CXX_FLAGS}
	${CUDA_PATH}/bin/nvcc tensornet_example_gradients.cu -o tensornet_example_gradients ${CXX_FLAGS}
	${CUDA_PATH}/bin/nvcc legacy/tensornet_example_legacy.cu -o tensornet_example_legacy ${CXX_FLAGS}
	${CUDA_PATH}/bin/nvcc legacy/tensornet_example_reuse_legacy.cu -o tensornet_example_reuse_legacy ${CXX_FLAGS}
	${CUDA_PATH}/bin/nvcc approxTN/tensor_svd_example.cu -o tensor_svd_example ${CXX_FLAGS}
	${CUDA_PATH}/bin/nvcc approxTN/tensor_qr_example.cu -o tensor_qr_example ${CXX_FLAGS}
	${CUDA_PATH}/bin/nvcc approxTN/gate_split_example.cu -o gate_split_example ${CXX_FLAGS}
	${CUDA_PATH}/bin/nvcc approxTN/mps_example.cu -o mps_example ${CXX_FLAGS}
	${CUDA_PATH}/bin/nvcc high_level/amplitudes_example.cu -o amplitudes_example ${CXX_FLAGS}
	${CUDA_PATH}/bin/nvcc high_level/amplitudes_mcg_example.cu -o amplitudes_mcg_example ${CXX_FLAGS}
	${CUDA_PATH}/bin/nvcc high_level/expectation_example.cu -o expectation_example ${CXX_FLAGS}
	${CUDA_PATH}/bin/nvcc high_level/expectation_gradient_example.cu -o expectation_gradient_example ${CXX_FLAGS}
	${CUDA_PATH}/bin/nvcc high_level/marginal_example.cu -o marginal_example ${CXX_FLAGS}
	${CUDA_PATH}/bin/nvcc high_level/mixed_state_example.cu -o mixed_state_example ${CXX_FLAGS}
	${CUDA_PATH}/bin/nvcc high_level/sampling_example.cu -o sampling_example ${CXX_FLAGS}
	${CUDA_PATH}/bin/nvcc high_level/mps_amplitudes_example.cu -o mps_amplitudes_example ${CXX_FLAGS}
	${CUDA_PATH}/bin/nvcc high_level/mps_expectation_example.cu -o mps_expectation_example ${CXX_FLAGS}
	${CUDA_PATH}/bin/nvcc high_level/mps_marginal_example.cu -o mps_marginal_example ${CXX_FLAGS}
	${CUDA_PATH}/bin/nvcc high_level/mpo_mps_sampling_example.cu -o mpo_mps_sampling_example ${CXX_FLAGS}
	${CUDA_PATH}/bin/nvcc high_level/mps_sampling_example.cu -o mps_sampling_example ${CXX_FLAGS}
	${CUDA_PATH}/bin/nvcc high_level/qft_mps_sampling_example.cu -o qft_mps_sampling_example ${CXX_FLAGS}
	${CUDA_PATH}/bin/nvcc high_level/proj_mps_circuit_dmrg_example.cu -o proj_mps_circuit_dmrg_example ${CXX_FLAGS} -lcublas
    ifdef MPI_ROOT
		${CUDA_PATH}/bin/nvcc tensornet_example_mpi.cu -Xlinker -rpath,${MPI_ROOT}/lib -L${MPI_ROOT}/lib -o tensornet_example_mpi ${CXX_FLAGS} -lmpi
		${CUDA_PATH}/bin/nvcc tensornet_example_mpi_auto.cu -Xlinker -rpath,${MPI_ROOT}/lib -L${MPI_ROOT}/lib -o tensornet_example_mpi_auto ${CXX_FLAGS} -lmpi
		${CUDA_PATH}/bin/nvcc legacy/tensornet_example_mpi_legacy.cu -Xlinker -rpath,${MPI_ROOT}/lib -L${MPI_ROOT}/lib -o tensornet_example_mpi_legacy ${CXX_FLAGS} -lmpi
		${CUDA_PATH}/bin/nvcc legacy/tensornet_example_mpi_auto_legacy.cu -Xlinker -rpath,${MPI_ROOT}/lib -L${MPI_ROOT}/lib -o tensornet_example_mpi_auto_legacy ${CXX_FLAGS} -lmpi
		${CUDA_PATH}/bin/nvcc high_level/sampling_mpi_example.cu -Xlinker -rpath,${MPI_ROOT}/lib -L${MPI_ROOT}/lib -o sampling_mpi_example ${CXX_FLAGS} -lmpi
		${CUDA_PATH}/bin/nvcc approxTN/decompose_example_mpi_nccl.cu -Xlinker -rpath,${MPI_ROOT}/lib -L${MPI_ROOT}/lib -o decompose_example_mpi_nccl ${CXX_FLAGS} -lmpi
    endif

check-env:
	@ echo "" && \
	echo "CUDA_PATH=${CUDA_PATH}"; \
	echo "CUTENSORNET_ROOT=${CUTENSORNET_ROOT}"; \
    echo "MPI_ROOT=${MPI_ROOT}"; \
	echo ""; \
	if [[ -z "${CUTENSORNET_ROOT}" ]]; \
	then \
		echo "" && \
		echo "Neither CUTENSORNET_ROOT nor CUQUANTUM_ROOT is set." && \
		exit 1; \
	fi; \
	if [[ -z "${MPI_ROOT}" ]]; \
	then \
		echo "" && \
		echo "MPI_ROOT is not set. Please set MPI_ROOT if you would like to build the distributed example(s)." && \
        echo ""; \
	fi

clean:
	rm -f tensornet_example tensornet_example.o
	rm -f tensornet_example_mtkahypar tensornet_example_mtkahypar.o
	rm -f tensornet_example_reuse tensornet_example_reuse.o
	rm -f tensornet_example_gradients tensornet_example_gradients.o
	rm -f tensornet_example_legacy tensornet_example_legacy.o
	rm -f tensornet_example_reuse_legacy tensornet_example_reuse_legacy.o
	rm -f tensor_svd_example tensor_svd_example.o
	rm -f tensor_qr_example tensor_qr_example.o
	rm -f gate_split_example gate_split_example.o
	rm -f mps_example mps_example.o
	rm -f amplitudes_example amplitudes_example.o
	rm -f amplitudes_mcg_example amplitudes_mcg_example.o
	rm -f expectation_example expectation_example.o
	rm -f expectation_gradient_example expectation_gradient_example.o
	rm -f marginal_example marginal_example.o
	rm -f mixed_state_example mixed_state_example.o
	rm -f sampling_example sampling_example.o
	rm -f mps_amplitudes_example mps_amplitudes_example.o
	rm -f mps_expectation_example mps_expectation_example.o
	rm -f mps_marginal_example mps_marginal_example.o
	rm -f mps_sampling_example mps_sampling_example.o
	rm -f mpo_mps_sampling_example mpo_mps_sampling_example.o
	rm -f qft_mps_sampling_example qft_mps_sampling_example.o
	rm -f proj_mps_circuit_dmrg_example proj_mps_circuit_dmrg_example.o
	rm -f tensornet_example_mpi tensornet_example_mpi.o
	rm -f tensornet_example_mpi_auto tensornet_example_mpi_auto.o
	rm -f tensornet_example_mpi_legacy tensornet_example_mpi_legacy.o
	rm -f tensornet_example_mpi_auto_legacy tensornet_example_mpi_auto_legacy.o
	rm -f sampling_mpi_example sampling_mpi_example.o
	rm -f decompose_example_mpi_nccl decompose_example_mpi_nccl.o
