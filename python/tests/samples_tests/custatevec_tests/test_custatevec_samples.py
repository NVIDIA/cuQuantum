# SPDX-FileCopyrightText: Copyright (c) 2021-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import glob
import os
import re

import pytest

from ..helpers import run_sample


samples_path = os.path.abspath(os.path.join(
    os.path.dirname(__file__), '..', '..', '..', 'samples', 'bindings', 'custatevec'))
sample_files = glob.glob(samples_path+'**/*.py', recursive=True)

# Handle MPI tests separately.
mpi_re = r".*_mpi[_]?.*\.py"
sample_files = list(filter(lambda f: not re.search(mpi_re, f), sample_files))


@pytest.mark.parametrize(
    'sample', sample_files
)
class TestcuStateVecSamples:

    def test_sample(self, sample):
        if os.path.basename(sample) == 'mgpu_swap_index_bits.py':
            import cupy as cp

            # The sample uses the first four visible GPUs (or all if fewer)
            # and requires peer access between every ordered device pair.
            devices = range(min(cp.cuda.runtime.getDeviceCount(), 4))
            for src in devices:
                for dst in devices:
                    if src != dst and not cp.cuda.runtime.deviceCanAccessPeer(src, dst):
                        pytest.skip(f"sample requires P2P access from GPU {src} to GPU {dst}")
        run_sample(samples_path, sample)
