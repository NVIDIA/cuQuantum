# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import glob
import os
import re

import pytest

from ..helpers import run_sample

_samples_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', 'samples'))

sample_files = []
for sub_directory in ('pauliprop', 'bindings/cupauliprop'):
    samples_path = os.path.join(_samples_root, sub_directory)
    # Scripts live directly in the area directory (pauliprop/*.py), not a subdirectory.
    sample_files += glob.glob(os.path.join(samples_path, '*.py'))

# Handle MPI and NCCL tests separately.
mpi_re = r".*_mpi[_]?.*\.py"
sample_files = list(filter(lambda f: not re.search(mpi_re, f), sample_files))


@pytest.mark.parametrize("sample", sample_files)
class TestcuPauliPropSamples:

    def test_sample(self, sample):
        run_sample(os.path.dirname(sample), sample)
