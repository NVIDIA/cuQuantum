# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import atexit
import glob
import os
import shutil
import sys
import tempfile

from Cython.Build import cythonize
from setuptools import setup, Extension, find_packages

# setuptools.build_meta does not put this directory on sys.path.
source_root = os.path.abspath(os.path.dirname(__file__))
sys.path.append(os.path.join(source_root, 'builder'))
import utils  # builder/utils.py


# Use README for the project long description
with open(os.path.join(source_root, "README.md")) as f:
    long_description = f.read()


# Get test requirements
with open(os.path.join(source_root, "tests/requirements.txt")) as f:
    tests_require = f.read().split('\n')


# Runtime dependencies
# - cuTENSOR version is constrained in the cutensornet-cuXX package
install_requires = [
    'numpy>=1.25, <3.0',  # ">=1.25,<3"
    'nvmath-python>=1.1.0, <2.0.0',  # ">=1.1.0,<2.0.0"
    'cuda-pathfinder>=1.8.4, <2',  # ">=1.8.4,<2"
    f'custatevec-cu{utils.cuda_major_ver}>=1.16.0, <2',  # ">=1.16.0,<2"
    f'cutensornet-cu{utils.cuda_major_ver}>=2.16.0, <3',  # ">=2.16.0,<3"
    f'cudensitymat-cu{utils.cuda_major_ver}>=0.8.0, <0.9',  # ">=0.8.0,<0.9.0"
    f'cupauliprop-cu{utils.cuda_major_ver}>=0.6.0, <0.7',  # ">=0.6.0,<0.7.0"
    f'custabilizer-cu{utils.cuda_major_ver}>=0.6.0, <0.7',  # ">=0.6.0,<0.7.0"
]
if utils.cuda_major_ver == '12':
    install_requires.append('cupy-cuda12x>=13.0')
    install_requires.append('cuda-bindings>=12.9.4, <13.0.0')
elif utils.cuda_major_ver == '13':
    install_requires.append('cupy-cuda13x>=13.6.0')
    install_requires.append('cuda-bindings>=13.0.3, <14.0.0')

# Each _internal binding has one source per platform (<lib>_linux.pyx); build it as <lib>.pyx.
if sys.platform == 'linux':
    src_files = glob.glob('**/**/_internal/*_linux.pyx')
elif sys.platform == 'win32':
    src_files = glob.glob('**/**/_internal/*_windows.pyx')
else:
    raise RuntimeError(f'platform is unrecognized: {sys.platform}')
dst_files = []
for src in src_files:
    # Copy through a temporary file in the same directory so that os.replace() is atomic.
    with tempfile.NamedTemporaryFile(delete=False, dir='.') as f:
        shutil.copy2(src, f.name)
        f_name = f.name
    dst = src.replace('_linux', '').replace('_windows', '')
    os.replace(f_name, f"./{dst}")
    dst_files.append(dst)


@atexit.register
def cleanup_dst_files():
    for dst in dst_files:
        try:
            os.remove(dst)
        except FileNotFoundError:
            pass


# Cython exceeds the default recursion limit on the large generated bindings.
sys.setrecursionlimit(50000)

# builder.utils.build_ext sets include_dirs to the CUDA headers for every extension.
ext_modules = [
    Extension(
        "cuquantum.bindings.custatevec",
        sources=["cuquantum/bindings/custatevec.pyx"],
        language="c++",
    ),
    Extension(
        "cuquantum.bindings.cycustatevec",
        sources=["cuquantum/bindings/cycustatevec.pyx"],
        language="c++",
    ),
    Extension(
        "cuquantum.bindings._internal.custatevec",
        sources=["cuquantum/bindings/_internal/custatevec.pyx"],
        language="c++",
    ),
    Extension(
        "cuquantum.bindings.custatevecEx",
        sources=["cuquantum/bindings/custatevecEx.pyx"],
        language="c++",
    ),
    Extension(
        "cuquantum.bindings.cycustatevecEx",
        sources=["cuquantum/bindings/cycustatevecEx.pyx"],
        language="c++",
    ),
    Extension(
        "cuquantum.bindings._internal.custatevecEx",
        sources=["cuquantum/bindings/_internal/custatevecEx.pyx"],
        language="c++",
    ),
    Extension(
        "cuquantum.bindings.cutensornet",
        sources=["cuquantum/bindings/cutensornet.pyx"],
        language="c++",
    ),
    Extension(
        "cuquantum.bindings.cycutensornet",
        sources=["cuquantum/bindings/cycutensornet.pyx"],
        language="c++",
    ),
    Extension(
        "cuquantum.bindings._internal.cutensornet",
        sources=["cuquantum/bindings/_internal/cutensornet.pyx"],
        language="c++",
    ),
    Extension(
        "cuquantum.bindings.cudensitymat",
        sources=["cuquantum/bindings/cudensitymat.pyx"],
        language="c++",
    ),
    Extension(
        "cuquantum.bindings.cycudensitymat",
        sources=["cuquantum/bindings/cycudensitymat.pyx"],
        language="c++",
    ),
    Extension(
        "cuquantum.bindings._internal.cudensitymat",
        sources=["cuquantum/bindings/_internal/cudensitymat.pyx"],
        language="c++",
    ),
    Extension(
        "cuquantum.bindings.cupauliprop",
        sources=["cuquantum/bindings/cupauliprop.pyx"],
        language="c++",
    ),
    Extension(
        "cuquantum.bindings.cycupauliprop",
        sources=["cuquantum/bindings/cycupauliprop.pyx"],
        language="c++",
    ),
    Extension(
        "cuquantum.bindings._internal.cupauliprop",
        sources=["cuquantum/bindings/_internal/cupauliprop.pyx"],
        language="c++",
    ),
    Extension(
        "cuquantum.bindings.custabilizer",
        sources=["cuquantum/bindings/custabilizer.pyx"],
        language="c++",
    ),
    Extension(
        "cuquantum.bindings.cycustabilizer",
        sources=["cuquantum/bindings/cycustabilizer.pyx"],
        language="c++",
    ),
    Extension(
        "cuquantum.bindings._internal.custabilizer",
        sources=["cuquantum/bindings/_internal/custabilizer.pyx"],
        language="c++",
    ),
    Extension(
        "cuquantum.bindings._utils",
        sources=["cuquantum/bindings/_utils.pyx"],
        include_dirs=[os.path.join(utils.cuda_path, 'include')],
        language="c++",
    ),
]


cmdclass = {
    'build_ext': utils.build_ext,
}

cuda_classifier = []
if utils.cuda_major_ver == '12':
    cuda_classifier.append("Environment :: GPU :: NVIDIA CUDA :: 12")
elif utils.cuda_major_ver == '13':
    cuda_classifier.append("Environment :: GPU :: NVIDIA CUDA :: 13")

setup(
    name=f"cuquantum-python-cu{utils.cuda_major_ver}",
    version=utils.cuqnt_py_ver,
    description="NVIDIA cuQuantum Python",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://developer.nvidia.com/cuquantum-sdk",
    project_urls={
        "Bug Tracker": "https://github.com/NVIDIA/cuQuantum/issues",
        "User Forum": "https://github.com/NVIDIA/cuQuantum/discussions",
        "Documentation": "https://docs.nvidia.com/cuda/cuquantum/latest/python/",
        "Source Code": "https://github.com/NVIDIA/cuQuantum",
    },
    author="NVIDIA Corporation",
    author_email="cuquantum-python@nvidia.com",
    license="BSD-3-Clause",
    license_files = ('LICENSE', 'NV.LICENSE'),
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Operating System :: POSIX :: Linux",
        "Topic :: Education",
        "Topic :: Scientific/Engineering",
        "Programming Language :: Python :: 3 :: Only",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Programming Language :: Python :: 3.14",
        "Programming Language :: Python :: Implementation :: CPython",
        "Environment :: GPU :: NVIDIA CUDA",
    ] + cuda_classifier,
    ext_modules=cythonize(ext_modules,
        verbose=True, language_level=3,
        compiler_directives={'embedsignature': True}),
    packages=find_packages(include=['cuquantum', 'cuquantum.*']),
    package_data=dict.fromkeys(
        find_packages(include=["cuquantum.*"]),
        ["*.pxd", "*.pyx", "*.py"],
    ),
    exclude_package_data={"": ["[Ss][Pp][Ee][Cc]*.[Mm][Dd]"]},
    zip_safe=False,
    python_requires='>=3.12',
    install_requires=install_requires,
    extras_require={
        "test": tests_require,
        "jax": [f"cuquantum-python-jax-cu{utils.cuda_major_ver}"]
    },
    cmdclass=cmdclass,
)
