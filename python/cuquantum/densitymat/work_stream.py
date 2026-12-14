# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

__all__ = ["WorkStream"]

from dataclasses import dataclass
from logging import Logger, getLogger
from typing import Optional, Union, Tuple, TYPE_CHECKING
import warnings
import weakref
import collections

import cupy as cp
import numpy as np

if TYPE_CHECKING:
    import mpi4py.MPI

from nvmath.internal import tensor_wrapper as nvmath_tensor_wrapper
from nvmath.internal import utils as nvmath_utils
from nvmath.internal.mem_limit import check_memory_str
from nvmath.internal.package_ifc_cuda import CUDAPackage

from nvmath import memory as nvmath_memory
from nvmath.memory import BaseCUDAMemoryManager, BaseCUDAMemoryManagerAsync
from cuquantum._internal import utils as cutn_utils

from cuquantum.bindings import cudensitymat as cudm
from ._internal.library_handle import LibraryHandle
from ._internal import utils
from ._internal.utils import InvalidObjectState
from ._internal.typemaps import ComputeTypeLike


# TODO[OPTIONAL]: move this map elsewhere
WORK_SPACE_KIND_MAP = {}
WORK_SPACE_KIND_MAP["SCRATCH"] = cudm.WorkspaceKind.WORKSPACE_SCRATCH
# WORK_SPACE_KIND_MAP["CACHE"] = cudm.WorkspaceKind.WORKSPACE_CACHE #Not yet implemented

# TODO[OPTIONAL]: move this map elsewhere
MEM_SPACE_MAP = {}
MEM_SPACE_MAP["DEVICE"] = cudm.Memspace.DEVICE
MEM_SPACE_MAP["HOST"] = cudm.Memspace.HOST


@dataclass
class WorkStream:
    """
    A data class containing the library handle, stream, workspace and configuration parameters.

    This object handles allocation and synchronization automatically.
    Additionally, a method to release the workspace is provided.
    The size of the workspace buffer is determined by either the :attr:`memory_limit` attribute or the maximum required workspace size among all objects using this ``WorkStream``.

    Attributes:
        device_id: CUDA device ordinal (used if the tensor network resides on the CPU).
            Device 0 will be used if not specified.
        stream: CUDA stream. The current stream will be used if not specified.
        memory_limit: Maximum memory available. It can be specified as a value (with optional suffix like
            K[iB], M[iB], G[iB]) or as a percentage. The default is 80% of the device memory.
        allocator: An object that supports the :class:`nvmath.BaseCUDAMemoryManager` or the
            :class:`nvmath.memory.BaseCUDAMemoryManagerAsync` protocol, used to draw device memory for the workspace.
            Either an allocator instance or an allocator class can be passed; a class is instantiated as
            ``allocator(device_id, logger)``. The memory is requested with ``memalloc(size)`` or, for a stream-ordered
            allocator, with ``memalloc_async(size, stream)``, where ``stream`` is the stream of this ``WorkStream``
            as a ``cuda.core`` stream, as in the nvmath protocol. The returned object
            must own the allocated memory and expose its address as the attribute ``device_ptr``, ``device_pointer``,
            or ``ptr``. If an allocator is not provided, the CuPy memory allocator of nvmath
            (:func:`cupy.cuda.alloc`) is used.
        compute_type: Deprecated, has no effect. A ``WorkStream`` may serve objects of several data types, so a
            compute type is requested by the ``compute_type`` argument of the ``prepare`` methods and of the methods of
            the states, which default to the default compute type of the data type of the object. Passing a value
            other than ``None`` emits a :class:`DeprecationWarning`.
        logger (logging.Logger): Python Logger object. The root logger will be used if a logger object is not provided.
        workspace_info: A property attribute that stores a 2-tuple of ints representing currently allocated and anticipated device workspace size in bytes.
        host_workspace_info: A property attribute that stores a 2-tuple of ints representing currently allocated and anticipated host workspace size in bytes.
            A ``prepare`` call records its host workspace requirement, e.g. for the SVD inside 2-site MPS updates; the host workspace is allocated (as pageable host memory) and attached automatically when a computation is run (not during ``prepare``).

    The properties :attr:`workspace_info` and :attr:`host_workspace_info` report the currently allocated and
    anticipated device and host workspace sizes in bytes.

    .. note::
        - Releasing the workspace releases both its workspace buffer and resets the maximum required size among the objects that uses this ``WorkStream`` instance.
        - Objects which have previously been exposed to this ``WorkStream`` instance do not require explicit calls to their ``prepare`` methods after the workspace has been released, except a shift-invert DMRG :class:`EigenDecomposition`, whose :meth:`EigenDecomposition.compute` does not prepare implicitly: call its :meth:`EigenDecomposition.prepare` again (its next compute currently raises ``cuDensityMatError`` otherwise).
        - Releasing the workspace buffer may be useful when intermediate computations do not involve the cuDensityMat API, or when the following computations require less workspace than the preceding ones.
        - Objects can only interact with each other if they use the same ``WorkStream`` and cannot change the ``WorkStream`` they use.
        - Some objects require a ``WorkStream`` at creation (``State``, :class:`OperatorAction`), while other objects require it only when their ``prepare`` method is called (:class:`Operator`).
        - Some objects acquire the ``WorkStream`` possibly indirectly (:class:`Operator`), while other objects acquire it always indirectly (:class:`OperatorTerm`, :class:`DenseOperator`, :class:`MultidiagonalOperator`).
        - A ``WorkStream`` and the objects using it are not thread-safe: their methods must not be called concurrently from multiple host threads.

    .. note::
        A compute type is honored by the tensor contractions of the action of operators on dense quantum states if
        they support it for the data type on the GPU; otherwise, the default compute type of the data type is used.
        The computations on matrix product states (time propagation, eigen-decomposition, operator action) honor
        ``COMPUTE_32F`` and ``COMPUTE_9X16BF`` for single precision, ``COMPUTE_64F`` and ``COMPUTE_64F_FIXEDPOINT_EMULATED`` for
        double precision (the emulated compute types from Hopper on), and use the default compute type of the data
        type otherwise; their emulated singular value and QR decompositions may allocate device memory outside the
        workspace. The eigen-spectrum computation and the eigen-decomposition replace every compute type other than
        ``COMPUTE_64F`` and ``COMPUTE_64F_FIXEDPOINT_EMULATED`` by ``COMPUTE_64F``.

    Examples:

        >>> import cupy as cp
        >>> from cuquantum.densitymat import WorkStream

        To create a ``WorkStream`` on a new CUDA stream, we can do

        >>> ctx = WorkStream(stream=cp.cuda.Stream())
    """

    device_id: Optional[int] = None
    stream: Optional[cp.cuda.Stream] = None
    memory_limit: Optional[Union[int, str]] = r"80%"
    allocator: Optional[Union[BaseCUDAMemoryManager, BaseCUDAMemoryManagerAsync]] = None
    compute_type: Optional[ComputeTypeLike] = None
    logger: Optional[Logger] = None

    def __post_init__(self):
        """
        Cast to cuquantum types, infer values dependent on multiple attributes, create handle if not passed and perform checks.
        """
        # register dummy finalizer, for safe cleanup if error occurs before proper finalizer is set
        self._finalizer = weakref.finalize(self, lambda: None)
        self._finalizer.detach()

        if self.compute_type is not None:
            warnings.warn(
                "The compute_type of WorkStream is deprecated and has no effect: a WorkStream may serve objects of "
                "several data types. Pass compute_type to the prepare methods (or to the methods of the states) instead.",
                DeprecationWarning,
                stacklevel=3,  # the caller of the generated __init__
            )
        self.blocking = True  # TODO: Support non-blocking WorkStream
        self.logger = getLogger() if self.logger is None else self.logger
        self.device_id = self.device_id if self.device_id is not None else 0
        self._handle = LibraryHandle(self.device_id, self.logger)
        self._do_timing = bool(self.logger and self.logger.handlers)
        # TODO: remove restrictions to cupy.cuda.Stream
        self._stream_holder = cutn_utils.get_or_create_stream(self.device_id, self.stream, "cupy")
        self.stream = self._stream_holder.obj
        check_memory_str(self.memory_limit, "memory limit")
        self._memory_limit = nvmath_utils.get_memory_limit_from_device_id(
            self.memory_limit, self.device_id
        )
        allocator_protocols = (BaseCUDAMemoryManager, BaseCUDAMemoryManagerAsync)
        if self.allocator is None:
            if "cupy" not in nvmath_memory._MEMORY_MANAGER:
                # nvmath registers its CuPy memory manager when it first encounters a CuPy object
                with nvmath_utils.device_ctx(self.device_id):
                    nvmath_tensor_wrapper.infer_tensor_package(cp.empty(0))
            self.allocator = nvmath_memory._MEMORY_MANAGER["cupy"]
        if isinstance(self.allocator, type) and issubclass(self.allocator, allocator_protocols):
            self.allocator = self.allocator(self.device_id, self.logger)
        if not isinstance(self.allocator, allocator_protocols):
            raise TypeError(
                "The allocator must be an object (or a class) that fulfils the BaseCUDAMemoryManager or "
                "BaseCUDAMemoryManagerAsync protocol."
            )

        # internal resource creation and release
        self._ptr = cudm.create_workspace(
            self._handle._validated_ptr
        )  # lifetime tied to instance lifetime
        self.logger.debug(
            f"WorkStream instance {self} created workspace descriptor {self._ptr} on device {self.device_id} with stream {self.stream}."
        )
        self._upstream_finalizers = collections.OrderedDict()
        self._finalizer = weakref.finalize(
            self,
            utils.generic_finalizer,
            self.logger,
            self._upstream_finalizers,
            (cudm.destroy_workspace, self._ptr),
            msg=f"Destroying Workspace instance {self}",
        )
        utils.register_with(self, self._handle, self.logger)

        # initialize other private attributes
        self._buf_scratch = None
        self._size_scratch = 0
        self._buf_host_scratch = None
        self._size_host_scratch = 0
        self._last_compute_event = None
        self._required_size_upper_bound = 0
        self._required_host_size_upper_bound = 0
        self.logger.info(
            f"Created WorkStream on device {self.device_id} with stream {self.stream}."
        )

    def _check_valid_state(self, *args, **kwargs):
        """ """
        if not self._valid_state:
            raise InvalidObjectState("The workspace cannot be used after resources are free'd")

    @property
    def _valid_state(self):
        return self._finalizer.alive

    @property
    @nvmath_utils.precondition(_check_valid_state)
    def _validated_ptr(self) -> int:
        """
        The workspace descriptor.
        """
        return self._ptr

    @property
    def workspace_info(self) -> Tuple[int, int]:
        """
        Information on current and anticipated workspace size in bytes.

        Returns:
            int
                the size of the currently allocated workspace buffer.
            int
                the size of the workspace buffer to be allocated in the future based on previous ``prepare`` calls of other API objects.
        """
        return self._size_scratch, self._required_size_upper_bound

    @property
    def host_workspace_info(self) -> Tuple[int, int]:
        """
        Information on current and anticipated host workspace size in bytes.

        A ``prepare`` call records its host workspace requirement, as some computations on matrix product states
        have. The host workspace is allocated (as pageable host memory) and attached automatically when a computation
        is run, not during ``prepare``.

        Returns:
            int
                the size of the currently allocated host workspace buffer.
            int
                the size of the host workspace buffer to be allocated in the future based on previous ``prepare`` calls of other API objects.
        """
        return self._size_host_scratch, self._required_host_size_upper_bound

    def set_communicator(
        self,
        comm: "mpi4py.MPI.Comm | Tuple[int, int] | int | None" = None,
        provider: str = "None",
    ) -> None:
        """
        Register a communicator with the library.

        The communicator can be set only once per ``WorkStream``: a second call raises :class:`RuntimeError`. Call
        this method before the ``WorkStream`` is passed to any other API object.

        Args:
            comm: The communicator to use. Accepted types depend on the provider:

                - For ``"MPI"``: an ``mpi4py.MPI.Comm`` instance, the address of an ``MPI_Comm`` handle as an integer,
                  or a tuple of (address, size in bytes).
                - For ``"NCCL"``: an existing ``ncclComm_t`` handle as an integer, or a 2-tuple ``(handle, size)``
                  whose second element is ignored. Passing an ``mpi4py.MPI.Comm`` raises
                  :class:`ValueError`. The NCCL communicator is owned by the user, who must keep it valid while the
                  ``WorkStream`` and the objects using it exist, and destroy it after them.
                - For ``"None"``: comm should be ``None``.

            provider: The communication backend - ``"None"``, ``"MPI"``, or ``"NCCL"``. The ``"NCCL"`` backend is
                experimental.

        Examples:
            Using MPI with explicit communicator::

                from mpi4py import MPI
                ctx = WorkStream()
                ctx.set_communicator(MPI.COMM_WORLD, provider="MPI")

            Using NCCL with an existing, user-owned communicator, whose ``ncclComm_t`` handle is the integer
            ``nccl_comm_ptr``::

                nccl_comm_ptr = ...
                ctx = WorkStream(device_id=local_rank)
                ctx.set_communicator(nccl_comm_ptr, provider="NCCL")
        """
        self._handle.set_communicator(comm, provider)

    def get_proc_rank(self) -> int:
        """
        Returns the process rank if a communicator was set previously via ``WorkStream.set_communicator``.
        """
        return self._handle.get_proc_rank()

    def get_num_ranks(self) -> int:
        """
        Returns the number of processes in the communicator that was set previously via ``WorkStream.set_communicator``.
        """
        return self._handle.get_num_ranks()

    def get_communicator(self):
        """
        Returns the communicator object if set previously via ``WorkStream.set_communicator``.
        """
        return self._handle._comm

    @nvmath_utils.precondition(_check_valid_state)
    def release_workspace(self, kind="SCRATCH") -> None:
        """
        Releases the workspace.

        This method has no direct user-facing side effects on other API objects.
        Releasing the workspace releases both its workspace buffer and resets the maximum required size among its users. Objects which have previously been exposed to this instance of WorkStream do not require explicit calls to their prepare methods after the workspace has been released, except a shift-invert DMRG :class:`EigenDecomposition`, which must be prepared again.
        Releasing the workspace buffer may be useful when performing intermediate computation not involving the cudensitymat API.
        Furthermore, releasing the workspace buffer may be useful if the following computations require less workspace than the preceding ones.
        """
        self._sync()  # may be redundand currently due to the way the memory buffer works
        if kind.lower() != "scratch":
            raise NotImplementedError(
                'WorkStream object does not support workspaces other than "scratch" at the moment.'
            )
        new_ptr = cudm.create_workspace(self._handle._validated_ptr)
        old_ptr = self._ptr
        # this is required for checks for whether prepare has been called on this workspace for a given instance, if this fails we need to implement a wrapper around the pointer
        assert new_ptr != old_ptr
        self._ptr = cudm.destroy_workspace(self._validated_ptr)
        setattr(self, f"_buf_{kind.lower()}", None)
        setattr(self, f"_size_{kind.lower()}", 0)
        setattr(self, f"_buf_host_{kind.lower()}", None)
        setattr(self, f"_size_host_{kind.lower()}", 0)
        self._ptr = new_ptr
        self._finalizer.detach()
        self._finalizer = weakref.finalize(
            self,
            utils.generic_finalizer,
            self.logger,
            self._upstream_finalizers,
            (cudm.destroy_workspace, self._ptr),
            msg=f"Destroying Workspace instance {self}",
        )
        self._required_size_upper_bound = 0
        self._required_host_size_upper_bound = 0

    def _workspace_set_memory(
        self,
        memory_ptr: int,
        size: int,
        memspace: str = "DEVICE",
        kind: str = "SCRATCH",
    ):
        """
        Attach memory buffer to a workspace descriptor.

        Args:
            memory_ptr: int
                Pointer to memory.
            size: int
                Size of allocated buffer in bytes.
            memspace: str
                "DEVICE" (default) or "HOST".
            kind: str
                "SCRATCH" (default) or "CACHE". Currently only "SCRATCH" is supported.
        """

        self.logger.info(
            f"Attaching {memspace.lower()} memory buffer of size {size} for device {self.device_id} with stream {self.stream}."
        )
        if memspace not in MEM_SPACE_MAP:
            raise ValueError(f'memspace must be "DEVICE" or "HOST", got {memspace!r}.')
        if kind != "SCRATCH":
            raise NotImplementedError(
                'Currently only kind = "SCRATCH" is supported in cudensitymat.workspace_set_memory.'
            )

        cudm.workspace_set_memory(
            self._handle._validated_ptr,
            self._validated_ptr,
            MEM_SPACE_MAP[memspace],
            WORK_SPACE_KIND_MAP[kind],
            memory_ptr,
            size,
        )

    def _update_required_size_upper_bound(self, memspace="DEVICE", kind="SCRATCH") -> tuple[int]:
        """
        Updates the upper bound to workspace sizes required among all previous prepare calls.

        The host requirement reported by the same prepare call is tracked alongside the device
        requirement, so that callers only need to track the device size.

        Returns:
            int:
                Workspace size required by most recent prepare call in ``memspace``.
            int:
                Upper bound to workspace sizes required in ``memspace``.
        """
        if memspace == "DEVICE":
            self._update_required_size_upper_bound("HOST", kind)
        _, size = cudm.workspace_get_memory(
            self._handle._validated_ptr,
            self._validated_ptr,
            MEM_SPACE_MAP[memspace],
            WORK_SPACE_KIND_MAP[kind],
        )
        bound_attr = "_required_size_upper_bound" if memspace == "DEVICE" else "_required_host_size_upper_bound"
        setattr(self, bound_attr, max(getattr(self, bound_attr), size))
        return size, getattr(self, bound_attr)

    @nvmath_utils.precondition(_check_valid_state)
    def _sync(self) -> None:
        if self._last_compute_event:
            self._last_compute_event.synchronize()
            self._last_compute_event = None

    @nvmath_utils.precondition(_check_valid_state)
    def _maybe_allocate(self, memspace="DEVICE", kind="SCRATCH") -> None:
        """
        Allocates workspace buffer and attaches it to workspace descriptor, if necessary.

        Allocating the device workspace also allocates and attaches the host workspace when a
        previous ``prepare`` call reported a host requirement, so callers only need to request
        the device workspace.

        Args:
            memspace: str
                "DEVICE" (default) or "HOST".
            kind: str
                "SCRATCH" (default) or "CACHE". Currently only "SCRATCH" is supported.
        """
        if kind != "SCRATCH":
            raise NotImplementedError('Currently only kind = "SCRATCH" is supported.')
        if memspace == "HOST":
            self._maybe_allocate_host(kind)
            return
        if memspace != "DEVICE":
            raise ValueError(f'memspace must be "DEVICE" or "HOST", got {memspace!r}.')
        self._maybe_allocate_host(kind)
        _ptr, _size = cudm.workspace_get_memory(
            self._handle._validated_ptr,
            self._validated_ptr,
            MEM_SPACE_MAP[memspace],
            WORK_SPACE_KIND_MAP[kind],
        )
        if _ptr == 0:
            # normal state after prepare call
            _buf_size = getattr(self, f"_size_{kind.lower()}")
            if _buf_size is None or _buf_size < self._required_size_upper_bound:
                with nvmath_utils.device_ctx(self.device_id), self._stream_holder.ctx:
                    try:
                        self.logger.info(
                            f"Allocating memory buffer of size {self._required_size_upper_bound} on device {self.device_id} with stream {self.stream}."
                        )
                        if isinstance(self.allocator, BaseCUDAMemoryManagerAsync):
                            # stream-ordered: allocated, used, and freed on the stream of this WorkStream,
                            # which the protocol passes as a cuda.core stream
                            allocation_stream = CUDAPackage.create_external_stream(self.device_id, self.stream.ptr)
                            _buf = self.allocator.memalloc_async(self._required_size_upper_bound, allocation_stream)
                        else:
                            _buf = self.allocator.memalloc(self._required_size_upper_bound)
                    except TypeError as e:
                        message = (
                            "The method 'memalloc' or 'memalloc_async' in the allocator object must conform to the "
                            "interface in the 'BaseCUDAMemoryManager' or 'BaseCUDAMemoryManagerAsync' protocol."
                        )
                        raise TypeError(message) from e
                setattr(self, f"_size_{kind.lower()}", self._required_size_upper_bound)
                setattr(self, f"_buf_{kind.lower()}", _buf)
                ptr = nvmath_utils.get_ptr_from_memory_pointer(_buf) if _buf is not None else 0
            else:
                _buf = getattr(self, f"_buf_{kind.lower()}")
                ptr = nvmath_utils.get_ptr_from_memory_pointer(_buf) if _buf is not None else 0

            self._workspace_set_memory(ptr, getattr(self, f"_size_{kind.lower()}"), memspace, kind)

        else:
            # buffer currently attached
            # nothing to do here
            assert (
                nvmath_utils.get_ptr_from_memory_pointer(getattr(self, f"_buf_{kind.lower()}")),
                getattr(self, f"_size_{kind.lower()}"),
            ) == (_ptr, _size)

    def _maybe_allocate_host(self, kind="SCRATCH") -> None:
        """
        Allocates the host workspace buffer and attaches it to the workspace descriptor, if a
        previous ``prepare`` call reported a host requirement and no sufficient buffer is attached.

        The buffer is pageable host memory owned by this instance; it is kept alive until the
        workspace is released or a larger buffer replaces it.
        """
        required = self._required_host_size_upper_bound
        if required == 0:
            return
        _ptr, _size = cudm.workspace_get_memory(
            self._handle._validated_ptr,
            self._validated_ptr,
            MEM_SPACE_MAP["HOST"],
            WORK_SPACE_KIND_MAP[kind],
        )
        buf_attr, size_attr = f"_buf_host_{kind.lower()}", f"_size_host_{kind.lower()}"
        if _ptr != 0 and _size >= required:
            # buffer currently attached and large enough
            assert getattr(self, buf_attr) is not None and getattr(self, buf_attr).ctypes.data == _ptr
            return
        if getattr(self, buf_attr) is None or getattr(self, size_attr) < required:
            self.logger.info(f"Allocating host memory buffer of size {required} for device {self.device_id}.")
            setattr(self, buf_attr, np.empty(required, dtype=np.uint8))
            setattr(self, size_attr, required)
        buf = getattr(self, buf_attr)
        self._workspace_set_memory(buf.ctypes.data, getattr(self, size_attr), "HOST", kind)
