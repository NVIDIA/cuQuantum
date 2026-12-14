# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause


import weakref

import cupy as cp
import pytest
from nvmath import MemoryPointer
from nvmath.memory import BaseCUDAMemoryManagerAsync

from cuquantum.bindings import cudensitymat as cudm
from cuquantum.densitymat import WorkStream
from cuquantum.densitymat.work_stream import MEM_SPACE_MAP, WORK_SPACE_KIND_MAP


class _RecordingAllocator:
    """Synchronous allocator following the nvmath protocol; its buffers expose only ``device_ptr``."""

    def __init__(self, device_id=0, logger=None):
        self.requested = []

    def memalloc(self, size):
        self.requested.append(size)
        buffer = cp.cuda.alloc(size)
        return MemoryPointer(buffer.ptr, size, finalizer=lambda: buffer)


class _RecordingAsyncAllocator:
    """Stream-ordered allocator following the nvmath async protocol; its buffers expose only ``device_ptr``."""

    def __init__(self, device_id=0, logger=None):
        self.requested = []
        self.streams = []

    def memalloc_async(self, size, stream):
        self.requested.append(size)
        self.streams.append(stream)
        with cp.cuda.ExternalStream(int(stream.handle)):
            buffer = cp.cuda.alloc(size)
        return MemoryPointer(buffer.ptr, size, finalizer=lambda: buffer)


class TestWorkStream:

    def test_default(self):
        ctx = WorkStream()
        assert ctx.device_id == 0
        assert ctx.blocking == True
        assert ctx._valid_state
        assert ctx._handle._valid_state

    def test_set_memory_limit(self):
        ctx = WorkStream(memory_limit="75%")
        assert ctx.memory_limit == "75%"

    def test_set_stream(self):
        ctx = WorkStream(stream=cp.cuda.Stream(4))
        assert ctx.stream == cp.cuda.Stream(4)

    @pytest.mark.skipif(cp.cuda.runtime.getDeviceCount() < 2, reason="not enough GPUs")
    def test_multiple_devices(self):
        with cp.cuda.Device(1):
            ctx_default = WorkStream()
            ctx_explicit = WorkStream(device_id=cp.cuda.Device().id)
        assert ctx_default.device_id == 0
        assert ctx_explicit.device_id == 1

    def test_handle_reference(self):
        ctx = WorkStream()
        ref = weakref.ref(ctx._handle)
        ctx = None
        assert ref() is None

    def test_host_workspace_info(self):
        ctx = WorkStream()
        assert ctx.host_workspace_info == (0, 0)
        ctx.release_workspace()
        assert ctx.host_workspace_info == (0, 0)


class TestDeprecatedMemoryModule:

    @pytest.mark.parametrize("name", ["BaseCUDAMemoryManager", "MemoryPointer"])
    def test_deprecated_nvmath_reexports(self, name):
        import nvmath.memory
        from cuquantum.densitymat import memory

        with pytest.warns(DeprecationWarning, match=f"nvmath.{name}"):
            assert getattr(memory, name) is getattr(nvmath.memory, name)
        # the warning is raised on every access
        with pytest.warns(DeprecationWarning, match=f"nvmath.{name}"):
            getattr(memory, name)

    def test_from_import(self):
        import nvmath.memory

        with pytest.warns(DeprecationWarning, match="nvmath.MemoryPointer"):
            from cuquantum.densitymat.memory import MemoryPointer
        assert MemoryPointer is nvmath.memory.MemoryPointer

    def test_unknown_attribute(self):
        from cuquantum.densitymat import memory

        with pytest.raises(AttributeError, match="_MEMORY_MANAGER"):
            memory._MEMORY_MANAGER


class TestWorkStreamAllocator:

    SIZE = 1 << 20

    def _allocate(self, ctx):
        """Allocates the device workspace and returns the (pointer, size) attached to the descriptor."""
        ctx._required_size_upper_bound = self.SIZE
        ctx._maybe_allocate()
        return cudm.workspace_get_memory(
            ctx._handle._validated_ptr,
            ctx._validated_ptr,
            MEM_SPACE_MAP["DEVICE"],
            WORK_SPACE_KIND_MAP["SCRATCH"],
        )

    def test_default_allocator(self):
        ctx = WorkStream()
        assert isinstance(ctx.allocator, BaseCUDAMemoryManagerAsync)
        ptr, size = self._allocate(ctx)
        assert ptr != 0
        assert size == self.SIZE

    @pytest.mark.parametrize("as_instance", [False, True], ids=["class", "instance"])
    @pytest.mark.parametrize("allocator_type", [_RecordingAllocator, _RecordingAsyncAllocator])
    def test_custom_allocator(self, allocator_type, as_instance):
        allocator = allocator_type(0, None) if as_instance else allocator_type
        ctx = WorkStream(allocator=allocator)
        assert isinstance(ctx.allocator, allocator_type)
        if as_instance:
            assert ctx.allocator is allocator
        ptr, size = self._allocate(ctx)
        # the buffers expose only ``device_ptr``, as nvmath.MemoryPointer does
        assert ptr != 0
        assert ptr == ctx._buf_scratch.device_ptr
        assert size == self.SIZE
        assert ctx.allocator.requested == [self.SIZE]
        if allocator_type is _RecordingAsyncAllocator:
            # a stream-ordered allocator receives the stream of the WorkStream as a cuda.core stream
            assert [int(stream.handle) for stream in ctx.allocator.streams] == [ctx.stream.ptr]

    @pytest.mark.parametrize("allocator", [object(), int], ids=["instance", "class"])
    def test_invalid_allocator(self, allocator):
        with pytest.raises(TypeError, match="allocator"):
            WorkStream(allocator=allocator)
