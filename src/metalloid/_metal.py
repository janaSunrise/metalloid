import ctypes
import math
import operator
from collections.abc import Iterable, Sequence
from ctypes import (
    Structure,
    byref,
    c_bool,
    c_char_p,
    c_uint64,
    c_ulong,
    c_void_p,
)
from dataclasses import dataclass
from enum import IntEnum
from functools import cached_property
from typing import Any, SupportsIndex

import numpy as np
import numpy.typing as npt

from metalloid._objc import AutoreleasePool, Object, from_str, send, to_str
from metalloid.errors import (
    AllocationError,
    CompileError,
    KernelNotFoundError,
    MetalError,
)

_metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")

# MTLCreateSystemDefaultDevice needs it loaded, per Apple's documentation.
ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")

_metal.MTLCreateSystemDefaultDevice.argtypes = []
_metal.MTLCreateSystemDefaultDevice.restype = c_void_p

# MTLStorageModeShared: memory the CPU and GPU share.
_MTL_RESOURCE_STORAGE_MODE_SHARED = 0

# MTLCommandBufferStatusError: the GPU couldn't run the command buffer.
_MTL_COMMAND_BUFFER_STATUS_ERROR = 5

# MTLPipelineOptionBindingInfo: report the kernel's bindings when building it.
_MTL_PIPELINE_OPTION_BINDING_INFO = 1

# MTLBindingTypeBuffer: a [[buffer(i)]] argument.
_MTL_BINDING_TYPE_BUFFER = 0


class _MTLDataType(IntEnum):
    """The ``MTLDataType`` scalars that have a NumPy dtype. ``BFloat`` has none."""

    FLOAT = 3
    HALF = 16
    INT = 29
    UINT = 33
    SHORT = 37
    USHORT = 41
    CHAR = 45
    UCHAR = 49
    BOOL = 53
    LONG = 81
    ULONG = 85


_DTYPES: dict[int, np.dtype[Any]] = {
    _MTLDataType.FLOAT: np.dtype(np.float32),
    _MTLDataType.HALF: np.dtype(np.float16),
    _MTLDataType.INT: np.dtype(np.int32),
    _MTLDataType.UINT: np.dtype(np.uint32),
    _MTLDataType.SHORT: np.dtype(np.int16),
    _MTLDataType.USHORT: np.dtype(np.uint16),
    _MTLDataType.CHAR: np.dtype(np.int8),
    _MTLDataType.UCHAR: np.dtype(np.uint8),
    _MTLDataType.BOOL: np.dtype(np.bool_),
    _MTLDataType.LONG: np.dtype(np.int64),
    _MTLDataType.ULONG: np.dtype(np.uint64),
}


class _MTLSize(Structure):
    _fields_ = (("width", c_ulong), ("height", c_ulong), ("depth", c_ulong))
    width: int
    height: int
    depth: int


class Access(IntEnum):
    """How a kernel may use an argument: ``MTLBindingAccess``.

    https://developer.apple.com/documentation/metal/mtlbindingaccess
    """

    READ_ONLY = 0
    READ_WRITE = 1
    WRITE_ONLY = 2


@dataclass(frozen=True)
class Argument:
    """A kernel's ``[[buffer(i)]]`` argument, as Metal's reflection reports it.

    https://developer.apple.com/documentation/metal/mtlbufferbinding

    Attributes:
        name: The argument's name in the source.
        index: Its slot, the ``i`` in ``[[buffer(i)]]``.
        dtype: The element type, or ``None`` for a type NumPy has no dtype
            for: a vector such as ``float4``, a struct, or ``bfloat``.
        size: The element size in bytes, known even when ``dtype`` isn't.
        access: `Access.READ_ONLY` for ``constant`` and ``const device``,
            `Access.READ_WRITE` for ``device``.
        used: Whether the kernel's code uses it. Declaring it is enough to
            be listed.
    """

    name: str
    index: int
    dtype: np.dtype[Any] | None
    size: int
    access: Access
    used: bool

    def __str__(self) -> str:
        return f"{self.name!r} (slot {self.index})"


def _describe(error: int | None) -> str:
    """Return the description of the ``NSError`` at ``error``, if there is one.

    The error and its description are autoreleased. Call this inside the pool
    the error was returned in.
    """
    if error is None:
        return "Metal reported no error description"
    return to_str(send(error, "localizedDescription", restype=c_void_p))


def _arguments(reflection: int) -> tuple[Argument, ...]:
    """Return the buffer arguments in an ``MTLComputePipelineReflection``.

    They're sorted by slot. The reflection is autoreleased: call this inside
    the pool it was returned in.
    """
    bindings = send(reflection, "bindings", restype=c_void_p)
    assert bindings is not None, "bindings is nonnull in MTLComputePipeline.h"
    arguments = []
    for i in range(send(bindings, "count", restype=c_ulong)):
        binding = send(
            bindings, "objectAtIndex:", i, restype=c_void_p, argtypes=(c_ulong,)
        )
        assert binding is not None, "an NSArray holds no nil"
        if send(binding, "type", restype=c_ulong) != _MTL_BINDING_TYPE_BUFFER:
            continue
        arguments.append(
            Argument(
                name=to_str(send(binding, "name", restype=c_void_p)),
                index=send(binding, "index", restype=c_ulong),
                dtype=_DTYPES.get(send(binding, "bufferDataType", restype=c_ulong)),
                size=send(binding, "bufferDataSize", restype=c_ulong),
                access=Access(send(binding, "access", restype=c_ulong)),
                # The getter is isUsed, not used: @property (getter=isUsed).
                used=send(binding, "isUsed", restype=c_bool),
            )
        )
    return tuple(sorted(arguments, key=lambda argument: argument.index))


def _sizes(value: SupportsIndex | Sequence[SupportsIndex]) -> tuple[int, ...]:
    """Return ``value`` as a tuple of sizes, one for a bare int.

    Raises:
        TypeError: If a size isn't an integer, such as ``2.0``.
    """
    if isinstance(value, Sequence):
        return tuple(operator.index(size) for size in value)
    return (operator.index(value),)


def _checked_args(
    kernel: "Kernel", args: Iterable["Buffer | np.generic | float"]
) -> list[tuple[int, "Buffer | np.generic"]]:
    """Return each of ``args`` with its slot, checked so that encoding can't fail.

    ``args`` fill ``kernel.arguments`` in slot order. Arguments the kernel
    never uses can be left off the end.

    Raises:
        TypeError: If there are more ``args`` than arguments, one the kernel
            uses is missing, or one doesn't match its argument.
        OverflowError: If a Python number doesn't fit its argument's dtype.
    """
    args = tuple(args)  # A generator could only be read once.
    arguments = kernel.arguments
    if len(args) > len(arguments):
        names = ", ".join(argument.name for argument in arguments)
        raise TypeError(
            f"{kernel.name!r} takes {len(arguments)} arguments ({names}), "
            f"got {len(args)}"
        )

    for argument in arguments[len(args) :]:
        if argument.used:
            raise TypeError(f"{kernel.name!r} is missing {argument}")

    return [
        (argument.index, _checked_arg(argument, arg))
        for argument, arg in zip(arguments, args, strict=False)
    ]


def _checked_arg(argument: Argument, arg: object) -> "Buffer | np.generic":
    """Return ``arg`` as a `Buffer` or NumPy scalar that fits ``argument``.

    Raises:
        TypeError: If ``arg`` has the wrong dtype or itemsize, or isn't a
            `Buffer`, a NumPy number or a Python number.
        OverflowError: If a Python number doesn't fit the argument's dtype.
    """
    if isinstance(arg, Buffer):
        _check_dtype(argument, arg.dtype, "Buffer")
        return arg

    # np.void is a structured scalar, which can fill a struct or a vector.
    if isinstance(arg, np.number | np.bool_ | np.void):
        _check_gpu_dtype(arg.dtype)
        _check_dtype(argument, arg.dtype, "scalar")
        return arg

    if isinstance(arg, bool | int | float):
        return _from_python(argument, arg)

    raise TypeError(
        f"{argument} takes a Buffer, a NumPy scalar or a Python number, "
        f"got {type(arg).__name__}"
    )


def _check_gpu_dtype(dtype: np.dtype[Any]) -> None:
    """Check that the GPU can read ``dtype``.

    Raises:
        TypeError: If ``dtype`` holds Python objects, or isn't in the
            machine's byte order.
    """
    if dtype.hasobject:
        raise TypeError(f"the GPU can't read Python objects, got dtype {dtype}")
    if not dtype.isnative:
        raise TypeError(f"the GPU reads the machine's byte order, got dtype {dtype}")


def _check_dtype(argument: Argument, dtype: np.dtype[Any], what: str) -> None:
    """Check that ``dtype`` is ``argument``'s, or only its itemsize if it has none.

    Raises:
        TypeError: If it doesn't match.
    """
    if argument.dtype is None:
        if dtype.itemsize != argument.size:
            raise TypeError(
                f"{argument} is {argument.size} bytes per element, "
                f"got a {what} of {dtype}, {dtype.itemsize} bytes"
            )
    elif dtype != argument.dtype:
        raise TypeError(f"{argument} is {argument.dtype}, got a {dtype} {what}")


def _from_python(argument: Argument, number: float) -> np.generic:
    """Return ``number`` as a NumPy scalar of ``argument``'s dtype.

    A ``float`` fills only a floating-point argument, since an integer one
    would drop its fraction, and a ``bool`` only a ``bool`` one.

    Raises:
        TypeError: If the argument has no dtype, or ``number`` is the wrong
            kind for it.
        OverflowError: If ``number`` doesn't fit the dtype.
    """
    dtype = argument.dtype
    if dtype is None:
        raise TypeError(
            f"{argument} has no NumPy dtype, so a Python number can't "
            f"fill it. Pass a Buffer or a NumPy scalar of {argument.size} bytes"
        )

    # "b" boolean, "i" signed integer, "u" unsigned integer, "f" floating point
    accepts = {"b": bool, "i": int, "u": int, "f": float | int}[dtype.kind]

    # bool is a subclass of int, so it's checked on its own.
    if isinstance(number, bool) != (dtype.kind == "b") or not isinstance(
        number, accepts
    ):
        raise TypeError(
            f"{argument} is {dtype}, got {type(number).__name__} {number!r}"
        )

    try:
        with np.errstate(over="raise"):
            scalar: np.generic = dtype.type(number)
    except (OverflowError, FloatingPointError) as error:
        raise OverflowError(
            f"{argument} is {dtype}, which can't hold {number!r}"
        ) from error

    return scalar


def _threadgroup(kernel: "Kernel", grid: tuple[int, int, int]) -> _MTLSize:
    """Return the largest threadgroup for ``kernel`` that fits in ``grid``.

    A threadgroup is one SIMD-group wide and as tall as the limit allows, as
    in Apple's "Calculating threadgroup and grid sizes", or as wide as the
    limit allows when the grid is a single row. No side is longer than the
    grid's, and the room a short side leaves goes to the next one.
    """
    total = kernel.max_total_threads_per_threadgroup
    x, y, z = grid
    one_row = y == 1 and z == 1
    width = min(x, total if one_row else kernel.thread_execution_width)
    height = min(y, total // width)
    depth = min(z, total // (width * height))
    return _MTLSize(width, height, depth)


class Device:
    """The system's default GPU.

    https://developer.apple.com/documentation/metal/mtldevice
    """

    def __init__(self) -> None:
        """Open the default GPU.

        https://developer.apple.com/documentation/metal/mtlcreatesystemdefaultdevice()

        Raises:
            MetalError: If the system has no Metal device.
        """
        with AutoreleasePool():
            ptr: int | None = _metal.MTLCreateSystemDefaultDevice()
            if ptr is None:
                raise MetalError("no Metal device found")
            self._obj = Object(ptr, owned=True)

            # One queue for the device's lifetime as per Apple.
            queue = send(self._obj.ptr, "newCommandQueue", restype=c_void_p)
            if queue is None:
                raise MetalError("Metal could not create a command queue")
            self._queue = Object(queue, owned=True)

    def __repr__(self) -> str:
        return f"<Device {self.name!r}>"

    @cached_property
    def name(self) -> str:
        """The GPU's full name.

        https://developer.apple.com/documentation/metal/mtldevice/name
        """
        with AutoreleasePool():
            return to_str(send(self._obj.ptr, "name", restype=c_void_p))

    @cached_property
    def has_unified_memory(self) -> bool:
        """Whether the GPU shares its memory with the CPU.

        https://developer.apple.com/documentation/metal/mtldevice/hasunifiedmemory
        """
        with AutoreleasePool():
            return send(self._obj.ptr, "hasUnifiedMemory", restype=c_bool)

    @property
    def recommended_max_working_set_size(self) -> int:
        """Bytes the GPU can use without hurting performance.

        https://developer.apple.com/documentation/metal/mtldevice/recommendedmaxworkingsetsize
        """
        with AutoreleasePool():
            return send(self._obj.ptr, "recommendedMaxWorkingSetSize", restype=c_uint64)

    @cached_property
    def max_threads_per_threadgroup(self) -> tuple[int, int, int]:
        """The largest threadgroup as ``(width, height, depth)``.

        https://developer.apple.com/documentation/metal/mtldevice/maxthreadsperthreadgroup
        """
        with AutoreleasePool():
            size = send(self._obj.ptr, "maxThreadsPerThreadgroup", restype=_MTLSize)
        return size.width, size.height, size.depth

    @cached_property
    def max_buffer_length(self) -> int:
        """The largest buffer, in bytes, the GPU can allocate.

        https://developer.apple.com/documentation/metal/mtldevice/maxbufferlength
        """
        with AutoreleasePool():
            return send(self._obj.ptr, "maxBufferLength", restype=c_ulong)

    def _nbytes(self, shape: tuple[int, ...], dtype: np.dtype[Any]) -> int:
        """Return the bytes a buffer of ``shape`` and ``dtype`` needs.

        Raises:
            TypeError: If ``dtype`` holds Python objects, isn't in the
                machine's byte order, or is a subarray dtype.
            ValueError: If a dimension is negative, or the buffer would hold
                no bytes or more than `max_buffer_length`.
        """
        _check_gpu_dtype(dtype)
        # NumPy turns a subarray dtype into extra axes, so an array over the
        # buffer couldn't keep it.
        if dtype.subdtype is not None:
            base, extra = dtype.subdtype
            raise TypeError(
                f"a subarray dtype becomes extra axes in NumPy, got {dtype}. "
                f"Add {extra} to the shape with dtype {base}, or use a "
                f"structured dtype such as [('v', '{base.str}', {extra})]"
            )
        if any(size < 0 for size in shape):
            raise ValueError(f"dimensions can't be negative, got {shape}")

        nbytes = math.prod(shape) * dtype.itemsize
        limit = self.max_buffer_length
        if not 0 < nbytes <= limit:
            raise ValueError(f"a buffer holds 1 to {limit} bytes, got {nbytes}")
        return nbytes

    def new_buffer(
        self, shape: SupportsIndex | Sequence[SupportsIndex], dtype: npt.DTypeLike
    ) -> "Buffer":
        """Allocate a zeroed buffer of ``shape`` and ``dtype``, like `numpy.zeros`.

        https://developer.apple.com/documentation/metal/mtldevice/makebuffer(length:options:)

        Raises:
            TypeError: If a dimension isn't an integer, or ``dtype`` holds
                Python objects, isn't in the machine's byte order, or is a
                subarray dtype such as ``'(4,)f4'``.
            ValueError: If a dimension is negative, or the buffer would hold
                no bytes or more than `max_buffer_length`.
            AllocationError: If Metal can't allocate it.
        """
        shape = _sizes(shape)
        dtype = np.dtype(dtype)
        nbytes = self._nbytes(shape, dtype)

        with AutoreleasePool():
            ptr = send(
                self._obj.ptr,
                "newBufferWithLength:options:",
                nbytes,
                _MTL_RESOURCE_STORAGE_MODE_SHARED,
                restype=c_void_p,
                argtypes=(c_ulong, c_ulong),
            )
            if ptr is None:
                raise AllocationError(f"Metal could not allocate {nbytes} bytes")

            return Buffer(Object(ptr, owned=True), shape, dtype)

    def new_buffer_from(self, array: npt.NDArray[Any]) -> "Buffer":
        """Allocate a buffer holding a copy of ``array``, with its shape and dtype.

        https://developer.apple.com/documentation/metal/mtldevice/makebuffer(bytes:length:options:)

        Raises:
            TypeError: If ``array`` isn't a NumPy array, holds Python objects,
                or isn't in the machine's byte order. A list would become
                ``float64`` or ``int64``, which rarely match the kernel's types.
            ValueError: If ``array`` is empty, or larger than
                `max_buffer_length`.
            AllocationError: If Metal can't allocate it.
        """
        if not isinstance(array, np.ndarray):
            raise TypeError(f"expected a NumPy array, got {type(array).__name__}")
        # Metal copies one block of bytes, in C order.
        if not array.flags.c_contiguous:
            array = array.copy(order="C")
        nbytes = self._nbytes(array.shape, array.dtype)

        with AutoreleasePool():
            ptr = send(
                self._obj.ptr,
                "newBufferWithBytes:length:options:",
                array.ctypes.data,
                nbytes,
                _MTL_RESOURCE_STORAGE_MODE_SHARED,
                restype=c_void_p,
                argtypes=(c_void_p, c_ulong, c_ulong),
            )
            if ptr is None:
                raise AllocationError(f"Metal could not allocate {nbytes} bytes")

            return Buffer(Object(ptr, owned=True), array.shape, array.dtype)

    def compile(self, source: str) -> "Library":
        """Compile Metal Shading Language ``source`` into a library.

        https://developer.apple.com/documentation/metal/mtldevice/makelibrary(source:options:)

        Raises:
            ValueError: If ``source`` holds a NUL character.
            CompileError: If the source doesn't compile.
        """
        with AutoreleasePool():
            error = c_void_p()
            ptr = send(
                self._obj.ptr,
                "newLibraryWithSource:options:error:",
                from_str(source),
                None,
                byref(error),
                restype=c_void_p,
                argtypes=(c_void_p, c_void_p, c_void_p),
            )
            if ptr is None:
                raise CompileError(_describe(error.value))

        return Library(self, Object(ptr, owned=True))

    def run(
        self,
        kernel: "Kernel",
        args: Iterable["Buffer | np.generic | float"],
        threads: SupportsIndex | Sequence[SupportsIndex],
        threadgroup: SupportsIndex | Sequence[SupportsIndex] | None = None,
    ) -> None:
        """Run ``kernel`` on a grid of GPU threads and wait until it finishes.

        ``args`` fill the kernel's `Kernel.arguments` in slot order, skipping
        gaps in the slot numbers. Arguments the kernel never uses can be left
        off the end. Each is a `Buffer` or a NumPy scalar of the argument's
        dtype, or a Python number, which becomes one. Metal copies a scalar
        when the work is encoded. An argument with no dtype, such as a
        ``float4`` or a struct, takes one of the same itemsize, such as the
        structured dtype ``[("xyzw", "f4", 4)]``.

        ``threads`` is the grid: ``n``, ``(width, height)``, or ``(width,
        height, depth)``. Each thread gets its position in
        ``[[thread_position_in_grid]]``, ``x`` first. An array of shape
        ``(rows, cols)`` takes ``threads=(cols, rows)``.

        ``threadgroup`` is how many threads form one threadgroup, which runs
        on one GPU core and can share its threadgroup memory. It takes as
        many sizes as ``threads``. Without it, `run` uses the largest the
        kernel allows. Pass it when the kernel is written for one size, such
        as one that shares threadgroup memory.

        https://developer.apple.com/documentation/metal/mtlcomputecommandencoder/setbuffer(_:offset:index:)
        https://developer.apple.com/documentation/metal/mtlcomputecommandencoder/setbytes(_:length:index:)
        https://developer.apple.com/documentation/metal/mtlcomputecommandencoder/dispatchthreads(_:threadsperthreadgroup:)

        Raises:
            TypeError: If there are more ``args`` than arguments, one the
                kernel uses is missing, or one has the wrong dtype or
                itemsize. Or if a size in ``threads`` or ``threadgroup``
                isn't an integer.
            OverflowError: If a Python number doesn't fit its argument's
                dtype, such as ``-1`` for a ``uint``.
            ValueError: If ``threads`` has more than 3 sizes, or one below 1.
                If ``threadgroup`` has a different number of sizes, one below
                1, or more threads than the kernel or device allows.
            MetalError: If Metal can't encode the work, or the GPU fails to
                run it.
        """
        # Metal aborts the process if an encoder is freed before endEncoding,
        # so everything that can fail happens before there is one.
        bound = _checked_args(kernel, args)
        grid = _sizes(threads)
        if not 1 <= len(grid) <= 3 or min(grid) < 1:
            raise ValueError(f"threads takes 1 to 3 sizes of at least 1, got {threads}")

        width, height, depth = grid + (1,) * (3 - len(grid))
        size = _MTLSize(width, height, depth)
        if threadgroup is None:
            group = _threadgroup(kernel, (width, height, depth))
        else:
            group = self._checked_threadgroup(kernel, threadgroup, len(grid))

        with AutoreleasePool():
            commands = send(self._queue.ptr, "commandBuffer", restype=c_void_p)
            if commands is None:
                raise MetalError("Metal could not create a command buffer")
            encoder = send(commands, "computeCommandEncoder", restype=c_void_p)
            if encoder is None:
                raise MetalError("Metal could not create a compute command encoder")

            send(
                encoder,
                "setComputePipelineState:",
                kernel._obj.ptr,
                restype=None,
                argtypes=(c_void_p,),
            )
            for idx, arg in bound:
                if isinstance(arg, Buffer):
                    send(
                        encoder,
                        "setBuffer:offset:atIndex:",
                        arg._obj.ptr,
                        0,
                        idx,
                        restype=None,
                        argtypes=(c_void_p, c_ulong, c_ulong),
                    )
                else:
                    send(
                        encoder,
                        "setBytes:length:atIndex:",
                        arg.tobytes(),
                        arg.nbytes,
                        idx,
                        restype=None,
                        argtypes=(c_char_p, c_ulong, c_ulong),
                    )
            send(
                encoder,
                "dispatchThreads:threadsPerThreadgroup:",
                size,
                group,
                restype=None,
                argtypes=(_MTLSize, _MTLSize),
            )
            send(encoder, "endEncoding", restype=None)

            send(commands, "commit", restype=None)
            send(commands, "waitUntilCompleted", restype=None)

            status = send(commands, "status", restype=c_ulong)
            if status == _MTL_COMMAND_BUFFER_STATUS_ERROR:
                error = send(commands, "error", restype=c_void_p)
                raise MetalError(_describe(error))

    def _checked_threadgroup(
        self,
        kernel: "Kernel",
        threadgroup: SupportsIndex | Sequence[SupportsIndex],
        dimensions: int,
    ) -> _MTLSize:
        """Return ``threadgroup`` as an ``MTLSize``, checked against the limits.

        Raises:
            TypeError: If a size isn't an integer.
            ValueError: If ``threadgroup`` doesn't have ``dimensions`` sizes of
                at least 1, or has more threads than ``kernel`` allows in
                total or the device allows along a side.
        """
        sizes = _sizes(threadgroup)
        if len(sizes) != dimensions or min(sizes) < 1:
            raise ValueError(
                f"threadgroup takes {dimensions} sizes of at least 1, as threads "
                f"does, got {threadgroup}"
            )
        sizes += (1,) * (3 - dimensions)

        total = math.prod(sizes)
        limit = kernel.max_total_threads_per_threadgroup
        if total > limit:
            raise ValueError(
                f"{kernel.name!r} allows at most {limit} threads per threadgroup, "
                f"got {total}"
            )
        sides = self.max_threads_per_threadgroup
        if any(size > side for size, side in zip(sizes, sides, strict=True)):
            raise ValueError(
                f"a threadgroup's sides are at most {sides} threads, got {sizes}"
            )

        return _MTLSize(*sizes)


class Buffer:
    """GPU memory shaped like a NumPy array, shared by the CPU and GPU.

    Make one with `Device.new_buffer` or `Device.new_buffer_from`. NumPy reads
    it as an array without copying: ``np.asarray(buffer)``, or `numpy`. Its
    memory is freed once the buffer and every array over it are gone.
    `Device.run` waits for the GPU, so the memory is safe to read and write
    once it returns.

    https://developer.apple.com/documentation/metal/mtlbuffer
    """

    def __init__(
        self, obj: Object, shape: tuple[int, ...], dtype: np.dtype[Any]
    ) -> None:
        """Wrap the ``MTLBuffer`` in ``obj``. Use `Device.new_buffer`."""
        self._obj = obj
        contents = send(obj.ptr, "contents", restype=c_void_p)
        assert contents is not None, "contents is nonnull in MTLBuffer.h"

        self._contents = contents
        self._shape = shape
        self._dtype = dtype

    def __repr__(self) -> str:
        return f"<Buffer {self.shape} {self.dtype}>"

    @property
    def shape(self) -> tuple[int, ...]:
        """The array's shape."""
        return self._shape

    @property
    def dtype(self) -> np.dtype[Any]:
        """The array's element type."""
        return self._dtype

    @property
    def ndim(self) -> int:
        """The number of dimensions."""
        return len(self._shape)

    @property
    def size(self) -> int:
        """The number of elements."""
        return math.prod(self._shape)

    @property
    def nbytes(self) -> int:
        """The buffer's size in bytes."""
        return self.size * self._dtype.itemsize

    @property
    def __array_interface__(self) -> dict[str, Any]:
        """Describe the buffer's memory to NumPy: its address, shape and dtype.

        NumPy builds an array over the memory without copying, and keeps the
        buffer in the array's ``base``, so the array keeps it alive.

        https://numpy.org/doc/stable/reference/arrays.interface.html
        """
        return {
            "version": 3,
            "data": (self._contents, False),  # False: not read-only
            "shape": self._shape,
            "typestr": self._dtype.str,
            "descr": self._dtype.descr,  # a structured dtype's fields
        }

    def numpy(self) -> npt.NDArray[Any]:
        """Return a NumPy array over the buffer's memory, without copying.

        The same as ``np.asarray(buffer)``. Writes to the array are writes to
        the buffer, and the array keeps the buffer alive. To read the bytes as
        another type, use the array's ``view``.
        """
        return np.asarray(self)


class Library:
    """Compiled kernels, from `Device.compile`.

    `kernel` builds each kernel's pipeline once, on its first call for that
    name, and returns the same `Kernel` after that.

    https://developer.apple.com/documentation/metal/mtllibrary
    """

    def __init__(self, device: Device, obj: Object) -> None:
        """Wrap the ``MTLLibrary`` in ``obj``. Use `Device.compile`."""
        self._device = device
        self._obj = obj
        self._kernels: dict[str, Kernel] = {}

    def __repr__(self) -> str:
        return f"<Library {self.function_names!r}>"

    @property
    def function_names(self) -> list[str]:
        """The names of the library's functions, kernels among them, sorted.

        https://developer.apple.com/documentation/metal/mtllibrary/functionnames
        """
        with AutoreleasePool():
            array = send(self._obj.ptr, "functionNames", restype=c_void_p)
            assert array is not None, "functionNames is nonnull in MTLLibrary.h"
            count = send(array, "count", restype=c_ulong)
            names = (
                send(array, "objectAtIndex:", i, restype=c_void_p, argtypes=(c_ulong,))
                for i in range(count)
            )
            return sorted(to_str(name) for name in names)

    def kernel(self, name: str) -> "Kernel":
        """Return the kernel function ``name``, ready to run.

        Building a pipeline takes milliseconds, so the first call for
        ``name`` builds it and later calls return the same `Kernel`.

        https://developer.apple.com/documentation/metal/mtllibrary/makefunction(name:)
        https://developer.apple.com/documentation/metal/mtldevice/makecomputepipelinestate(function:options:reflection:)

        Raises:
            ValueError: If ``name`` holds a NUL character.
            KernelNotFoundError: If the library has no kernel called ``name``.
            CompileError: If Metal can't build a pipeline for it.
        """
        if (kernel := self._kernels.get(name)) is not None:
            return kernel

        with AutoreleasePool():
            ptr = send(
                self._obj.ptr,
                "newFunctionWithName:",
                from_str(name),
                restype=c_void_p,
                argtypes=(c_void_p,),
            )
            if ptr is None:
                raise KernelNotFoundError(
                    f"no kernel named {name!r}, the library has {self.function_names}"
                )
            function = Object(ptr, owned=True)

            reflection = c_void_p()
            error = c_void_p()
            ptr = send(
                self._device._obj.ptr,
                "newComputePipelineStateWithFunction:options:reflection:error:",
                function.ptr,
                _MTL_PIPELINE_OPTION_BINDING_INFO,
                byref(reflection),
                byref(error),
                restype=c_void_p,
                argtypes=(c_void_p, c_ulong, c_void_p, c_void_p),
            )
            if ptr is None:
                raise CompileError(_describe(error.value))
            pipeline = Object(ptr, owned=True)
            assert reflection.value is not None, "BindingInfo was requested"
            arguments = _arguments(reflection.value)

        kernel = Kernel(self._device, pipeline, name, arguments)
        self._kernels[name] = kernel
        return kernel


class Kernel:
    """A kernel function compiled into a pipeline the GPU can run.

    Get one from `Library.kernel` and call it to run it on the device that
    compiled it: ``saxpy(2.5, x, y, threads=4)`` is
    ``device.run(saxpy, [2.5, x, y], threads=4)``. It doesn't need its
    `Library` once it's made.

    https://developer.apple.com/documentation/metal/mtlcomputepipelinestate

    Attributes:
        name: The kernel function's name in its source.
        arguments: Its ``[[buffer(i)]]`` arguments, sorted by slot. Slots
            come from the source and can have gaps.
    """

    def __init__(
        self, device: Device, obj: Object, name: str, arguments: tuple[Argument, ...]
    ) -> None:
        """Wrap the ``MTLComputePipelineState`` in ``obj``. Use `Library.kernel`."""
        self._device = device
        self._obj = obj
        self.name = name
        self.arguments = arguments

    def __call__(
        self,
        *args: "Buffer | np.generic | float",
        threads: SupportsIndex | Sequence[SupportsIndex],
        threadgroup: SupportsIndex | Sequence[SupportsIndex] | None = None,
    ) -> None:
        """Run the kernel on the device that compiled it, with `Device.run`.

        ``args`` fill `arguments` in slot order. ``threads`` and
        ``threadgroup`` are keyword-only, so they can't be taken for an
        argument. Raises what `Device.run` raises.
        """
        self._device.run(self, args, threads, threadgroup)

    def __repr__(self) -> str:
        return f"<Kernel {self.name!r}>"

    @cached_property
    def max_total_threads_per_threadgroup(self) -> int:
        """The most threads one threadgroup can have for this kernel.

        https://developer.apple.com/documentation/metal/mtlcomputepipelinestate/maxtotalthreadsperthreadgroup
        """
        with AutoreleasePool():
            return send(self._obj.ptr, "maxTotalThreadsPerThreadgroup", restype=c_ulong)

    @cached_property
    def thread_execution_width(self) -> int:
        """The SIMD-group size. Threadgroups run best as a multiple of it.

        https://developer.apple.com/documentation/metal/mtlcomputepipelinestate/threadexecutionwidth
        """
        with AutoreleasePool():
            return send(self._obj.ptr, "threadExecutionWidth", restype=c_ulong)
