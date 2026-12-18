import weakref
from ctypes import c_float, c_void_p

import numpy as np
import pytest

from metalloid import (
    Access,
    Argument,
    Buffer,
    CompileError,
    Device,
    KernelNotFoundError,
)
from metalloid._objc import send

ADD = """
kernel void add(const device float *a [[buffer(0)]],
                const device float *b [[buffer(1)]],
                device float *out [[buffer(2)]],
                uint i [[thread_position_in_grid]]) {
    out[i] = a[i] + b[i];
}
"""


def test_device_name() -> None:
    assert Device().name.startswith("Apple")


def test_device_has_unified_memory() -> None:
    assert Device().has_unified_memory


def test_device_working_set_is_positive() -> None:
    assert Device().recommended_max_working_set_size > 0


def test_device_max_threads_per_threadgroup() -> None:
    assert min(Device().max_threads_per_threadgroup) > 0


def test_new_buffer_is_zeroed() -> None:
    buffer = Device().new_buffer((2, 3), np.float32)
    array = buffer.numpy()
    assert buffer.nbytes == 24
    assert array.shape == (2, 3)
    assert array.dtype == np.float32
    assert not array.any()


def test_numpy_writes_reach_metal() -> None:
    buffer = Device().new_buffer(4, np.float32)
    buffer.numpy()[:] = [1.5, 2.5, 3.5, 4.5]
    contents = send(buffer._obj.ptr, "contents", restype=c_void_p)
    assert contents is not None
    assert list((c_float * 4).from_address(contents)) == [1.5, 2.5, 3.5, 4.5]


def test_array_keeps_buffer_alive() -> None:
    buffer = Device().new_buffer(4, np.float32)
    alive = weakref.ref(buffer)
    array = buffer.numpy()
    del buffer
    assert alive() is not None
    del array
    assert alive() is None


def test_numpy_reads_buffers_directly() -> None:
    buffer = Device().new_buffer_from(np.arange(6, dtype=np.float32).reshape(2, 3))
    array = np.asarray(buffer)
    assert array.dtype == np.float32
    np.testing.assert_array_equal(array, [[0, 1, 2], [3, 4, 5]])


def test_structured_buffer_keeps_its_fields() -> None:
    points = np.zeros(2, dtype=[("x", np.float32), ("y", np.float32)])
    points["y"] = [1, 2]
    buffer = Device().new_buffer_from(points)
    np.testing.assert_array_equal(buffer.numpy()["y"], [1, 2])


def test_new_buffer_from_copies_array() -> None:
    array = np.arange(6, dtype=np.int16).reshape(2, 3)
    buffer = Device().new_buffer_from(array)
    array[:] = 0
    np.testing.assert_array_equal(buffer.numpy(), [[0, 1, 2], [3, 4, 5]])
    assert buffer.numpy().dtype == np.int16


def test_new_buffer_from_lays_out_rows() -> None:
    columns = np.arange(6, dtype=np.float32).reshape(2, 3).T
    np.testing.assert_array_equal(Device().new_buffer_from(columns).numpy(), columns)


def test_new_buffer_from_rejects_lists() -> None:
    with pytest.raises(TypeError, match="NumPy array"):
        Device().new_buffer_from([1.0, 2.0])  # type: ignore[arg-type]


def test_buffers_reject_python_objects() -> None:
    device = Device()
    with pytest.raises(TypeError, match="Python objects"):
        device.new_buffer(4, object)
    with pytest.raises(TypeError, match="Python objects"):
        device.new_buffer_from(np.array([None]))


@pytest.mark.parametrize("shape", [0, (3, 0)])
def test_buffers_reject_no_bytes(shape: int | tuple[int, ...]) -> None:
    device = Device()
    with pytest.raises(ValueError, match="got 0"):
        device.new_buffer(shape, np.float32)
    with pytest.raises(ValueError, match="got 0"):
        device.new_buffer_from(np.zeros(shape, np.float32))


def test_new_buffer_rejects_more_than_max() -> None:
    device = Device()
    with pytest.raises(ValueError, match="1 to"):
        device.new_buffer(device.max_buffer_length + 1, np.uint8)


def test_new_buffer_rejects_negative_dimensions() -> None:
    with pytest.raises(ValueError, match="negative"):
        Device().new_buffer((-2, -3), np.float32)


def test_new_buffer_rejects_subarray_dtypes() -> None:
    with pytest.raises(TypeError, match=r"Add \(4,\) to the shape with dtype float32"):
        Device().new_buffer(2, "(4,)f4")


def test_buffers_reject_non_native_byte_order() -> None:
    device = Device()
    with pytest.raises(TypeError, match="byte order"):
        device.new_buffer(4, ">f4")
    with pytest.raises(TypeError, match="byte order"):
        device.new_buffer_from(np.ones(4, ">f4"))


def test_kernel_reports_thread_limits() -> None:
    kernel = Device().compile(ADD).kernel("add")
    assert kernel.thread_execution_width > 0
    assert kernel.max_total_threads_per_threadgroup >= kernel.thread_execution_width


def test_compile_error_carries_compiler_message() -> None:
    with pytest.raises(CompileError, match="undeclared identifier 'c'"):
        Device().compile(ADD.replace("b[i]", "c[i]"))


def test_missing_kernel_raises() -> None:
    with pytest.raises(KernelNotFoundError, match=r"'nope', the library has \['add'\]"):
        Device().compile(ADD).kernel("nope")


def test_kernel_builds_its_pipeline_once() -> None:
    library = Device().compile(ADD)
    assert library.kernel("add") is library.kernel("add")


def test_kernel_reports_its_buffer_arguments() -> None:
    source = """
    struct Params { float scale; uint n; };

    kernel void k(constant float &alpha [[buffer(0)]],
                  device float *y [[buffer(2)]],
                  constant Params &p [[buffer(3)]],
                  device float4 *unused [[buffer(5)]],
                  threadgroup float *tg [[threadgroup(0)]],
                  uint i [[thread_position_in_grid]]) {
        tg[0] = alpha;
        y[i] = tg[0] * p.scale;
    }
    """
    f32 = np.dtype(np.float32)
    assert Device().compile(source).kernel("k").arguments == (
        Argument("alpha", 0, f32, 4, Access.READ_ONLY, used=True),
        Argument("y", 2, f32, 4, Access.READ_WRITE, used=True),
        Argument("p", 3, None, 8, Access.READ_ONLY, used=True),
        Argument("unused", 5, None, 16, Access.READ_WRITE, used=False),
    )


@pytest.mark.parametrize(
    ("metal", "dtype"),
    [
        ("float", np.float32),
        ("half", np.float16),
        ("int", np.int32),
        ("uint", np.uint32),
        ("short", np.int16),
        ("ushort", np.uint16),
        ("char", np.int8),
        ("uchar", np.uint8),
        ("bool", np.bool_),
        ("long", np.int64),
        ("ulong", np.uint64),
        ("bfloat", None),
    ],
)
def test_argument_dtype_matches_metal_type(metal: str, dtype: type | None) -> None:
    source = f"kernel void k(device {metal} *x [[buffer(0)]]) {{ x[0] = 0; }}"
    (argument,) = Device().compile(source).kernel("k").arguments
    assert argument.dtype == (None if dtype is None else np.dtype(dtype))
    assert argument.size == (2 if dtype is None else np.dtype(dtype).itemsize)


def test_function_names_are_sorted() -> None:
    scale = "kernel void scale(device float *x [[buffer(0)]]) { x[0] *= 2; }"
    assert Device().compile(ADD + scale).function_names == ["add", "scale"]


@pytest.mark.parametrize("n", [1, 1000, 100_003])
def test_run_adds_arrays(n: int) -> None:
    device = Device()
    add = device.compile(ADD).kernel("add")
    a = np.arange(n, dtype=np.float32)
    b = 2 * a
    out = device.new_buffer(n, np.float32)

    device.run(add, [device.new_buffer_from(a), device.new_buffer_from(b), out], n)

    np.testing.assert_array_equal(out.numpy(), a + b)


SAXPY = """
kernel void saxpy(constant float &alpha [[buffer(0)]],
                  const device float *x [[buffer(1)]],
                  device float *y [[buffer(2)]],
                  uint i [[thread_position_in_grid]]) {
    y[i] = alpha * x[i] + y[i];
}
"""


def test_run_passes_scalars() -> None:
    device = Device()
    saxpy = device.compile(SAXPY).kernel("saxpy")
    x = device.new_buffer_from(np.array([1, 2, 3, 4], np.float32))
    y = device.new_buffer_from(np.full(4, 10, np.float32))

    device.run(saxpy, [np.float32(2.5), x, y], threads=4)

    np.testing.assert_array_equal(y.numpy(), [12.5, 15, 17.5, 20])


@pytest.mark.parametrize("alpha", [2.5, 2])
def test_run_converts_python_numbers(alpha: float) -> None:
    device = Device()
    saxpy = device.compile(SAXPY).kernel("saxpy")
    x = device.new_buffer_from(np.array([1, 2, 3, 4], np.float32))
    y = device.new_buffer(4, np.float32)

    device.run(saxpy, [alpha, x, y], threads=4)

    np.testing.assert_array_equal(y.numpy(), [alpha * i for i in (1, 2, 3, 4)])


def test_calling_a_kernel_runs_it() -> None:
    device = Device()
    saxpy = device.compile(SAXPY).kernel("saxpy")
    x = device.new_buffer_from(np.array([1, 2, 3, 4], np.float32))
    y = device.new_buffer_from(np.full(4, 10, np.float32))

    saxpy(2.5, x, y, threads=4)

    np.testing.assert_array_equal(y.numpy(), [12.5, 15, 17.5, 20])


def test_calling_a_kernel_checks_its_args() -> None:
    device = Device()
    saxpy = device.compile(SAXPY).kernel("saxpy")
    x = device.new_buffer(4, np.float32)

    with pytest.raises(TypeError, match=r"'saxpy' is missing 'y' \(slot 2\)"):
        saxpy(2.5, x, threads=4)


def test_run_rejects_wrong_dtypes() -> None:
    device = Device()
    saxpy = device.compile(SAXPY).kernel("saxpy")
    x, y = device.new_buffer(4, np.float32), device.new_buffer(4, np.float32)
    x64 = device.new_buffer(4, np.float64)

    with pytest.raises(
        TypeError, match=r"'alpha' \(slot 0\) is float32, got a float64"
    ):
        device.run(saxpy, [np.float64(2.5), x, y], threads=4)
    with pytest.raises(TypeError, match=r"'x' \(slot 1\) is float32, got a float64"):
        device.run(saxpy, [np.float32(2.5), x64, y], threads=4)


def test_run_rejects_missing_and_extra_args() -> None:
    device = Device()
    saxpy = device.compile(SAXPY).kernel("saxpy")
    x, y = device.new_buffer(4, np.float32), device.new_buffer(4, np.float32)

    with pytest.raises(TypeError, match=r"missing 'y' \(slot 2\)"):
        device.run(saxpy, [2.5, x], threads=4)
    with pytest.raises(TypeError, match=r"takes 3 arguments \(alpha, x, y\), got 4"):
        device.run(saxpy, [2.5, x, y, y], threads=4)


def test_run_fills_slots_in_order_across_gaps() -> None:
    source = """
    kernel void k(constant int &a [[buffer(1)]],
                  device int *out [[buffer(4)]]) {
        out[0] = a;
    }
    """
    device = Device()
    out = device.new_buffer(1, np.int32)

    device.run(device.compile(source).kernel("k"), [7, out], threads=1)

    assert out.numpy()[0] == 7


def test_run_lets_unused_args_off_the_end() -> None:
    source = """
    kernel void k(device int *out [[buffer(0)]],
                  device int *spare [[buffer(1)]]) {
        out[0] = 7;
    }
    """
    device = Device()
    out = device.new_buffer(1, np.int32)

    device.run(device.compile(source).kernel("k"), [out], threads=1)

    assert out.numpy()[0] == 7


VECTORS = """
struct Params { float scale; uint n; };

kernel void k(constant Params &p [[buffer(0)]],
              device float4 *v [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
    v[i] *= p.scale;
}
"""


def test_run_checks_only_itemsize_without_a_dtype() -> None:
    device = Device()
    kernel = device.compile(VECTORS).kernel("k")
    params = np.array([(2.0, 4)], [("scale", "f4"), ("n", "u4")])[0]
    v = device.new_buffer_from(np.ones(2, [("xyzw", "f4", 4)]))

    device.run(kernel, [params, v], threads=2)

    np.testing.assert_array_equal(v.numpy()["xyzw"], np.full((2, 4), 2))


def test_run_rejects_wrong_itemsize_without_a_dtype() -> None:
    device = Device()
    kernel = device.compile(VECTORS).kernel("k")
    params = np.array([(2.0, 4)], [("scale", "f4"), ("n", "u4")])[0]
    rows = device.new_buffer_from(np.ones((2, 4), np.float32))

    with pytest.raises(TypeError, match=r"'v' \(slot 1\) is 16 bytes per element"):
        device.run(kernel, [params, rows], threads=2)
    with pytest.raises(TypeError, match="has no NumPy dtype"):
        device.run(kernel, [2.0, rows], threads=2)


def test_run_rejects_struct_scalars_in_the_wrong_byte_order() -> None:
    device = Device()
    kernel = device.compile(VECTORS).kernel("k")
    v = device.new_buffer_from(np.ones(2, [("xyzw", "f4", 4)]))
    swapped = np.array([(2.0, 4)], [("scale", ">f4"), ("n", ">u4")])[0]

    with pytest.raises(TypeError, match=r"byte order, got dtype \[\('scale', '>f4'\)"):
        device.run(kernel, [swapped, v], threads=2)


SCALARS = """
kernel void k(constant uint &n [[buffer(0)]],
              constant half &h [[buffer(1)]],
              constant bool &b [[buffer(2)]]) {}
"""


@pytest.mark.parametrize(
    ("args", "error", "match"),
    [
        ([2.5, 1.0, True], TypeError, "is uint32, got float 2.5"),
        ([True, 1.0, True], TypeError, "is uint32, got bool True"),
        ([1, 1.0, 1], TypeError, "is bool, got int 1"),
        ([-1, 1.0, True], OverflowError, "uint32, which can't hold -1"),
        ([1, 1e6, True], OverflowError, "float16, which can't hold 1000000.0"),
        ([np.str_("ab"), 1.0, True], TypeError, "got str_"),
    ],
)
def test_run_rejects_numbers_that_dont_fit(
    args: list[float | np.generic], error: type[Exception], match: str
) -> None:
    device = Device()
    kernel = device.compile(SCALARS).kernel("k")
    with pytest.raises(error, match=match):
        device.run(kernel, args, threads=1)


def test_run_binds_args_from_a_generator() -> None:
    device = Device()
    saxpy = device.compile(SAXPY).kernel("saxpy")
    x = device.new_buffer_from(np.ones(4, np.float32))
    y = device.new_buffer(4, np.float32)

    bound: list[Buffer | np.generic] = [np.float32(3), x, y]
    args = (arg for arg in bound)
    device.run(saxpy, args, threads=4)

    np.testing.assert_array_equal(y.numpy(), [3, 3, 3, 3])


def test_numpy_integers_are_sizes() -> None:
    device = Device()
    saxpy = device.compile(SAXPY).kernel("saxpy")
    four = np.int64(4)
    x = device.new_buffer_from(np.ones(4, np.float32))
    y = device.new_buffer(four, np.float32)

    device.run(saxpy, [np.float32(3), x, y], threads=four, threadgroup=four)

    np.testing.assert_array_equal(y.numpy(), [3, 3, 3, 3])


@pytest.mark.parametrize(
    ("threads", "threadgroup"), [((4.0, 2), (2, 2)), ((4, 2), (2.0, 2)), (4.0, None)]
)
def test_run_rejects_non_integer_sizes(
    threads: tuple[float, ...] | float, threadgroup: tuple[float, ...] | None
) -> None:
    device = Device()
    add = device.compile(ADD).kernel("add")
    buffers = [device.new_buffer(8, np.float32) for _ in range(3)]
    with pytest.raises(TypeError, match="integer"):
        device.run(add, buffers, threads, threadgroup)  # type: ignore[arg-type]


POSITION = """
kernel void position(device uint *out [[buffer(0)]],
                     uint3 p [[thread_position_in_grid]],
                     uint3 n [[threads_per_grid]]) {
    out[(p.z * n.y + p.y) * n.x + p.x] = p.x + 1000 * p.y + 1000000 * p.z;
}
"""


@pytest.mark.parametrize("grid", [(1000,), (5, 3), (999, 70), (5, 3, 2)])
def test_run_grid_positions(grid: tuple[int, ...]) -> None:
    device = Device()
    position = device.compile(POSITION).kernel("position")
    shape = (1, 1, *grid[::-1])[-3:]  # (depth, rows, cols)
    out = device.new_buffer(shape, np.uint32)

    device.run(position, [out], threads=grid)

    z, y, x = np.indices(shape)
    np.testing.assert_array_equal(out.numpy(), x + 1000 * y + 1_000_000 * z)


@pytest.mark.parametrize("threads", [0, -1, (4, 0), (), (1, 1, 1, 1)])
def test_run_rejects_bad_grids(threads: int | tuple[int, ...]) -> None:
    device = Device()
    add = device.compile(ADD).kernel("add")
    buffers = [device.new_buffer(4, np.float32) for _ in range(3)]
    with pytest.raises(ValueError, match="1 to 3 sizes"):
        device.run(add, buffers, threads=threads)


GROUP = """
kernel void group(device uint *out [[buffer(0)]],
                  uint3 p [[thread_position_in_grid]],
                  uint3 n [[threads_per_grid]],
                  uint3 g [[threadgroup_position_in_grid]]) {
    out[(p.z * n.y + p.y) * n.x + p.x] = g.x + 1000 * g.y + 1000000 * g.z;
}
"""


@pytest.mark.parametrize(
    ("grid", "threadgroup"),
    [((64,), (16,)), ((10, 6), (4, 3)), ((8, 8, 8), (2, 4, 8))],
)
def test_run_uses_threadgroup(
    grid: tuple[int, ...], threadgroup: tuple[int, ...]
) -> None:
    device = Device()
    group = device.compile(GROUP).kernel("group")
    shape = (1, 1, *grid[::-1])[-3:]  # (depth, rows, cols)
    out = device.new_buffer(shape, np.uint32)

    device.run(group, [out], threads=grid, threadgroup=threadgroup)

    z, y, x = np.indices(shape)
    w, h, d = threadgroup + (1,) * (3 - len(threadgroup))
    expected = x // w + 1000 * (y // h) + 1_000_000 * (z // d)
    np.testing.assert_array_equal(out.numpy(), expected)


THREADGROUP_SIZE = """
kernel void threadgroup_size(device uint *out [[buffer(0)]],
                             uint3 p [[thread_position_in_grid]],
                             uint3 n [[threads_per_grid]],
                             uint3 t [[threads_per_threadgroup]]) {
    out[(p.z * n.y + p.y) * n.x + p.x] = t.x * t.y * t.z;
}
"""


@pytest.mark.parametrize("grid", [(4096, 1), (1, 4096), (4, 4, 4096), (1, 1, 4096)])
def test_run_fills_threadgroups_on_narrow_grids(grid: tuple[int, ...]) -> None:
    device = Device()
    kernel = device.compile(THREADGROUP_SIZE).kernel("threadgroup_size")
    out = device.new_buffer(grid[::-1], np.uint32)

    device.run(kernel, [out], threads=grid)

    assert np.all(out.numpy() == kernel.max_total_threads_per_threadgroup)


@pytest.mark.parametrize(
    ("threads", "threadgroup"), [(64, (8, 8)), ((8, 8), 8), (64, 0), ((8, 8), (8, -1))]
)
def test_run_rejects_threadgroup_shape(
    threads: int | tuple[int, ...], threadgroup: int | tuple[int, ...]
) -> None:
    device = Device()
    add = device.compile(ADD).kernel("add")
    buffers = [device.new_buffer(4, np.float32) for _ in range(3)]
    with pytest.raises(ValueError, match="sizes of at least 1"):
        device.run(add, buffers, threads=threads, threadgroup=threadgroup)


def test_run_rejects_threadgroup_over_kernel_limit() -> None:
    device = Device()
    add = device.compile(ADD).kernel("add")
    buffers = [device.new_buffer(4, np.float32) for _ in range(3)]
    limit = add.max_total_threads_per_threadgroup
    with pytest.raises(ValueError, match=f"at most {limit} threads"):
        device.run(add, buffers, threads=4, threadgroup=limit + 1)
