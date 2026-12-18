# Refinements

## Errors

- [x] One base exception, `MetalError`, for every failure from Metal.
      `CompileError`, `KernelNotFoundError` (also a `LookupError`), and
      `AllocationError` (also a `MemoryError`) derive from it. Bad arguments
      stay `ValueError` and `TypeError`.
- [x] `new_buffer(0)` raises `AllocationError`. It's a bad argument, not a lack of
      memory. Both buffer constructors raise `ValueError` with the valid range
      (note 09).
- [ ] Objective-C exceptions abort the process and can't be caught (an
      unrecognized selector, mutating an immutable string). Consider a debug
      mode that checks `respondsToSelector:` before sending.
- [x] `to_str(nil)` fails with `'NoneType' has no attribute 'decode'`. It
      raises `ValueError`, as does a string with no UTF-8 form.
- [ ] Messaging nil silently returns 0 or `None`, which hides bugs. The type
      checker now rejects a receiver that may be `None`, and `Object(None)`,
      but nothing checks at runtime.
- [x] `Buffer.numpy()` passes on NumPy's errors when the size isn't a multiple
      of the dtype or the shape doesn't fit. A buffer records its dtype and
      shape, so `numpy()` takes no arguments and can't get them wrong.
- [ ] A GPU failure raises only its description. The `MTLCommandBufferError`
      code would tell a timeout, a page fault, and running out of memory apart.

## API

- [x] Public API: nothing is exported from `metalloid`, so
      `from metalloid import Device` fails. `Device` and the errors are
      exported, and so are `Buffer`, `Library`, and `Kernel`, the types its
      methods return, so annotations don't import `metalloid._metal`.
- [x] `__repr__` for `Device`, `Buffer`, `Library`, and `Kernel`, e.g.
      `<Device 'Apple M1 Pro'>`, `<Buffer (4,) float32>`, `<Library ['add']>`,
      `<Kernel 'add'>`.
- [ ] `Device()` gets the same `MTLDevice` every call, but makes a new command
      queue each time. Consider a cached default device.
- [x] Buffers can only be created empty. `new_buffer(shape, dtype)` and
      `new_buffer_from(array)` (note 09).
- [ ] `Library` reaches into `Device._obj`. Classes shouldn't use each other's
      private attributes.
- [x] `new_buffer` and `run` rejected `np.int64` sizes: both used
      `isinstance(x, int)`. One helper, `_sizes`, takes anything
      `operator.index` does, and the sizes are annotated `SupportsIndex`.
- [x] `np.str_` passed `run`'s scalar check, since it's an `np.generic`.
      Scalars must be NumPy numbers, `bool`s or structured (`np.void`) now
      (note 10).
- [x] `run` takes `threadgroup=`, for kernels written for one size. It's
      checked against the kernel's and the device's limits before encoding
      (note 09).

## Correctness

- [x] Autorelease pools: creation calls have one, property reads don't. Every
      public method has one now, and so does the finalizer's `release`: reading
      `device.name` and freeing buffers leaked (note 05).
- [ ] Nothing stops the CPU reading a buffer while the GPU writes it (note 06).
      `run` waits, so this holds today. Revisit if `run` stops waiting
      (note 08).
- [x] `run` didn't check that every slot the kernel uses is bound, or that
      each argument has the kernel's dtype. Both are checked against
      reflection now (note 10).
- [ ] `run` doesn't check that the buffers hold `threads` elements. The
      kernel then reads and writes past the end, with no error. Reflection
      reports one element's size, not how far the kernel reads.
- [x] A subarray dtype such as `'(4,)f4'` made a buffer whose `numpy()` has
      dtype `V16` and can't be written to: NumPy expands it into an extra
      axis. `new_buffer` rejects it, and suggests the extra axis or a
      structured dtype, which a `float4` argument takes.
- [x] `make_string` in `tests/test_objc.py` runs without a pool, leaks, and
      duplicates `from_str`. The tests use `from_str` in a pool.
- [x] `from_str` stops at a NUL character: `from_str("a\0b")` is `"a"`. Raise
      `ValueError` instead, as Python's own C-facing functions do
      (`os.stat("a\0b")`: "embedded null character").
- [ ] Kernels compile with fast math. `compile` passes `options: nil`, and
      `metal::sin` gave the same results as `fast::sin`: 8.8e-5 error against
      1.0e-7 for `precise::sin`. Default to precise math.
- [x] `new_buffer((-2, -3), …)` allocated: `_nbytes` checked only the
      product. It rejects each negative dimension now.
- [x] A dtype in non-native byte order, such as `>f4`, was accepted, and the
      GPU read it wrong. `_nbytes` rejects it.
- [x] A float in `threads` with `threadgroup=` aborted the process: the grid's
      `MTLSize` was built after the encoder existed. Sizes must be integers,
      and both sizes are built before encoding.
- [x] `run` with `args` as a generator bound nothing: the type check used it
      up. `run` makes a tuple first.

## Documentation

- [x] Link Apple's Metal documentation in docstrings, e.g. `Device.new_buffer`
      to `newBufferWithLength:options:`, so readers can go from metalloid to
      the API it wraps.

## Typing

- [x] `send` returns `Any`, so callers annotate every result
      (`size: int = ...`). `send` is overloaded on `restype` instead (note
      02), and `Object.send` is gone so there's one place to type. Plain
      `CDLL` functions still return `Any`.

## Performance

- [ ] Measure the cost of `send`: the arity check, the cache lookup, and the
      ctypes call, against the time a whole `run` takes.
- [ ] Each pool is two extra messages through `NSAutoreleasePool`, about 1 µs,
      which triples a property read. `objc_autoreleasePoolPush` and
      `objc_autoreleasePoolPop` take 0.27 µs but aren't in the public headers.
- [ ] Each `run` is one command buffer and one wait: about 240 µs for an
      empty kernel. 100 dispatches in one command buffer cost 7.3 µs each.
- [ ] `new_buffer_from` copies a non-contiguous array twice, to C order and
      then into Metal. `new_buffer` plus `np.copyto` copies once.
- [x] `Device` and `Kernel` read their fixed properties once
      (`cached_property`).
- [x] The automatic threadgroup fits the grid. A (1, 1, 1048576) grid went
      from 1505 µs to 38 µs of GPU time (note 09).

## Project

- [ ] Importing on Linux or an Intel Mac should fail with a clear message, not
      a ctypes error.
