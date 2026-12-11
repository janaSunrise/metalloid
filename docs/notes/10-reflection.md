# 10 · Reflection

Sources:
- [`newComputePipelineStateWithFunction:options:reflection:error:`](https://developer.apple.com/documentation/metal/mtldevice/makecomputepipelinestate(function:options:reflection:))
- [`MTLBinding`](https://developer.apple.com/documentation/metal/mtlbinding)
- [`MTLBufferBinding`](https://developer.apple.com/documentation/metal/mtlbufferbinding)

## Why

Note 09 left three calls that give wrong numbers and no error:

```py
run(saxpy, [np.float64(2.5), x, y], ...)    # alpha reads 0.0
run(saxpy, [np.float32(2.5), x64, y], ...)  # x is float64, read as float32 pairs
run(saxpy, [np.float32(2.5), x], ...)       # y is never bound
```

`run` can't catch any of them, because it doesn't know what the kernel takes.
The compiler knows that `alpha` is a 4-byte `float`, `x` points to `float`s, and
there are three arguments.

## Asking for it

Note 07 builds pipelines with `newComputePipelineStateWithFunction:error:`.
It has a variant with two more parameters:

```objc
- (nullable id <MTLComputePipelineState>)
    newComputePipelineStateWithFunction:(id <MTLFunction>)computeFunction
                                options:(MTLPipelineOption)options
                             reflection:(MTLAutoreleasedComputePipelineReflection * __nullable)reflection
                                  error:(__autoreleasing NSError **)error;
```

**`options`.** Bit flags saying what to report. `MTLPipelineOptionBindingInfo`
(`1`) asks for the kernel's arguments. Apple's page: "An option that provides
binding information for pipeline state resources."

Passing a slot for the reflection isn't enough. With `options` set to `0`,
Metal leaves the slot `nil`, with `1`, it writes an `MTLComputePipelineReflection`
into it.

**`reflection`.** An out-parameter, like the `NSError **` in note 07. We pass
the address of an empty slot and Metal writes an object into it. The type
name says who owns that object:

```objc
typedef __autoreleasing MTLComputePipelineReflection * __nullable
    MTLAutoreleasedComputePipelineReflection;
```

`__autoreleasing` means the caller doesn't own it (note 03). Everything
needed from it has to be read inside the pool it came back in, before the
pool drains.

```py
reflection = c_void_p()
error = c_void_p()
pipeline = send(device, "newComputePipelineStateWithFunction:options:reflection:error:",
                function, 1, byref(reflection), byref(error),
                restype=c_void_p, argtypes=(c_void_p, c_ulong, c_void_p, c_void_p))
bindings = send(reflection.value, "bindings", restype=c_void_p)  # an NSArray
```

`bindings` is an `NSArray`: `count` gives its length and `objectAtIndex:` one
element. It needs macOS 13. The older `arguments` property is deprecated in
its favour.

## A binding

Each element conforms to the `MTLBinding` protocol (note 01), which declares:

| Property | Type | Meaning |
|---|---|---|
| `name` | `NSString` | the argument's name in the source |
| `type` | `MTLBindingType` | which argument table: buffer (`0`), threadgroup memory (`1`), texture, ... |
| `index` | `NSUInteger` | the slot: the `i` in `[[buffer(i)]]` |
| `access` | `MTLBindingAccess` | read-only (`0`), read-write (`1`), write-only (`2`) |
| `used` | `BOOL` | whether the kernel's code uses it |
| `argument` | `BOOL` | whether it's a parameter of the function |

On `used`, Apple's page: "The value is `NO` when the function declares the
binding but never uses it."

A buffer binding also conforms to `MTLBufferBinding`, which adds what it
points to:

| Property | Type | Meaning |
|---|---|---|
| `bufferDataType` | `MTLDataType` | the element type: `Float`, `Float4`, `Struct`, ... |
| `bufferDataSize` | `NSUInteger` | the element size in bytes |

On `bufferDataSize`, Apple's page: "This value is `sizeof(T)` for a parameter
such as `device T *argName`."

A threadgroup binding conforms to `MTLThreadgroupBinding` instead, with
`threadgroupMemoryDataSize` and `threadgroupMemoryAlignment`.

### `used` isn't read with `used`

This one is easy to miss in the header:

```objc
@property (readonly, getter=isUsed) BOOL used;
```

A property read is a message (note 05), and the message is the getter's
selector. Here that's `isUsed`, not `used`. A binding answers
`respondsToSelector:` with NO for `used` and YES for `isUsed`. Sending `used` is an unrecognized selector. `argument` is the same, with
`isArgument`.

## What a kernel reports

A kernel with one of everything: a scalar, an input and an output array, a
struct, an argument it never uses, a gap in the slots, and threadgroup
memory.

```metal
struct Params { float scale; uint n; };

kernel void k(constant float &alpha [[buffer(0)]],
              const device float *x  [[buffer(1)]],
              device float *y        [[buffer(2)]],
              constant Params &p     [[buffer(3)]],
              device float *unused   [[buffer(5)]],
              threadgroup float *tg  [[threadgroup(0)]],
              uint i [[thread_position_in_grid]])
{
    tg[0] = x[i];
    y[i] = alpha * tg[0] + y[i] * p.scale;
}
```

| `name` | `type` | `index` | `access` | `used` | `bufferDataType` | size |
|---|---|---|---|---|---|---|
| `alpha` | buffer | 0 | read-only | YES | `Float` | 4 |
| `x` | buffer | 1 | read-only | YES | `Float` | 4 |
| `y` | buffer | 2 | read-write | YES | `Float` | 4 |
| `p` | buffer | 3 | read-only | YES | `Struct` | 8 |
| `unused` | buffer | 5 | read-write | NO | `Float` | 4 |
| `tg` | threadgroup | 0 | read-write | YES | | 4 |

What the table shows:

- **`i` isn't there.** `[[thread_position_in_grid]]` is filled in by the GPU,
  not bound by the caller. The bindings are exactly what the caller has to supply.
- **`const device` and `constant` are read-only, `device` is read-write.** The
  kernel says which buffers a dispatch can change.
- **`unused` is listed, with `used` NO.** Declaring an argument is enough to
  get a binding.
- **Slot 4 is missing.** Slot numbers come from the source and can have gaps.
- **`tg` has its own index 0.** Threadgroup memory is a separate table from
  buffers, so `[[buffer(0)]]` and `[[threadgroup(0)]]` don't collide.
- **A struct reports only its size.** `Params` is `Struct`, 8 bytes; its
  fields are in `bufferStructType`.

### What it can't tell

**`&` from `*`.** `constant float &alpha` and `device float *x` both report a
buffer of `Float`, 4 bytes. The difference is in how the kernel reads the
slot, one value or many, and reflection doesn't report it.

**How far the kernel reads.** `bufferDataSize` is one element. Whether
`x[i]` stays inside the buffer depends on `i`, which depends on the grid and
the code. Only running the kernel tells.

## Data types

`MTLDataType` has one value per Metal type, vectors included. The scalars,
with what each reported in a kernel taking a pointer to each, and the
matching NumPy dtype. The values are from `MTLDataType.h`:

| Metal | `MTLDataType` | Value | Size | NumPy |
|---|---|---|---|---|
| `float` | `Float` | 3 | 4 | `float32` |
| `half` | `Half` | 16 | 2 | `float16` |
| `bfloat` | `BFloat` | 121 | 2 | none |
| `int` | `Int` | 29 | 4 | `int32` |
| `uint` | `UInt` | 33 | 4 | `uint32` |
| `short` | `Short` | 37 | 2 | `int16` |
| `ushort` | `UShort` | 41 | 2 | `uint16` |
| `char` | `Char` | 45 | 1 | `int8` |
| `uchar` | `UChar` | 49 | 1 | `uint8` |
| `bool` | `Bool` | 53 | 1 | `bool` |
| `long` | `Long` | 81 | 8 | `int64` |
| `ulong` | `ULong` | 85 | 8 | `uint64` |

Vectors follow their scalar: `float4` is `Float4` (6), 16 bytes; `uint2` is
`UInt2` (34), 8 bytes. A vector, a struct or a `bfloat` has no single NumPy
dtype, but its size is still known.
