# How a NumPy array keeps its memory alive

Sources:
- [`ndarray.base`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.base.html)
- [`sys.getrefcount`](https://docs.python.org/3/library/sys.html#sys.getrefcount)

## `base`

Every NumPy array has a `base` attribute:

> Base object if memory is from some other object.

An array that allocated its own memory has `base = None`. An array that
borrowed memory, such as a slice or `np.frombuffer(x)`, has the lender in
`base`, and `flags.owndata` is `False`.

Storing it there is an ordinary Python reference, the same as `y = x`. Python
frees an object only when nothing refers to it, so while the array exists, the
lender can't be freed.

## Watching it

`sys.getrefcount` reports how many references an object has, plus one for its
own argument:

```py
buf = Device().new_buffer(4, np.float32)
sys.getrefcount(buf)                  # 2: our variable

arr = np.asarray(buf)
sys.getrefcount(buf)                  # 3: our variable and arr.base
arr.base is buf                       # True

del arr
sys.getrefcount(buf)                  # 2: back to our variable
```

## What `np.asarray` does

1. Reads the object's `__array_interface__`: the address of its memory, a
   shape, and a dtype.
2. Builds an array over the memory at that address, without copying.
3. Stores the object in the array's `base`.
4. When the array is freed, drops `base`, and the object's count goes down.

Step 3 is what keeps the `Buffer` alive. The dict from step 1 holds the
address only, as an `int`.

## Why a bare address isn't enough

An address is just an `int`. Python tracks references between objects, not
what numbers might point to. An array built from an address has a `base` too,
but it is a ctypes array that holds only that number:

```mermaid
flowchart LR
    a1[array from asarray] -- base --> b1[Buffer] --> m1[MTLBuffer]
    a2[array from an address] -- base --> c2[ctypes array] -. only a number .-> m2[(memory)]
```

In the second case only your own variable keeps the `Buffer` alive. Once it's
gone, the `Buffer` is freed, its `Object` releases the `MTLBuffer` (note 04),
and Metal frees the memory. The array still holds the old address, which now
points at freed memory, with no error to warn you.
