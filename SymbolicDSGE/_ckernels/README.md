# Native numeric kernels for SymbolicDSGE

`_ckernels` is the kernel collection supplying all intensive numeric routines for Python modules.
Kernels are written in C and backed by a set of primitives in `_common`. The I/O layer connecting kernels to Python is written in Cython and the use of the CPython API is limited to the rare `PyMem` and `PyCapsule` calls.

## Tips, guidelines, and conventions

Memory management is exclusively handled in Cython and buffers are passed to C as pointers into a memoryview's buffer. This is the only strict convention applying to the whole of `_ckernels`. It removes the buffer lifecycle and allocation error handling concerns from C and the resulting numerical code is often OS/arch portable by design.

The floating point optimization flags we use do not guarantee IEEE 754 compliance. A bug on one architecture showed that arithmetic does not reliably propagate NaNs ([#771](https://github.com/SymbolicDSGE/SymbolicDSGE/issues/771)). Therefore it is strongly recommended to use explicit `isfinite` checks where NaNs are possible.

## Common primitives

`sdsge_common.h` and `sdsge_linalg.{c,h}` are the primary blocks of `_common`. The former contains shared types, macros, and utilities; while the latter houses the linear algebra (LA) routines with BLAS/LAPACK fallbacks. `_common` is built as a static library and linked into every extension in `_ckernels` by default.

__Common types:__ Aliases for all signed/unsigned integer types use `{i/u}{8/16/32/64}`, floating point types similarly use `f{32/64}`. Native code generally sticks to `f64` and `i64`.
Additionally, we define an `arena_size` type for communicating the scratch buffer requirements of a kernel to the Cython layer.
The type stores element counts for floating point and integer scratch. Allocation is then made in one contiguous buffer per type and passed to C as a pointer. Utilities for making, adding, and finding the maximum of `arena_size`-s are provided in `sdsge_common.h`.

__Linear algebra:__ It's best to use routines from `sdsge_linalg` where possible. This makes sure the BLAS and LAPACK fallback thresholds (in `_common/sdsge_tune.h`) are incorporated into the kernel and throughput doesn't deteriorate with increasing problem size. Adding a new LA routine to `sdsge_linalg` is allowed, and preferred if a general LA routine is in need and missing. The aforementioned BLAS/LAPACK fallbacks are tuned by measuring the crossover point between the hand-written and dispatched kernels. For an initial addition, you need not conduct this measurement. Adding the kernel with an accompanying `TODO` comment is completely reasonable.

## Cython

Cython prepares the inputs for C kernels and gathers the outputs. `numpy` is used to back the memoryviews and to validate that an incoming input argument is suitable for the kernels (C-order, contiguous, correct dtype, ...) alongside size and shape checks. In general it is best to avoid complicated control flow in Cython, however some places require choosing between elaborate entry points and blobs of duplicated code. There's no strict rule here, but in general, having a buffer's origin and end-of-life easily readable is preferable for debugging and maintenance.

> [!WARNING]
> __Cross-frame Cython allocations and use-after-free__
>
> `numpy`-backed buffers are deallocated when their last owning reference is released.
> Raw C pointers do not keep the underlying allocation alive.
>
> Therefore this pattern is invalid:
>
> ```cython
> cdef void alloc_my_struct(my_struct *cstruct):
>     cdef double[::1] buf = np.empty(100, dtype=np.float64)
>     cstruct.buf = &buf[0]  # (1)
>
> def compute():
>     cdef my_struct cstruct
>     alloc_my_struct(&cstruct)
>     with nogil:
>         cfunc(&cstruct)  # (2)
> ```
>
> 1. `buf` is a local `memoryview` that keeps the underlying `numpy` array alive inside the frame of `alloc_my_struct`. The struct only stores a raw pointer, which does not count as a reference to the underlying `numpy` array. Upon return from `alloc_my_struct`, the `memoryview` is released and the `numpy` array is deallocated.
> 2. `cstruct.buf` is now a dangling pointer and dereferencing it in C is undefined behavior and may stay completely silent while producing incorrect results.
>
> If you allocate buffers in a helper function, ensure that an owning reference survives for the entire duration of their use. One way to achieve this is to maintain a list of `memoryview`s in the calling frame:
>
> ```cython
> cdef void alloc_my_struct(my_struct *cstruct, list keepalive):
>     cdef double[::1] buf = np.empty(100, dtype=np.float64)
>     keepalive.append(buf)  # (1)
>     cstruct.buf = &buf[0]
>
> def compute():
>     cdef my_struct cstruct
>     keepalive = []
>     alloc_my_struct(&cstruct, keepalive)
>     with nogil:
>         cfunc(&cstruct)  # (2)
> ```
>
> 1. `keepalive` stores a reference to the `memoryview` and keeps the underlying buffer alive. The helper can now return freely.
> 2. `cstruct.buf` is a valid pointer and can be dereferenced safely in C.

## Package dependencies and OpenMP

Packages in `_ckernels` do not communicate with each other at build time by default. Instead, we exclusively declare the C sources' inter-package dependencies in `setup.py` via the `_EXTRA_DEPS` dictionary. Similarly, OpenMP does not reach all packages by default. The `_OPENMP_OWNERS` set declares the specific packages that use it. For example, `estimation` requires a broad set of capabilities. It depends on `core`, `kalman`, `optim`, and `rng`. It also needs OpenMP for parallelizing MCMC chains. Therefore, the `estimation` dependency structure is declared as follows in `setup.py`:

```python
_EXTRA_DEPS = {
    ...,
    "estimation": ["core", "kalman", "optim", "rng"],
    ...,
}
_OPENMP_OWNERS = {..., "estimation", ...}
```

## Layout

`setup.py` matches files with patterns; changes and new files will be automatically discovered. Cython files carry leading underscores and are compiled into modules. The generated C files inherit the name and the leading underscore. Therefore, any C file not carrying the underscore is considered hand-written. Conversely, hand-written C must not start with an underscore: `setup.py` leaves such a file out of the build, and git ignores it. An extension and C pair example is represented as such in the file system:

```text
_ckernels/
    core/
        __init__.py
        _core.pyx    # Extension
        _core.pxd    # [optional] Cython declarations
        _core.pyi    # Type hints for exported functions
        core.c       # Hand-written C
        core.h       # Hand-written C header
```

## Tests

The test suite (`./tests`) contains a `ckernels` subdirectory where bare kernel tests often reside. The C source is tested through the Cython exports that make it accessible to Python. Consequently, the tests exercise Cython and C together. Some tests, for example parity tests against goldens, may use kernel entries outside of the `ckernels` tests.
