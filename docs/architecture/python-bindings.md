# Python Bindings Architecture

The `python/` package (`pyxis`) exposes `pyxis`, `pyxis-fit`, and `pyxis-proj` to Python 3.13+ through the PyO3 extension module `pyxis._core`.

## Submodule-Only Package Root

- The package root (`pyxis`) exports only submodules (`angle`, `crypto`, `geodetic`, `migrate`, `proj`, `residuals`, `space`) and exception classes (`PyxisError`, `ProjError`, `FitError`).
- All APIs are accessed through their submodule (for example `pyxis.geodetic.Ellipsoid`, `pyxis.proj.Transformer`, `pyxis.residuals.fit_helmert7`, and `pyxis.angle.angle_to_dms`).
- Python modules are thin typed wrappers with no computational logic; all numerical routines execute in Rust (`pyxis`, `pyxis-fit`, and `pyxis-proj`).

## Zero-Copy Columnar & `copy` Semantics

- Every coordinate function and transformer method accepts either Python/NumPy scalars or array-like inputs of arbitrary shape (`1D`, `2D`, `ND`).
- **`copy=True` (default)**: Converts inputs into fresh C-contiguous `float64` NumPy arrays preserving shape, transforms them in Rust, and returns new arrays.
- **`copy=False`**: Validates that every input array is a C-contiguous, writeable `float64` `numpy.ndarray`, verifies matching shapes and non-aliasing pointers, and mutates the underlying buffers **in-place with zero copies**.
- `Transformer` and `Pipeline` pass `&mut [f64]` slices directly into `pyxis_proj`'s `CoordBatchMut` columnar path, while element-wise `pyxis` operations and `pyxis-fit` least-squares solves release the GIL (`py.detach`) and parallelize element-wise loops via `rayon` for large arrays.

## Exceptions & Typing

- `PyxisError(ValueError)` wraps `pyxis::PyxisError`.
- `ProjError(PyxisError)` wraps `pyxis_proj::PyxisProjError`.
- `FitError(PyxisError)` wraps `pyxis_fit::FitError`.
- PEP 561 type checking is supported via `pyxis/py.typed`, `pyxis/_core.pyi`, and `pyxis/__init__.pyi`, with NumPy-style docstrings enforced by `ruff.toml`.
