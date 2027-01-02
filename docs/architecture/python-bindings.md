# Python Bindings Architecture

The `python/` package (`pyxis`) exposes both `pyxis` and `pyxis-proj` to Python 3.13+ through the PyO3 extension module `pyxis._core`.

## Zero-Copy Columnar & `copy` Semantics

- Every coordinate function and transformer method accepts either Python/NumPy scalars or array-like inputs of arbitrary shape (`1D`, `2D`, `ND`).
- **`copy=True` (default)**: Converts inputs into fresh C-contiguous `float64` NumPy arrays preserving shape, transforms them in Rust, and returns new arrays.
- **`copy=False`**: Validates that every input array is a C-contiguous, writeable `float64` `numpy.ndarray`, verifies matching shapes and non-aliasing pointers, and mutates the underlying buffers **in-place with zero copies**.
- `Transformer` and `Pipeline` pass `&mut [f64]` slices directly into `pyxis_proj`'s `CoordBatchMut` columnar path, while element-wise `pyxis` operations release the GIL (`py.detach`) and parallelize via `rayon` for large arrays.

## Exceptions & Typing

- `PyxisError(ValueError)` wraps `pyxis::PyxisError`.
- `ProjError(PyxisError)` wraps `pyxis_proj::PyxisProjError`.
- PEP 561 type checking is supported via `pyxis/py.typed`, `pyxis/_core.pyi`, and `pyxis/__init__.pyi`, with NumPy-style docstrings enforced by `ruff.toml`.
