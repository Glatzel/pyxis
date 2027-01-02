use numpy::{PyArrayDyn, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyModule};
use rayon::prelude::*;

pub const PARALLEL_THRESHOLD: usize = 4096;

pub enum BufferOrScalar<'py> {
    Scalar(f64),
    Array(Bound<'py, PyArrayDyn<f64>>),
}

pub fn extract_input<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    copy: bool,
) -> PyResult<BufferOrScalar<'py>> {
    if let Ok(val) = obj.extract::<f64>() {
        return Ok(BufferOrScalar::Scalar(val));
    }

    if !copy {
        let arr = obj.cast::<PyArrayDyn<f64>>().map_err(|_| {
            PyTypeError::new_err("copy=False requires a C-contiguous, writeable float64 numpy.ndarray")
        })?;
        if !arr.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "copy=False requires C-contiguous float64 numpy.ndarray",
            ));
        }
        // Validate writeability via numpy flags
        let flags = arr.getattr("flags")?;
        let writeable: bool = flags.getattr("writeable")?.extract()?;
        if !writeable {
            return Err(PyValueError::new_err(
                "copy=False requires a writeable numpy.ndarray",
            ));
        }
        return Ok(BufferOrScalar::Array(arr.clone()));
    }

    let np = PyModule::import(py, "numpy")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", np.getattr("float64")?)?;
    kwargs.set_item("order", "C")?;
    kwargs.set_item("copy", true)?;
    let arr_obj = np.call_method("array", (obj,), Some(&kwargs))?;
    let arr = arr_obj.cast_into::<PyArrayDyn<f64>>().map_err(|_| {
        PyTypeError::new_err("input must be a float or array-like of floats")
    })?;
    if arr.ndim() == 0 {
        let val: f64 = arr.getattr("item")?.call0()?.extract()?;
        return Ok(BufferOrScalar::Scalar(val));
    }
    Ok(BufferOrScalar::Array(arr))
}

pub fn ensure_distinct_ptrs(ptrs: &[usize]) -> PyResult<()> {
    for i in 0..ptrs.len() {
        for j in (i + 1)..ptrs.len() {
            if ptrs[i] == ptrs[j] {
                return Err(PyValueError::new_err(
                    "copy=False inputs must not alias the same array",
                ));
            }
        }
    }
    Ok(())
}

pub fn map_1_to_1<'py, F>(
    py: Python<'py>,
    x_obj: &Bound<'py, PyAny>,
    copy: bool,
    f: F,
) -> PyResult<Py<PyAny>>
where
    F: Fn(f64) -> f64 + Sync + Send,
{
    match extract_input(py, x_obj, copy)? {
        BufferOrScalar::Scalar(x) => Ok(f(x).into_pyobject(py)?.into_any().unbind()),
        BufferOrScalar::Array(arr) => {
            let slice = unsafe { arr.as_slice_mut() }
                .map_err(|_| PyValueError::new_err("array must be C-contiguous"))?;
            py.detach(|| {
                if slice.len() >= PARALLEL_THRESHOLD {
                    slice.par_iter_mut().for_each(|v| *v = f(*v));
                } else {
                    for v in slice.iter_mut() {
                        *v = f(*v);
                    }
                }
            });
            Ok(arr.into_any().unbind())
        }
    }
}

pub fn map_2_to_2<'py, F>(
    py: Python<'py>,
    x_obj: &Bound<'py, PyAny>,
    y_obj: &Bound<'py, PyAny>,
    copy: bool,
    f: F,
) -> PyResult<(Py<PyAny>, Py<PyAny>)>
where
    F: Fn(f64, f64) -> (f64, f64) + Sync + Send,
{
    match (extract_input(py, x_obj, copy)?, extract_input(py, y_obj, copy)?) {
        (BufferOrScalar::Scalar(x), BufferOrScalar::Scalar(y)) => {
            let (ox, oy) = f(x, y);
            Ok((
                ox.into_pyobject(py)?.into_any().unbind(),
                oy.into_pyobject(py)?.into_any().unbind(),
            ))
        }
        (BufferOrScalar::Array(x_arr), BufferOrScalar::Array(y_arr)) => {
            if x_arr.shape() != y_arr.shape() {
                return Err(PyValueError::new_err(format!(
                    "mismatched array shapes: {:?} vs {:?}",
                    x_arr.shape(),
                    y_arr.shape()
                )));
            }
            if !copy {
                ensure_distinct_ptrs(&[x_arr.data() as usize, y_arr.data() as usize])?;
            }
            let xs = unsafe { x_arr.as_slice_mut() }
                .map_err(|_| PyValueError::new_err("x array must be C-contiguous"))?;
            let ys = unsafe { y_arr.as_slice_mut() }
                .map_err(|_| PyValueError::new_err("y array must be C-contiguous"))?;
            py.detach(|| {
                if xs.len() >= PARALLEL_THRESHOLD {
                    xs.par_iter_mut().zip(ys.par_iter_mut()).for_each(|(x, y)| {
                        (*x, *y) = f(*x, *y);
                    });
                } else {
                    for (x, y) in xs.iter_mut().zip(ys.iter_mut()) {
                        (*x, *y) = f(*x, *y);
                    }
                }
            });
            Ok((x_arr.into_any().unbind(), y_arr.into_any().unbind()))
        }
        _ => Err(PyTypeError::new_err(
            "x and y must both be scalars or both be arrays",
        )),
    }
}

pub fn map_3_to_3<'py, F>(
    py: Python<'py>,
    x_obj: &Bound<'py, PyAny>,
    y_obj: &Bound<'py, PyAny>,
    z_obj: &Bound<'py, PyAny>,
    copy: bool,
    f: F,
) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyAny>)>
where
    F: Fn(f64, f64, f64) -> PyResult<(f64, f64, f64)> + Sync + Send,
{
    match (
        extract_input(py, x_obj, copy)?,
        extract_input(py, y_obj, copy)?,
        extract_input(py, z_obj, copy)?,
    ) {
        (
            BufferOrScalar::Scalar(x),
            BufferOrScalar::Scalar(y),
            BufferOrScalar::Scalar(z),
        ) => {
            let (ox, oy, oz) = f(x, y, z)?;
            Ok((
                ox.into_pyobject(py)?.into_any().unbind(),
                oy.into_pyobject(py)?.into_any().unbind(),
                oz.into_pyobject(py)?.into_any().unbind(),
            ))
        }
        (
            BufferOrScalar::Array(x_arr),
            BufferOrScalar::Array(y_arr),
            BufferOrScalar::Array(z_arr),
        ) => {
            if x_arr.shape() != y_arr.shape() || x_arr.shape() != z_arr.shape() {
                return Err(PyValueError::new_err(format!(
                    "mismatched array shapes: {:?}, {:?}, {:?}",
                    x_arr.shape(),
                    y_arr.shape(),
                    z_arr.shape()
                )));
            }
            if !copy {
                ensure_distinct_ptrs(&[
                    x_arr.data() as usize,
                    y_arr.data() as usize,
                    z_arr.data() as usize,
                ])?;
            }
            let xs = unsafe { x_arr.as_slice_mut() }
                .map_err(|_| PyValueError::new_err("x array must be C-contiguous"))?;
            let ys = unsafe { y_arr.as_slice_mut() }
                .map_err(|_| PyValueError::new_err("y array must be C-contiguous"))?;
            let zs = unsafe { z_arr.as_slice_mut() }
                .map_err(|_| PyValueError::new_err("z array must be C-contiguous"))?;
            py.detach(|| -> PyResult<()> {
                if xs.len() >= PARALLEL_THRESHOLD {
                    xs.par_iter_mut()
                        .zip(ys.par_iter_mut())
                        .zip(zs.par_iter_mut())
                        .try_for_each(|((x, y), z)| -> PyResult<()> {
                            (*x, *y, *z) = f(*x, *y, *z)?;
                            Ok(())
                        })?;
                } else {
                    for ((x, y), z) in xs.iter_mut().zip(ys.iter_mut()).zip(zs.iter_mut()) {
                        (*x, *y, *z) = f(*x, *y, *z)?;
                    }
                }
                Ok(())
            })?;
            Ok((
                x_arr.into_any().unbind(),
                y_arr.into_any().unbind(),
                z_arr.into_any().unbind(),
            ))
        }
        _ => Err(PyTypeError::new_err(
            "x, y, and z must all be scalars or all be arrays",
        )),
    }
}

pub fn map_1_to_3<'py, F>(
    py: Python<'py>,
    x_obj: &Bound<'py, PyAny>,
    f: F,
) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyAny>)>
where
    F: Fn(f64) -> (f64, f64, f64) + Sync + Send,
{
    match extract_input(py, x_obj, true)? {
        BufferOrScalar::Scalar(x) => {
            let (a, b, c) = f(x);
            Ok((
                a.into_pyobject(py)?.into_any().unbind(),
                b.into_pyobject(py)?.into_any().unbind(),
                c.into_pyobject(py)?.into_any().unbind(),
            ))
        }
        BufferOrScalar::Array(arr) => {
            let shape = arr.shape().to_vec();
            let a_arr = PyArrayDyn::<f64>::zeros(py, shape.as_slice(), false);
            let b_arr = PyArrayDyn::<f64>::zeros(py, shape.as_slice(), false);
            let c_arr = PyArrayDyn::<f64>::zeros(py, shape.as_slice(), false);
            let src = unsafe { arr.as_slice() }
                .map_err(|_| PyValueError::new_err("array must be C-contiguous"))?;
            let as_ = unsafe { a_arr.as_slice_mut() }
                .map_err(|_| PyValueError::new_err("array must be C-contiguous"))?;
            let bs_ = unsafe { b_arr.as_slice_mut() }
                .map_err(|_| PyValueError::new_err("array must be C-contiguous"))?;
            let cs_ = unsafe { c_arr.as_slice_mut() }
                .map_err(|_| PyValueError::new_err("array must be C-contiguous"))?;
            py.detach(|| {
                if src.len() >= PARALLEL_THRESHOLD {
                    src.par_iter()
                        .zip(as_.par_iter_mut())
                        .zip(bs_.par_iter_mut())
                        .zip(cs_.par_iter_mut())
                        .for_each(|(((x, a), b), c)| {
                            (*a, *b, *c) = f(*x);
                        });
                } else {
                    for (((x, a), b), c) in src
                        .iter()
                        .zip(as_.iter_mut())
                        .zip(bs_.iter_mut())
                        .zip(cs_.iter_mut())
                    {
                        (*a, *b, *c) = f(*x);
                    }
                }
            });
            Ok((
                a_arr.into_any().unbind(),
                b_arr.into_any().unbind(),
                c_arr.into_any().unbind(),
            ))
        }
    }
}

pub fn map_3_to_1<'py, F>(
    py: Python<'py>,
    x_obj: &Bound<'py, PyAny>,
    y_obj: &Bound<'py, PyAny>,
    z_obj: &Bound<'py, PyAny>,
    f: F,
) -> PyResult<Py<PyAny>>
where
    F: Fn(f64, f64, f64) -> f64 + Sync + Send,
{
    match (
        extract_input(py, x_obj, true)?,
        extract_input(py, y_obj, true)?,
        extract_input(py, z_obj, true)?,
    ) {
        (
            BufferOrScalar::Scalar(x),
            BufferOrScalar::Scalar(y),
            BufferOrScalar::Scalar(z),
        ) => Ok(f(x, y, z).into_pyobject(py)?.into_any().unbind()),
        (
            BufferOrScalar::Array(x_arr),
            BufferOrScalar::Array(y_arr),
            BufferOrScalar::Array(z_arr),
        ) => {
            if x_arr.shape() != y_arr.shape() || x_arr.shape() != z_arr.shape() {
                return Err(PyValueError::new_err(format!(
                    "mismatched array shapes: {:?}, {:?}, {:?}",
                    x_arr.shape(),
                    y_arr.shape(),
                    z_arr.shape()
                )));
            }
            let xs = unsafe { x_arr.as_slice_mut() }
                .map_err(|_| PyValueError::new_err("x array must be C-contiguous"))?;
            let ys = unsafe { y_arr.as_slice() }
                .map_err(|_| PyValueError::new_err("y array must be C-contiguous"))?;
            let zs = unsafe { z_arr.as_slice() }
                .map_err(|_| PyValueError::new_err("z array must be C-contiguous"))?;
            py.detach(|| {
                if xs.len() >= PARALLEL_THRESHOLD {
                    xs.par_iter_mut()
                        .zip(ys.par_iter())
                        .zip(zs.par_iter())
                        .for_each(|((x, y), z)| {
                            *x = f(*x, *y, *z);
                        });
                } else {
                    for ((x, y), z) in xs.iter_mut().zip(ys.iter()).zip(zs.iter()) {
                        *x = f(*x, *y, *z);
                    }
                }
            });
            Ok(x_arr.into_any().unbind())
        }
        _ => Err(PyTypeError::new_err(
            "x, y, and z must all be scalars or all be arrays",
        )),
    }
}
