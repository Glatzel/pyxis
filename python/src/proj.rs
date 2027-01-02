use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use numpy::{PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyxis_proj::{Coord4D, CoordBatchMut, Pipeline, Transformer, registry};

use crate::array::{BufferOrScalar, ensure_distinct_ptrs, extract_input};
use crate::error::proj_err;

#[allow(clippy::too_many_arguments)]
fn run_pipeline<'py>(
    py: Python<'py>,
    pipe: &Pipeline,
    inv: bool,
    x_obj: &Bound<'py, PyAny>,
    y_obj: &Bound<'py, PyAny>,
    z_obj: Option<&Bound<'py, PyAny>>,
    t_obj: Option<&Bound<'py, PyAny>>,
    copy: bool,
) -> PyResult<Py<PyAny>> {
    let bx = extract_input(py, x_obj, copy)?;
    let by = extract_input(py, y_obj, copy)?;
    let bz = z_obj.map(|o| extract_input(py, o, copy)).transpose()?;
    let bt = t_obj.map(|o| extract_input(py, o, copy)).transpose()?;

    match (bx, by, bz, bt) {
        (BufferOrScalar::Scalar(x), BufferOrScalar::Scalar(y), None, None) => {
            let c = Coord4D::xy(x, y);
            let out = if inv {
                pipe.inverse(c)
            } else {
                pipe.transform(c)
            }
            .map_err(proj_err)?;
            Ok((out.x, out.y).into_pyobject(py)?.into_any().unbind())
        }
        (
            BufferOrScalar::Scalar(x),
            BufferOrScalar::Scalar(y),
            Some(BufferOrScalar::Scalar(z)),
            None,
        ) => {
            let c = Coord4D::xyz(x, y, z);
            let out = if inv {
                pipe.inverse(c)
            } else {
                pipe.transform(c)
            }
            .map_err(proj_err)?;
            Ok((out.x, out.y, out.z).into_pyobject(py)?.into_any().unbind())
        }
        (
            BufferOrScalar::Scalar(x),
            BufferOrScalar::Scalar(y),
            Some(BufferOrScalar::Scalar(z)),
            Some(BufferOrScalar::Scalar(t)),
        ) => {
            let c = Coord4D::xyzt(x, y, z, t);
            let out = if inv {
                pipe.inverse(c)
            } else {
                pipe.transform(c)
            }
            .map_err(proj_err)?;
            Ok((out.x, out.y, out.z, out.t)
                .into_pyobject(py)?
                .into_any()
                .unbind())
        }
        (BufferOrScalar::Array(xa), BufferOrScalar::Array(ya), None, None) => {
            if xa.shape() != ya.shape() {
                return Err(PyValueError::new_err(format!(
                    "mismatched array shapes: {:?} vs {:?}",
                    xa.shape(),
                    ya.shape()
                )));
            }
            if !copy {
                ensure_distinct_ptrs(&[xa.data() as usize, ya.data() as usize])?;
            }
            let xs = unsafe { xa.as_slice_mut() }
                .map_err(|_| PyValueError::new_err("x array must be C-contiguous"))?;
            let ys = unsafe { ya.as_slice_mut() }
                .map_err(|_| PyValueError::new_err("y array must be C-contiguous"))?;
            py.detach(|| {
                let mut batch = CoordBatchMut::new_2d(xs, ys).map_err(proj_err)?;
                if inv {
                    pipe.inverse_mut(&mut batch)
                } else {
                    pipe.transform_mut(&mut batch)
                }
                .map_err(proj_err)
            })?;
            Ok((xa, ya).into_pyobject(py)?.into_any().unbind())
        }
        (
            BufferOrScalar::Array(xa),
            BufferOrScalar::Array(ya),
            Some(BufferOrScalar::Array(za)),
            None,
        ) => {
            if xa.shape() != ya.shape() || xa.shape() != za.shape() {
                return Err(PyValueError::new_err(
                    "mismatched array shapes across x, y, z",
                ));
            }
            if !copy {
                ensure_distinct_ptrs(&[
                    xa.data() as usize,
                    ya.data() as usize,
                    za.data() as usize,
                ])?;
            }
            let xs = unsafe { xa.as_slice_mut() }
                .map_err(|_| PyValueError::new_err("x array must be C-contiguous"))?;
            let ys = unsafe { ya.as_slice_mut() }
                .map_err(|_| PyValueError::new_err("y array must be C-contiguous"))?;
            let zs = unsafe { za.as_slice_mut() }
                .map_err(|_| PyValueError::new_err("z array must be C-contiguous"))?;
            py.detach(|| {
                let mut batch = CoordBatchMut::new_3d(xs, ys, zs).map_err(proj_err)?;
                if inv {
                    pipe.inverse_mut(&mut batch)
                } else {
                    pipe.transform_mut(&mut batch)
                }
                .map_err(proj_err)
            })?;
            Ok((xa, ya, za).into_pyobject(py)?.into_any().unbind())
        }
        (
            BufferOrScalar::Array(xa),
            BufferOrScalar::Array(ya),
            Some(BufferOrScalar::Array(za)),
            Some(BufferOrScalar::Array(ta)),
        ) => {
            if xa.shape() != ya.shape() || xa.shape() != za.shape() || xa.shape() != ta.shape() {
                return Err(PyValueError::new_err(
                    "mismatched array shapes across x, y, z, t",
                ));
            }
            if !copy {
                ensure_distinct_ptrs(&[
                    xa.data() as usize,
                    ya.data() as usize,
                    za.data() as usize,
                    ta.data() as usize,
                ])?;
            }
            let xs = unsafe { xa.as_slice_mut() }
                .map_err(|_| PyValueError::new_err("x array must be C-contiguous"))?;
            let ys = unsafe { ya.as_slice_mut() }
                .map_err(|_| PyValueError::new_err("y array must be C-contiguous"))?;
            let zs = unsafe { za.as_slice_mut() }
                .map_err(|_| PyValueError::new_err("z array must be C-contiguous"))?;
            let ts = unsafe { ta.as_slice_mut() }
                .map_err(|_| PyValueError::new_err("t array must be C-contiguous"))?;
            py.detach(|| {
                let mut batch = CoordBatchMut::new_4d(xs, ys, zs, ts).map_err(proj_err)?;
                if inv {
                    pipe.inverse_mut(&mut batch)
                } else {
                    pipe.transform_mut(&mut batch)
                }
                .map_err(proj_err)
            })?;
            Ok((xa, ya, za, ta).into_pyobject(py)?.into_any().unbind())
        }
        _ => Err(PyTypeError::new_err(
            "coordinate components must all be scalars or all be arrays, and t requires z",
        )),
    }
}

#[pyclass(frozen, eq, name = "Transformer")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyTransformer {
    src: String,
    dst: String,
    always_xy: bool,
    inner: Transformer,
}

#[pymethods]
impl PyTransformer {
    #[classmethod]
    #[pyo3(signature = (src, dst, *, always_xy = false))]
    fn from_crs(
        _cls: &Bound<'_, pyo3::types::PyType>,
        src: &str,
        dst: &str,
        always_xy: bool,
    ) -> PyResult<Self> {
        let t = Transformer::from_crs(src, dst)
            .and_then(|t| t.always_xy(always_xy))
            .map_err(proj_err)?;
        Ok(Self {
            src: src.to_string(),
            dst: dst.to_string(),
            always_xy,
            inner: t,
        })
    }

    #[getter]
    fn src_crs(&self) -> &str { &self.src }

    #[getter]
    fn dst_crs(&self) -> &str { &self.dst }

    #[getter]
    fn always_xy(&self) -> bool { self.always_xy }

    #[pyo3(signature = (x, y, z = None, t = None, *, copy = true))]
    #[allow(clippy::too_many_arguments)]
    fn transform<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        y: &Bound<'py, PyAny>,
        z: Option<&Bound<'py, PyAny>>,
        t: Option<&Bound<'py, PyAny>>,
        copy: bool,
    ) -> PyResult<Py<PyAny>> {
        run_pipeline(py, self.inner.pipeline(), false, x, y, z, t, copy)
    }

    #[pyo3(signature = (x, y, z = None, t = None, *, copy = true))]
    #[allow(clippy::too_many_arguments)]
    fn inverse<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        y: &Bound<'py, PyAny>,
        z: Option<&Bound<'py, PyAny>>,
        t: Option<&Bound<'py, PyAny>>,
        copy: bool,
    ) -> PyResult<Py<PyAny>> {
        run_pipeline(py, self.inner.pipeline(), true, x, y, z, t, copy)
    }

    fn __hash__(&self) -> u64 {
        let mut h = DefaultHasher::new();
        self.inner.hash(&mut h);
        h.finish()
    }

    fn __repr__(&self) -> String {
        format!(
            "Transformer(src_crs={:?}, dst_crs={:?}, always_xy={})",
            self.src, self.dst, self.always_xy
        )
    }
}

#[pyclass(frozen, name = "Pipeline")]
#[derive(Debug, Clone)]
pub struct PyPipeline {
    spec: String,
    inner: Pipeline,
}

#[pymethods]
impl PyPipeline {
    #[classmethod]
    fn from_proj_str(_cls: &Bound<'_, pyo3::types::PyType>, proj_str: &str) -> PyResult<Self> {
        let inner = Pipeline::from_proj_str(proj_str).map_err(proj_err)?;
        Ok(Self {
            spec: proj_str.to_string(),
            inner,
        })
    }

    #[pyo3(signature = (x, y, z = None, t = None, *, copy = true))]
    #[allow(clippy::too_many_arguments)]
    fn transform<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        y: &Bound<'py, PyAny>,
        z: Option<&Bound<'py, PyAny>>,
        t: Option<&Bound<'py, PyAny>>,
        copy: bool,
    ) -> PyResult<Py<PyAny>> {
        run_pipeline(py, &self.inner, false, x, y, z, t, copy)
    }

    #[pyo3(signature = (x, y, z = None, t = None, *, copy = true))]
    #[allow(clippy::too_many_arguments)]
    fn inverse<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        y: &Bound<'py, PyAny>,
        z: Option<&Bound<'py, PyAny>>,
        t: Option<&Bound<'py, PyAny>>,
        copy: bool,
    ) -> PyResult<Py<PyAny>> {
        run_pipeline(py, &self.inner, true, x, y, z, t, copy)
    }

    fn __len__(&self) -> usize { self.inner.steps().len() }

    fn __repr__(&self) -> String { format!("Pipeline({:?})", self.spec) }
}

#[pyfunction]
pub fn supported_operations() -> Vec<&'static str> {
    registry::operations().iter().map(|m| m.id).collect()
}

#[pyfunction]
pub fn supported_ellipsoids() -> Vec<&'static str> {
    registry::ellipsoids().iter().map(|e| e.id).collect()
}

#[pyfunction]
pub fn supported_units() -> Vec<&'static str> { registry::units().iter().map(|u| u.id).collect() }

#[pyfunction]
pub fn supported_prime_meridians() -> Vec<&'static str> {
    registry::prime_meridians().iter().map(|p| p.id).collect()
}
