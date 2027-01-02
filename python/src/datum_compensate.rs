use pyo3::prelude::*;

use crate::array::map_2_to_2;
use crate::error::pyxis_err;

#[pyclass(frozen, eq, name = "DatumCompensate")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PyDatumCompensate {
    inner: pyxis::DatumCompensate<f64>,
    hb: f64,
    radius: f64,
    x0: f64,
    y0: f64,
}

#[pymethods]
impl PyDatumCompensate {
    #[new]
    fn new(hb: f64, radius: f64, x0: f64, y0: f64) -> PyResult<Self> {
        let inner = pyxis::DatumCompensate::new(hb, radius, x0, y0).map_err(pyxis_err)?;
        Ok(Self {
            inner,
            hb,
            radius,
            x0,
            y0,
        })
    }

    #[getter]
    fn hb(&self) -> f64 { self.hb }

    #[getter]
    fn radius(&self) -> f64 { self.radius }

    #[getter]
    fn x0(&self) -> f64 { self.x0 }

    #[getter]
    fn y0(&self) -> f64 { self.y0 }

    #[pyo3(signature = (xc, yc, *, copy = true))]
    fn transform<'py>(
        &self,
        py: Python<'py>,
        xc: &Bound<'py, PyAny>,
        yc: &Bound<'py, PyAny>,
        copy: bool,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let proc_ = self.inner;
        map_2_to_2(py, xc, yc, copy, move |x, y| proc_.transform(x, y))
    }

    #[pyo3(signature = (x, y, *, copy = true))]
    fn inverse<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        y: &Bound<'py, PyAny>,
        copy: bool,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let proc_ = self.inner;
        map_2_to_2(py, x, y, copy, move |px, py_| proc_.inverse(px, py_))
    }

    fn __repr__(&self) -> String {
        format!(
            "DatumCompensate(hb={}, radius={}, x0={}, y0={})",
            self.hb, self.radius, self.x0, self.y0
        )
    }
}

#[pyfunction]
#[pyo3(signature = (xc, yc, hb, radius, x0, y0, *, copy = true))]
#[allow(clippy::too_many_arguments)]
pub fn datum_compensate<'py>(
    py: Python<'py>,
    xc: &Bound<'py, PyAny>,
    yc: &Bound<'py, PyAny>,
    hb: f64,
    radius: f64,
    x0: f64,
    y0: f64,
    copy: bool,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let proc_ = pyxis::DatumCompensate::new(hb, radius, x0, y0).map_err(pyxis_err)?;
    map_2_to_2(py, xc, yc, copy, move |x, y| proc_.transform(x, y))
}
