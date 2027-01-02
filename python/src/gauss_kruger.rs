use pyo3::prelude::*;

use crate::array::map_2_to_2;
use crate::ellipsoid::PyEllipsoid;
use crate::error::pyxis_err;

#[pyclass(frozen, name = "ProjectionResult")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PyProjectionResult {
    inner: pyxis::ProjectionResult<f64>,
}

#[pymethods]
impl PyProjectionResult {
    #[getter]
    fn easting(&self) -> f64 { self.inner.easting }

    #[getter]
    fn northing(&self) -> f64 { self.inner.northing }

    #[getter]
    fn convergence(&self) -> f64 { self.inner.convergence }

    #[getter]
    fn scale(&self) -> f64 { self.inner.scale }

    fn __repr__(&self) -> String {
        format!(
            "ProjectionResult(easting={}, northing={}, convergence={}, scale={})",
            self.inner.easting, self.inner.northing, self.inner.convergence, self.inner.scale
        )
    }
}

#[pyclass(frozen, eq, name = "GaussKruger")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PyGaussKruger {
    inner: pyxis::GaussKruger<f64>,
}

#[pymethods]
impl PyGaussKruger {
    #[new]
    #[pyo3(signature = (ellipsoid, central_meridian_deg, false_easting = 500_000.0, false_northing = 0.0, scale_factor = 1.0))]
    fn new(
        ellipsoid: &PyEllipsoid,
        central_meridian_deg: f64,
        false_easting: f64,
        false_northing: f64,
        scale_factor: f64,
    ) -> PyResult<Self> {
        let inner = pyxis::GaussKruger::with_scale(
            ellipsoid.inner,
            central_meridian_deg,
            false_easting,
            false_northing,
            scale_factor,
        )
        .map_err(pyxis_err)?;
        Ok(Self { inner })
    }

    #[classmethod]
    #[pyo3(signature = (ellipsoid, zone, *, with_zone_prefix = false))]
    fn zone_3deg(
        _cls: &Bound<'_, pyo3::types::PyType>,
        ellipsoid: &PyEllipsoid,
        zone: u16,
        with_zone_prefix: bool,
    ) -> PyResult<Self> {
        let inner = pyxis::GaussKruger::zone_3deg(ellipsoid.inner, zone, with_zone_prefix)
            .map_err(pyxis_err)?;
        Ok(Self { inner })
    }

    #[classmethod]
    #[pyo3(signature = (ellipsoid, zone, *, with_zone_prefix = false))]
    fn zone_6deg(
        _cls: &Bound<'_, pyo3::types::PyType>,
        ellipsoid: &PyEllipsoid,
        zone: u16,
        with_zone_prefix: bool,
    ) -> PyResult<Self> {
        let inner = pyxis::GaussKruger::zone_6deg(ellipsoid.inner, zone, with_zone_prefix)
            .map_err(pyxis_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn ellipsoid(&self) -> PyEllipsoid {
        PyEllipsoid {
            inner: *self.inner.ellipsoid(),
        }
    }

    #[getter]
    fn central_meridian_deg(&self) -> f64 { self.inner.central_meridian_deg() }

    #[getter]
    fn false_easting(&self) -> f64 { self.inner.false_easting() }

    #[getter]
    fn false_northing(&self) -> f64 { self.inner.false_northing() }

    #[getter]
    fn scale_factor(&self) -> f64 { self.inner.scale_factor() }

    #[pyo3(signature = (lon, lat, *, copy = true))]
    fn forward<'py>(
        &self,
        py: Python<'py>,
        lon: &Bound<'py, PyAny>,
        lat: &Bound<'py, PyAny>,
        copy: bool,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let gk = self.inner;
        map_2_to_2(py, lon, lat, copy, move |x, y| gk.forward(x, y))
    }

    #[pyo3(signature = (easting, northing, *, copy = true))]
    fn inverse<'py>(
        &self,
        py: Python<'py>,
        easting: &Bound<'py, PyAny>,
        northing: &Bound<'py, PyAny>,
        copy: bool,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let gk = self.inner;
        map_2_to_2(py, easting, northing, copy, move |e, n| gk.inverse(e, n))
    }

    fn forward_with_factors(&self, lon: f64, lat: f64) -> PyProjectionResult {
        PyProjectionResult {
            inner: self.inner.forward_with_factors(lon, lat),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "GaussKruger(central_meridian_deg={}, false_easting={}, false_northing={}, scale_factor={})",
            self.inner.central_meridian_deg(),
            self.inner.false_easting(),
            self.inner.false_northing(),
            self.inner.scale_factor()
        )
    }
}

#[pyfunction]
pub fn zone_from_lon_3deg(lon_deg: f64) -> u16 { pyxis::zone_from_lon_3deg(lon_deg) }

#[pyfunction]
pub fn zone_from_lon_6deg(lon_deg: f64) -> u16 { pyxis::zone_from_lon_6deg(lon_deg) }
