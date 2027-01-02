use pyo3::prelude::*;

use crate::array::map_1_to_1;
use crate::error::pyxis_err;

#[pyclass(frozen, eq, name = "Ellipsoid")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PyEllipsoid {
    pub inner: pyxis::Ellipsoid<f64>,
}

#[pymethods]
impl PyEllipsoid {
    #[new]
    fn new(semi_major_axis: f64, inverse_flattening: f64) -> PyResult<Self> {
        let inner = pyxis::Ellipsoid::from_semi_major_and_invf(semi_major_axis, inverse_flattening)
            .map_err(pyxis_err)?;
        Ok(Self { inner })
    }

    #[classmethod]
    fn from_semi_axes(_cls: &Bound<'_, pyo3::types::PyType>, a: f64, b: f64) -> PyResult<Self> {
        let inner = pyxis::Ellipsoid::from_semi_axis(a, b).map_err(pyxis_err)?;
        Ok(Self { inner })
    }

    #[classmethod]
    fn sphere(_cls: &Bound<'_, pyo3::types::PyType>, radius: f64) -> PyResult<Self> {
        let inner = pyxis::Ellipsoid::sphere(radius).map_err(pyxis_err)?;
        Ok(Self { inner })
    }

    #[classmethod]
    fn wgs84(_cls: &Bound<'_, pyo3::types::PyType>) -> Self {
        Self {
            inner: pyxis::Ellipsoid::wgs84(),
        }
    }

    #[classmethod]
    fn cgcs2000(_cls: &Bound<'_, pyo3::types::PyType>) -> Self {
        Self {
            inner: pyxis::Ellipsoid::cgcs2000(),
        }
    }

    #[classmethod]
    fn grs80(_cls: &Bound<'_, pyo3::types::PyType>) -> Self {
        Self {
            inner: pyxis::Ellipsoid::grs80(),
        }
    }

    #[classmethod]
    fn krasovsky_1940(_cls: &Bound<'_, pyo3::types::PyType>) -> Self {
        Self {
            inner: pyxis::Ellipsoid::krasovsky_1940(),
        }
    }

    #[classmethod]
    fn iag75(_cls: &Bound<'_, pyo3::types::PyType>) -> Self {
        Self {
            inner: pyxis::Ellipsoid::iag75(),
        }
    }

    #[classmethod]
    fn wgs72(_cls: &Bound<'_, pyo3::types::PyType>) -> Self {
        Self {
            inner: pyxis::Ellipsoid::wgs72(),
        }
    }

    #[getter]
    fn semi_major_axis(&self) -> f64 { self.inner.semi_major_axis() }

    #[getter]
    fn semi_minor_axis(&self) -> f64 { self.inner.semi_minor_axis() }

    #[getter]
    fn eccentricity(&self) -> f64 { self.inner.eccentricity() }

    #[getter]
    fn eccentricity2(&self) -> f64 { self.inner.eccentricity2() }

    #[getter]
    fn second_eccentricity2(&self) -> f64 { self.inner.second_eccentricity2() }

    #[getter]
    fn flattening(&self) -> f64 { self.inner.flattening() }

    #[getter]
    fn inverse_flattening(&self) -> f64 { self.inner.inverse_flattening() }

    #[pyo3(signature = (lat_rad, *, copy = true))]
    fn prime_vertical_radius<'py>(
        &self,
        py: Python<'py>,
        lat_rad: &Bound<'py, PyAny>,
        copy: bool,
    ) -> PyResult<Py<PyAny>> {
        let ell = self.inner;
        map_1_to_1(py, lat_rad, copy, move |lat| ell.prime_vertical_radius(lat))
    }

    #[pyo3(signature = (lat_rad, *, copy = true))]
    fn meridian_radius<'py>(
        &self,
        py: Python<'py>,
        lat_rad: &Bound<'py, PyAny>,
        copy: bool,
    ) -> PyResult<Py<PyAny>> {
        let ell = self.inner;
        map_1_to_1(py, lat_rad, copy, move |lat| ell.meridian_radius(lat))
    }

    fn __repr__(&self) -> String {
        format!(
            "Ellipsoid(semi_major_axis={}, inverse_flattening={})",
            self.inner.semi_major_axis(),
            self.inner.inverse_flattening()
        )
    }
}
