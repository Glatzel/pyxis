use pyo3::prelude::*;

use crate::array::map_3_to_3;
use crate::ellipsoid::PyEllipsoid;
use crate::error::pyxis_err;

#[pyfunction]
#[pyo3(signature = (lon, lat, height, ellipsoid = None, *, copy = true))]
pub fn geodetic_to_ecef<'py>(
    py: Python<'py>,
    lon: &Bound<'py, PyAny>,
    lat: &Bound<'py, PyAny>,
    height: &Bound<'py, PyAny>,
    ellipsoid: Option<&PyEllipsoid>,
    copy: bool,
) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyAny>)> {
    let ell = ellipsoid.map_or_else(pyxis::Ellipsoid::wgs84, |e| e.inner);
    map_3_to_3(py, lon, lat, height, copy, move |x, y, z| {
        Ok(pyxis::geodetic_to_ecef(x, y, z, &ell))
    })
}

#[pyfunction]
#[pyo3(signature = (x, y, z, ellipsoid = None, *, threshold = 1e-12, max_iter = 25, copy = true))]
#[allow(clippy::too_many_arguments)]
pub fn ecef_to_geodetic<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    z: &Bound<'py, PyAny>,
    ellipsoid: Option<&PyEllipsoid>,
    threshold: f64,
    max_iter: usize,
    copy: bool,
) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyAny>)> {
    let ell = ellipsoid.map_or_else(pyxis::Ellipsoid::wgs84, |e| e.inner);
    map_3_to_3(py, x, y, z, copy, move |cx, cy, cz| {
        pyxis::try_ecef_to_geodetic(cx, cy, cz, &ell, threshold, max_iter).map_err(pyxis_err)
    })
}
