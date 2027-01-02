use pyo3::prelude::*;
use pyxis::crypto::CryptoSpace;

use crate::array::map_2_to_2;
use crate::error::{PyxisError, pyxis_err};

#[pyfunction]
#[pyo3(signature = (lon, lat, src, dst, *, exact = false, copy = true))]
pub fn convert_crypto<'py>(
    py: Python<'py>,
    lon: &Bound<'py, PyAny>,
    lat: &Bound<'py, PyAny>,
    src: &str,
    dst: &str,
    exact: bool,
    copy: bool,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let from_space = src.parse::<CryptoSpace>().map_err(pyxis_err)?;
    let to_space = dst.parse::<CryptoSpace>().map_err(pyxis_err)?;
    if from_space == to_space {
        return Err(PyxisError::new_err(format!(
            "source and target crypto spaces must differ (got '{from_space}')"
        )));
    }
    map_2_to_2(py, lon, lat, copy, move |x, y| {
        from_space.convert(to_space, x, y, exact)
    })
}

macro_rules! crypto_pair_fn {
    ($py_name:ident, $rust_fn:path) => {
        #[pyfunction]
        #[pyo3(signature = (lon, lat, *, copy = true))]
        pub fn $py_name<'py>(
            py: Python<'py>,
            lon: &Bound<'py, PyAny>,
            lat: &Bound<'py, PyAny>,
            copy: bool,
        ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
            map_2_to_2(py, lon, lat, copy, $rust_fn)
        }
    };
}

crypto_pair_fn!(wgs84_to_gcj02, pyxis::crypto::wgs84_to_gcj02);
crypto_pair_fn!(gcj02_to_wgs84, pyxis::crypto::gcj02_to_wgs84);
crypto_pair_fn!(gcj02_to_bd09, pyxis::crypto::gcj02_to_bd09);
crypto_pair_fn!(bd09_to_gcj02, pyxis::crypto::bd09_to_gcj02);
crypto_pair_fn!(wgs84_to_bd09, pyxis::crypto::wgs84_to_bd09);
crypto_pair_fn!(bd09_to_wgs84, pyxis::crypto::bd09_to_wgs84);

#[pyfunction]
pub fn is_in_china(lon: f64, lat: f64) -> bool { pyxis::crypto::is_in_china(lon, lat) }

#[pyfunction]
#[pyo3(signature = (lon1, lat1, lon2, lat2, semi_major_axis = 6_378_137.0))]
pub fn haversine_distance(
    lon1: f64,
    lat1: f64,
    lon2: f64,
    lat2: f64,
    semi_major_axis: f64,
) -> f64 {
    pyxis::crypto::haversine_distance(lon1, lat1, lon2, lat2, semi_major_axis)
}
