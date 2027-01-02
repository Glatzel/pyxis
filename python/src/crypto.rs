use numpy::{PyArrayDyn, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use pyo3::{Python, pyfunction};
use pyxis::crypto::CryptoSpace;
use rayon::prelude::*;
fn get_crypto_fn(
    from: &str,
    to: &str,
    exact: bool,
) -> Result<impl Fn(f64, f64) -> (f64, f64), PyErr> {
    let from_space = from
        .parse::<CryptoSpace>()
        .map_err(|_| pyo3::exceptions::PyTypeError::new_err(format!("Unsupported input: from: {from}, to: {to}")))?;
    let to_space = to
        .parse::<CryptoSpace>()
        .map_err(|_| pyo3::exceptions::PyTypeError::new_err(format!("Unsupported input: from: {from}, to: {to}")))?;
    if from_space == to_space {
        return Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "Unsupported input: from: {from}, to: {to}"
        )));
    }
    Ok(move |lon, lat| from_space.convert(to_space, lon, lat, exact))
}
#[pyfunction]
pub fn py_crypto(
    py: Python<'_>,
    lon_py: Py<PyAny>,
    lat_py: Py<PyAny>,
    from: String,
    to: String,
    exact: bool,
) -> Result<pyo3::Bound<'_, PyTuple>, PyErr> {
    let crypto_fn = get_crypto_fn(&from, &to, exact)?;
    if let (Ok(lon_ref), Ok(lat_ref)) = (
        lon_py.cast_bound::<PyArrayDyn<f64>>(py),
        lat_py.cast_bound::<PyArrayDyn<f64>>(py),
    ) {
        let lon_array = unsafe { lon_ref.as_slice_mut().unwrap() };
        let lat_array = unsafe { lat_ref.as_slice_mut().unwrap() };
        lon_array
            .par_iter_mut()
            .zip(lat_array.par_iter_mut())
            .for_each(|(x, y)| {
                (*x, *y) = crypto_fn(*x, *y);
            });
        (lon_ref, lat_ref).into_pyobject(py)
    } else if let (Ok(lon), Ok(lat)) = (lon_py.extract::<f64>(py), lat_py.extract::<f64>(py)) {
        crypto_fn(lon, lat).into_pyobject(py)
    } else {
        Err(pyo3::exceptions::PyTypeError::new_err(
            "Input must be a float or a 1D numpy.ndarray of floats.",
        ))
    }
}
