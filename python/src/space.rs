use pyo3::prelude::*;

use crate::array::{map_2_to_2, map_3_to_3};
use crate::error::PyxisError;

fn parse_space(s: &str) -> PyResult<&'static str> {
    match s.to_ascii_lowercase().as_str() {
        "cartesian" => Ok("cartesian"),
        "cylindrical" => Ok("cylindrical"),
        "spherical" => Ok("spherical"),
        _ => Err(PyxisError::new_err(format!(
            "unknown coordinate space '{s}' (expected CARTESIAN, CYLINDRICAL, or SPHERICAL)"
        ))),
    }
}

#[pyfunction]
#[pyo3(signature = (x, y, z, src, dst, *, copy = true))]
pub fn convert_space<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    z: &Bound<'py, PyAny>,
    src: &str,
    dst: &str,
    copy: bool,
) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyAny>)> {
    let from = parse_space(src)?;
    let to = parse_space(dst)?;
    if from == to {
        return Err(PyxisError::new_err(format!(
            "source and target spaces must differ (got '{from}')"
        )));
    }
    let f: fn(f64, f64, f64) -> (f64, f64, f64) = match (from, to) {
        ("cartesian", "cylindrical") => pyxis::cartesian_to_cylindrical,
        ("cartesian", "spherical") => pyxis::cartesian_to_spherical,
        ("cylindrical", "cartesian") => pyxis::cylindrical_to_cartesian,
        ("cylindrical", "spherical") => pyxis::cylindrical_to_spherical,
        ("spherical", "cartesian") => pyxis::spherical_to_cartesian,
        ("spherical", "cylindrical") => pyxis::spherical_to_cylindrical,
        _ => unreachable!(),
    };
    map_3_to_3(py, x, y, z, copy, move |a, b, c| Ok(f(a, b, c)))
}

#[pyfunction]
#[pyo3(signature = (x, y, *, copy = true))]
pub fn cartesian_to_polar<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    copy: bool,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    map_2_to_2(py, x, y, copy, pyxis::cartesian_to_polar)
}

#[pyfunction]
#[pyo3(signature = (r, theta, *, copy = true))]
pub fn polar_to_cartesian<'py>(
    py: Python<'py>,
    r: &Bound<'py, PyAny>,
    theta: &Bound<'py, PyAny>,
    copy: bool,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    map_2_to_2(py, r, theta, copy, pyxis::polar_to_cartesian)
}
