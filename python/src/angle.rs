use pyo3::prelude::*;

use crate::array::{map_1_to_3, map_3_to_1};

#[pyfunction]
pub fn angle_to_dms<'py>(
    py: Python<'py>,
    angle: &Bound<'py, PyAny>,
) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyAny>)> {
    map_1_to_3(py, angle, pyxis::angle::angle_to_dms)
}

#[pyfunction]
pub fn dms_to_angle<'py>(
    py: Python<'py>,
    deg: &Bound<'py, PyAny>,
    minutes: &Bound<'py, PyAny>,
    sec: &Bound<'py, PyAny>,
) -> PyResult<Py<PyAny>> {
    map_3_to_1(py, deg, minutes, sec, pyxis::angle::dms_to_angle)
}
