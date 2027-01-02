use pyo3::prelude::*;

use crate::array::map_2_to_2;

#[pyclass(frozen, eq, name = "Rotation2D")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PyRotation2D {
    inner: pyxis::Rotation2D<f64>,
}

#[pymethods]
impl PyRotation2D {
    #[classmethod]
    fn from_degrees(_cls: &Bound<'_, pyo3::types::PyType>, angle_deg: f64) -> Self {
        Self {
            inner: pyxis::Rotation2D::from_degrees(angle_deg),
        }
    }

    #[classmethod]
    fn from_radians(_cls: &Bound<'_, pyo3::types::PyType>, angle_rad: f64) -> Self {
        Self {
            inner: pyxis::Rotation2D::from_radians(angle_rad),
        }
    }

    #[getter]
    fn cos(&self) -> f64 { self.inner.cos() }

    #[getter]
    fn sin(&self) -> f64 { self.inner.sin() }

    #[allow(clippy::wrong_self_convention)]
    fn to_matrix(&self) -> [[f64; 2]; 2] { self.inner.to_matrix() }

    fn inverse(&self) -> Self {
        Self {
            inner: self.inner.inverse(),
        }
    }

    #[pyo3(signature = (x, y, *, copy = true))]
    fn rotate<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        y: &Bound<'py, PyAny>,
        copy: bool,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let rot = self.inner;
        map_2_to_2(py, x, y, copy, move |px, py_| rot.rotate(px, py_))
    }

    #[pyo3(signature = (x, y, *, copy = true))]
    fn rotate_inverse<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        y: &Bound<'py, PyAny>,
        copy: bool,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let rot = self.inner;
        map_2_to_2(py, x, y, copy, move |px, py_| rot.rotate_inverse(px, py_))
    }

    fn __repr__(&self) -> String {
        format!(
            "Rotation2D(cos={}, sin={})",
            self.inner.cos(),
            self.inner.sin()
        )
    }
}

#[pyfunction]
#[pyo3(signature = (origin_x, origin_y, abs_x, abs_y, angle_deg, *, copy = true))]
#[allow(clippy::too_many_arguments)]
pub fn rel_2d<'py>(
    py: Python<'py>,
    origin_x: f64,
    origin_y: f64,
    abs_x: &Bound<'py, PyAny>,
    abs_y: &Bound<'py, PyAny>,
    angle_deg: f64,
    copy: bool,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let rot = pyxis::Rotation2D::from_degrees(angle_deg);
    map_2_to_2(py, abs_x, abs_y, copy, move |ax, ay| {
        pyxis::migrate::rel_2d(origin_x, origin_y, ax, ay, rot)
    })
}

#[pyfunction]
#[pyo3(signature = (origin_x, origin_y, rel_x, rel_y, angle_deg, *, copy = true))]
#[allow(clippy::too_many_arguments)]
pub fn abs_2d<'py>(
    py: Python<'py>,
    origin_x: f64,
    origin_y: f64,
    rel_x: &Bound<'py, PyAny>,
    rel_y: &Bound<'py, PyAny>,
    angle_deg: f64,
    copy: bool,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let rot = pyxis::Rotation2D::from_degrees(angle_deg);
    map_2_to_2(py, rel_x, rel_y, copy, move |rx, ry| {
        pyxis::migrate::abs_2d(origin_x, origin_y, rx, ry, rot)
    })
}

#[pyfunction]
#[pyo3(signature = (abs_x, abs_y, rel_x, rel_y, angle_deg, *, copy = true))]
#[allow(clippy::too_many_arguments)]
pub fn origin_2d<'py>(
    py: Python<'py>,
    abs_x: &Bound<'py, PyAny>,
    abs_y: &Bound<'py, PyAny>,
    rel_x: f64,
    rel_y: f64,
    angle_deg: f64,
    copy: bool,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let rot = pyxis::Rotation2D::from_degrees(angle_deg);
    map_2_to_2(py, abs_x, abs_y, copy, move |ax, ay| {
        pyxis::migrate::origin_2d(ax, ay, rel_x, rel_y, rot)
    })
}
