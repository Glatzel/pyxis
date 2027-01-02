use pyo3::exceptions::PyValueError;
use pyo3::{PyErr, create_exception};

create_exception!(pyxis._core, PyxisError, PyValueError);
create_exception!(pyxis._core, ProjError, PyxisError);
create_exception!(pyxis._core, FitError, PyxisError);

#[inline]
pub fn pyxis_err(err: pyxis::PyxisError) -> PyErr { PyxisError::new_err(err.to_string()) }

#[inline]
pub fn proj_err(err: pyxis_proj::PyxisProjError) -> PyErr { ProjError::new_err(err.to_string()) }

#[inline]
pub fn fit_err(err: pyxis_fit::FitError) -> PyErr { FitError::new_err(err.to_string()) }
