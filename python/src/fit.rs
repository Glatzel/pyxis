use numpy::{PyArray1, PyArray2, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use pyxis_fit::{
    FitReport, Helmert3Params, Helmert6Params, Helmert7Params, HelmertConvention, HelmertOptions,
};

use crate::error::fit_err;

#[pyclass(name = "HelmertFitResult", frozen)]
pub struct PyHelmertFitResult {
    params: Vec<f64>,
    residuals: Vec<f64>,
    n_points: usize,
    rmse: f64,
    max_residual: f64,
    objective: f64,
    evaluations: usize,
}

impl PyHelmertFitResult {
    fn from_report<P>(
        params: Vec<f64>,
        report: FitReport<P>,
    ) -> Self {
        let n_points = report.residuals.len();
        let mut residuals = Vec::with_capacity(n_points * 3);
        for r in report.residuals {
            residuals.extend_from_slice(&r);
        }
        Self {
            params,
            residuals,
            n_points,
            rmse: report.rmse,
            max_residual: report.max_residual,
            objective: report.objective,
            evaluations: report.evaluations,
        }
    }
}

#[pymethods]
impl PyHelmertFitResult {
    #[getter]
    fn params<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.params)
    }

    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let flat = PyArray1::from_slice(py, &self.residuals);
        flat.reshape([self.n_points, 3])
    }

    #[getter]
    fn rmse(&self) -> f64 { self.rmse }

    #[getter]
    fn max_residual(&self) -> f64 { self.max_residual }

    #[getter]
    fn objective(&self) -> f64 { self.objective }

    #[getter]
    fn evaluations(&self) -> usize { self.evaluations }

    fn __repr__(&self) -> String {
        format!(
            "HelmertFitResult(n_params={}, n_points={}, rmse={:.3e}, max_residual={:.3e}, evaluations={})",
            self.params.len(),
            self.n_points,
            self.rmse,
            self.max_residual,
            self.evaluations
        )
    }
}

fn extract_points_3d(py: Python<'_>, obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<[f64; 3]>> {
    let np = PyModule::import(py, "numpy")?;
    let arr_obj = np.call_method1("ascontiguousarray", (obj, np.getattr("float64")?))?;
    let arr = arr_obj
        .cast_into::<PyArray2<f64>>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 2D array of shape (N, 3)")))?;
    let shape = arr.shape();
    if shape.len() != 2 || shape[1] != 3 {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (N, 3), got {shape:?}"
        )));
    }
    let slice = unsafe { arr.as_slice() }
        .map_err(|_| PyValueError::new_err(format!("{name} must be C-contiguous")))?;
    let (chunks, _) = slice.as_chunks::<3>();
    Ok(chunks.to_vec())
}

fn extract_fixed<const N: usize>(obj: Option<&Bound<'_, PyAny>>, name: &str) -> PyResult<[f64; N]> {
    let Some(obj) = obj else {
        return Ok([0.0; N]);
    };
    let mut out = [0.0; N];
    let mut count = 0usize;
    for item in obj.try_iter()? {
        if count >= N {
            return Err(PyValueError::new_err(format!(
                "{name} must contain exactly {N} values"
            )));
        }
        out[count] = item?.extract::<f64>()?;
        count += 1;
    }
    if count != N {
        return Err(PyValueError::new_err(format!(
            "{name} must contain exactly {N} values, got {count}"
        )));
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn parse_options(
    convention: &str,
    exact: bool,
    ftol: f64,
    xtol: f64,
    gtol: f64,
    max_iterations: Option<usize>,
    center_points: bool,
) -> PyResult<HelmertOptions> {
    let conv = if convention.eq_ignore_ascii_case("position_vector") {
        HelmertConvention::PositionVector
    } else if convention.eq_ignore_ascii_case("coordinate_frame") {
        HelmertConvention::CoordinateFrame
    } else {
        return Err(PyValueError::new_err(format!(
            "unknown convention '{convention}' (expected 'position_vector' or 'coordinate_frame')"
        )));
    };
    Ok(HelmertOptions {
        convention: conv,
        exact,
        ftol,
        xtol,
        gtol,
        max_iterations,
        center_points,
    })
}

#[pyfunction]
#[pyo3(signature = (
    source_points,
    target_points,
    initial_guess = None,
    *,
    convention = "position_vector",
    exact = false,
    ftol = 1e-12,
    xtol = 1e-12,
    gtol = 1e-12,
    max_iterations = None,
    center_points = true,
))]
#[allow(clippy::too_many_arguments)]
pub fn fit_helmert3(
    py: Python<'_>,
    source_points: &Bound<'_, PyAny>,
    target_points: &Bound<'_, PyAny>,
    initial_guess: Option<&Bound<'_, PyAny>>,
    convention: &str,
    exact: bool,
    ftol: f64,
    xtol: f64,
    gtol: f64,
    max_iterations: Option<usize>,
    center_points: bool,
) -> PyResult<PyHelmertFitResult> {
    let src = extract_points_3d(py, source_points, "source_points")?;
    let dst = extract_points_3d(py, target_points, "target_points")?;
    let init = extract_fixed::<3>(initial_guess, "initial_guess")?;
    let opts = parse_options(
        convention,
        exact,
        ftol,
        xtol,
        gtol,
        max_iterations,
        center_points,
    )?;
    let initial = Helmert3Params {
        tx: init[0],
        ty: init[1],
        tz: init[2],
    };
    let report = py
        .detach(|| pyxis_fit::fit_helmert3(&src, &dst, initial, &opts))
        .map_err(fit_err)?;
    Ok(PyHelmertFitResult::from_report(
        report.params.to_array().to_vec(),
        report,
    ))
}

#[pyfunction]
#[pyo3(signature = (
    source_points,
    target_points,
    initial_guess = None,
    *,
    convention = "position_vector",
    exact = false,
    ftol = 1e-12,
    xtol = 1e-12,
    gtol = 1e-12,
    max_iterations = None,
    center_points = true,
))]
#[allow(clippy::too_many_arguments)]
pub fn fit_helmert6(
    py: Python<'_>,
    source_points: &Bound<'_, PyAny>,
    target_points: &Bound<'_, PyAny>,
    initial_guess: Option<&Bound<'_, PyAny>>,
    convention: &str,
    exact: bool,
    ftol: f64,
    xtol: f64,
    gtol: f64,
    max_iterations: Option<usize>,
    center_points: bool,
) -> PyResult<PyHelmertFitResult> {
    let src = extract_points_3d(py, source_points, "source_points")?;
    let dst = extract_points_3d(py, target_points, "target_points")?;
    let init = extract_fixed::<6>(initial_guess, "initial_guess")?;
    let opts = parse_options(
        convention,
        exact,
        ftol,
        xtol,
        gtol,
        max_iterations,
        center_points,
    )?;
    let initial = Helmert6Params {
        tx: init[0],
        ty: init[1],
        tz: init[2],
        rx: init[3],
        ry: init[4],
        rz: init[5],
    };
    let report = py
        .detach(|| pyxis_fit::fit_helmert6(&src, &dst, initial, &opts))
        .map_err(fit_err)?;
    Ok(PyHelmertFitResult::from_report(
        report.params.to_array().to_vec(),
        report,
    ))
}

#[pyfunction]
#[pyo3(signature = (
    source_points,
    target_points,
    initial_guess = None,
    *,
    convention = "position_vector",
    exact = false,
    ftol = 1e-12,
    xtol = 1e-12,
    gtol = 1e-12,
    max_iterations = None,
    center_points = true,
))]
#[allow(clippy::too_many_arguments)]
pub fn fit_helmert7(
    py: Python<'_>,
    source_points: &Bound<'_, PyAny>,
    target_points: &Bound<'_, PyAny>,
    initial_guess: Option<&Bound<'_, PyAny>>,
    convention: &str,
    exact: bool,
    ftol: f64,
    xtol: f64,
    gtol: f64,
    max_iterations: Option<usize>,
    center_points: bool,
) -> PyResult<PyHelmertFitResult> {
    let src = extract_points_3d(py, source_points, "source_points")?;
    let dst = extract_points_3d(py, target_points, "target_points")?;
    let init = extract_fixed::<7>(initial_guess, "initial_guess")?;
    let opts = parse_options(
        convention,
        exact,
        ftol,
        xtol,
        gtol,
        max_iterations,
        center_points,
    )?;
    let initial = Helmert7Params {
        tx: init[0],
        ty: init[1],
        tz: init[2],
        rx: init[3],
        ry: init[4],
        rz: init[5],
        scale: init[6],
    };
    let report = py
        .detach(|| pyxis_fit::fit_helmert7(&src, &dst, initial, &opts))
        .map_err(fit_err)?;
    Ok(PyHelmertFitResult::from_report(
        report.params.to_array().to_vec(),
        report,
    ))
}
