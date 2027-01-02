mod angle;
mod array;
mod crypto;
mod datum_compensate;
mod ellipsoid;
mod error;
mod fit;
mod gauss_kruger;
mod geodetic;
mod migrate;
mod proj;
mod space;

use pyo3::prelude::*;

#[pymodule]
fn _core(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Exceptions
    m.add("PyxisError", py.get_type::<error::PyxisError>())?;
    m.add("ProjError", py.get_type::<error::ProjError>())?;
    m.add("FitError", py.get_type::<error::FitError>())?;

    // Angle
    m.add_function(wrap_pyfunction!(angle::angle_to_dms, m)?)?;
    m.add_function(wrap_pyfunction!(angle::dms_to_angle, m)?)?;

    // Fit / Residuals
    m.add_class::<fit::PyHelmertFitResult>()?;
    m.add_function(wrap_pyfunction!(fit::fit_helmert3, m)?)?;
    m.add_function(wrap_pyfunction!(fit::fit_helmert6, m)?)?;
    m.add_function(wrap_pyfunction!(fit::fit_helmert7, m)?)?;

    // Ellipsoid & Gauss-Kruger & Geodetic
    m.add_class::<ellipsoid::PyEllipsoid>()?;
    m.add_class::<gauss_kruger::PyProjectionResult>()?;
    m.add_class::<gauss_kruger::PyGaussKruger>()?;
    m.add_function(wrap_pyfunction!(gauss_kruger::zone_from_lon_3deg, m)?)?;
    m.add_function(wrap_pyfunction!(gauss_kruger::zone_from_lon_6deg, m)?)?;
    m.add_function(wrap_pyfunction!(geodetic::geodetic_to_ecef, m)?)?;
    m.add_function(wrap_pyfunction!(geodetic::ecef_to_geodetic, m)?)?;

    // Datum compensate
    m.add_class::<datum_compensate::PyDatumCompensate>()?;
    m.add_function(wrap_pyfunction!(datum_compensate::datum_compensate, m)?)?;

    // Crypto
    m.add_function(wrap_pyfunction!(crypto::convert_crypto, m)?)?;
    m.add_function(wrap_pyfunction!(crypto::wgs84_to_gcj02, m)?)?;
    m.add_function(wrap_pyfunction!(crypto::gcj02_to_wgs84, m)?)?;
    m.add_function(wrap_pyfunction!(crypto::gcj02_to_bd09, m)?)?;
    m.add_function(wrap_pyfunction!(crypto::bd09_to_gcj02, m)?)?;
    m.add_function(wrap_pyfunction!(crypto::wgs84_to_bd09, m)?)?;
    m.add_function(wrap_pyfunction!(crypto::bd09_to_wgs84, m)?)?;
    m.add_function(wrap_pyfunction!(crypto::is_in_china, m)?)?;
    m.add_function(wrap_pyfunction!(crypto::haversine_distance, m)?)?;

    // Space
    m.add_function(wrap_pyfunction!(space::convert_space, m)?)?;
    m.add_function(wrap_pyfunction!(space::cartesian_to_polar, m)?)?;
    m.add_function(wrap_pyfunction!(space::polar_to_cartesian, m)?)?;

    // Migrate / Rotation2D
    m.add_class::<migrate::PyRotation2D>()?;
    m.add_function(wrap_pyfunction!(migrate::rel_2d, m)?)?;
    m.add_function(wrap_pyfunction!(migrate::abs_2d, m)?)?;
    m.add_function(wrap_pyfunction!(migrate::origin_2d, m)?)?;

    // pyxis-proj
    m.add_class::<proj::PyTransformer>()?;
    m.add_class::<proj::PyPipeline>()?;
    m.add_function(wrap_pyfunction!(proj::supported_operations, m)?)?;
    m.add_function(wrap_pyfunction!(proj::supported_ellipsoids, m)?)?;
    m.add_function(wrap_pyfunction!(proj::supported_units, m)?)?;
    m.add_function(wrap_pyfunction!(proj::supported_prime_meridians, m)?)?;

    Ok(())
}
