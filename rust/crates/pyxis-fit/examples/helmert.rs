use float_cmp::assert_approx_eq;
use pyxis_fit::{
    Helmert3Params, Helmert6Params, Helmert7Params, HelmertConvention, HelmertOptions,
    fit_helmert3, fit_helmert6, fit_helmert7,
};

fn main() -> mischief::Result<()> {
    fit_3_and_6_params()?;
    fit_7_params_exact_and_towgs84()?;
    fit_ecef_regional_network()?;
    Ok(())
}

fn sample_points() -> Vec<[f64; 3]> {
    vec![
        [0.0, 0.0, 0.0],
        [100.0, 0.0, 0.0],
        [0.0, 100.0, 0.0],
        [0.0, 0.0, 100.0],
        [50.0, 50.0, 50.0],
    ]
}

fn fit_3_and_6_params() -> mischief::Result<()> {
    let src = sample_points();
    let opts = HelmertOptions::default();

    let truth3 = Helmert3Params {
        tx: 1.5,
        ty: -2.25,
        tz: 3.75,
    };
    let dst3: Vec<[f64; 3]> = src.iter().map(|&p| truth3.apply(p)).collect();
    let rep3 = fit_helmert3(&src, &dst3, Helmert3Params::default(), &opts)?;
    assert_approx_eq!(f64, rep3.params.tx, truth3.tx, epsilon = 1e-9);
    assert_approx_eq!(f64, rep3.params.ty, truth3.ty, epsilon = 1e-9);
    assert_approx_eq!(f64, rep3.params.tz, truth3.tz, epsilon = 1e-9);
    assert!(rep3.rmse < 1e-12 && rep3.max_residual < 1e-12);

    let truth6 = Helmert6Params {
        tx: 12.5,
        ty: -7.25,
        tz: 3.75,
        rx: 1e-4,
        ry: -2e-4,
        rz: 3e-4,
    };
    let dst6: Vec<[f64; 3]> = src
        .iter()
        .map(|&p| truth6.apply(p, opts.convention, opts.exact))
        .collect();
    let rep6 = fit_helmert6(&src, &dst6, Helmert6Params::default(), &opts)?;
    assert_approx_eq!(f64, rep6.params.tx, truth6.tx, epsilon = 1e-8);
    assert_approx_eq!(f64, rep6.params.rx, truth6.rx, epsilon = 1e-11);
    assert!(rep6.rmse < 1e-10);
    Ok(())
}

fn fit_7_params_exact_and_towgs84() -> mischief::Result<()> {
    let src = sample_points();
    let truth = Helmert7Params {
        tx: 10.0,
        ty: -20.0,
        tz: 30.0,
        rx: 15.0_f64.to_radians(),
        ry: -10.0_f64.to_radians(),
        rz: 25.0_f64.to_radians(),
        scale: 0.002,
    };
    let opts = HelmertOptions {
        exact: true,
        ..HelmertOptions::default()
    };
    let dst: Vec<[f64; 3]> = src
        .iter()
        .map(|&p| truth.apply(p, opts.convention, opts.exact))
        .collect();
    let rep = fit_helmert7(&src, &dst, Helmert7Params::default(), &opts)?;
    assert_approx_eq!(f64, rep.params.tx, truth.tx, epsilon = 1e-8);
    assert_approx_eq!(f64, rep.params.rx, truth.rx, epsilon = 1e-10);
    assert_approx_eq!(f64, rep.params.scale, truth.scale, epsilon = 1e-10);

    let towgs84 = rep.params.to_towgs84();
    assert_approx_eq!(f64, towgs84[6], 2000.0, epsilon = 1e-4);
    Ok(())
}

fn fit_ecef_regional_network() -> mischief::Result<()> {
    let base = [-2_764_000.0, 4_787_000.0, 3_170_000.0];
    let offsets = [
        [0.0, 0.0, 0.0],
        [10_000.0, 0.0, 0.0],
        [0.0, 10_000.0, 0.0],
        [0.0, 0.0, 10_000.0],
        [5_000.0, 7_000.0, -3_000.0],
        [-4_000.0, 6_000.0, 8_000.0],
    ];
    let src: Vec<[f64; 3]> = offsets
        .iter()
        .map(|o| [base[0] + o[0], base[1] + o[1], base[2] + o[2]])
        .collect();
    let truth = Helmert7Params {
        tx: 25.0,
        ty: -12.0,
        tz: 8.5,
        rx: 5e-6,
        ry: -3e-6,
        rz: 7e-6,
        scale: 2e-6,
    };
    let opts = HelmertOptions {
        convention: HelmertConvention::CoordinateFrame,
        exact: true,
        center_points: true,
        ..HelmertOptions::default()
    };
    let dst: Vec<[f64; 3]> = src
        .iter()
        .map(|&p| truth.apply(p, opts.convention, opts.exact))
        .collect();
    let rep = fit_helmert7(&src, &dst, Helmert7Params::default(), &opts)?;
    assert_approx_eq!(f64, rep.params.tx, truth.tx, epsilon = 1e-4);
    assert_approx_eq!(f64, rep.params.ty, truth.ty, epsilon = 1e-4);
    assert_approx_eq!(f64, rep.params.tz, truth.tz, epsilon = 1e-4);
    assert_approx_eq!(f64, rep.params.scale, truth.scale, epsilon = 1e-10);
    assert!(rep.rmse < 1e-7);
    Ok(())
}

#[test]
fn test_fit_3_and_6_params() -> mischief::Result<()> { fit_3_and_6_params() }

#[test]
fn test_fit_7_params_exact_and_towgs84() -> mischief::Result<()> {
    fit_7_params_exact_and_towgs84()
}

#[test]
fn test_fit_ecef_regional_network() -> mischief::Result<()> { fit_ecef_regional_network() }
