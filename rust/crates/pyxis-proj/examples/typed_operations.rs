use float_cmp::assert_approx_eq;
use pyxis::Ellipsoid;
use pyxis_proj::OperationExt;
use pyxis_proj::op::conversion::Cartesian;
use pyxis_proj::op::projection::{LambertConformalConic, Mercator, TransverseMercator};

fn main() -> mischief::Result<()> {
    typed_projections()?;
    typed_cartesian_batch()?;
    Ok(())
}

fn typed_projections() -> mischief::Result<()> {
    let tm = TransverseMercator::builder(Ellipsoid::grs80())
        .central_meridian_deg(118.5)
        .false_easting(500_000.0)
        .build()?;
    let pt = (118.2_f64.to_radians(), 25.5_f64.to_radians());
    let (lon, lat) = tm.inverse(tm.forward(pt)?)?;
    assert_approx_eq!(f64, lon, pt.0, epsilon = 1e-12);
    assert_approx_eq!(f64, lat, pt.1, epsilon = 1e-12);

    let lcc = LambertConformalConic::builder(Ellipsoid::grs80())
        .central_meridian_deg(-116.25)
        .latitude_of_origin_deg(32.166_667)
        .standard_parallel_1_deg(33.883_333)
        .standard_parallel_2_deg(32.783_333)
        .to_meter(1200.0 / 3937.0)
        .build()?;
    let p_ca = (-116.5_f64.to_radians(), 33.2_f64.to_radians());
    let (lon_ca, lat_ca) = lcc.inverse(lcc.forward(p_ca)?)?;
    assert_approx_eq!(f64, lon_ca, p_ca.0, epsilon = 1e-11);
    assert_approx_eq!(f64, lat_ca, p_ca.1, epsilon = 1e-11);

    let merc = Mercator::builder(Ellipsoid::wgs84())
        .latitude_of_true_scale_deg(30.0)
        .build()?;
    let (lon_m, lat_m) = merc.inverse(merc.forward(pt)?)?;
    assert_approx_eq!(f64, lon_m, pt.0, epsilon = 1e-11);
    assert_approx_eq!(f64, lat_m, pt.1, epsilon = 1e-11);
    Ok(())
}

fn typed_cartesian_batch() -> mischief::Result<()> {
    let cart = Cartesian::new(Ellipsoid::wgs84());
    let mut xs = vec![120.0_f64.to_radians(), 121.0_f64.to_radians()];
    let mut ys = vec![30.0_f64.to_radians(), 31.0_f64.to_radians()];
    let mut zs = vec![10.0, 20.0];

    cart.forward_mut(&mut (xs.as_mut_slice(), ys.as_mut_slice(), zs.as_mut_slice()))?;
    assert!(xs[0] < 0.0 && ys[0] > 0.0 && zs[0] > 0.0);

    cart.inverse_mut(&mut (xs.as_mut_slice(), ys.as_mut_slice(), zs.as_mut_slice()))?;
    assert_approx_eq!(f64, xs[0].to_degrees(), 120.0, epsilon = 1e-11);
    assert_approx_eq!(f64, ys[0].to_degrees(), 30.0, epsilon = 1e-11);
    assert_approx_eq!(f64, zs[0], 10.0, epsilon = 1e-8);
    Ok(())
}

#[test]
fn test_typed_projections() -> mischief::Result<()> {
    typed_projections()
}

#[test]
fn test_typed_cartesian_batch() -> mischief::Result<()> {
    typed_cartesian_batch()
}
