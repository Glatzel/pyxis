use core::f64::consts::PI;

use float_cmp::assert_approx_eq;
use pyxis::Ellipsoid;
use pyxis_proj::Pipeline;
use pyxis_proj::op::conversion::UnitConvert;
use pyxis_proj::op::projection::TransverseMercator;

fn main() -> mischief::Result<()> {
    proj_string_pipeline()?;
    static_typed_pipeline()?;
    Ok(())
}

fn proj_string_pipeline() -> mischief::Result<()> {
    let spec = concat!(
        "+proj=pipeline ",
        "+step +proj=push +v_3 ",
        "+step +proj=cart +ellps=WGS84 ",
        "+step +proj=helmert +x=1.0 +y=-2.0 +z=3.0 ",
        "+step +proj=cart +inv +ellps=WGS84 ",
        "+step +proj=pop +v_3"
    );
    let pipe = Pipeline::from_proj_str(spec)?;

    let input = (120.0_f64.to_radians(), 30.0_f64.to_radians(), 50.0);
    let shifted = pipe.transform(input)?;
    assert_eq!(shifted.2, 50.0);

    let back = pipe.inverse(shifted)?;
    assert_approx_eq!(f64, back.0, input.0, epsilon = 1e-11);
    assert_approx_eq!(f64, back.1, input.1, epsilon = 1e-11);
    assert_approx_eq!(f64, back.2, input.2, epsilon = 1e-12);

    // Zero-copy columnar batch through the same push/pop pipeline
    let mut xs = vec![input.0, 121.0_f64.to_radians()];
    let mut ys = vec![input.1, 31.0_f64.to_radians()];
    let mut zs = vec![50.0, 60.0];
    pipe.transform_mut(&mut (xs.as_mut_slice(), ys.as_mut_slice(), zs.as_mut_slice()))?;
    assert_eq!(xs[0], shifted.0);
    assert_eq!(ys[0], shifted.1);
    assert_eq!(zs[0], 50.0);
    Ok(())
}

fn static_typed_pipeline() -> mischief::Result<()> {
    let deg_to_rad = PI / 180.0;
    let tm = TransverseMercator::builder(Ellipsoid::cgcs2000())
        .central_meridian_deg(117.0)
        .false_easting(500_000.0)
        .build()?;
    let pipe = Pipeline::new()
        .then(UnitConvert::horizontal(deg_to_rad, 1.0)?)
        .then(tm);

    let (e, n) = pipe.transform((117.5_f64, 30.0))?;
    let (lon, lat) = pipe.inverse((e, n))?;
    assert_approx_eq!(f64, lon, 117.5, epsilon = 1e-11);
    assert_approx_eq!(f64, lat, 30.0, epsilon = 1e-11);
    Ok(())
}

#[test]
fn test_proj_string_pipeline() -> mischief::Result<()> {
    proj_string_pipeline()
}

#[test]
fn test_static_typed_pipeline() -> mischief::Result<()> {
    static_typed_pipeline()
}
