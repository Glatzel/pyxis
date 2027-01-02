use float_cmp::assert_approx_eq;
use pyxis_proj::Transformer;

fn main() -> mischief::Result<()> {
    convert_2d()?;
    convert_3d()?;
    convert_state_plane_and_proj_str()?;
    Ok(())
}

fn convert_2d() -> mischief::Result<()> {
    let t = Transformer::from_crs("EPSG:4326", "EPSG:4496")?.always_xy(true)?;
    let (e, n) = t.transform((120.0_f64, 30.0))?;
    assert_approx_eq!(f64, e, 19_955_590.738_889_01, epsilon = 1e-6);
    assert_approx_eq!(f64, n, 3_416_780.562_127_255, epsilon = 1e-6);

    let (lon, lat) = t.inverse((e, n))?;
    assert_approx_eq!(f64, lon, 120.0, epsilon = 1e-11);
    assert_approx_eq!(f64, lat, 30.0, epsilon = 1e-11);
    Ok(())
}

fn convert_3d() -> mischief::Result<()> {
    let t = Transformer::from_crs("EPSG:4326", "EPSG:4978")?.always_xy(true)?;
    let [x, y, z] = t.transform([120.0_f64, 30.0, 10.0])?;
    assert_approx_eq!(f64, x, -2_764_132.649_773_435, epsilon = 1e-6);
    assert_approx_eq!(f64, y, 4_787_618.188_267_582, epsilon = 1e-6);
    assert_approx_eq!(f64, z, 3_170_378.735_383_637, epsilon = 1e-6);

    let [lon, lat, h] = t.inverse([x, y, z])?;
    assert_approx_eq!(f64, lon, 120.0, epsilon = 1e-11);
    assert_approx_eq!(f64, lat, 30.0, epsilon = 1e-11);
    assert_approx_eq!(f64, h, 10.0, epsilon = 1e-8);
    Ok(())
}

fn convert_state_plane_and_proj_str() -> mischief::Result<()> {
    let ca = Transformer::from_crs("EPSG:2230", "EPSG:26946")?.always_xy(true)?;
    let (mx, my) = ca.transform((4_760_096.421_921, 3_744_293.729_449))?;
    assert!(mx > 1_000_000.0 && my > 1_000_000.0);

    let from = "+proj=tmerc +lat_0=0 +lon_0=118.5 +k=1 +x_0=500000 +y_0=0 +ellps=GRS80 +units=m +no_defs +type=crs";
    let to = "+proj=longlat +datum=WGS84 +no_defs +type=crs";
    let dehua = Transformer::from_crs(from, to)?.always_xy(true)?;
    let (lon, lat) = dehua.transform((469_706.569_129_424_87, 2_821_763.831_232_311))?;
    assert_approx_eq!(f64, lon, 118.198_680_344_810_11, epsilon = 1e-12);
    assert_approx_eq!(f64, lat, 25.502_591_181_714_72, epsilon = 1e-12);
    Ok(())
}

#[test]
fn test_convert_2d() -> mischief::Result<()> {
    convert_2d()
}

#[test]
fn test_convert_3d() -> mischief::Result<()> {
    convert_3d()
}

#[test]
fn test_convert_state_plane_and_proj_str() -> mischief::Result<()> {
    convert_state_plane_and_proj_str()
}
