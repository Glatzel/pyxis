use float_cmp::assert_approx_eq;
use pyxis_proj::{Coord, Coord4D, CoordBatchMut, Transformer};

#[derive(Debug, Clone, Copy, PartialEq)]
struct GpsPoint {
    lon: f64,
    lat: f64,
    alt: f64,
}

impl Coord for GpsPoint {
    const HAS_Z: bool = true;

    fn to_coord4d(&self) -> Coord4D {
        Coord4D::xyz(self.lon, self.lat, self.alt)
    }

    fn from_coord4d(c: Coord4D) -> Self {
        Self {
            lon: c.x,
            lat: c.y,
            alt: c.z,
        }
    }
}

fn main() -> mischief::Result<()> {
    convert_scalar()?;
    convert_aos_batch()?;
    convert_columnar_batch()?;
    Ok(())
}

fn convert_scalar() -> mischief::Result<()> {
    let t = Transformer::from_crs("EPSG:4326", "EPSG:4496")?.always_xy(true)?;
    let pt = t.transform(GpsPoint {
        lon: 120.0,
        lat: 30.0,
        alt: 42.5,
    })?;
    assert_approx_eq!(f64, pt.lon, 19_955_590.738_889_01, epsilon = 1e-6);
    assert_approx_eq!(f64, pt.lat, 3_416_780.562_127_255, epsilon = 1e-6);
    assert_eq!(pt.alt, 42.5);
    Ok(())
}

fn convert_aos_batch() -> mischief::Result<()> {
    let t = Transformer::from_crs("EPSG:4326", "EPSG:4496")?.always_xy(true)?;
    let mut track = vec![
        GpsPoint {
            lon: 120.0,
            lat: 30.0,
            alt: 10.0,
        },
        GpsPoint {
            lon: 121.0,
            lat: 31.0,
            alt: 20.0,
        },
    ];
    t.transform_mut(&mut track)?;
    assert_approx_eq!(f64, track[0].lon, 19_955_590.738_889_01, epsilon = 1e-6);
    assert_approx_eq!(f64, track[0].lat, 3_416_780.562_127_255, epsilon = 1e-6);
    assert_eq!(track[0].alt, 10.0);
    Ok(())
}

fn convert_columnar_batch() -> mischief::Result<()> {
    let t = Transformer::from_crs("EPSG:4326", "EPSG:4496")?.always_xy(true)?;

    // Zero-copy 2D columnar batch
    let mut xs = vec![120.0, 50.0];
    let mut ys = vec![30.0, -80.0];
    t.transform_mut(&mut (xs.as_mut_slice(), ys.as_mut_slice()))?;
    assert_approx_eq!(f64, xs[0], 19_955_590.738_889_01, epsilon = 1e-6);
    assert_approx_eq!(f64, ys[0], 3_416_780.562_127_255, epsilon = 1e-6);

    // Zero-copy 3D columnar batch + streaming iterator
    let t_ecef = Transformer::from_crs("EPSG:4326", "EPSG:4978")?.always_xy(true)?;
    let mut lon = vec![120.0, 121.0];
    let mut lat = vec![30.0, 31.0];
    let mut h = vec![10.0, 20.0];
    let mut batch = CoordBatchMut::new_3d(&mut lon, &mut lat, &mut h)?;
    t_ecef.transform_mut(&mut batch)?;

    let streamed: Vec<_> = t_ecef
        .transform_iter([(120.0, 30.0, 10.0), (121.0, 31.0, 20.0)])
        .collect::<Result<_, _>>()?;
    assert_eq!(lon[0], streamed[0].0);
    assert_eq!(lat[0], streamed[0].1);
    assert_eq!(h[0], streamed[0].2);
    Ok(())
}

#[test]
fn test_convert_scalar() -> mischief::Result<()> {
    convert_scalar()
}

#[test]
fn test_convert_aos_batch() -> mischief::Result<()> {
    convert_aos_batch()
}

#[test]
fn test_convert_columnar_batch() -> mischief::Result<()> {
    convert_columnar_batch()
}
