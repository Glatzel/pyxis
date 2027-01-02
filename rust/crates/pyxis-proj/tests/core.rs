use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use float_cmp::assert_approx_eq;
use pyxis::Ellipsoid;
use pyxis_proj::op::OperationExt;
use pyxis_proj::op::conversion::{AxisSwap, Cartesian, LongLat, Noop, UnitConvert};
use pyxis_proj::op::datum::{Helmert, HelmertConvention, Molodensky};
use pyxis_proj::op::projection::{
    AlbersEqualArea, LambertAzimuthalEqualArea, LambertConformalConic, Mercator, Stereographic,
    TransverseMercator, Utm, WebMercator,
};
use pyxis_proj::{
    Coord, Coord2D, Coord3D, Coord4D, CoordBatchMut, Pipeline, PyxisProjError, Transformer,
};

#[derive(Debug, Clone, Copy, PartialEq)]
struct CustomPt {
    lon: f64,
    lat: f64,
    h: f64,
}

impl Coord for CustomPt {
    const HAS_Z: bool = true;
    fn to_coord4d(&self) -> Coord4D {
        Coord4D::xyz(self.lon, self.lat, self.h)
    }
    fn from_coord4d(c: Coord4D) -> Self {
        Self {
            lon: c.x,
            lat: c.y,
            h: c.z,
        }
    }
}

#[test]
fn coord_scalar_and_buffer_layouts() -> Result<(), PyxisProjError> {
    let t = Transformer::from_crs("EPSG:4326", "EPSG:32650")?.always_xy(true)?;

    // Scalar 2D/3D/4D tuples, arrays, f32, structs, and custom Coord
    let (x0, y0) = t.transform((117.0_f64, 30.0))?;
    let a2: [f64; 2] = t.transform([117.0_f64, 30.0])?;
    assert_eq!(a2, [x0, y0]);

    let c2 = t.transform(Coord2D::new(117.0, 30.0))?;
    assert_eq!((c2.x, c2.y), (x0, y0));

    let c3 = t.transform(Coord3D::new(117.0, 30.0, 42.5))?;
    assert_eq!((c3.x, c3.y, c3.z), (x0, y0, 42.5));

    let c4 = t.transform(Coord4D::xyzt(117.0, 30.0, 42.5, 2026.0))?;
    assert_eq!((c4.x, c4.y, c4.z, c4.t), (x0, y0, 42.5, 2026.0));

    let f32_pt: (f32, f32) = t.transform((117.0_f32, 30.0))?;
    assert_approx_eq!(f32, f32_pt.0, x0 as f32, epsilon = 1.0);

    let custom = t.transform(CustomPt {
        lon: 117.0,
        lat: 30.0,
        h: 12.0,
    })?;
    assert_eq!((custom.lon, custom.lat, custom.h), (x0, y0, 12.0));

    // Multi-chunk batch (> CHUNK_LEN = 64): 150 points bit-identical across
    // scalar, AoS, and zero-copy columnar batch
    let pts: Vec<(f64, f64)> = (0..150)
        .map(|i| (116.0 + f64::from(i) * 0.01, 29.0 + f64::from(i) * 0.01))
        .collect();
    let scalar: Vec<(f64, f64)> = t
        .transform_iter(pts.iter().copied())
        .collect::<Result<_, _>>()?;

    let mut aos = pts.clone();
    t.transform_mut(&mut aos)?;

    let mut xs: Vec<f64> = pts.iter().map(|p| p.0).collect();
    let mut ys: Vec<f64> = pts.iter().map(|p| p.1).collect();
    t.transform_mut(&mut (xs.as_mut_slice(), ys.as_mut_slice()))?;

    for i in 0..pts.len() {
        assert_eq!(aos[i].0, scalar[i].0);
        assert_eq!(aos[i].1, scalar[i].1);
        assert_eq!(xs[i], scalar[i].0);
        assert_eq!(ys[i], scalar[i].1);
    }

    // Fixed-size array AoS and f32 columnar slices
    let mut arr = [[117.0_f64, 30.0], [118.0, 31.0]];
    t.transform_mut(&mut arr)?;
    assert_eq!(arr[0], [x0, y0]);

    let mut fx = [117.0_f32, 118.0];
    let mut fy = [30.0_f32, 31.0];
    t.transform_mut(&mut (fx.as_mut_slice(), fy.as_mut_slice()))?;
    assert_approx_eq!(f32, fx[0], x0 as f32, epsilon = 1.0);

    // CoordBatchMut mismatched length error
    let mut x3 = [1.0, 2.0, 3.0];
    let mut y2 = [1.0, 2.0];
    assert!(matches!(
        CoordBatchMut::new_2d(&mut x3, &mut y2),
        Err(PyxisProjError::MismatchedBufferLengths { axis: "y", .. })
    ));

    Ok(())
}

#[test]
fn all_phase1_operations_roundtrip_and_errors() -> Result<(), PyxisProjError> {
    let wgs84 = Ellipsoid::wgs84();
    let sphere = Ellipsoid::sphere(6_371_000.0)?;
    let pt = (118.2_f64.to_radians(), 25.5_f64.to_radians());

    // tmerc (including non-zero lat_0)
    let tm = TransverseMercator::builder(wgs84)
        .central_meridian_deg(118.5)
        .latitude_of_origin_deg(25.0)
        .scale_factor(0.9996)
        .false_easting(500_000.0)
        .false_northing(100_000.0)
        .build()?;
    let (lon, lat) = tm.inverse(tm.forward(pt)?)?;
    assert_approx_eq!(f64, lon, pt.0, epsilon = 1e-12);
    assert_approx_eq!(f64, lat, pt.1, epsilon = 1e-12);

    // utm + invalid zone
    assert!(Utm::new(wgs84, 0, false, 1.0).is_err());
    assert!(Utm::new(wgs84, 61, true, 1.0).is_err());
    for south in [false, true] {
        let utm = Utm::new(wgs84, 50, south, 1.0)?;
        let rt = utm.inverse(utm.forward(pt)?)?;
        assert_approx_eq!(f64, rt.0, pt.0, epsilon = 1e-12);
        assert_approx_eq!(f64, rt.1, pt.1, epsilon = 1e-12);
    }

    // lcc 1SP & 2SP + spherical
    for ellps in [wgs84, sphere] {
        let lcc1 = LambertConformalConic::builder(ellps)
            .central_meridian_deg(116.0)
            .latitude_of_origin_deg(40.0)
            .standard_parallel_1_deg(40.0)
            .scale_factor(0.999)
            .build()?;
        let rt1 = lcc1.inverse(lcc1.forward((116.5_f64.to_radians(), 40.2_f64.to_radians()))?)?;
        assert_approx_eq!(f64, rt1.0, 116.5_f64.to_radians(), epsilon = 1e-11);
        assert_approx_eq!(f64, rt1.1, 40.2_f64.to_radians(), epsilon = 1e-11);

        let lcc2 = LambertConformalConic::builder(ellps)
            .central_meridian_deg(-116.25)
            .latitude_of_origin_deg(32.166_667)
            .standard_parallel_1_deg(33.883_333)
            .standard_parallel_2_deg(32.783_333)
            .to_meter(1200.0 / 3937.0)
            .build()?;
        let rt2 = lcc2.inverse(lcc2.forward((-116.5_f64.to_radians(), 33.2_f64.to_radians()))?)?;
        assert_approx_eq!(f64, rt2.0, -116.5_f64.to_radians(), epsilon = 1e-11);
        assert_approx_eq!(f64, rt2.1, 33.2_f64.to_radians(), epsilon = 1e-11);
    }

    // merc & webmerc
    for ellps in [wgs84, sphere] {
        let merc = Mercator::builder(ellps)
            .latitude_of_true_scale_deg(30.0)
            .build()?;
        let rt = merc.inverse(merc.forward(pt)?)?;
        assert_approx_eq!(f64, rt.0, pt.0, epsilon = 1e-11);
        assert_approx_eq!(f64, rt.1, pt.1, epsilon = 1e-11);
    }
    let wm = WebMercator::wgs84();
    let rt_wm = wm.inverse(wm.forward(pt)?)?;
    assert_approx_eq!(f64, rt_wm.0, pt.0, epsilon = 1e-12);
    assert_approx_eq!(f64, rt_wm.1, pt.1, epsilon = 1e-12);

    // laea & stere (polar, equatorial, oblique) + aea
    for ellps in [wgs84, sphere] {
        for lat0 in [0.0_f64, 45.0, 90.0, -90.0] {
            let p_test = if lat0.abs() > 80.0 {
                (10.0_f64.to_radians(), lat0.signum() * 75.0_f64.to_radians())
            } else {
                (12.0_f64.to_radians(), 47.0_f64.to_radians())
            };
            let laea = LambertAzimuthalEqualArea::new(ellps, 10.0, lat0, 0.0, 0.0, 1.0)?;
            let rt_l = laea.inverse(laea.forward(p_test)?)?;
            assert_approx_eq!(f64, rt_l.0, p_test.0, epsilon = 1e-10);
            assert_approx_eq!(f64, rt_l.1, p_test.1, epsilon = 1e-10);

            let stere = Stereographic::new(ellps, 10.0, lat0, None, 0.999, 0.0, 0.0, 1.0)?;
            let rt_s = stere.inverse(stere.forward(p_test)?)?;
            assert_approx_eq!(f64, rt_s.0, p_test.0, epsilon = 1e-10);
            assert_approx_eq!(f64, rt_s.1, p_test.1, epsilon = 1e-10);
        }

        let aea = AlbersEqualArea::new(ellps, 105.0, 30.0, 25.0, 47.0, 0.0, 0.0, 1.0)?;
        let rt_a = aea.inverse(aea.forward(pt)?)?;
        assert_approx_eq!(f64, rt_a.0, pt.0, epsilon = 1e-10);
        assert_approx_eq!(f64, rt_a.1, pt.1, epsilon = 1e-10);
    }

    // cart, longlat, unitconvert, axisswap, noop
    let cart = Cartesian::new(wgs84);
    let rt_c = cart.inverse(cart.forward((pt.0, pt.1, 123.4))?)?;
    assert_approx_eq!(f64, rt_c.0, pt.0, epsilon = 1e-12);
    assert_approx_eq!(f64, rt_c.1, pt.1, epsilon = 1e-12);
    assert_approx_eq!(f64, rt_c.2, 123.4, epsilon = 1e-8);

    assert_eq!(LongLat::radians().forward(pt)?, pt);
    assert_eq!(Noop.forward(pt)?, pt);

    let uc = UnitConvert::horizontal(1000.0, 1.0)?;
    assert_eq!(uc.forward((2.5, 3.5))?, (2500.0, 3500.0));
    assert_eq!(uc.inverse((2500.0, 3500.0))?, (2.5, 3.5));

    let swap = AxisSwap::new(&[-2, 1, 3, 4])?;
    assert_eq!(swap.forward((1.0, 2.0, 3.0))?, (-2.0, 1.0, 3.0));
    assert_eq!(swap.inverse((-2.0, 1.0, 3.0))?, (1.0, 2.0, 3.0));

    // helmert (both conventions, exact & linearized) & molodensky (standard &
    // abridged)
    for exact in [false, true] {
        for conv in [
            HelmertConvention::PositionVector,
            HelmertConvention::CoordinateFrame,
        ] {
            let h = Helmert::new(
                [1.0, -2.0, 3.0],
                [0.1, -0.2, 0.3],
                1.5,
                [0.01, 0.02, -0.01],
                [0.001, 0.002, -0.001],
                0.05,
                2015.0,
                conv,
                exact,
            );
            let ecef = (-2_764_132.0, 4_787_618.0, 3_170_378.0, 2025.0);
            let rt_h = h.inverse(h.forward(ecef)?)?;
            let tol = if exact { 1e-8 } else { 1e-4 };
            assert_approx_eq!(f64, rt_h.0, ecef.0, epsilon = tol);
            assert_approx_eq!(f64, rt_h.1, ecef.1, epsilon = tol);
            assert_approx_eq!(f64, rt_h.2, ecef.2, epsilon = tol);
        }
    }

    for abridged in [false, true] {
        let m = Molodensky::new(wgs84, -251.0, -1.419e-5, -87.0, -98.0, -121.0, abridged);
        let rt_m = m.inverse(m.forward((pt.0, pt.1, 50.0))?)?;
        assert_approx_eq!(f64, rt_m.0, pt.0, epsilon = 1e-8);
        assert_approx_eq!(f64, rt_m.1, pt.1, epsilon = 1e-8);
    }

    Ok(())
}

#[test]
fn pipeline_proj_str_dms_and_stack_150() -> Result<(), PyxisProjError> {
    // DMS parsing & pipeline with push/pop
    let p_str = "+proj=pipeline +step +proj=push +v_3 +step +proj=cart +ellps=WGS84 +step +proj=cart +inv +ellps=WGS84 +step +proj=pop +v_3";
    let pipe = Pipeline::from_proj_str(p_str)?;

    let pts: Vec<(f64, f64, f64)> = (0..150)
        .map(|i| {
            (
                (110.0 + f64::from(i) * 0.05).to_radians(),
                (25.0 + f64::from(i) * 0.05).to_radians(),
                100.0 + f64::from(i),
            )
        })
        .collect();

    let mut aos = pts.clone();
    pipe.transform_mut(&mut aos)?;
    pipe.inverse_mut(&mut aos)?;

    let mut xs: Vec<f64> = pts.iter().map(|p| p.0).collect();
    let mut ys: Vec<f64> = pts.iter().map(|p| p.1).collect();
    let mut zs: Vec<f64> = pts.iter().map(|p| p.2).collect();
    pipe.transform_mut(&mut (xs.as_mut_slice(), ys.as_mut_slice(), zs.as_mut_slice()))?;

    for i in 0..pts.len() {
        assert_approx_eq!(f64, aos[i].0, pts[i].0, epsilon = 1e-11);
        assert_approx_eq!(f64, aos[i].1, pts[i].1, epsilon = 1e-11);
        assert_approx_eq!(f64, aos[i].2, pts[i].2, epsilon = 1e-12);
        assert_approx_eq!(f64, xs[i], pts[i].0, epsilon = 1e-11);
        assert_approx_eq!(f64, ys[i], pts[i].1, epsilon = 1e-11);
        assert_approx_eq!(f64, zs[i], pts[i].2, epsilon = 1e-12);
    }

    // DMS + error handling
    let lcc = Pipeline::from_proj_str(
        "+proj=lcc +lat_0=32d10' +lon_0=116d15'W +lat_1=33d53'12.5\"N +lat_2=32d47'N +ellps=GRS80",
    )?;
    assert_eq!(lcc.steps().len(), 1);

    let underflow = Pipeline::from_proj_str("+proj=pipeline +step +proj=pop +v_1")?;
    assert!(matches!(
        underflow.transform((1.0, 2.0)),
        Err(PyxisProjError::PipelineStackUnderflow)
    ));
    assert!(matches!(
        Pipeline::from_proj_str("proj=tmerc"),
        Err(PyxisProjError::ParseProjString {
            position: Some(0),
            ..
        })
    ));

    Ok(())
}

#[test]
fn transformer_epsg_axis_order_and_hash() -> Result<(), PyxisProjError> {
    let t_latlon = Transformer::from_crs("EPSG:4326", "EPSG:3857")?;
    let t_xy = t_latlon.clone().always_xy(true)?;

    let (x1, y1) = t_latlon.transform((30.0_f64, 120.0))?;
    let (x2, y2) = t_xy.transform((120.0_f64, 30.0))?;
    assert_eq!((x1, y1), (x2, y2));

    // CGCS2000 4490 -> 4496 (NorthingEasting by default, EastingNorthing when
    // always_xy(true))
    let gk_ne = Transformer::from_crs("EPSG:4490", "EPSG:4496")?;
    let gk_en = gk_ne.clone().always_xy(true)?;
    let (n, e) = gk_ne.transform((30.0_f64, 120.0))?;
    let (e2, n2) = gk_en.transform((120.0_f64, 30.0))?;
    assert_eq!((e, n), (e2, n2));

    // Geocentric 4978 & California 2230 -> 26946
    let ecef = Transformer::from_crs("EPSG:4326", "EPSG:4978")?.always_xy(true)?;
    let (x, y, z) = ecef.transform((120.0_f64, 30.0, 10.0))?;
    assert!(x < 0.0 && y > 0.0 && z > 0.0);

    let ca = Transformer::from_crs("EPSG:2230", "EPSG:26946")?.always_xy(true)?;
    let (cx, cy) = ca.transform((4_760_096.421_921, 3_744_293.729_449))?;
    assert!(cx > 1_000_000.0 && cy > 1_000_000.0);

    // Eq + Hash
    assert_ne!(t_latlon, t_xy);
    let mut h1 = DefaultHasher::new();
    let mut h2 = DefaultHasher::new();
    t_latlon.hash(&mut h1);
    t_xy.hash(&mut h2);
    assert_ne!(h1.finish(), h2.finish());

    Ok(())
}
