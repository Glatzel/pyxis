use float_cmp::assert_approx_eq;
use proj::{Area, Context};
use pyxis_proj::{Coord4D, CoordBatchMut, Pipeline, Transformer};

fn proj_transform(proj_str: &str, inv: bool, c: Coord4D) -> mischief::Result<Coord4D> {
    let ctx = Context::new()?;
    let pj = ctx.create(proj_str)?;
    let out = pj.project(inv, (c.x, c.y, c.z, c.t))?;
    Ok(Coord4D::xyzt(out.0, out.1, out.2, out.3))
}

fn crs_transform(from: &str, to: &str, c: (f64, f64)) -> mischief::Result<(f64, f64)> {
    let ctx = Context::new()?;
    let pj = ctx.create_crs_to_crs(from, to, &Area::default())?;
    let pj = ctx.normalize_for_visualization(&pj)?;
    Ok(pj.convert(c)?)
}

fn assert_pipeline_parity(
    proj_str: &str,
    pts: &[(f64, f64)],
    tol_fwd: f64,
    tol_inv: f64,
) -> mischief::Result<()> {
    let pipe = Pipeline::from_proj_str(proj_str)?;
    for &(lon_deg, lat_deg) in pts {
        let input = Coord4D::xy(lon_deg.to_radians(), lat_deg.to_radians());
        let expected_fwd = proj_transform(proj_str, false, input)?;
        let actual_fwd = pipe.transform(input)?;
        assert_approx_eq!(f64, actual_fwd.x, expected_fwd.x, epsilon = tol_fwd);
        assert_approx_eq!(f64, actual_fwd.y, expected_fwd.y, epsilon = tol_fwd);

        let expected_inv = proj_transform(proj_str, true, expected_fwd)?;
        let actual_inv = pipe.inverse(actual_fwd)?;
        assert_approx_eq!(f64, actual_inv.x, expected_inv.x, epsilon = tol_inv);
        assert_approx_eq!(f64, actual_inv.y, expected_inv.y, epsilon = tol_inv);
    }
    Ok(())
}

#[test]
fn differential_projections() -> mischief::Result<()> {
    let pts = [(118.2, 25.5), (120.0, 30.0), (-116.5, 33.2), (2.35, 48.85)];

    assert_pipeline_parity(
        "+proj=tmerc +lat_0=0 +lon_0=118.5 +k=1 +x_0=500000 +y_0=0 +ellps=GRS80 +units=m",
        &pts[..2],
        1e-7,
        1e-11,
    )?;
    assert_pipeline_parity(
        "+proj=tmerc +lat_0=30 +lon_0=120 +k=0.9996 +x_0=500000 +y_0=100000 +ellps=WGS84 +units=m",
        &pts[..2],
        1e-7,
        1e-11,
    )?;
    assert_pipeline_parity("+proj=utm +zone=50 +ellps=WGS84", &pts[..2], 1e-7, 1e-11)?;
    assert_pipeline_parity(
        "+proj=utm +zone=50 +south +ellps=WGS84",
        &pts[..2],
        1e-7,
        1e-11,
    )?;
    assert_pipeline_parity(
        "+proj=lcc +lat_0=32d10' +lon_0=-116d15' +lat_1=33d53' +lat_2=32d47' +x_0=2000000.0001016 +y_0=500000.0001016 +ellps=GRS80 +units=us-ft",
        &[(-116.5, 33.2), (-117.0, 32.8)],
        1e-7,
        1e-11,
    )?;
    assert_pipeline_parity(
        "+proj=lcc +lat_0=40 +lon_0=116 +lat_1=40 +k_0=0.999 +x_0=500000 +y_0=0 +ellps=WGS84",
        &[(116.5, 40.2)],
        1e-7,
        1e-11,
    )?;
    assert_pipeline_parity(
        "+proj=merc +lon_0=0 +lat_ts=30 +ellps=WGS84",
        &pts,
        1e-7,
        1e-11,
    )?;
    assert_pipeline_parity("+proj=webmerc +ellps=WGS84", &pts, 1e-7, 1e-11)?;
    assert_pipeline_parity(
        "+proj=laea +lat_0=45 +lon_0=10 +ellps=WGS84",
        &[(12.0, 47.0), (2.35, 48.85)],
        1e-6,
        1e-10,
    )?;
    assert_pipeline_parity(
        "+proj=laea +lat_0=90 +lon_0=0 +ellps=WGS84",
        &[(10.0, 75.0)],
        1e-6,
        1e-10,
    )?;
    assert_pipeline_parity(
        "+proj=laea +lat_0=0 +lon_0=10 +ellps=WGS84",
        &[(12.0, 15.0)],
        1e-6,
        1e-9,
    )?;
    assert_pipeline_parity(
        "+proj=stere +lat_0=90 +lat_ts=71 +lon_0=0 +ellps=WGS84",
        &[(10.0, 75.0)],
        1e-6,
        1e-10,
    )?;
    assert_pipeline_parity(
        "+proj=stere +lat_0=45 +lon_0=10 +k_0=0.999 +ellps=WGS84",
        &[(12.0, 47.0)],
        1e-6,
        1e-10,
    )?;
    assert_pipeline_parity(
        "+proj=aea +lat_0=30 +lon_0=105 +lat_1=25 +lat_2=47 +ellps=WGS84",
        &[(116.0, 39.0), (120.0, 30.0)],
        1e-6,
        1e-10,
    )?;

    Ok(())
}

#[test]
fn differential_cart_helmert_molodensky_and_pipeline() -> mischief::Result<()> {
    // cart 3D
    let cart_str = "+proj=cart +ellps=WGS84";
    let pipe_cart = Pipeline::from_proj_str(cart_str)?;
    let pt3 = Coord4D::xyz(120.0_f64.to_radians(), 30.0_f64.to_radians(), 50.0);
    let p_fwd = proj_transform(cart_str, false, pt3)?;
    let r_fwd = pipe_cart.transform(pt3)?;
    assert_approx_eq!(f64, r_fwd.x, p_fwd.x, epsilon = 1e-7);
    assert_approx_eq!(f64, r_fwd.y, p_fwd.y, epsilon = 1e-7);
    assert_approx_eq!(f64, r_fwd.z, p_fwd.z, epsilon = 1e-7);
    let r_inv = pipe_cart.inverse(r_fwd)?;
    assert_approx_eq!(f64, r_inv.x, pt3.x, epsilon = 1e-11);
    assert_approx_eq!(f64, r_inv.y, pt3.y, epsilon = 1e-11);
    assert_approx_eq!(f64, r_inv.z, pt3.z, epsilon = 1e-7);

    // helmert 14-param PositionVector + CoordinateFrame
    for conv in ["position_vector", "coordinate_frame"] {
        let h_str = format!(
            "+proj=helmert +x=0.1 +y=-0.2 +z=0.3 +rx=0.01 +ry=-0.02 +rz=0.03 +s=0.5 +dx=0.001 +dy=0.002 +dz=-0.001 +drx=0.0001 +dry=0.0002 +drz=-0.0001 +ds=0.01 +t_epoch=2010.0 +convention={conv}"
        );
        let pipe_h = Pipeline::from_proj_str(&h_str)?;
        let ecef = Coord4D::xyzt(-2_764_132.0, 4_787_618.0, 3_170_378.0, 2024.0);
        let p_h = proj_transform(&h_str, false, ecef)?;
        let r_h = pipe_h.transform(ecef)?;
        assert_approx_eq!(f64, r_h.x, p_h.x, epsilon = 1e-7);
        assert_approx_eq!(f64, r_h.y, p_h.y, epsilon = 1e-7);
        assert_approx_eq!(f64, r_h.z, p_h.z, epsilon = 1e-7);
        let r_hi = pipe_h.inverse(r_h)?;
        assert_approx_eq!(f64, r_hi.x, ecef.x, epsilon = 1e-6);
        assert_approx_eq!(f64, r_hi.y, ecef.y, epsilon = 1e-6);
        assert_approx_eq!(f64, r_hi.z, ecef.z, epsilon = 1e-6);
    }

    // molodensky
    let m_str = "+proj=molodensky +ellps=intl +da=-251 +df=-0.14192702e-4 +dx=-87 +dy=-98 +dz=-121";
    let pipe_m = Pipeline::from_proj_str(m_str)?;
    let p_m = proj_transform(m_str, false, pt3)?;
    let r_m = pipe_m.transform(pt3)?;
    assert_approx_eq!(f64, r_m.x, p_m.x, epsilon = 1e-10);
    assert_approx_eq!(f64, r_m.y, p_m.y, epsilon = 1e-10);
    assert_approx_eq!(f64, r_m.z, p_m.z, epsilon = 1e-7);

    // pipeline with push/pop
    let p_str = "+proj=pipeline +step +proj=push +v_3 +step +proj=cart +ellps=WGS84 +step +proj=cart +inv +ellps=WGS84 +step +proj=pop +v_3";
    let pipe = Pipeline::from_proj_str(p_str)?;
    let res = pipe.transform(pt3)?;
    assert_approx_eq!(f64, res.x, pt3.x, epsilon = 1e-11);
    assert_approx_eq!(f64, res.y, pt3.y, epsilon = 1e-11);
    assert_approx_eq!(f64, res.z, pt3.z, epsilon = 1e-12);

    Ok(())
}

#[test]
fn differential_tools_and_batch_layouts() -> mischief::Result<()> {
    // 1. EPSG:2230 -> EPSG:26946 (tools/pyxis-cli test_proj & test_output)
    let t1 = Transformer::from_crs("EPSG:2230", "EPSG:26946")?.always_xy(true)?;
    let p1 = crs_transform(
        "EPSG:2230",
        "EPSG:26946",
        (4_760_096.421_921, 3_744_293.729_449),
    )?;
    let r1 = t1.transform((4_760_096.421_921, 3_744_293.729_449))?;
    assert_approx_eq!(f64, r1.0, p1.0, epsilon = 1e-6);
    assert_approx_eq!(f64, r1.1, p1.1, epsilon = 1e-6);

    // 2. Dehua interchange (tools/pyxis-cli test_command_chain)
    let from = "+proj=tmerc +lat_0=0 +lon_0=118.5 +k=1 +x_0=500000 +y_0=0 +ellps=GRS80 +units=m +no_defs +type=crs";
    let to = "+proj=longlat +datum=WGS84 +no_defs +type=crs";
    let t2 = Transformer::from_crs(from, to)?.always_xy(true)?;
    let r2 = t2.transform((469_706.569_129_424_87, 2_821_763.831_232_311))?;
    assert_approx_eq!(f64, r2.0, 118.198_680_344_810_04, epsilon = 1e-11);
    assert_approx_eq!(f64, r2.1, 25.502_591_181_714_727, epsilon = 1e-11);

    // 3. EPSG:4326 -> EPSG:4496 & EPSG:4978 & EPSG:3857
    for epsg in ["EPSG:4496", "EPSG:3857"] {
        let t = Transformer::from_crs("EPSG:4326", epsg)?.always_xy(true)?;
        let p = crs_transform("EPSG:4326", epsg, (120.0, 30.0))?;
        let r = t.transform((120.0, 30.0))?;
        assert_approx_eq!(f64, r.0, p.0, epsilon = 1e-6);
        assert_approx_eq!(f64, r.1, p.1, epsilon = 1e-6);
    }

    // 4. Bit-identical results across scalar, AoS, and zero-copy columnar batch
    let t = Transformer::from_crs("EPSG:4326", "EPSG:32650")?.always_xy(true)?;
    let input = [(117.0, 30.0), (118.5, 25.5), (120.0, 31.2)];
    let scalar: Vec<(f64, f64)> = t.transform_iter(input).collect::<Result<_, _>>()?;
    let mut aos = input.to_vec();
    t.transform_mut(&mut aos)?;
    let mut xs = vec![117.0, 118.5, 120.0];
    let mut ys = vec![30.0, 25.5, 31.2];
    let mut batch = CoordBatchMut::new_2d(&mut xs, &mut ys)?;
    t.transform_mut(&mut batch)?;

    for i in 0..input.len() {
        assert_eq!(aos[i].0, scalar[i].0);
        assert_eq!(aos[i].1, scalar[i].1);
        assert_eq!(xs[i], scalar[i].0);
        assert_eq!(ys[i], scalar[i].1);
    }

    Ok(())
}

#[test]
fn coverage_docs_are_in_sync() -> mischief::Result<()> {
    let report = pyxis_proj_parity::coverage::generate_report()?;
    let md = pyxis_proj_parity::coverage::render_markdown(&report);
    let json = format!("{}\n", serde_json::to_string_pretty(&report)?);
    let docs_dir = pyxis_proj_parity::coverage::repo_root()
        .join("docs")
        .join("reference");
    assert_eq!(
        std::fs::read_to_string(docs_dir.join("proj-coverage.md"))?.replace("\r\n", "\n"),
        md,
        "docs/reference/proj-coverage.md is out of date"
    );
    assert_eq!(
        std::fs::read_to_string(docs_dir.join("proj-coverage.json"))?.replace("\r\n", "\n"),
        json,
        "docs/reference/proj-coverage.json is out of date"
    );
    Ok(())
}
