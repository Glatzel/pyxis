#![allow(clippy::excessive_precision)]

use float_cmp::assert_approx_eq;
use pyxis_proj::{Coord4D, CoordBatchMut, Pipeline, Transformer};

struct PipelineGolden {
    lon_deg: f64,
    lat_deg: f64,
    fwd: (f64, f64),
    inv: (f64, f64),
}

fn assert_pipeline_parity(
    proj_str: &str,
    cases: &[PipelineGolden],
    tol_fwd: f64,
    tol_inv: f64,
) -> mischief::Result<()> {
    let pipe = Pipeline::from_proj_str(proj_str)?;
    for case in cases {
        let input = Coord4D::xy(case.lon_deg.to_radians(), case.lat_deg.to_radians());
        let actual_fwd = pipe.transform(input)?;
        assert_approx_eq!(f64, actual_fwd.x, case.fwd.0, epsilon = tol_fwd);
        assert_approx_eq!(f64, actual_fwd.y, case.fwd.1, epsilon = tol_fwd);

        let actual_inv = pipe.inverse(actual_fwd)?;
        assert_approx_eq!(f64, actual_inv.x, case.inv.0, epsilon = tol_inv);
        assert_approx_eq!(f64, actual_inv.y, case.inv.1, epsilon = tol_inv);
    }
    Ok(())
}

// Golden vectors frozen from PROJ 9.9.1 before retiring `proj` / `proj-sys`.
#[test]
fn differential_projections() -> mischief::Result<()> {
    assert_pipeline_parity(
        "+proj=tmerc +lat_0=0 +lon_0=118.5 +k=1 +x_0=500000 +y_0=0 +ellps=GRS80 +units=m",
        &[
            PipelineGolden {
                lon_deg: 118.2,
                lat_deg: 25.5,
                fwd: (4.698_385_954_686_116_3e5, 2.821_476_476_823_612_6e6),
                inv: (2.062_979_175_857_297_5e0, 4.450_589_592_585_540_4e-1),
            },
            PipelineGolden {
                lon_deg: 120.0,
                lat_deg: 30.0,
                fwd: (6.447_377_490_911_943_6e5, 3.321_060_840_926_540_1e6),
                inv: (2.094_395_102_393_195_3e0, 5.235_987_755_982_988_2e-1),
            },
        ],
        1e-7,
        1e-11,
    )?;
    assert_pipeline_parity(
        "+proj=tmerc +lat_0=30 +lon_0=120 +k=0.9996 +x_0=500000 +y_0=100000 +ellps=WGS84 +units=m",
        &[
            PipelineGolden {
                lon_deg: 118.2,
                lat_deg: 25.5,
                fwd: (3.190_856_238_890_779_2e5, -3.972_477_543_735_790_5e5),
                inv: (2.062_979_175_857_297_5e0, 4.450_589_592_585_540_4e-1),
            },
            PipelineGolden {
                lon_deg: 120.0,
                lat_deg: 30.0,
                fwd: (5.0e5, 1.0e5),
                inv: (2.094_395_102_393_195_3e0, 5.235_987_755_982_988_2e-1),
            },
        ],
        1e-7,
        1e-11,
    )?;
    assert_pipeline_parity(
        "+proj=utm +zone=50 +ellps=WGS84",
        &[
            PipelineGolden {
                lon_deg: 118.2,
                lat_deg: 25.5,
                fwd: (6.206_025_986_747_245_8e5, 2.820_857_671_315_084_2e6),
                inv: (2.062_979_175_857_297_5e0, 4.450_589_592_585_539_3e-1),
            },
            PipelineGolden {
                lon_deg: 120.0,
                lat_deg: 30.0,
                fwd: (7.894_096_532_364_639e5, 3.322_575_904_384_763_5e6),
                inv: (2.094_395_102_393_195_3e0, 5.235_987_755_982_988_2e-1),
            },
        ],
        1e-7,
        1e-11,
    )?;
    assert_pipeline_parity(
        "+proj=utm +zone=50 +south +ellps=WGS84",
        &[
            PipelineGolden {
                lon_deg: 118.2,
                lat_deg: 25.5,
                fwd: (6.206_025_986_747_245_8e5, 1.282_085_767_131_508_5e7),
                inv: (2.062_979_175_857_297_5e0, 4.450_589_592_585_541_5e-1),
            },
            PipelineGolden {
                lon_deg: 120.0,
                lat_deg: 30.0,
                fwd: (7.894_096_532_364_639e5, 1.332_257_590_438_476_4e7),
                inv: (2.094_395_102_393_195_3e0, 5.235_987_755_982_988_2e-1),
            },
        ],
        1e-7,
        1e-11,
    )?;
    assert_pipeline_parity(
        "+proj=lcc +lat_0=32d10' +lon_0=-116d15' +lat_1=33d53' +lat_2=32d47' +x_0=2000000.0001016 +y_0=500000.0001016 +ellps=GRS80 +units=us-ft",
        &[
            PipelineGolden {
                lon_deg: -116.5,
                lat_deg: 33.2,
                fwd: (6.485_192_338_790_693_3e6, 2.016_488_870_743_330_1e6),
                inv: (-2.033_308_578_573_394e0, 5.794_493_116_621_178_8e-1),
            },
            PipelineGolden {
                lon_deg: -117.0,
                lat_deg: 32.8,
                fwd: (6.331_198_558_517_678_6e6, 1.871_686_396_099_035_2e6),
                inv: (-2.042_035_224_833_365_5e0, 5.724_679_946_541_395_6e-1),
            },
        ],
        1e-7,
        1e-11,
    )?;
    assert_pipeline_parity(
        "+proj=lcc +lat_0=40 +lon_0=116 +lat_1=40 +k_0=0.999 +x_0=500000 +y_0=0 +ellps=WGS84",
        &[PipelineGolden {
            lon_deg: 116.5,
            lat_deg: 40.2,
            fwd: (5.425_295_635_858_831_2e5, 2.230_443_117_936_644_9e4),
            inv: (2.033_308_578_573_394e0, 7.016_223_593_017_206_8e-1),
        }],
        1e-7,
        1e-11,
    )?;
    assert_pipeline_parity(
        "+proj=merc +lon_0=0 +lat_ts=30 +ellps=WGS84",
        &[
            PipelineGolden {
                lon_deg: 118.2,
                lat_deg: 25.5,
                fwd: (1.140_467_832_565_596_7e7, 2.529_955_174_177_240_6e6),
                inv: (2.062_979_175_857_297_1e0, 4.450_589_592_585_539_3e-1),
            },
            PipelineGolden {
                lon_deg: 120.0,
                lat_deg: 30.0,
                fwd: (1.157_835_363_010_758e7, 3.018_190_880_923_887_7e6),
                inv: (2.094_395_102_393_194_8e0, 5.235_987_755_982_988_2e-1),
            },
            PipelineGolden {
                lon_deg: -116.5,
                lat_deg: 33.2,
                fwd: (-1.124_065_164_922_944_5e7, 3.379_016_189_979_744_1e6),
                inv: (-2.033_308_578_573_394e0, 5.794_493_116_621_173_3e-1),
            },
            PipelineGolden {
                lon_deg: 2.35,
                lat_deg: 48.85,
                fwd: (2.267_427_585_896_068_2e5, 5.388_812_945_197_552_4e6),
                inv: (4.101_523_742_186_673_9e-2, 8.525_933_395_992_300_1e-1),
            },
        ],
        1e-7,
        1e-11,
    )?;
    assert_pipeline_parity(
        "+proj=webmerc +ellps=WGS84",
        &[
            PipelineGolden {
                lon_deg: 118.2,
                lat_deg: 25.5,
                fwd: (1.315_796_381_176_493_7e7, 2.937_284_437_423_843_9e6),
                inv: (2.062_979_175_857_297_5e0, 4.450_589_592_585_539_9e-1),
            },
            PipelineGolden {
                lon_deg: 120.0,
                lat_deg: 30.0,
                fwd: (1.335_833_889_519_282_8e7, 3.503_549_843_504_375_3e6),
                inv: (2.094_395_102_393_195_3e0, 5.235_987_755_982_988_2e-1),
            },
            PipelineGolden {
                lon_deg: -116.5,
                lat_deg: 33.2,
                fwd: (-1.296_872_067_741_637_1e7, 3.921_880_806_703_244_3e6),
                inv: (-2.033_308_578_573_394e0, 5.794_493_116_621_174_4e-1),
            },
            PipelineGolden {
                lon_deg: 2.35,
                lat_deg: 48.85,
                fwd: (2.616_008_033_641_928_9e5, 6.249_447_752_791_279_9e6),
                inv: (4.101_523_742_186_673_9e-2, 8.525_933_395_992_301_2e-1),
            },
        ],
        1e-7,
        1e-11,
    )?;
    assert_pipeline_parity(
        "+proj=laea +lat_0=45 +lon_0=10 +ellps=WGS84",
        &[
            PipelineGolden {
                lon_deg: 12.0,
                lat_deg: 47.0,
                fwd: (1.521_214_435_574_959_5e5, 2.241_746_759_791_522_9e5),
                inv: (2.094_395_102_393_195_6e-1, 8.203_047_484_373_349_2e-1),
            },
            PipelineGolden {
                lon_deg: 2.35,
                lat_deg: 48.85,
                fwd: (-5.607_190_888_063_568_9e5, 4.547_711_477_521_751_7e5),
                inv: (4.101_523_742_186_674_6e-2, 8.525_933_395_992_300_1e-1),
            },
        ],
        1e-6,
        1e-10,
    )?;
    assert_pipeline_parity(
        "+proj=laea +lat_0=90 +lon_0=0 +ellps=WGS84",
        &[PipelineGolden {
            lon_deg: 10.0,
            lat_deg: 75.0,
            fwd: (2.900_358_711_170_699_1e5, -1.644_875_162_903_223_9e6),
            inv: (1.745_329_251_994_329_5e-1, 1.308_996_938_995_747_2e0),
        }],
        1e-6,
        1e-10,
    )?;
    assert_pipeline_parity(
        "+proj=laea +lat_0=0 +lon_0=10 +ellps=WGS84",
        &[PipelineGolden {
            lon_deg: 12.0,
            lat_deg: 15.0,
            fwd: (2.169_457_412_239_365_2e5, 1.654_502_385_138_231_1e6),
            inv: (2.094_395_102_393_195_6e-1, 2.617_993_877_991_494_1e-1),
        }],
        1e-6,
        1e-9,
    )?;
    assert_pipeline_parity(
        "+proj=stere +lat_0=90 +lat_ts=71 +lon_0=0 +ellps=WGS84",
        &[PipelineGolden {
            lon_deg: 10.0,
            lat_deg: 75.0,
            fwd: (2.845_717_229_405_272_5e5, -1.613_886_438_689_900_1e6),
            inv: (1.745_329_251_994_329_5e-1, 1.308_996_938_995_747e0),
        }],
        1e-6,
        1e-10,
    )?;
    assert_pipeline_parity(
        "+proj=stere +lat_0=45 +lon_0=10 +k_0=0.999 +ellps=WGS84",
        &[PipelineGolden {
            lon_deg: 12.0,
            lat_deg: 47.0,
            fwd: (1.520_155_949_024_763e5, 2.240_187_042_098_001_1e5),
            inv: (2.094_395_102_393_195_6e-1, 8.203_047_484_373_344_7e-1),
        }],
        1e-6,
        1e-10,
    )?;
    assert_pipeline_parity(
        "+proj=aea +lat_0=30 +lon_0=105 +lat_1=25 +lat_2=47 +ellps=WGS84",
        &[
            PipelineGolden {
                lon_deg: 116.0,
                lat_deg: 39.0,
                fwd: (9.342_614_301_685_721_2e5, 1.067_067_962_617_146_1e6),
                inv: (2.024_581_932_313_422_4e0, 6.806_784_082_777_888_1e-1),
            },
            PipelineGolden {
                lon_deg: 120.0,
                lat_deg: 30.0,
                fwd: (1.424_561_025_650_721e6, 1.078_213_546_712_362e5),
                inv: (2.094_395_102_393_195_3e0, 5.235_987_755_982_987_1e-1),
            },
        ],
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
    let r_fwd = pipe_cart.transform(pt3)?;
    assert_approx_eq!(f64, r_fwd.x, -2.764_149_970_281_511_1e6, epsilon = 1e-7);
    assert_approx_eq!(f64, r_fwd.y, 4.787_648_188_267_582_1e6, epsilon = 1e-7);
    assert_approx_eq!(f64, r_fwd.z, 3.170_398_735_383_636_8e6, epsilon = 1e-7);
    let r_inv = pipe_cart.inverse(r_fwd)?;
    assert_approx_eq!(f64, r_inv.x, pt3.x, epsilon = 1e-11);
    assert_approx_eq!(f64, r_inv.y, pt3.y, epsilon = 1e-11);
    assert_approx_eq!(f64, r_inv.z, pt3.z, epsilon = 1e-7);

    // helmert 14-param PositionVector + CoordinateFrame
    for (conv, expected) in [
        (
            "position_vector",
            (
                -2.764_134_583_251_780_8e6,
                4.787_620_333_586_845_6e6,
                3.170_380_349_152_341e6,
            ),
        ),
        (
            "coordinate_frame",
            (
                -2.764_132_726_837_179_6e6,
                4.787_621_450_564_194_5e6,
                3.170_380_280_931_499_3e6,
            ),
        ),
    ] {
        let h_str = format!(
            "+proj=helmert +x=0.1 +y=-0.2 +z=0.3 +rx=0.01 +ry=-0.02 +rz=0.03 +s=0.5 +dx=0.001 +dy=0.002 +dz=-0.001 +drx=0.0001 +dry=0.0002 +drz=-0.0001 +ds=0.01 +t_epoch=2010.0 +convention={conv}"
        );
        let pipe_h = Pipeline::from_proj_str(&h_str)?;
        let ecef = Coord4D::xyzt(-2_764_132.0, 4_787_618.0, 3_170_378.0, 2024.0);
        let r_h = pipe_h.transform(ecef)?;
        assert_approx_eq!(f64, r_h.x, expected.0, epsilon = 1e-7);
        assert_approx_eq!(f64, r_h.y, expected.1, epsilon = 1e-7);
        assert_approx_eq!(f64, r_h.z, expected.2, epsilon = 1e-7);
        let r_hi = pipe_h.inverse(r_h)?;
        assert_approx_eq!(f64, r_hi.x, ecef.x, epsilon = 1e-6);
        assert_approx_eq!(f64, r_hi.y, ecef.y, epsilon = 1e-6);
        assert_approx_eq!(f64, r_hi.z, ecef.z, epsilon = 1e-6);
    }

    // molodensky
    let m_str = "+proj=molodensky +ellps=intl +da=-251 +df=-0.14192702e-4 +dx=-87 +dy=-98 +dz=-121";
    let pipe_m = Pipeline::from_proj_str(m_str)?;
    let r_m = pipe_m.transform(pt3)?;
    assert_approx_eq!(f64, r_m.x, 2.094_417_593_733_738_6e0, epsilon = 1e-10);
    assert_approx_eq!(f64, r_m.y, 5.235_730_967_238_772e-1, epsilon = 1e-10);
    assert_approx_eq!(f64, r_m.z, 1.818_866_753_499_800_7e2, epsilon = 1e-7);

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
    let r1 = t1.transform((4_760_096.421_921, 3_744_293.729_449))?;
    assert_approx_eq!(f64, r1.0, 1.450_880_291_060_502_2e6, epsilon = 1e-6);
    assert_approx_eq!(f64, r1.1, 1.141_263_011_160_478_2e6, epsilon = 1e-6);

    // 2. Dehua interchange (tools/pyxis-cli test_command_chain)
    let from = "+proj=tmerc +lat_0=0 +lon_0=118.5 +k=1 +x_0=500000 +y_0=0 +ellps=GRS80 +units=m +no_defs +type=crs";
    let to = "+proj=longlat +datum=WGS84 +no_defs +type=crs";
    let t2 = Transformer::from_crs(from, to)?.always_xy(true)?;
    let r2 = t2.transform((469_706.569_129_424_87, 2_821_763.831_232_311))?;
    assert_approx_eq!(f64, r2.0, 118.198_680_344_810_04, epsilon = 1e-11);
    assert_approx_eq!(f64, r2.1, 25.502_591_181_714_727, epsilon = 1e-11);

    // 3. EPSG:4326 -> EPSG:4496 & EPSG:3857
    for (epsg, expected) in [
        (
            "EPSG:4496",
            (1.995_559_073_888_900_9e7, 3.416_780_562_127_254_9e6),
        ),
        (
            "EPSG:3857",
            (1.335_833_889_519_282_8e7, 3.503_549_843_504_375_3e6),
        ),
    ] {
        let t = Transformer::from_crs("EPSG:4326", epsg)?.always_xy(true)?;
        let r = t.transform((120.0, 30.0))?;
        assert_approx_eq!(f64, r.0, expected.0, epsilon = 1e-6);
        assert_approx_eq!(f64, r.1, expected.1, epsilon = 1e-6);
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
