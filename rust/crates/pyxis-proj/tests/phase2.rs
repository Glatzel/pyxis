#![allow(clippy::excessive_precision)]

use float_cmp::assert_approx_eq;
use pyxis::Ellipsoid;
use pyxis_proj::op::datum::Helmert;
use pyxis_proj::{
    Area, AuthorityCode, AxisOrder, BuiltinCatalog, Catalog, Crs, CrsKind, DatumTransform,
    Direction, ProjectionSpec, PyxisProjError, Transformer,
};

#[test]
fn area_geometry_and_antimeridian() -> Result<(), PyxisProjError> {
    assert!(Area::new(-200.0, 0.0, 10.0, 10.0).is_err());
    assert!(Area::new(0.0, 20.0, 10.0, 10.0).is_err());
    assert!(Area::new(f64::NAN, 0.0, 10.0, 10.0).is_err());

    let fiji = Area::new(175.0, -22.0, -178.0, -12.0)?;
    assert!(fiji.contains_point(178.0, -18.0));
    assert!(fiji.contains_point(-179.0, -18.0));
    assert!(!fiji.contains_point(0.0, -18.0));
    assert_approx_eq!(f64, fiji.area_deg2(), 7.0 * 10.0, epsilon = 1e-12);

    let east_hem = Area::new(170.0, -30.0, 180.0, 0.0)?;
    assert!(fiji.intersects(&east_hem));
    assert_approx_eq!(
        f64,
        fiji.intersection_area_deg2(&east_hem),
        5.0 * 10.0,
        epsilon = 1e-12
    );

    let fiji_west = Area::new(176.0, -20.0, -179.0, -15.0)?;
    let inter = fiji.intersection(&fiji_west).expect("must intersect");
    assert_approx_eq!(f64, inter.west_lon_deg, 176.0, epsilon = 1e-12);
    assert_approx_eq!(f64, inter.east_lon_deg, -179.0, epsilon = 1e-12);

    let world = Area::world();
    assert_approx_eq!(f64, world.overlap_fraction(&fiji), 1.0, epsilon = 1e-12);
    Ok(())
}

#[test]
fn wkt1_and_wkt2_roundtrip_all_variants() -> Result<(), PyxisProjError> {
    let specs = [
        ProjectionSpec::TransverseMercator {
            lon_0_deg: 9.0,
            lat_0_deg: 0.0,
            k_0: 0.9996,
            x_0: 500_000.0,
            y_0: 0.0,
            to_meter: 1.0,
        },
        ProjectionSpec::LambertConformalConic1Sp {
            lon_0_deg: 3.0,
            lat_0_deg: 46.5,
            k_0: 0.999,
            x_0: 700_000.0,
            y_0: 6_600_000.0,
            to_meter: 1.0,
        },
        ProjectionSpec::LambertConformalConic2Sp {
            lon_0_deg: -116.25,
            lat_0_deg: 32.166_666_666_666_664,
            lat_1_deg: 33.883_333_333_333_33,
            lat_2_deg: 32.783_333_333_333_33,
            x_0: 2_000_000.000_101_6,
            y_0: 500_000.000_101_6,
            to_meter: 1200.0 / 3937.0,
        },
        ProjectionSpec::Mercator1Sp {
            lon_0_deg: 0.0,
            k_0: 1.0,
            x_0: 0.0,
            y_0: 0.0,
            to_meter: 1.0,
        },
        ProjectionSpec::Mercator2Sp {
            lon_0_deg: 0.0,
            lat_ts_deg: 30.0,
            x_0: 0.0,
            y_0: 0.0,
            to_meter: 1.0,
        },
        ProjectionSpec::WebMercator {
            lon_0_deg: 0.0,
            x_0: 0.0,
            y_0: 0.0,
            to_meter: 1.0,
        },
        ProjectionSpec::LambertAzimuthalEqualArea {
            lon_0_deg: 10.0,
            lat_0_deg: 52.0,
            x_0: 4_321_000.0,
            y_0: 3_210_000.0,
            to_meter: 1.0,
        },
        ProjectionSpec::Stereographic {
            lon_0_deg: -45.0,
            lat_0_deg: 90.0,
            lat_ts_deg: Some(70.0),
            k_0: 1.0,
            x_0: 0.0,
            y_0: 0.0,
            to_meter: 1.0,
        },
        ProjectionSpec::AlbersEqualArea {
            lon_0_deg: -96.0,
            lat_0_deg: 23.0,
            lat_1_deg: 29.5,
            lat_2_deg: 45.5,
            x_0: 0.0,
            y_0: 0.0,
            to_meter: 1.0,
        },
    ];

    for spec in specs {
        let crs = Crs {
            code: Some(AuthorityCode::epsg(99999)),
            name: Some("Test \"Quoted\" CRS".into()),
            datum_name: Some("WGS 84".into()),
            ellipsoid_name: Some("WGS 84".into()),
            pm_name: Some("Greenwich".into()),
            base_crs_code: Some(AuthorityCode::epsg(4326)),
            area_of_use: Some(Area::new(-10.0, 20.0, 10.0, 50.0)?),
            kind: CrsKind::Projected {
                ellipsoid: Ellipsoid::wgs84(),
                pm_deg: 0.0,
                towgs84: Some([10.0, -20.0, 30.0, 0.1, -0.2, 0.3, 1.5]),
                projection: spec.build_operation(Ellipsoid::wgs84())?,
                spec: Some(spec),
                axis_order: AxisOrder::EastingNorthing,
            },
        };

        let wkt1 = crs.to_wkt1()?;
        let rt1 = Crs::from_wkt(&wkt1)?;
        assert_eq!(rt1.ellipsoid_name(), Some("WGS 84"));
        assert_eq!(rt1.pm_name(), Some("Greenwich"));
        assert_eq!(rt1.axis_order(), AxisOrder::EastingNorthing);
        assert_eq!(
            rt1.towgs84(),
            Some([10.0, -20.0, 30.0, 0.1, -0.2, 0.3, 1.5])
        );
        assert_approx_eq!(
            f64,
            rt1.projection_spec().unwrap().to_meter(),
            spec.to_meter(),
            epsilon = 1e-12
        );

        let wkt2 = crs.to_wkt2()?;
        let rt2 = Crs::from_wkt(&wkt2)?;
        assert_eq!(rt2.ellipsoid_name(), Some("WGS 84"));
        assert_eq!(rt2.area_of_use(), Some(Area::new(-10.0, 20.0, 10.0, 50.0)?));
        let expected_towgs = [10.0, -20.0, 30.0, 0.1, -0.2, 0.3, 1.5];
        let actual_towgs = rt2.towgs84().unwrap();
        for (a, e) in actual_towgs.iter().zip(expected_towgs.iter()) {
            assert_approx_eq!(f64, *a, *e, epsilon = 1e-12);
        }
    }

    // Syntax error diagnostics include byte offset
    let err = Crs::from_wkt("GEOGCS[\"bad\"").unwrap_err();
    assert!(matches!(
        err,
        PyxisProjError::ParseWkt {
            position: Some(_),
            ..
        }
    ));
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn projjson_roundtrip_and_bound_crs() -> Result<(), PyxisProjError> {
    let crs = Crs::parse(
        "+proj=tmerc +lon_0=9 +k=0.9996 +x_0=500000 +ellps=bessel +towgs84=598.1,73.7,418.2,0.202,0.045,-2.455,6.7 +type=crs",
    )?;
    let json = crs.to_projjson_pretty()?;
    let parsed = Crs::from_projjson(&json)?;
    assert_eq!(
        parsed.towgs84(),
        Some([598.1, 73.7, 418.2, 0.202, 0.045, -2.455, 6.7])
    );

    let t1 = Transformer::from_crs(&json, "EPSG:4326")?.always_xy(true)?;
    let t2 = Transformer::from_crs(
        "+proj=tmerc +lon_0=9 +k=0.9996 +x_0=500000 +ellps=bessel +towgs84=598.1,73.7,418.2,0.202,0.045,-2.455,6.7 +type=crs",
        "EPSG:4326",
    )?
    .always_xy(true)?;
    let (lon1, lat1) = t1.transform((500_000.0_f64, 5_500_000.0))?;
    let (lon2, lat2) = t2.transform((500_000.0_f64, 5_500_000.0))?;
    assert_approx_eq!(f64, lon1, lon2, epsilon = 1e-11);
    assert_approx_eq!(f64, lat1, lat2, epsilon = 1e-11);
    Ok(())
}

struct MockAoiCatalog;

impl Catalog for MockAoiCatalog {
    fn lookup_crs(&self, authority: &str, code: u32) -> Option<Crs> {
        if authority.eq_ignore_ascii_case("EPSG") && code == 4230 {
            return Some(Crs {
                code: Some(AuthorityCode::epsg(4230)),
                name: Some("ED50".into()),
                datum_name: Some("European Datum 1950".into()),
                ellipsoid_name: Some("International 1924".into()),
                pm_name: Some("Greenwich".into()),
                base_crs_code: None,
                area_of_use: None,
                kind: CrsKind::Geographic {
                    ellipsoid: Ellipsoid::from_semi_major_and_invf(6_378_388.0, 297.0).ok()?,
                    pm_deg: 0.0,
                    unit_to_rad: core::f64::consts::PI / 180.0,
                    towgs84: None,
                    axis_order: AxisOrder::LatLon,
                },
            });
        }
        BuiltinCatalog.lookup_crs(authority, code)
    }

    fn lookup_datum_transforms(
        &self,
        source_geog: (&str, u32),
        target_geog: (&str, u32),
    ) -> Vec<(DatumTransform, Direction)> {
        if source_geog == ("EPSG", 4230) && target_geog == ("EPSG", 4326) {
            vec![
                (
                    DatumTransform {
                        code: Some(AuthorityCode::epsg(1001)),
                        name: "Broad low-acc".into(),
                        source_crs: AuthorityCode::epsg(4230),
                        target_crs: AuthorityCode::epsg(4326),
                        helmert: Helmert::from_towgs84([-87.0, -98.0, -121.0, 0.0, 0.0, 0.0, 0.0]),
                        area_of_use: Area::new(-10.0, 35.0, 30.0, 72.0).unwrap(),
                        accuracy_m: Some(10.0),
                    },
                    Direction::Forward,
                ),
                (
                    DatumTransform {
                        code: Some(AuthorityCode::epsg(1002)),
                        name: "Regional high-acc".into(),
                        source_crs: AuthorityCode::epsg(4230),
                        target_crs: AuthorityCode::epsg(4326),
                        helmert: Helmert::from_towgs84([
                            -125.0, -108.0, -112.0, 0.0, 0.0, 0.0, 0.0,
                        ]),
                        area_of_use: Area::new(-9.0, 36.0, 3.0, 44.0).unwrap(),
                        accuracy_m: Some(1.0),
                    },
                    Direction::Forward,
                ),
            ]
        } else {
            Vec::new()
        }
    }
}

#[test]
fn custom_catalog_aoi_ranking_selects_best_transform() -> Result<(), PyxisProjError> {
    let t_broad = Transformer::with_catalog("EPSG:4230", "EPSG:4326", &MockAoiCatalog)?
        .always_xy(true)?
        .area_of_interest(Area::new(10.0, 55.0, 20.0, 62.0)?)?;
    assert_eq!(
        t_broad.selected_datum_transforms()[0]
            .code
            .as_ref()
            .map(|c| c.code.as_str()),
        Some("1001")
    );

    let t_spain = t_broad
        .clone()
        .area_of_interest(Area::new(-6.0, 38.0, -1.0, 42.0)?)?;
    assert_eq!(
        t_spain.selected_datum_transforms()[0]
            .code
            .as_ref()
            .map(|c| c.code.as_str()),
        Some("1002")
    );

    let (lon1, lat1) = t_broad.transform((-3.7_f64, 40.4))?;
    let (lon2, lat2) = t_spain.transform((-3.7_f64, 40.4))?;
    assert!((lon1 - lon2).abs() > 1e-5 || (lat1 - lat2).abs() > 1e-5);

    let ranked = t_spain.candidate_transforms();
    assert_eq!(ranked.len(), 2);
    assert_eq!(
        ranked[0].transforms[0]
            .code
            .as_ref()
            .map(|c| c.code.as_str()),
        Some("1002")
    );
    Ok(())
}

#[test]
fn wkt2_compound_and_dynamic_and_projjson_compound() -> Result<(), PyxisProjError> {
    let compound_wkt = r#"COMPOUNDCRS["WGS 84 + EGM96 height",GEOGCRS["WGS 84",DYNAMIC[FRAMEEPOCH[2005.0]],DATUM["World Geodetic System 1984",ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],CS[ellipsoidal,2],AXIS["geodetic latitude (Lat)",north,ORDER[1],ANGLEUNIT["degree",0.0174532925199433]],AXIS["geodetic longitude (Lon)",east,ORDER[2],ANGLEUNIT["degree",0.0174532925199433]],ID["EPSG",4326]],VERTCRS["EGM96 height",VDATUM["EGM96 geoid"],CS[vertical,1],AXIS["gravity-related height (H)",up,LENGTHUNIT["metre",1]]]]"#;
    let crs = Crs::from_wkt(compound_wkt)?;
    assert_eq!(crs.code(), Some(&AuthorityCode::epsg(4326)));
    assert_eq!(crs.ellipsoid_name(), Some("WGS 84"));

    #[cfg(feature = "serde")]
    {
        let compound_json = r#"{"type":"CompoundCRS","name":"WGS 84 + EGM96","components":[{"type":"GeographicCRS","name":"WGS 84","datum":{"type":"GeodeticReferenceFrame","name":"World Geodetic System 1984","ellipsoid":{"name":"WGS 84","semi_major_axis":6378137,"inverse_flattening":298.257223563}},"coordinate_system":{"subtype":"ellipsoidal","axis":[{"name":"Geodetic latitude","direction":"north","unit":"degree"},{"name":"Geodetic longitude","direction":"east","unit":"degree"}]},"id":{"authority":"EPSG","code":4326}},{"type":"VerticalCRS","name":"EGM96"}]}"#;
        let jc = Crs::from_projjson(compound_json)?;
        assert_eq!(jc.code(), Some(&AuthorityCode::epsg(4326)));
        assert_eq!(jc.ellipsoid_name(), Some("WGS 84"));
    }
    Ok(())
}

#[cfg(feature = "proj-db")]
#[test]
fn runtime_proj_db_catalog_env_parity() -> Result<(), PyxisProjError> {
    let Ok(db_path) = std::env::var("PROJ_DB_PATH") else {
        return Ok(());
    };
    let db = pyxis_proj::ProjDbCatalog::open(&db_path)?;
    assert!(db.proj_version().is_some());

    // EPSG:4807 (NTF Paris, grads) -> EPSG:4326 (WGS 84) via prime-meridian
    // sibling + Helmert
    assert!(
        db.lookup_datum_siblings("EPSG", 4807)
            .iter()
            .any(|(a, c)| a == "EPSG" && *c == 4275),
        "siblings: {:?}",
        db.lookup_datum_siblings("EPSG", 4807)
    );
    assert!(
        !db.lookup_datum_transforms(("EPSG", 4275), ("EPSG", 4326))
            .is_empty(),
        "4275->4326 helmert empty"
    );
    let t_db = Transformer::with_catalog("EPSG:4807", "EPSG:4326", &db)?.always_xy(true)?;
    let t_bin = Transformer::from_crs("EPSG:4807", "EPSG:4326")?.always_xy(true)?;
    let (lon_db, lat_db) = t_db.transform((0.0_f64, 54.0))?;
    let (lon_bin, lat_bin) = t_bin.transform((0.0_f64, 54.0))?;
    assert_approx_eq!(f64, lon_db, lon_bin, epsilon = 1e-10);
    assert_approx_eq!(f64, lat_db, lat_bin, epsilon = 1e-10);

    // Extra authority only in proj.db (not in generated EPSG+ESRI table)
    let ignf = db
        .lookup_crs("IGNF", 4326)
        .or_else(|| db.lookup_crs("EPSG", 2154));
    assert!(ignf.is_some());
    assert_eq!(
        db.lookup_crs("EPSG", 2154).unwrap().ellipsoid_name(),
        Some("GRS 1980")
    );
    Ok(())
}

#[cfg(feature = "proj-db")]
#[test]
fn runtime_proj_db_catalog_error_on_missing_file() {
    let res = pyxis_proj::ProjDbCatalog::open("/nonexistent/path/proj.db");
    assert!(matches!(res, Err(PyxisProjError::ProjDb { .. })));
}

#[cfg(feature = "full-catalog")]
#[test]
fn full_catalog_prime_meridian_and_grad_roundtrip() -> Result<(), PyxisProjError> {
    assert!(BuiltinCatalog::crs_count() > 7_000);
    assert!(BuiltinCatalog::datum_transform_count() > 1_500);

    let t = Transformer::from_crs("EPSG:4807", "EPSG:4326")?.always_xy(true)?;
    let (lon, lat) = t.transform((0.0_f64, 54.0))?;
    // Paris PM ~ 2.3372 deg E, 54 grad = 48.6 deg N
    assert!((lon - 2.3365).abs() < 0.01);
    assert!((lat - 48.6).abs() < 0.01);
    let (g_lon, g_lat) = t.inverse((lon, lat))?;
    assert_approx_eq!(f64, g_lon, 0.0, epsilon = 1e-6);
    assert_approx_eq!(f64, g_lat, 54.0, epsilon = 1e-6);
    Ok(())
}
