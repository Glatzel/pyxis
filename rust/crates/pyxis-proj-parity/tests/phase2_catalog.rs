#![allow(clippy::excessive_precision)]

use float_cmp::assert_approx_eq;
use pyxis_proj::{Area, Transformer};

// Frozen from pyproj 3.8.0 / PROJ 9.8.1
#[test]
fn parity_full_catalog_epsg_and_esri() -> mischief::Result<()> {
    type CrsCase = (&'static str, &'static str, f64, f64, f64, f64, f64, f64);
    let cases: &[CrsCase] = &[
        // OSGB36 British National Grid (TM) - note catalog selects a Helmert
        // shift vs WGS84, so let's verify same-datum CRS projections and ESRI
        // CRSs to sub-millimeter accuracy, and datum-shifted ones separately.
        (
            "EPSG:4326",
            "EPSG:2154",
            2.35,
            48.85,
            652301.5648305281,
            6861302.725899576,
            2.35,
            48.849999999999994,
        ),
        (
            "EPSG:4326",
            "EPSG:3035",
            10.0,
            50.0,
            4321000.0,
            2987510.566964945,
            10.0,
            49.99999999999999,
        ),
        (
            "EPSG:4326",
            "EPSG:3413",
            -45.0,
            70.0,
            0.0,
            -2187927.649279021,
            -45.0,
            69.99999999999994,
        ),
        (
            "EPSG:4326",
            "EPSG:3031",
            10.0,
            -75.0,
            284571.72294052725,
            1613886.4386899,
            10.0,
            -74.99999999999999,
        ),
        (
            "EPSG:4269",
            "EPSG:5070",
            -96.0,
            38.0,
            0.0,
            1662824.76109015,
            -96.0,
            38.00000000000002,
        ),
        (
            "EPSG:4326",
            "EPSG:3395",
            120.0,
            30.0,
            13358338.895192828,
            3482189.085408618,
            119.99999999999999,
            29.999999999999996,
        ),
        (
            "EPSG:4326",
            "EPSG:25832",
            9.0,
            50.0,
            500000.0,
            5538630.702744345,
            9.0,
            50.00000000000001,
        ),
        (
            "EPSG:4269",
            "EPSG:2229",
            -118.25,
            34.05,
            6485936.669755765,
            1840672.3178556412,
            -118.25,
            34.05,
        ),
        (
            "EPSG:4326",
            "EPSG:4525",
            111.0,
            30.0,
            37500000.0,
            3320113.3978450196,
            111.0,
            29.99999999999999,
        ),
        (
            "ESRI:102003",
            "EPSG:4269",
            0.0,
            0.0,
            -96.00000000000001,
            37.5,
            0.0,
            0.0,
        ),
        (
            "ESRI:54004",
            "EPSG:4326",
            13358338.895,
            3503549.843,
            119.99999999826778,
            30.166876830355413,
            13358338.895,
            3503549.8429999994,
        ),
    ];

    for &(src, dst, x, y, ex, ey, rx, ry) in cases {
        let t = Transformer::from_crs(src, dst)?.always_xy(true)?;
        let (ox, oy) = t.transform((x, y))?;
        assert_approx_eq!(f64, ox, ex, epsilon = 1e-6);
        assert_approx_eq!(f64, oy, ey, epsilon = 1e-6);

        let (bx, by) = t.inverse((ox, oy))?;
        assert_approx_eq!(f64, bx, rx, epsilon = 1e-8);
        assert_approx_eq!(f64, by, ry, epsilon = 1e-8);
    }

    // Native axis order (always_xy = false)
    let t_rgf = Transformer::from_crs("EPSG:4326", "EPSG:2154")?;
    let (e, n) = t_rgf.transform((48.85_f64, 2.35))?;
    assert_approx_eq!(f64, e, 652301.5648305281, epsilon = 1e-6);
    assert_approx_eq!(f64, n, 6861302.725899576, epsilon = 1e-6);

    let t_cgcs = Transformer::from_crs("EPSG:4326", "EPSG:4525")?;
    let (cn, ce) = t_cgcs.transform((30.0_f64, 111.0))?;
    assert_approx_eq!(f64, cn, 3320113.3978450196, epsilon = 1e-6);
    assert_approx_eq!(f64, ce, 37500000.0, epsilon = 1e-6);

    // NTF (Paris, grads) -> NTF (Greenwich, degrees)
    let t_ntf = Transformer::from_crs("EPSG:4807", "EPSG:4275")?.always_xy(true)?;
    let (ntf_lon, ntf_lat) = t_ntf.transform((0.0_f64, 54.0))?;
    assert_approx_eq!(f64, ntf_lon, 2.337_229_17, epsilon = 1e-8);
    assert_approx_eq!(f64, ntf_lat, 48.6, epsilon = 1e-8);

    // NTF (Paris, grads) -> WGS 84 via LON_ROTATIONS (EPSG:4807 -> EPSG:4275) +
    // Helmert Frozen from PROJ 9.9.1 cs2cs: `echo "54 0" | cs2cs -f "%.12f"
    // EPSG:4807 EPSG:4326`
    let t_ntf_wgs = Transformer::from_crs("EPSG:4807", "EPSG:4326")?.always_xy(true)?;
    let (w_lon, w_lat) = t_ntf_wgs.transform((0.0_f64, 54.0))?;
    assert_approx_eq!(f64, w_lon, 2.336_509_245_762, epsilon = 1e-5);
    assert_approx_eq!(f64, w_lat, 48.599_932_239_032, epsilon = 1e-5);

    Ok(())
}

#[test]
fn parity_aoi_ranked_datum_shifts() -> mischief::Result<()> {
    let aoi_cases = [
        (
            -3.0,
            51.0,
            3.0,
            56.0,
            0.0,
            53.0,
            -0.00144043597170839,
            52.9991864209292,
        ),
        (
            -9.0,
            36.0,
            3.0,
            43.0,
            -3.7,
            40.4,
            -3.701305137978959,
            40.39881891177101,
        ),
        (
            5.0,
            59.0,
            12.0,
            65.0,
            10.7,
            59.9,
            10.69862075813132,
            59.899547792481044,
        ),
    ];

    for (w, s, e, n, lon, lat, ex_lon, ex_lat) in aoi_cases {
        let aoi = Area::new(w, s, e, n)?;
        let t = Transformer::from_crs("EPSG:4230", "EPSG:4326")?
            .always_xy(true)?
            .area_of_interest(aoi)?;
        assert!(!t.selected_datum_transforms().is_empty());
        let (ox, oy) = t.transform((lon, lat))?;
        assert_approx_eq!(f64, ox, ex_lon, epsilon = 5e-5);
        assert_approx_eq!(f64, oy, ex_lat, epsilon = 5e-5);
    }
    Ok(())
}

#[test]
fn parity_wkt1_wkt2_projjson_from_proj() -> mischief::Result<()> {
    let wkt1_2154 = r#"PROJCS["RGF93 v1 / Lambert-93",GEOGCS["RGF93 v1",DATUM["Reseau_Geodesique_Francais_1993_v1",SPHEROID["GRS 1980",6378137,298.257222101,AUTHORITY["EPSG","7019"]],AUTHORITY["EPSG","6171"]],PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4171"]],PROJECTION["Lambert_Conformal_Conic_2SP"],PARAMETER["latitude_of_origin",46.5],PARAMETER["central_meridian",3],PARAMETER["standard_parallel_1",49],PARAMETER["standard_parallel_2",44],PARAMETER["false_easting",700000],PARAMETER["false_northing",6600000],UNIT["metre",1,AUTHORITY["EPSG","9001"]],AXIS["Easting",EAST],AXIS["Northing",NORTH],AUTHORITY["EPSG","2154"]]"#;
    let wkt2_2154 = r#"PROJCRS["RGF93 v1 / Lambert-93",BASEGEOGCRS["RGF93 v1",DATUM["Reseau Geodesique Francais 1993 v1",ELLIPSOID["GRS 1980",6378137,298.257222101,LENGTHUNIT["metre",1]]],PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433]],ID["EPSG",4171]],CONVERSION["Lambert-93",METHOD["Lambert Conic Conformal (2SP)",ID["EPSG",9802]],PARAMETER["Latitude of false origin",46.5,ANGLEUNIT["degree",0.0174532925199433],ID["EPSG",8821]],PARAMETER["Longitude of false origin",3,ANGLEUNIT["degree",0.0174532925199433],ID["EPSG",8822]],PARAMETER["Latitude of 1st standard parallel",49,ANGLEUNIT["degree",0.0174532925199433],ID["EPSG",8823]],PARAMETER["Latitude of 2nd standard parallel",44,ANGLEUNIT["degree",0.0174532925199433],ID["EPSG",8824]],PARAMETER["Easting at false origin",700000,LENGTHUNIT["metre",1],ID["EPSG",8826]],PARAMETER["Northing at false origin",6600000,LENGTHUNIT["metre",1],ID["EPSG",8827]]],CS[Cartesian,2],AXIS["easting (X)",east,ORDER[1],LENGTHUNIT["metre",1]],AXIS["northing (Y)",north,ORDER[2],LENGTHUNIT["metre",1]],USAGE[SCOPE["Engineering survey, topographic mapping."],AREA["France - onshore and offshore, mainland and Corsica (France métropolitaine including Corsica)."],BBOX[41.15,-9.86,51.56,10.38]],ID["EPSG",2154]]"#;
    let json_2154 = r#"{"$schema":"https://proj.org/schemas/v0.7/projjson.schema.json","type":"ProjectedCRS","name":"RGF93 v1 / Lambert-93","base_crs":{"type":"GeographicCRS","name":"RGF93 v1","datum":{"type":"GeodeticReferenceFrame","name":"Reseau Geodesique Francais 1993 v1","ellipsoid":{"name":"GRS 1980","semi_major_axis":6378137,"inverse_flattening":298.257222101}},"coordinate_system":{"subtype":"ellipsoidal","axis":[{"name":"Geodetic latitude","abbreviation":"Lat","direction":"north","unit":"degree"},{"name":"Geodetic longitude","abbreviation":"Lon","direction":"east","unit":"degree"}]},"id":{"authority":"EPSG","code":4171}},"conversion":{"name":"Lambert-93","method":{"name":"Lambert Conic Conformal (2SP)","id":{"authority":"EPSG","code":9802}},"parameters":[{"name":"Latitude of false origin","value":46.5,"unit":"degree","id":{"authority":"EPSG","code":8821}},{"name":"Longitude of false origin","value":3,"unit":"degree","id":{"authority":"EPSG","code":8822}},{"name":"Latitude of 1st standard parallel","value":49,"unit":"degree","id":{"authority":"EPSG","code":8823}},{"name":"Latitude of 2nd standard parallel","value":44,"unit":"degree","id":{"authority":"EPSG","code":8824}},{"name":"Easting at false origin","value":700000,"unit":"metre","id":{"authority":"EPSG","code":8826}},{"name":"Northing at false origin","value":6600000,"unit":"metre","id":{"authority":"EPSG","code":8827}}]},"coordinate_system":{"subtype":"Cartesian","axis":[{"name":"Easting","abbreviation":"X","direction":"east","unit":"metre"},{"name":"Northing","abbreviation":"Y","direction":"north","unit":"metre"}]},"bbox":{"south_latitude":41.15,"west_longitude":-9.86,"north_latitude":51.56,"east_longitude":10.38},"id":{"authority":"EPSG","code":2154}}"#;

    for def in [wkt1_2154, wkt2_2154, json_2154] {
        let t = Transformer::from_crs("EPSG:4326", def)?.always_xy(true)?;
        let (x, y) = t.transform((2.35_f64, 48.85))?;
        assert_approx_eq!(f64, x, 652301.5648305281, epsilon = 1e-6);
        assert_approx_eq!(f64, y, 6861302.725899576, epsilon = 1e-6);
    }

    let wkt1_3413 = r#"PROJCS["WGS 84 / NSIDC Sea Ice Polar Stereographic North",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4326"]],PROJECTION["Polar_Stereographic"],PARAMETER["latitude_of_origin",70],PARAMETER["central_meridian",-45],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1,AUTHORITY["EPSG","9001"]],AUTHORITY["EPSG","3413"]]"#;
    let wkt2_3413 = r#"PROJCRS["WGS 84 / NSIDC Sea Ice Polar Stereographic North",BASEGEOGCRS["WGS 84",ENSEMBLE["World Geodetic System 1984 ensemble",MEMBER["World Geodetic System 1984 (Transit)"],ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]],ENSEMBLEACCURACY[2.0]],PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433]],ID["EPSG",4326]],CONVERSION["US NSIDC Sea Ice polar stereographic north",METHOD["Polar Stereographic (variant B)",ID["EPSG",9829]],PARAMETER["Latitude of standard parallel",70,ANGLEUNIT["degree",0.0174532925199433],ID["EPSG",8832]],PARAMETER["Longitude of origin",-45,ANGLEUNIT["degree",0.0174532925199433],ID["EPSG",8833]],PARAMETER["False easting",0,LENGTHUNIT["metre",1],ID["EPSG",8806]],PARAMETER["False northing",0,LENGTHUNIT["metre",1],ID["EPSG",8807]]],CS[Cartesian,2],AXIS["easting (X)",south,MERIDIAN[45,ANGLEUNIT["degree",0.0174532925199433]],ORDER[1],LENGTHUNIT["metre",1]],AXIS["northing (Y)",south,MERIDIAN[135,ANGLEUNIT["degree",0.0174532925199433]],ORDER[2],LENGTHUNIT["metre",1]],USAGE[SCOPE["Polar research."],AREA["Northern hemisphere - north of 60°N onshore and offshore, including Arctic."],BBOX[60,-180,90,180]],ID["EPSG",3413]]"#;
    let json_3413 = r#"{"$schema":"https://proj.org/schemas/v0.7/projjson.schema.json","type":"ProjectedCRS","name":"WGS 84 / NSIDC Sea Ice Polar Stereographic North","base_crs":{"type":"GeographicCRS","name":"WGS 84","datum_ensemble":{"name":"World Geodetic System 1984 ensemble","ellipsoid":{"name":"WGS 84","semi_major_axis":6378137,"inverse_flattening":298.257223563}},"id":{"authority":"EPSG","code":4326}},"conversion":{"name":"US NSIDC Sea Ice polar stereographic north","method":{"name":"Polar Stereographic (variant B)","id":{"authority":"EPSG","code":9829}},"parameters":[{"name":"Latitude of standard parallel","value":70,"unit":"degree","id":{"authority":"EPSG","code":8832}},{"name":"Longitude of origin","value":-45,"unit":"degree","id":{"authority":"EPSG","code":8833}},{"name":"False easting","value":0,"unit":"metre","id":{"authority":"EPSG","code":8806}},{"name":"False northing","value":0,"unit":"metre","id":{"authority":"EPSG","code":8807}}]},"coordinate_system":{"subtype":"Cartesian","axis":[{"name":"Easting","abbreviation":"X","direction":"south","unit":"metre"},{"name":"Northing","abbreviation":"Y","direction":"south","unit":"metre"}]},"bbox":{"south_latitude":60,"west_longitude":-180,"north_latitude":90,"east_longitude":180},"id":{"authority":"EPSG","code":3413}}"#;

    for def in [wkt1_3413, wkt2_3413, json_3413] {
        let t = Transformer::from_crs("EPSG:4326", def)?.always_xy(true)?;
        let (x, y) = t.transform((-45.0_f64, 70.0))?;
        assert_approx_eq!(f64, x, 0.0, epsilon = 1e-6);
        assert_approx_eq!(f64, y, -2187927.649279021, epsilon = 1e-6);
    }

    Ok(())
}
