//! Built-in registries for PROJ operations, ellipsoids, units, prime
//! meridians, and datums.

use pyxis::Ellipsoid;

use crate::op::{OpCapabilities, OpCategory, OpMeta};

/// Built-in ellipsoid entry matching PROJ's `proj_list_ellps`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EllipsoidEntry {
    /// PROJ `+ellps=<id>` identifier.
    pub id: &'static str,
    /// Human-readable ellipsoid name.
    pub name: &'static str,
    /// Semi-major axis `a` in meters.
    pub semi_major_axis: f64,
    /// Inverse flattening `1/f` (`f64::INFINITY` for sphere).
    pub inverse_flattening: f64,
}

impl EllipsoidEntry {
    /// Constructs a [`pyxis::Ellipsoid`] from this entry.
    #[must_use]
    pub fn to_ellipsoid(self) -> Ellipsoid<f64> {
        Ellipsoid::from_semi_major_and_invf(self.semi_major_axis, self.inverse_flattening)
            .expect("built-in ellipsoid entry must be valid")
    }
}

/// Built-in linear or angular unit entry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UnitEntry {
    /// PROJ `+units=<id>` identifier.
    pub id: &'static str,
    /// Human-readable unit name.
    pub name: &'static str,
    /// Multiplicative factor to meters (for linear) or radians (for angular).
    pub factor: f64,
    /// `true` if angular unit, `false` if linear unit.
    pub is_angular: bool,
}

/// Built-in prime meridian entry matching PROJ's `proj_list_prime_meridians`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrimeMeridianEntry {
    /// PROJ `+pm=<id>` identifier.
    pub id: &'static str,
    /// Offset east of Greenwich in degrees.
    pub offset_deg: f64,
}

/// Built-in datum entry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DatumEntry {
    /// PROJ `+datum=<id>` identifier.
    pub id: &'static str,
    /// Associated ellipsoid identifier.
    pub ellipsoid_id: &'static str,
    /// Optional 7-parameter `+towgs84` transform to WGS84
    /// `[dx, dy, dz, rx_arcsec, ry_arcsec, rz_arcsec, ds_ppm]`.
    pub towgs84: Option<[f64; 7]>,
}

const ELLIPSOIDS: &[EllipsoidEntry] = &[
    EllipsoidEntry {
        id: "WGS84",
        name: "WGS 84",
        semi_major_axis: 6_378_137.0,
        inverse_flattening: 298.257_223_563,
    },
    EllipsoidEntry {
        id: "GRS80",
        name: "GRS 1980(IUGG, 1980)",
        semi_major_axis: 6_378_137.0,
        inverse_flattening: 298.257_222_101,
    },
    EllipsoidEntry {
        id: "CGCS2000",
        name: "China Geodetic Coordinate System 2000",
        semi_major_axis: 6_378_137.0,
        inverse_flattening: 298.257_222_101,
    },
    EllipsoidEntry {
        id: "intl",
        name: "International 1909 (Hayford)",
        semi_major_axis: 6_378_388.0,
        inverse_flattening: 297.0,
    },
    EllipsoidEntry {
        id: "krass",
        name: "Krassovsky, 1942",
        semi_major_axis: 6_378_245.0,
        inverse_flattening: 298.3,
    },
    EllipsoidEntry {
        id: "bessel",
        name: "Bessel 1841",
        semi_major_axis: 6_377_397.155,
        inverse_flattening: 299.152_812_8,
    },
    EllipsoidEntry {
        id: "clrk66",
        name: "Clarke 1866",
        semi_major_axis: 6_378_206.4,
        inverse_flattening: 294.978_698_213_898_2,
    },
    EllipsoidEntry {
        id: "clrk80",
        name: "Clarke 1880 mod.",
        semi_major_axis: 6_378_249.145,
        inverse_flattening: 293.465,
    },
    EllipsoidEntry {
        id: "clrk80ign",
        name: "Clarke 1880 (IGN)",
        semi_major_axis: 6_378_249.2,
        inverse_flattening: 293.466_021_293_626_9,
    },
    EllipsoidEntry {
        id: "airy",
        name: "Airy 1830",
        semi_major_axis: 6_377_563.396,
        inverse_flattening: 299.324_964_6,
    },
    EllipsoidEntry {
        id: "mod_airy",
        name: "Modified Airy",
        semi_major_axis: 6_377_340.189,
        inverse_flattening: 299.324_964_6,
    },
    EllipsoidEntry {
        id: "WGS72",
        name: "WGS 72",
        semi_major_axis: 6_378_135.0,
        inverse_flattening: 298.26,
    },
    EllipsoidEntry {
        id: "WGS66",
        name: "WGS 66",
        semi_major_axis: 6_378_145.0,
        inverse_flattening: 298.25,
    },
    EllipsoidEntry {
        id: "WGS60",
        name: "WGS 60",
        semi_major_axis: 6_378_165.0,
        inverse_flattening: 298.3,
    },
    EllipsoidEntry {
        id: "GRS67",
        name: "GRS 67(IUGG 1967)",
        semi_major_axis: 6_378_160.0,
        inverse_flattening: 298.247_167_427,
    },
    EllipsoidEntry {
        id: "aust_SA",
        name: "Australian Natl & S. Amer. 1969",
        semi_major_axis: 6_378_160.0,
        inverse_flattening: 298.25,
    },
    EllipsoidEntry {
        id: "helmert",
        name: "Helmert 1906",
        semi_major_axis: 6_378_200.0,
        inverse_flattening: 298.3,
    },
    EllipsoidEntry {
        id: "evrst30",
        name: "Everest 1830",
        semi_major_axis: 6_377_276.345,
        inverse_flattening: 300.801_7,
    },
    EllipsoidEntry {
        id: "evrstSS",
        name: "Everest 1830 (Sabah & Sarawak)",
        semi_major_axis: 6_377_298.556,
        inverse_flattening: 300.801_7,
    },
    EllipsoidEntry {
        id: "evrst48",
        name: "Everest 1948",
        semi_major_axis: 6_377_304.063,
        inverse_flattening: 300.801_7,
    },
    EllipsoidEntry {
        id: "evrst56",
        name: "Everest 1956",
        semi_major_axis: 6_377_301.243,
        inverse_flattening: 300.801_7,
    },
    EllipsoidEntry {
        id: "evrst69",
        name: "Everest 1969",
        semi_major_axis: 6_377_295.664,
        inverse_flattening: 300.801_7,
    },
    EllipsoidEntry {
        id: "IAU76",
        name: "IAU 1976",
        semi_major_axis: 6_378_140.0,
        inverse_flattening: 298.257,
    },
    EllipsoidEntry {
        id: "sphere",
        name: "Normal Sphere (r=6370997)",
        semi_major_axis: 6_370_997.0,
        inverse_flattening: f64::INFINITY,
    },
];

const UNITS: &[UnitEntry] = &[
    UnitEntry {
        id: "km",
        name: "Kilometer",
        factor: 1000.0,
        is_angular: false,
    },
    UnitEntry {
        id: "m",
        name: "Meter",
        factor: 1.0,
        is_angular: false,
    },
    UnitEntry {
        id: "dm",
        name: "Decimeter",
        factor: 0.1,
        is_angular: false,
    },
    UnitEntry {
        id: "cm",
        name: "Centimeter",
        factor: 0.01,
        is_angular: false,
    },
    UnitEntry {
        id: "mm",
        name: "Millimeter",
        factor: 0.001,
        is_angular: false,
    },
    UnitEntry {
        id: "kmi",
        name: "International Nautical Mile",
        factor: 1852.0,
        is_angular: false,
    },
    UnitEntry {
        id: "in",
        name: "International Inch",
        factor: 0.0254,
        is_angular: false,
    },
    UnitEntry {
        id: "ft",
        name: "International Foot",
        factor: 0.3048,
        is_angular: false,
    },
    UnitEntry {
        id: "yd",
        name: "International Yard",
        factor: 0.9144,
        is_angular: false,
    },
    UnitEntry {
        id: "mi",
        name: "International Statute Mile",
        factor: 1609.344,
        is_angular: false,
    },
    UnitEntry {
        id: "fath",
        name: "International Fathom",
        factor: 1.8288,
        is_angular: false,
    },
    UnitEntry {
        id: "ch",
        name: "International Chain",
        factor: 20.1168,
        is_angular: false,
    },
    UnitEntry {
        id: "link",
        name: "International Link",
        factor: 0.201_168,
        is_angular: false,
    },
    UnitEntry {
        id: "us-in",
        name: "U.S. Surveyor's Inch",
        factor: 1.0 / 39.37,
        is_angular: false,
    },
    UnitEntry {
        id: "us-ft",
        name: "U.S. Surveyor's Foot",
        factor: 1200.0 / 3937.0,
        is_angular: false,
    },
    UnitEntry {
        id: "us-yd",
        name: "U.S. Surveyor's Yard",
        factor: 3600.0 / 3937.0,
        is_angular: false,
    },
    UnitEntry {
        id: "us-ch",
        name: "U.S. Surveyor's Chain",
        factor: 20.116_840_233_680_467,
        is_angular: false,
    },
    UnitEntry {
        id: "us-mi",
        name: "U.S. Surveyor's Statute Mile",
        factor: 1_609.347_218_694_437_3,
        is_angular: false,
    },
    UnitEntry {
        id: "ind-yd",
        name: "Indian Yard",
        factor: 0.914_395_23,
        is_angular: false,
    },
    UnitEntry {
        id: "ind-ft",
        name: "Indian Foot",
        factor: 0.304_798_41,
        is_angular: false,
    },
    UnitEntry {
        id: "ind-ch",
        name: "Indian Chain",
        factor: 20.116_695_06,
        is_angular: false,
    },
    // Angular units (factor to radians)
    UnitEntry {
        id: "rad",
        name: "Radian",
        factor: 1.0,
        is_angular: true,
    },
    UnitEntry {
        id: "deg",
        name: "Degree",
        factor: core::f64::consts::PI / 180.0,
        is_angular: true,
    },
    UnitEntry {
        id: "grad",
        name: "Grad",
        factor: core::f64::consts::PI / 200.0,
        is_angular: true,
    },
    UnitEntry {
        id: "arcsec",
        name: "Arc-second",
        factor: core::f64::consts::PI / (180.0 * 3600.0),
        is_angular: true,
    },
];

const PRIME_MERIDIANS: &[PrimeMeridianEntry] = &[
    PrimeMeridianEntry {
        id: "greenwich",
        offset_deg: 0.0,
    },
    PrimeMeridianEntry {
        id: "lisbon",
        offset_deg: -9.0 - 7.0 / 60.0 - 54.862 / 3600.0,
    },
    PrimeMeridianEntry {
        id: "paris",
        offset_deg: 2.0 + 20.0 / 60.0 + 14.025 / 3600.0,
    },
    PrimeMeridianEntry {
        id: "bogota",
        offset_deg: -(74.0 + 4.0 / 60.0 + 51.3 / 3600.0),
    },
    PrimeMeridianEntry {
        id: "madrid",
        offset_deg: -(3.0 + 41.0 / 60.0 + 16.58 / 3600.0),
    },
    PrimeMeridianEntry {
        id: "rome",
        offset_deg: 12.0 + 27.0 / 60.0 + 8.4 / 3600.0,
    },
    PrimeMeridianEntry {
        id: "bern",
        offset_deg: 7.0 + 26.0 / 60.0 + 22.5 / 3600.0,
    },
    PrimeMeridianEntry {
        id: "jakarta",
        offset_deg: 106.0 + 48.0 / 60.0 + 27.79 / 3600.0,
    },
    PrimeMeridianEntry {
        id: "ferro",
        offset_deg: -(17.0 + 40.0 / 60.0),
    },
    PrimeMeridianEntry {
        id: "brussels",
        offset_deg: 4.0 + 22.0 / 60.0 + 4.71 / 3600.0,
    },
    PrimeMeridianEntry {
        id: "stockholm",
        offset_deg: 18.0 + 3.0 / 60.0 + 29.8 / 3600.0,
    },
    PrimeMeridianEntry {
        id: "athens",
        offset_deg: 23.0 + 42.0 / 60.0 + 58.815 / 3600.0,
    },
    PrimeMeridianEntry {
        id: "oslo",
        offset_deg: 10.0 + 43.0 / 60.0 + 22.5 / 3600.0,
    },
];

const DATUMS: &[DatumEntry] = &[
    DatumEntry {
        id: "WGS84",
        ellipsoid_id: "WGS84",
        towgs84: Some([0.0; 7]),
    },
    DatumEntry {
        id: "NAD83",
        ellipsoid_id: "GRS80",
        towgs84: Some([0.0; 7]),
    },
    DatumEntry {
        id: "CGCS2000",
        ellipsoid_id: "CGCS2000",
        towgs84: Some([0.0; 7]),
    },
    DatumEntry {
        id: "GRS80",
        ellipsoid_id: "GRS80",
        towgs84: Some([0.0; 7]),
    },
    DatumEntry {
        id: "NAD27",
        ellipsoid_id: "clrk66",
        towgs84: None,
    },
    DatumEntry {
        id: "OSGB36",
        ellipsoid_id: "airy",
        towgs84: Some([446.448, -125.157, 542.060, 0.1502, 0.2470, 0.8421, -20.4894]),
    },
    DatumEntry {
        id: "potsdam",
        ellipsoid_id: "bessel",
        towgs84: Some([598.1, 73.7, 418.2, 0.202, 0.045, -2.455, 6.7]),
    },
    DatumEntry {
        id: "ire65",
        ellipsoid_id: "mod_airy",
        towgs84: Some([482.530, -130.596, 564.557, -1.042, -0.214, -0.631, 8.15]),
    },
    DatumEntry {
        id: "nzgd49",
        ellipsoid_id: "intl",
        towgs84: Some([59.47, -5.04, 187.44, 0.47, -0.1, 1.024, -4.5993]),
    },
    DatumEntry {
        id: "GGRS87",
        ellipsoid_id: "GRS80",
        towgs84: Some([-199.87, 74.79, 246.62, 0.0, 0.0, 0.0, 0.0]),
    },
    DatumEntry {
        id: "carthage",
        ellipsoid_id: "clrk80ign",
        towgs84: Some([-263.0, 6.0, 431.0, 0.0, 0.0, 0.0, 0.0]),
    },
    DatumEntry {
        id: "hermannskogel",
        ellipsoid_id: "bessel",
        towgs84: Some([577.326, 90.129, 463.919, 5.137, 1.474, 5.297, 2.4232]),
    },
];

/// Push/pop pipeline control metadata.
pub const META_PUSH: OpMeta = OpMeta {
    id: "push",
    aliases: &[],
    name: "Save coordinate values on stack",
    category: OpCategory::PipelineControl,
    capabilities: OpCapabilities::FORWARD
        .union(OpCapabilities::INVERSE)
        .union(OpCapabilities::D3)
        .union(OpCapabilities::D4)
        .union(OpCapabilities::NO_STD),
};

/// Pop pipeline control metadata.
pub const META_POP: OpMeta = OpMeta {
    id: "pop",
    aliases: &[],
    name: "Restore coordinate values from stack",
    category: OpCategory::PipelineControl,
    capabilities: OpCapabilities::FORWARD
        .union(OpCapabilities::INVERSE)
        .union(OpCapabilities::D3)
        .union(OpCapabilities::D4)
        .union(OpCapabilities::NO_STD),
};

/// Pipeline operation metadata (meta-operation).
pub const META_PIPELINE: OpMeta = OpMeta {
    id: "pipeline",
    aliases: &[],
    name: "Transformation pipeline",
    category: OpCategory::PipelineControl,
    capabilities: OpCapabilities::FORWARD
        .union(OpCapabilities::INVERSE)
        .union(OpCapabilities::D3)
        .union(OpCapabilities::D4)
        .union(OpCapabilities::NO_STD),
};

const OPERATIONS: &[&OpMeta] = &[
    &crate::op::projection::tmerc::META,
    &crate::op::projection::utm::META,
    &crate::op::projection::lcc::META,
    &crate::op::projection::merc::META,
    &crate::op::projection::webmerc::META,
    &crate::op::projection::laea::META,
    &crate::op::projection::stere::META,
    &crate::op::projection::aea::META,
    &crate::op::conversion::longlat::META,
    &crate::op::conversion::cart::META,
    &crate::op::conversion::unitconvert::META,
    &crate::op::conversion::axisswap::META,
    &crate::op::conversion::noop::META,
    &crate::op::datum::helmert::META,
    &crate::op::datum::molodensky::META,
    &META_PIPELINE,
    &META_PUSH,
    &META_POP,
];

/// Returns all built-in PROJ operation metadata entries.
#[must_use]
pub const fn operations() -> &'static [&'static OpMeta] {
    OPERATIONS
}

/// Returns all built-in ellipsoid entries.
#[must_use]
pub const fn ellipsoids() -> &'static [EllipsoidEntry] {
    ELLIPSOIDS
}

/// Returns all built-in unit entries.
#[must_use]
pub const fn units() -> &'static [UnitEntry] {
    UNITS
}

/// Returns all built-in prime meridian entries.
#[must_use]
pub const fn prime_meridians() -> &'static [PrimeMeridianEntry] {
    PRIME_MERIDIANS
}

/// Returns all built-in datum entries.
#[must_use]
pub const fn datums() -> &'static [DatumEntry] {
    DATUMS
}

/// Looks up an ellipsoid by PROJ `+ellps` identifier (case-insensitive).
#[must_use]
pub fn lookup_ellipsoid(id: &str) -> Option<EllipsoidEntry> {
    ELLIPSOIDS
        .iter()
        .find(|e| e.id.eq_ignore_ascii_case(id))
        .copied()
}

/// Looks up a unit by PROJ `+units` identifier (case-insensitive).
#[must_use]
pub fn lookup_unit(id: &str) -> Option<UnitEntry> {
    UNITS
        .iter()
        .find(|u| u.id.eq_ignore_ascii_case(id))
        .copied()
}

/// Looks up a prime meridian by PROJ `+pm` identifier (case-insensitive).
#[must_use]
pub fn lookup_prime_meridian(id: &str) -> Option<PrimeMeridianEntry> {
    PRIME_MERIDIANS
        .iter()
        .find(|pm| pm.id.eq_ignore_ascii_case(id))
        .copied()
}

/// Looks up a datum by PROJ `+datum` identifier (case-insensitive).
#[must_use]
pub fn lookup_datum(id: &str) -> Option<DatumEntry> {
    DATUMS
        .iter()
        .find(|d| d.id.eq_ignore_ascii_case(id))
        .copied()
}
