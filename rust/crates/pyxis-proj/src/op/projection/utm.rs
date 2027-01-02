//! Universal Transverse Mercator projection (`+proj=utm`).

use alloc::format;

use pyxis::Ellipsoid;

use crate::PyxisProjError;
use crate::coord::Coord4D;
use crate::op::projection::TransverseMercator;
use crate::op::{OpCapabilities, OpCategory, OpMeta, Operation};

/// Metadata for `+proj=utm`.
pub const META: OpMeta = OpMeta {
    id: "utm",
    aliases: &[],
    name: "Universal Transverse Mercator (UTM)",
    category: OpCategory::Projection,
    capabilities: OpCapabilities::FORWARD
        .union(OpCapabilities::INVERSE)
        .union(OpCapabilities::ELLIPSOIDAL)
        .union(OpCapabilities::SPHERICAL)
        .union(OpCapabilities::D3)
        .union(OpCapabilities::D4)
        .union(OpCapabilities::NO_STD),
};

/// Universal Transverse Mercator projection (`+proj=utm`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Utm {
    inner: TransverseMercator,
    zone: u8,
    south: bool,
}

impl Utm {
    /// Creates a [`Utm`] projection for `zone` (`1..=60`) and hemisphere.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError::InvalidParameter`] if `zone` is outside
    /// `1..=60`.
    pub fn new(
        ellipsoid: Ellipsoid<f64>,
        zone: u8,
        south: bool,
        to_meter: f64,
    ) -> Result<Self, PyxisProjError> {
        if !(1..=60).contains(&zone) {
            return Err(PyxisProjError::InvalidParameter {
                param: "zone",
                reason: format!("UTM zone must be in 1..=60, got {zone}"),
            });
        }
        let lon_0_deg = f64::from(zone) * 6.0 - 183.0;
        let y_0 = if south { 10_000_000.0 } else { 0.0 };
        let inner = TransverseMercator::builder(ellipsoid)
            .central_meridian_deg(lon_0_deg)
            .scale_factor(0.9996)
            .false_easting(500_000.0)
            .false_northing(y_0)
            .to_meter(to_meter)
            .build()?;
        Ok(Self { inner, zone, south })
    }

    /// Returns the UTM zone (`1..=60`).
    #[must_use]
    pub const fn zone(&self) -> u8 {
        self.zone
    }

    /// Returns `true` for the southern hemisphere (`+south`).
    #[must_use]
    pub const fn is_south(&self) -> bool {
        self.south
    }
}

impl Operation for Utm {
    fn meta(&self) -> &'static OpMeta {
        &META
    }

    #[inline]
    fn forward_one(&self, c: Coord4D) -> Result<Coord4D, PyxisProjError> {
        self.inner.forward_one(c)
    }

    #[inline]
    fn inverse_one(&self, c: Coord4D) -> Result<Coord4D, PyxisProjError> {
        self.inner.inverse_one(c)
    }
}
