//! Geodetic `(lon_rad, lat_rad, h)` <-> Geocentric ECEF `(X, Y, Z)` conversion
//! (`+proj=cart`), backed by [`pyxis::geodetic`].

use pyxis::Ellipsoid;

use crate::PyxisProjError;
use crate::coord::Coord4D;
use crate::op::{OpCapabilities, OpCategory, OpMeta, Operation};

/// Metadata for `+proj=cart`.
pub const META: OpMeta = OpMeta {
    id: "cart",
    aliases: &[],
    name: "Geodetic/geographic to geocentric (Cartesian)",
    category: OpCategory::Conversion,
    capabilities: OpCapabilities::FORWARD
        .union(OpCapabilities::INVERSE)
        .union(OpCapabilities::ELLIPSOIDAL)
        .union(OpCapabilities::SPHERICAL)
        .union(OpCapabilities::D3)
        .union(OpCapabilities::D4)
        .union(OpCapabilities::NO_STD),
};

/// Geodetic `(lon_rad, lat_rad, height_m)` <-> ECEF `(x, y, z)` conversion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cartesian {
    ellipsoid: Ellipsoid<f64>,
}

impl Cartesian {
    /// Creates a [`Cartesian`] conversion on `ellipsoid`.
    #[must_use]
    pub const fn new(ellipsoid: Ellipsoid<f64>) -> Self { Self { ellipsoid } }

    /// Returns the reference ellipsoid.
    #[must_use]
    pub const fn ellipsoid(&self) -> Ellipsoid<f64> { self.ellipsoid }
}

impl Operation for Cartesian {
    fn meta(&self) -> &'static OpMeta { &META }

    #[inline]
    fn forward_one(&self, c: Coord4D) -> Result<Coord4D, PyxisProjError> {
        let (x, y, z) = pyxis::geodetic_to_ecef(
            c.x.to_degrees(),
            c.y.to_degrees(),
            c.z,
            &self.ellipsoid,
        );
        Ok(Coord4D::xyzt(x, y, z, c.t))
    }

    #[inline]
    fn inverse_one(&self, c: Coord4D) -> Result<Coord4D, PyxisProjError> {
        let (lon_deg, lat_deg, h) =
            pyxis::try_ecef_to_geodetic(c.x, c.y, c.z, &self.ellipsoid, 1e-12, 25)?;
        Ok(Coord4D::xyzt(
            lon_deg.to_radians(),
            lat_deg.to_radians(),
            h,
            c.t,
        ))
    }
}
