//! Standard and abridged Molodensky datum transformation (`+proj=molodensky`).

#[allow(unused_imports)]
use num_traits::Float as _;
use pyxis::Ellipsoid;

use crate::PyxisProjError;
use crate::coord::Coord4D;
use crate::op::{OpCapabilities, OpCategory, OpMeta, Operation};

/// Metadata for `+proj=molodensky`.
pub const META: OpMeta = OpMeta {
    id: "molodensky",
    aliases: &[],
    name: "Molodensky transformation",
    category: OpCategory::Datum,
    capabilities: OpCapabilities::FORWARD
        .union(OpCapabilities::INVERSE)
        .union(OpCapabilities::ELLIPSOIDAL)
        .union(OpCapabilities::D3)
        .union(OpCapabilities::D4)
        .union(OpCapabilities::NO_STD),
};

/// Standard and abridged Molodensky transformation between two ellipsoids
/// in `(lon_rad, lat_rad, h)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Molodensky {
    ellipsoid: Ellipsoid<f64>,
    da: f64,
    df: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    abridged: bool,
}

impl Molodensky {
    /// Creates a [`Molodensky`] transformation from source `ellipsoid`,
    /// ellipsoid differences `da`, `df`, and geocentric shifts `dx, dy, dz`.
    #[must_use]
    pub const fn new(
        ellipsoid: Ellipsoid<f64>,
        da: f64,
        df: f64,
        dx: f64,
        dy: f64,
        dz: f64,
        abridged: bool,
    ) -> Self {
        Self {
            ellipsoid,
            da,
            df,
            dx,
            dy,
            dz,
            abridged,
        }
    }

    fn shift(&self, c: Coord4D, sign: f64) -> Coord4D {
        let a = self.ellipsoid.semi_major_axis();
        let f = self.ellipsoid.flattening();
        let e2 = self.ellipsoid.eccentricity2();
        let (sin_lat, cos_lat) = c.y.sin_cos();
        let (sin_lon, cos_lon) = c.x.sin_cos();

        let dx = sign * self.dx;
        let dy = sign * self.dy;
        let dz = sign * self.dz;
        let da = sign * self.da;
        let df = sign * self.df;

        let w2 = 1.0 - e2 * sin_lat * sin_lat;
        let w = w2.sqrt();
        let rn = a / w;
        let rm = a * (1.0 - e2) / (w2 * w);

        let dlon = (-dx * sin_lon + dy * cos_lon) / ((rn + c.z) * cos_lat);

        let (dlat, dh) = if self.abridged {
            let dlat = ((-dx * sin_lat * cos_lon - dy * sin_lat * sin_lon + dz * cos_lat)
                + (a * df + f * da) * (2.0 * sin_lat * cos_lat))
                / (rm + c.z);
            let dh = dx * cos_lat * cos_lon + dy * cos_lat * sin_lon + dz * sin_lat - da
                + (a * df + f * da) * sin_lat * sin_lat;
            (dlat, dh)
        } else {
            let b_over_a = 1.0 - f;
            let a_over_b = 1.0 / b_over_a;
            let dlat = (-dx * sin_lat * cos_lon - dy * sin_lat * sin_lon
                + dz * cos_lat
                + da * (rn * e2 * sin_lat * cos_lat) / a
                + df * (rm * a_over_b + rn * b_over_a) * sin_lat * cos_lat)
                / (rm + c.z);
            let dh = dx * cos_lat * cos_lon + dy * cos_lat * sin_lon + dz * sin_lat
                - da * (a / rn)
                + df * b_over_a * rn * sin_lat * sin_lat;
            (dlat, dh)
        };

        Coord4D::xyzt(c.x + dlon, c.y + dlat, c.z + dh, c.t)
    }
}

impl Operation for Molodensky {
    fn meta(&self) -> &'static OpMeta { &META }

    fn forward_one(&self, c: Coord4D) -> Result<Coord4D, PyxisProjError> {
        Ok(self.shift(c, 1.0))
    }

    fn inverse_one(&self, c: Coord4D) -> Result<Coord4D, PyxisProjError> {
        Ok(self.shift(c, -1.0))
    }
}
