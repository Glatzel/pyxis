//! 3/7/14-parameter Helmert transformation (`+proj=helmert`).

use core::f64::consts::PI;

#[allow(unused_imports)]
use num_traits::Float as _;

use crate::PyxisProjError;
use crate::coord::Coord4D;
use crate::op::{OpCapabilities, OpCategory, OpMeta, Operation};

const ARCSEC_TO_RAD: f64 = PI / (180.0 * 3600.0);

/// Metadata for `+proj=helmert`.
pub const META: OpMeta = OpMeta {
    id: "helmert",
    aliases: &[],
    name: "3(4)-, 7(8)- and 14-parameter Helmert transformation",
    category: OpCategory::Datum,
    capabilities: OpCapabilities::FORWARD
        .union(OpCapabilities::INVERSE)
        .union(OpCapabilities::ELLIPSOIDAL)
        .union(OpCapabilities::SPHERICAL)
        .union(OpCapabilities::D3)
        .union(OpCapabilities::D4)
        .union(OpCapabilities::NO_STD),
};

/// Rotation sign convention for [`Helmert`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum HelmertConvention {
    /// PROJ / EPSG 9606 Position Vector transformation (default).
    #[default]
    PositionVector,
    /// EPSG 9607 Coordinate Frame rotation (opposite rotation signs).
    CoordinateFrame,
}

/// 3/7/14-parameter Helmert 3D/4D Cartesian frame transformation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Helmert {
    /// Translation `(tx, ty, tz)` in meters.
    pub translation: [f64; 3],
    /// Rotation `(rx, ry, rz)` in arcseconds.
    pub rotation_arcsec: [f64; 3],
    /// Scale difference in ppm.
    pub scale_ppm: f64,
    /// Translation rates `(dx, dy, dz)` in meters/year.
    pub translation_rate: [f64; 3],
    /// Rotation rates `(drx, dry, drz)` in arcseconds/year.
    pub rotation_rate_arcsec: [f64; 3],
    /// Scale rate in ppm/year.
    pub scale_rate_ppm: f64,
    /// Reference epoch `t_epoch` in decimal years.
    pub t_epoch: f64,
    /// Rotation convention.
    pub convention: HelmertConvention,
    /// Use exact trigonometric rotation matrix instead of small-angle
    /// linearization.
    pub exact: bool,
    has_rates: bool,
}

impl Default for Helmert {
    fn default() -> Self {
        Self {
            translation: [0.0; 3],
            rotation_arcsec: [0.0; 3],
            scale_ppm: 0.0,
            translation_rate: [0.0; 3],
            rotation_rate_arcsec: [0.0; 3],
            scale_rate_ppm: 0.0,
            t_epoch: 0.0,
            convention: HelmertConvention::PositionVector,
            exact: false,
            has_rates: false,
        }
    }
}

impl Helmert {
    /// Creates a 7-parameter [`Helmert`] from `+towgs84` parameters
    /// `[dx, dy, dz, rx_arcsec, ry_arcsec, rz_arcsec, ds_ppm]`.
    #[must_use]
    pub const fn from_towgs84(p: [f64; 7]) -> Self {
        Self {
            translation: [p[0], p[1], p[2]],
            rotation_arcsec: [p[3], p[4], p[5]],
            scale_ppm: p[6],
            translation_rate: [0.0; 3],
            rotation_rate_arcsec: [0.0; 3],
            scale_rate_ppm: 0.0,
            t_epoch: 0.0,
            convention: HelmertConvention::PositionVector,
            exact: false,
            has_rates: false,
        }
    }

    /// Creates a full 14-parameter [`Helmert`] and computes `has_rates`.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        translation: [f64; 3],
        rotation_arcsec: [f64; 3],
        scale_ppm: f64,
        translation_rate: [f64; 3],
        rotation_rate_arcsec: [f64; 3],
        scale_rate_ppm: f64,
        t_epoch: f64,
        convention: HelmertConvention,
        exact: bool,
    ) -> Self {
        let has_rates = translation_rate.iter().any(|v| *v != 0.0)
            || rotation_rate_arcsec.iter().any(|v| *v != 0.0)
            || scale_rate_ppm != 0.0;
        Self {
            translation,
            rotation_arcsec,
            scale_ppm,
            translation_rate,
            rotation_rate_arcsec,
            scale_rate_ppm,
            t_epoch,
            convention,
            exact,
            has_rates,
        }
    }

    #[inline]
    fn params_at(&self, t: f64) -> ([f64; 3], [f64; 3], f64) {
        let dt = if self.has_rates && t.is_finite() {
            t - self.t_epoch
        } else {
            0.0
        };
        let sign = match self.convention {
            HelmertConvention::PositionVector => 1.0,
            HelmertConvention::CoordinateFrame => -1.0,
        };
        let tr = [
            self.translation[0] + self.translation_rate[0] * dt,
            self.translation[1] + self.translation_rate[1] * dt,
            self.translation[2] + self.translation_rate[2] * dt,
        ];
        let rot = [
            sign * (self.rotation_arcsec[0] + self.rotation_rate_arcsec[0] * dt) * ARCSEC_TO_RAD,
            sign * (self.rotation_arcsec[1] + self.rotation_rate_arcsec[1] * dt) * ARCSEC_TO_RAD,
            sign * (self.rotation_arcsec[2] + self.rotation_rate_arcsec[2] * dt) * ARCSEC_TO_RAD,
        ];
        let scale = 1.0 + (self.scale_ppm + self.scale_rate_ppm * dt) * 1e-6;
        (tr, rot, scale)
    }

    #[inline]
    fn rot_matrix(rx: f64, ry: f64, rz: f64) -> [[f64; 3]; 3] {
        let (sx, cx) = rx.sin_cos();
        let (sy, cy) = ry.sin_cos();
        let (sz, cz) = rz.sin_cos();
        [
            [cy * cz, cx * sz + sx * sy * cz, sx * sz - cx * sy * cz],
            [-cy * sz, cx * cz - sx * sy * sz, sx * cz + cx * sy * sz],
            [sy, -sx * cy, cx * cy],
        ]
    }
}

impl Operation for Helmert {
    fn meta(&self) -> &'static OpMeta {
        &META
    }

    #[inline]
    fn forward_one(&self, c: Coord4D) -> Result<Coord4D, PyxisProjError> {
        let (tr, [rx, ry, rz], s) = self.params_at(c.t);
        let (x, y, z) = if self.exact {
            let r = Self::rot_matrix(rx, ry, rz);
            (
                tr[0] + s * (r[0][0] * c.x + r[0][1] * c.y + r[0][2] * c.z),
                tr[1] + s * (r[1][0] * c.x + r[1][1] * c.y + r[1][2] * c.z),
                tr[2] + s * (r[2][0] * c.x + r[2][1] * c.y + r[2][2] * c.z),
            )
        } else {
            (
                tr[0] + s * (c.x - rz * c.y + ry * c.z),
                tr[1] + s * (rz * c.x + c.y - rx * c.z),
                tr[2] + s * (-ry * c.x + rx * c.y + c.z),
            )
        };
        Ok(Coord4D::xyzt(x, y, z, c.t))
    }

    #[inline]
    fn inverse_one(&self, c: Coord4D) -> Result<Coord4D, PyxisProjError> {
        let (tr, [rx, ry, rz], s) = self.params_at(c.t);
        let dx = c.x - tr[0];
        let dy = c.y - tr[1];
        let dz = c.z - tr[2];
        let (x, y, z) = if self.exact {
            let r = Self::rot_matrix(rx, ry, rz);
            let inv_s = 1.0 / s;
            (
                inv_s * (r[0][0] * dx + r[1][0] * dy + r[2][0] * dz),
                inv_s * (r[0][1] * dx + r[1][1] * dy + r[2][1] * dz),
                inv_s * (r[0][2] * dx + r[1][2] * dy + r[2][2] * dz),
            )
        } else {
            let inv_s = 1.0 / s;
            let sx = dx * inv_s;
            let sy = dy * inv_s;
            let sz = dz * inv_s;
            // Inverse of small-angle matrix [1, -rz, ry; rz, 1, -rx; -ry, rx,
            // 1] uses transpose for small angles (matching PROJ).
            (
                sx + rz * sy - ry * sz,
                -rz * sx + sy + rx * sz,
                ry * sx - rx * sy + sz,
            )
        };
        Ok(Coord4D::xyzt(x, y, z, c.t))
    }
}
