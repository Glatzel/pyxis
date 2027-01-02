use crate::GeoFloat;

/// A 2D rotation stored as `(cos(theta), sin(theta))`.
///
/// Storing the trigonometric pair directly avoids redundant `sin`/`cos`
/// evaluations and guarantees orthogonality when inverting the rotation.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rotation2D<T> {
    cos: T,
    sin: T,
}

impl<T: GeoFloat> Rotation2D<T> {
    /// Creates a `Rotation2D` from an angle in radians.
    pub fn from_radians(radians: T) -> Self {
        let (sin, cos) = radians.sin_cos();
        Self { cos, sin }
    }

    /// Creates a `Rotation2D` from an angle in degrees.
    pub fn from_degrees(degrees: T) -> Self { Self::from_radians(degrees.to_radians()) }

    /// Returns `cos(theta)`.
    pub const fn cos(&self) -> T { self.cos }

    /// Returns `sin(theta)`.
    pub const fn sin(&self) -> T { self.sin }

    /// Returns the inverse rotation (`-theta`).
    pub fn inverse(&self) -> Self {
        Self {
            cos: self.cos,
            sin: -self.sin,
        }
    }

    /// Rotates `(x, y)` counter-clockwise by `theta`.
    pub fn rotate(&self, x: T, y: T) -> (T, T) {
        (self.cos * x - self.sin * y, self.sin * x + self.cos * y)
    }

    /// Rotates `(x, y)` by `-theta` (the inverse rotation).
    pub fn rotate_inverse(&self, x: T, y: T) -> (T, T) {
        (self.cos * x + self.sin * y, -self.sin * x + self.cos * y)
    }

    /// Converts this rotation to a 2x2 rotation matrix `[[cos, -sin], [sin, cos]]`.
    pub fn to_matrix(&self) -> [[T; 2]; 2] {
        [[self.cos, -self.sin], [self.sin, self.cos]]
    }
}

/// Creates a 2D rotation matrix for a given angle in radians.
///
/// # Arguments
///
/// * `radians` - The angle to rotate by, in radians.
///
/// # Returns
///
/// A 2x2 rotation matrix as a 2D array:
/// `[[cos(angle), -sin(angle)], [sin(angle), cos(angle)]]`.
///
/// # Example
///
/// ```rust
/// use float_cmp::assert_approx_eq;
/// let radians = 30.0f64.to_radians(); // 30 degrees in radians
/// let m = pyxis::rotate_matrix_2d(radians);
/// assert_approx_eq!(f64, m[0][0], radians.cos(), epsilon = 1e-16);
/// assert_approx_eq!(f64, m[0][1], -radians.sin(), epsilon = 1e-16);
/// assert_approx_eq!(f64, m[1][0], radians.sin(), epsilon = 1e-16);
/// assert_approx_eq!(f64, m[1][1], radians.cos(), epsilon = 1e-16);
/// ```
pub fn rotate_matrix_2d<T: GeoFloat>(radians: T) -> [[T; 2]; 2] {
    Rotation2D::from_radians(radians).to_matrix()
}

/// Rotates `(x, y)` by the given 2x2 rotation matrix.
///
/// # Example
///
/// ```rust
/// use float_cmp::assert_approx_eq;
/// let radians = 30.0f64.to_radians(); // 30 degrees in radians
/// let m = pyxis::rotate_matrix_2d(radians);
/// let result = pyxis::rotate_2d(3.0, 2.0, &m);
/// assert_approx_eq!(
///     f64,
///     result.0,
///     3.0 * radians.cos() - 2.0 * radians.sin(),
///     epsilon = 1e-15
/// );
/// assert_approx_eq!(
///     f64,
///     result.1,
///     3.0 * radians.sin() + 2.0 * radians.cos(),
///     epsilon = 1e-15
/// );
/// ```
pub fn rotate_2d<T: GeoFloat>(x: T, y: T, rotate_matrix: &[[T; 2]; 2]) -> (T, T) {
    let out_x = rotate_matrix[0][0] * x + rotate_matrix[0][1] * y;
    let out_y = rotate_matrix[1][0] * x + rotate_matrix[1][1] * y;
    (out_x, out_y)
}

#[cfg(test)]
mod tests {
    use float_cmp::assert_approx_eq;
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn test_rotation_2d_degrees_and_inverse() {
        let r = Rotation2D::from_degrees(90.0_f64);
        let (rx, ry) = r.rotate(1.0, 0.0);
        assert_approx_eq!(f64, rx, 0.0, epsilon = 1e-15);
        assert_approx_eq!(f64, ry, 1.0, epsilon = 1e-15);
        let (bx, by) = r.rotate_inverse(rx, ry);
        assert_approx_eq!(f64, bx, 1.0, epsilon = 1e-15);
        assert_approx_eq!(f64, by, 0.0, epsilon = 1e-15);
    }

    proptest! {
        #[test]
        fn test_rotation_roundtrip(
            x in -1e5_f64..1e5,
            y in -1e5_f64..1e5,
            angle in -10.0_f64..10.0,
        ) {
            let r = Rotation2D::from_radians(angle);
            let (rx, ry) = r.rotate(x, y);
            let (bx, by) = r.rotate_inverse(rx, ry);
            assert_approx_eq!(f64, bx, x, epsilon = 1e-9);
            assert_approx_eq!(f64, by, y, epsilon = 1e-9);
            assert_eq!(rotate_2d(x, y, &r.to_matrix()), (rx, ry));
        }
    }
}
