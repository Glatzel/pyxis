//! Defines sealed floating-point traits ([`GeoFloat`], [`GeoWorkFloat`]) for coordinate and geodetic math.
//!
//! # Examples
//!
//! ```
//! use pyxis::GeoFloat;
//!
//! let promoted = 1.5_f32.to_work();
//! assert_eq!(promoted, 1.5_f64);
//! ```

use core::fmt::{Debug, Display};

use num_traits::{ConstOne, Float, FloatConst, NumAssign};

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// Represents a high-precision working floating-point type (`f64` now; designed for future `f128`).
///
/// Types like `f32` (and future `f16`) promote to `Work = f64` for
/// precision-critical geodetic and projection calculations, while `f64` (and
/// future `f128`) compute natively at their own precision.
///
/// # Examples
///
/// ```
/// use pyxis::GeoWorkFloat;
///
/// fn square<W: GeoWorkFloat>(x: W) -> W {
///     x * x
/// }
///
/// assert_eq!(square(3.0_f64), 9.0);
/// ```
pub trait GeoWorkFloat: GeoFloat<Work = Self> {}

/// Defines a sealed floating-point trait for `pyxis` coordinate and geodetic calculations.
///
/// Associated [`Self::Work`] specifies the minimum working precision used for
/// intermediate geodetic computations:
/// - `f32::Work = f64` (future `f16::Work = f64`)
/// - `f64::Work = f64` (future `f128::Work = f128`)
///
/// # Examples
///
/// ```
/// use pyxis::GeoFloat;
///
/// let x: f32 = 2.5;
/// assert_eq!(f32::from_work(x.to_work()), 2.5_f32);
/// ```
pub trait GeoFloat:
    sealed::Sealed + Float + FloatConst + ConstOne + NumAssign + Debug + Display
{
    /// High-precision working float type used for internal geodetic math.
    type Work: GeoWorkFloat;

    /// Constant `2.0` in `Self`.
    const TWO: Self;

    /// Promotes `self` to the working float type [`Self::Work`].
    ///
    /// # Examples
    ///
    /// ```
    /// use pyxis::GeoFloat;
    ///
    /// assert_eq!(3.25_f32.to_work(), 3.25_f64);
    /// ```
    fn to_work(self) -> Self::Work;

    /// Converts a working float value back to `Self`.
    ///
    /// # Examples
    ///
    /// ```
    /// use pyxis::GeoFloat;
    ///
    /// assert_eq!(f32::from_work(3.25_f64), 3.25_f32);
    /// ```
    fn from_work(value: Self::Work) -> Self;
}

macro_rules! num {
    ($value:expr) => {
        <T as num_traits::NumCast>::from($value).unwrap()
    };
    ($ty:ty, $value:expr) => {
        <$ty as num_traits::NumCast>::from($value).unwrap()
    };
}
pub(crate) use num;

impl GeoWorkFloat for f64 {}

impl GeoFloat for f32 {
    type Work = f64;
    const TWO: Self = 2.0;

    #[inline]
    fn to_work(self) -> Self::Work { f64::from(self) }

    #[inline]
    fn from_work(value: Self::Work) -> Self { value as f32 }
}

impl GeoFloat for f64 {
    type Work = f64;
    const TWO: Self = 2.0;

    #[inline]
    fn to_work(self) -> Self::Work { self }

    #[inline]
    fn from_work(value: Self::Work) -> Self { value }
}
