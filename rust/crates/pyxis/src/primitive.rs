use core::fmt::{Debug, Display};

use num_traits::{ConstOne, Float, FloatConst, NumAssign};

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// High-precision working floating-point type (`f64` now; designed to also
/// include `f128` once stabilized).
///
/// Types like `f32` (and future `f16`) promote to `Work = f64` for
/// precision-critical geodetic and projection calculations, while `f64` (and
/// future `f128`) compute natively at their own precision.
pub trait GeoWorkFloat: GeoFloat<Work = Self> {}

/// Sealed floating-point trait for `pyxis` coordinate and geodetic calculations.
///
/// Associated [`Self::Work`] specifies the minimum working precision used for
/// intermediate geodetic computations:
/// - `f32::Work = f64` (future `f16::Work = f64`)
/// - `f64::Work = f64` (future `f128::Work = f128`)
pub trait GeoFloat:
    sealed::Sealed + Float + FloatConst + ConstOne + NumAssign + Debug + Display
{
    /// High-precision working float type used for internal geodetic math.
    type Work: GeoWorkFloat;

    const TWO: Self;

    /// Promotes `self` to the working float type [`Self::Work`].
    fn to_work(self) -> Self::Work;

    /// Converts a working float value back to `Self`.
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
