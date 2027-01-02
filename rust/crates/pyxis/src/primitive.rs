use core::fmt::{Debug, Display};

use num_traits::{ConstOne, Float, FloatConst, NumAssign};

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// Sealed floating-point trait for `pyxis` coordinate and geodetic calculations.
pub trait GeoFloat:
    sealed::Sealed + Float + FloatConst + ConstOne + NumAssign + Debug + Display
{
    const TWO: Self;
}

macro_rules! num {
    ($value:expr) => {
        <T>::from($value).unwrap()
    };
}
pub(crate) use num;
impl GeoFloat for f32 {
    const TWO: Self = 2.0;
}

impl GeoFloat for f64 {
    const TWO: Self = 2.0;
}
