//! Defines structured diagnostic error types for `pyxis`.
//!
//! # Examples
//!
//! ```
//! use pyxis::{Ellipsoid, PyxisError};
//!
//! let err = Ellipsoid::from_semi_major_and_invf(0.0, 298.257).unwrap_err();
//! assert!(matches!(err, PyxisError::InvalidEllipsoid { .. }));
//! ```

use alloc::string::String;

use mischief_api::IDiagnosis;

/// Represents errors returned by `pyxis` coordinate and geodetic operations.
///
/// # Examples
///
/// ```
/// use pyxis::PyxisError;
/// use pyxis::crypto::CryptoSpace;
///
/// let err = "invalid".parse::<CryptoSpace>().unwrap_err();
/// assert!(matches!(err, PyxisError::InvalidCryptoSpace { .. }));
/// ```
#[derive(Debug, Clone, PartialEq, Eq, IDiagnosis)]
#[diagnosis(display, error)]
pub enum PyxisError {
    /// Failed to parse a [`crate::crypto::CryptoSpace`] from a string.
    #[diagnosis(
        description = "unknown crypto coordinate space: '{input}' (expected BD09, GCJ02, or WGS84)"
    )]
    InvalidCryptoSpace {
        /// Unrecognized input string.
        input: String,
    },

    /// Invalid parameters were supplied when constructing an
    /// [`crate::Ellipsoid`].
    #[diagnosis(description = "invalid ellipsoid parameters: {reason}")]
    InvalidEllipsoid {
        /// Description of the invalid ellipsoid parameter.
        reason: &'static str,
    },

    /// Invalid parameters were supplied when constructing a
    /// [`crate::DatumCompensate`].
    #[diagnosis(description = "invalid datum compensation parameters: {reason}")]
    InvalidDatumCompensate {
        /// Description of the invalid datum compensation parameter.
        reason: &'static str,
    },

    /// Invalid parameters were supplied when constructing a
    /// [`crate::GaussKruger`] projection.
    #[diagnosis(description = "invalid Gauss-Krüger parameters: {reason}")]
    InvalidGaussKruger {
        /// Description of the invalid projection parameter.
        reason: &'static str,
    },

    /// Iterative solver did not reach the requested tolerance within `max_iter`
    /// iterations.
    #[diagnosis(description = "iterative solver did not converge within {max_iter} iterations")]
    ConvergenceFailed {
        /// Maximum number of iterations attempted.
        max_iter: usize,
    },
}
