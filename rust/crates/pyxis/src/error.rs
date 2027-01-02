use alloc::string::String;

use mischief_api::IDiagnosis;

/// Errors returned by `pyxis` coordinate and geodetic operations.
#[derive(Debug, Clone, PartialEq, Eq, IDiagnosis)]
#[diagnosis(display, error)]
pub enum PyxisError {
    /// Failed to parse a [`crate::crypto::CryptoSpace`] from a string.
    #[diagnosis(
        description = "unknown crypto coordinate space: '{input}' (expected BD09, GCJ02, or WGS84)"
    )]
    InvalidCryptoSpace { input: String },

    /// Invalid parameters were supplied when constructing an [`crate::Ellipsoid`].
    #[diagnosis(description = "invalid ellipsoid parameters: {reason}")]
    InvalidEllipsoid { reason: &'static str },

    /// Invalid parameters were supplied when constructing a [`crate::DatumCompensate`].
    #[diagnosis(description = "invalid datum compensation parameters: {reason}")]
    InvalidDatumCompensate { reason: &'static str },

    /// Invalid parameters were supplied when constructing a [`crate::GaussKruger`] projection.
    #[diagnosis(description = "invalid Gauss-Krüger parameters: {reason}")]
    InvalidGaussKruger { reason: &'static str },

    /// An iterative solver did not reach the requested tolerance within `max_iter` iterations.
    #[diagnosis(description = "iterative solver did not converge within {max_iter} iterations")]
    ConvergenceFailed { max_iter: usize },
}
