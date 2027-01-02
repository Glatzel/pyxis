//! Defines structured diagnostic error types for `pyxis-fit`.

use mischief_api::IDiagnosis;

/// Represents errors returned by `pyxis-fit` least-squares fitting routines.
#[derive(Debug, Clone, PartialEq, Eq, IDiagnosis)]
#[diagnosis(display, error)]
pub enum FitError {
    /// Source and target point slices have different lengths.
    #[diagnosis(description = "point count mismatch: source has {source}, target has {target}")]
    LengthMismatch {
        /// Number of source points.
        source: usize,
        /// Number of target points.
        target: usize,
    },

    /// Fewer points were supplied than required for the requested model.
    #[diagnosis(description = "insufficient points for {model}: got {got}, need at least {min}")]
    InsufficientPoints {
        /// Name of the fitting model.
        model: &'static str,
        /// Number of point pairs supplied.
        got: usize,
        /// Minimum required number of point pairs.
        min: usize,
    },

    /// A non-finite (`NaN` or infinite) value was encountered in inputs or
    /// initial parameters.
    #[diagnosis(description = "non-finite value in {field}")]
    NonFiniteInput {
        /// Name of the offending input field.
        field: &'static str,
    },

    /// An invalid solver option was supplied.
    #[diagnosis(description = "invalid fitting option: {reason}")]
    InvalidOption {
        /// Description of the invalid option.
        reason: &'static str,
    },

    /// The Levenberg-Marquardt solver failed to converge.
    #[diagnosis(description = "solver failed to converge: {reason}")]
    ConvergenceFailed {
        /// Reason for convergence failure.
        reason: &'static str,
    },
}
