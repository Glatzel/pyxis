//! Structured diagnostic error types for `pyxis-proj`.

use alloc::string::String;

use mischief_api::IDiagnosis;

use crate::coord::Direction;

/// Errors returned by `pyxis-proj` coordinate transformations, parsers, and
/// catalogs.
#[derive(Debug, Clone, PartialEq, Eq, IDiagnosis)]
#[diagnosis(display, error)]
pub enum PyxisProjError {
    /// Error propagated from the underlying [`pyxis`] geodetic math kernel.
    #[diagnosis(transparent)]
    Pyxis(#[diagnosis(from)] pyxis::PyxisError),

    /// Failed to parse a PROJ string or pipeline definition.
    #[diagnosis(description = "failed to parse PROJ string: {message}")]
    ParseProjString {
        /// Human-readable parse error description.
        message: String,
        /// Optional 0-based byte offset in the input string.
        position: Option<usize>,
    },

    /// Referenced an unknown PROJ operation identifier.
    #[diagnosis(description = "unknown PROJ operation: '{id}'")]
    UnknownOperation {
        /// Operation identifier.
        id: String,
    },

    /// Referenced an unknown ellipsoid identifier.
    #[diagnosis(description = "unknown ellipsoid: '{id}'")]
    UnknownEllipsoid {
        /// Ellipsoid identifier.
        id: String,
    },

    /// Referenced an unknown unit identifier.
    #[diagnosis(description = "unknown unit: '{id}'")]
    UnknownUnit {
        /// Unit identifier.
        id: String,
    },

    /// Referenced an unknown prime meridian identifier.
    #[diagnosis(description = "unknown prime meridian: '{id}'")]
    UnknownPrimeMeridian {
        /// Prime meridian identifier.
        id: String,
    },

    /// Referenced an unknown datum identifier.
    #[diagnosis(description = "unknown datum: '{id}'")]
    UnknownDatum {
        /// Datum identifier.
        id: String,
    },

    /// Failed to resolve a CRS specification (e.g., `EPSG:xxxx` or PROJ
    /// string).
    #[diagnosis(description = "unknown CRS specification: '{spec}'")]
    UnknownCrs {
        /// CRS specification string.
        spec: String,
    },

    /// Invalid or missing operation parameter.
    #[diagnosis(description = "invalid parameter '+{param}': {reason}")]
    InvalidParameter {
        /// Parameter name without leading `+`.
        param: &'static str,
        /// Reason the parameter is invalid.
        reason: String,
    },

    /// Operation does not support the requested transformation direction.
    #[diagnosis(description = "operation '{op}' does not support {direction} direction")]
    UnsupportedDirection {
        /// Operation identifier.
        op: &'static str,
        /// Requested direction.
        direction: Direction,
    },

    /// Coordinate lies outside the mathematical domain of an operation.
    #[diagnosis(description = "domain error in '{op}': {reason}")]
    DomainError {
        /// Operation identifier.
        op: &'static str,
        /// Reason for the domain error.
        reason: &'static str,
    },

    /// Structure-of-arrays coordinate buffers have mismatched slice lengths.
    #[diagnosis(
        description = "mismatched coordinate buffer length on '{axis}': expected {expected}, got {actual}"
    )]
    MismatchedBufferLengths {
        /// Expected slice length (matching `x`).
        expected: usize,
        /// Actual slice length.
        actual: usize,
        /// Axis name (`"y"`, `"z"`, or `"t"`).
        axis: &'static str,
    },

    /// Pipeline `pop` executed when the coordinate stack was empty.
    #[diagnosis(description = "pipeline coordinate stack underflow on 'pop'")]
    PipelineStackUnderflow,

    /// Cannot construct a transformation pipeline between two CRSs.
    #[diagnosis(description = "unsupported transformation from '{from}' to '{to}': {reason}")]
    UnsupportedTransformation {
        /// Source CRS specification.
        from: String,
        /// Target CRS specification.
        to: String,
        /// Reason the transformation cannot be constructed.
        reason: String,
    },

    /// Failed to parse a WKT1 or WKT2 CRS definition.
    #[diagnosis(description = "failed to parse WKT: {message}")]
    ParseWkt {
        /// Human-readable parse error description.
        message: String,
        /// Optional 0-based byte offset in the input string.
        position: Option<usize>,
    },

    /// Failed to parse a PROJJSON CRS definition.
    #[diagnosis(description = "failed to parse PROJJSON: {message}")]
    ParseProjJson {
        /// Human-readable parse error description.
        message: String,
    },

    /// Invalid geographic bounding box or area of use.
    #[diagnosis(description = "invalid area of use: {reason}")]
    InvalidArea {
        /// Reason the area bounds are invalid.
        reason: String,
    },

    /// Failed to serialize a CRS definition.
    #[diagnosis(description = "failed to serialize {format}: {reason}")]
    SerializationError {
        /// Target format (`"WKT1"`, `"WKT2"`, or `"PROJJSON"`).
        format: &'static str,
        /// Reason serialization failed.
        reason: String,
    },

    /// Runtime `proj.db` SQLite catalog error.
    #[diagnosis(description = "proj.db catalog error: {message}")]
    ProjDb {
        /// Human-readable database error description.
        message: String,
    },
}
