use core::fmt;

use envoy::EnvoyError;
use mischief_api::IDiagnosis;
use num_enum::{FromPrimitive, TryFromPrimitive};

///Three classes of errors are defined below. The belonging of a given error
/// code to a class can bit tested with a binary and test. The error class
/// itself can be used as an error value in some rare cases where the error does
/// not fit into a more precise error value.
///
///Those error codes are still quite generic for a number of them. Details on
/// the actual errors will be typically logged with the PJ_LOG_ERROR level.
///
/// # References
///
/// * <https://proj.org/en/stable/development/reference/datatypes.html#error-codes>
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, FromPrimitive)]
#[repr(u32)]
pub enum ProjErrorCode {
    Success = 0,

    //Errors in class PROJ_ERR_INVALID_OP
    /// Class of error codes typically related to coordinate operation
    /// initialization, typically when creating a PJ* object from a PROJ
    /// string.
    InvalidOp = proj_sys::PROJ_ERR_INVALID_OP,

    ///Invalid pipeline structure, missing +proj argument, etc.
    InvalidOpWrongSyntax = proj_sys::PROJ_ERR_INVALID_OP_WRONG_SYNTAX,

    ///Missing required operation parameter
    InvalidOpMissingArg = proj_sys::PROJ_ERR_INVALID_OP_MISSING_ARG,

    ///One of the operation parameter has an illegal value.
    InvalidOpIllegalArgValue = proj_sys::PROJ_ERR_INVALID_OP_ILLEGAL_ARG_VALUE,

    ///Mutually exclusive arguments
    InvalidOpMutuallyExclusiveArgs = proj_sys::PROJ_ERR_INVALID_OP_MUTUALLY_EXCLUSIVE_ARGS,

    ///File not found or with invalid content (particular case of
    /// PROJ_ERR_INVALID_OP_ILLEGAL_ARG_VALUE)
    InvalidOpFileNotFoundOrInvalid = proj_sys::PROJ_ERR_INVALID_OP_FILE_NOT_FOUND_OR_INVALID,

    //Errors in class PROJ_ERR_COORD_TRANSFM
    ///Class of error codes related to transformation on a specific coordinate.
    CoordTransfm = proj_sys::PROJ_ERR_COORD_TRANSFM,

    ///Invalid input coordinate. e.g. a latitude > 90°.
    CoordTransfmInvalidCoord = proj_sys::PROJ_ERR_COORD_TRANSFM_INVALID_COORD,

    ///Coordinate is outside of the projection domain. e.g. approximate
    /// mercator with |longitude - lon_0| > 90°, or iterative convergence method
    /// failed.
    CoordTransfmOutsideProjectionDomain =
        proj_sys::PROJ_ERR_COORD_TRANSFM_OUTSIDE_PROJECTION_DOMAIN,

    ///No operation found, e.g. if no match the required accuracy, or if
    /// ballpark transformations were asked to not be used and they would be
    /// only such candidate.
    CoordTransfmNoOperation = proj_sys::PROJ_ERR_COORD_TRANSFM_NO_OPERATION,

    ///Point to transform falls outside grid/subgrid/TIN.
    CoordTransfmOutsideGrid = proj_sys::PROJ_ERR_COORD_TRANSFM_OUTSIDE_GRID,

    ///Point to transform falls in a grid cell that evaluates to nodata.
    CoordTransfmGridAtNodata = proj_sys::PROJ_ERR_COORD_TRANSFM_GRID_AT_NODATA,

    ///Point to transform falls in a grid cell that evaluates to nodata.
    CoordTransfmNoConvergence = proj_sys::PROJ_ERR_COORD_TRANSFM_NO_CONVERGENCE,

    CoordTransfmMissingTime = proj_sys::PROJ_ERR_COORD_TRANSFM_MISSING_TIME,

    //Errors in class PROJ_ERR_OTHER
    ///Class of error codes that do not fit into one of the above class.
    #[num_enum(default)]
    Other = proj_sys::PROJ_ERR_OTHER,

    ///Error related to a misuse of PROJ API.
    OtherApiMisuse = proj_sys::PROJ_ERR_OTHER_API_MISUSE,

    ///No inverse method available
    OtherNoInverseOp = proj_sys::PROJ_ERR_OTHER_NO_INVERSE_OP,

    ///Failure when accessing a network resource.
    OtherNetworkError = proj_sys::PROJ_ERR_OTHER_NETWORK_ERROR,
}

impl ProjErrorCode {
    /// Returns the PROJ C API error code identifier for this error code.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Success => "PROJ_ERR_SUCCESS",
            Self::InvalidOp => "PROJ_ERR_INVALID_OP",
            Self::InvalidOpWrongSyntax => "PROJ_ERR_INVALID_OP_WRONG_SYNTAX",
            Self::InvalidOpMissingArg => "PROJ_ERR_INVALID_OP_MISSING_ARG",
            Self::InvalidOpIllegalArgValue => "PROJ_ERR_INVALID_OP_ILLEGAL_ARG_VALUE",
            Self::InvalidOpMutuallyExclusiveArgs => "PROJ_ERR_INVALID_OP_MUTUALLY_EXCLUSIVE_ARGS",
            Self::InvalidOpFileNotFoundOrInvalid => "PROJ_ERR_INVALID_OP_FILE_NOT_FOUND_OR_INVALID",
            Self::CoordTransfm => "PROJ_ERR_COORD_TRANSFM",
            Self::CoordTransfmInvalidCoord => "PROJ_ERR_COORD_TRANSFM_INVALID_COORD",
            Self::CoordTransfmOutsideProjectionDomain => {
                "PROJ_ERR_COORD_TRANSFM_OUTSIDE_PROJECTION_DOMAIN"
            }
            Self::CoordTransfmNoOperation => "PROJ_ERR_COORD_TRANSFM_NO_OPERATION",
            Self::CoordTransfmOutsideGrid => "PROJ_ERR_COORD_TRANSFM_OUTSIDE_GRID",
            Self::CoordTransfmGridAtNodata => "PROJ_ERR_COORD_TRANSFM_GRID_AT_NODATA",
            Self::CoordTransfmNoConvergence => "PROJ_ERR_COORD_TRANSFM_NO_CONVERGENCE",
            Self::CoordTransfmMissingTime => "PROJ_ERR_COORD_TRANSFM_MISSING_TIME",
            Self::Other => "PROJ_ERR_OTHER",
            Self::OtherApiMisuse => "PROJ_ERR_OTHER_API_MISUSE",
            Self::OtherNoInverseOp => "PROJ_ERR_OTHER_NO_INVERSE_OP",
            Self::OtherNetworkError => "PROJ_ERR_OTHER_NETWORK_ERROR",
        }
    }
}

impl AsRef<str> for ProjErrorCode {
    fn as_ref(&self) -> &str { self.as_str() }
}

impl fmt::Display for ProjErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} [{}]", self.as_str(), *self as u32)
    }
}

#[derive(Debug, IDiagnosis)]
#[diagnosis(display, error)]
pub enum ProjError {
    #[diagnosis(description = "ProjError {code}: {message}")]
    Proj {
        #[diagnosis(code)]
        code: ProjErrorCode,
        message: String,
    },
    #[diagnosis(transparent)]
    Envoy(#[diagnosis(from)] EnvoyError),
    #[diagnosis(transparent(foreign))]
    Io(#[diagnosis(from)] std::io::Error),
    #[diagnosis(transparent(foreign))]
    StrumParse(#[diagnosis(from)] strum::ParseError),
    NumEnumTryFromPrimitive(#[diagnosis(description)] String),
    Misc(#[diagnosis(description)] String),
    #[diagnosis(transparent(foreign))]
    Var(#[diagnosis(from)] std::env::VarError),
}
impl<T: TryFromPrimitive> From<num_enum::TryFromPrimitiveError<T>> for ProjError {
    fn from(value: num_enum::TryFromPrimitiveError<T>) -> Self {
        Self::NumEnumTryFromPrimitive(value.to_string())
    }
}
impl ProjError {
    pub const fn new(message: String) -> Self { Self::Misc(message) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_proj_error_code_and_display() {
        let err = ProjError::Proj {
            code: ProjErrorCode::InvalidOpWrongSyntax,
            message: "bad pipeline".to_string(),
        };
        assert_eq!(err.code(), Some("PROJ_ERR_INVALID_OP_WRONG_SYNTAX"));
        assert_eq!(
            err.to_string(),
            format!(
                "ProjError PROJ_ERR_INVALID_OP_WRONG_SYNTAX [{}]: bad pipeline",
                proj_sys::PROJ_ERR_INVALID_OP_WRONG_SYNTAX
            )
        );
    }

    #[test]
    fn test_foreign_io_source() {
        let io_err = std::io::Error::new(std::io::ErrorKind::NotFound, "missing file");
        let err = ProjError::from(io_err);
        assert!(matches!(err, ProjError::Io(_)));
        assert_eq!(err.to_string(), "missing file");
    }

    #[test]
    fn test_envoy_transparent_from() {
        use envoy::PtrToString as _;
        let envoy_err = core::ptr::null::<core::ffi::c_char>()
            .to_string()
            .unwrap_err();
        let err = ProjError::from(envoy_err);
        assert!(matches!(err, ProjError::Envoy(_)));
    }

    #[test]
    fn test_into_mischief_report() {
        fn inner() -> Result<(), ProjError> {
            Err(ProjError::new("custom error".to_string()))
        }
        fn outer() -> mischief::Result<()> {
            inner()?;
            Ok(())
        }
        let report = outer().unwrap_err();
        assert!(report.to_string().contains("custom error"));
    }
}
