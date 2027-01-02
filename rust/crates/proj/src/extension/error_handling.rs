/// Performs standardized error checking for PROJ operations.
///
/// This macro has **two forms** to handle different situations:
///
/// 1. **Check `self.errno()` for success or error**
///
/// ```ignore
/// check_result!(self);
/// ```
///
/// Expands to a `match` on `self.errno()`.
/// - If `ProjErrorCode::Success`, logs a debug message.
/// - Otherwise, it constructs a `ProjError` from `errno` and its string
///   description, logs an error, and immediately returns `Err(err)`.
///
/// 2. **Guard with a custom condition and message**
///
/// ```ignore
/// check_result!(condition_expr, message_expr);
/// ```
///
/// If `condition_expr` is true, immediately returns an `Err(ProjError)` with
/// `ProjErrorCode::Other` and a formatted message built from `message_expr`.
///
/// # Parameters
/// - `$self:ident` — usually `self` or another identifier with `errno()` and
///   `errno_string()` methods.
/// - `$condition:expr` — boolean condition to trigger an error return.
/// - `$message:expr` — value used to build the error message when the condition
///   fails.
///
/// # Effects
/// - Logs debug messages on success via `clerk::debug!`.
/// - Logs error messages on failure via `clerk::error!`.
/// - Constructs and returns a `crate::data_types::ProjError` on error.
///
/// # Notes
/// - Both forms use an early `return Err(...);`.
macro_rules! check_result {
    ($self:ident) => {
        match $self.errno() {
            $crate::data_types::ProjErrorCode::Success => {
                clerk::debug!("Proj Process succeeded.");
            }
            ecode => {
                let message = $self.errno_string(ecode)?;
                let err = $crate::data_types::ProjError::Proj {
                    code: ecode,
                    message,
                };
                clerk::error!("{}", err);
                return Err(err);
            }
        }
    };
    ($condition:expr,$message:expr) => {
        if $condition {
            return Err($crate::data_types::ProjError::Proj {
                code: $crate::data_types::ProjErrorCode::Other,
                message: format!("{}", $message),
            });
        }
    };
}
pub(crate) use check_result;
