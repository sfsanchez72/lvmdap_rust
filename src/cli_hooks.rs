//! `_no_traceback(type, value, traceback)`: the command-line `sys.excepthook` used by `dap_core` and the
//! `_cmdline` scripts (`print(value)`). AST-identical in every module that defines it.
use crate::pyyaml_dump::{py_repr_value, py_str, PyVal};

/// Python `str(exc)` for `exc = ExcType(*args)`.
///
/// `BaseException.__str__`: no args → `''`, one arg → `str(arg)`, several → `str(args)` (the tuple repr);
/// `KeyError.__str__` with one arg → `repr(arg)`. Exception classes with their own `__str__` beyond these
/// (OSError with errno/strerror, UnicodeError, SyntaxError families) are refused.
pub fn py_exception_str(exc_type: &str, args: &[PyVal]) -> Result<String, String> {
    let os_family = ["OSError", "FileNotFoundError", "PermissionError", "IsADirectoryError", "NotADirectoryError", "FileExistsError", "IOError", "EnvironmentError"];
    if (os_family.contains(&exc_type) && args.len() >= 2) || exc_type.starts_with("Unicode") || exc_type == "SyntaxError"
        || exc_type == "IndentationError" || exc_type == "TabError" {
        return Err(format!("Unsupported: {exc_type}.__str__ with {} args not modelled", args.len()));
    }
    Ok(match args.len() {
        0 => String::new(),
        1 if exc_type == "KeyError" => py_repr_value(&args[0])?,
        1 => py_str(&args[0])?,
        _ => py_str(&PyVal::Tuple(args.to_vec()))?,
    })
}

/// `_no_traceback(type, value, traceback)` → the text printed (`print(value)`: `str(value)` plus a newline).
pub fn no_traceback(exc_type: &str, args: &[PyVal]) -> Result<String, String> {
    Ok(py_exception_str(exc_type, args)? + "\n")
}
