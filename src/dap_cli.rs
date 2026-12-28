//! Small helpers of `lvmdap/_cmdline/dap.py`: `_resolve_multicomp_forced`, `_stamp_pilot_header` and `_main`.
use crate::dap_models::{str_to_bool, BoolArg};
use crate::pyfits::{FitsError, Header, Value};

/// `_resolve_multicomp_forced(args, secondary)`: `str_to_bool(getattr(args, 'multicomp_forced', secondary))`.
/// `multicomp_forced` is the attribute when the namespace has one (a non-bool value as `str(value)`, so an attribute
/// set to None gives "None" and the ArgumentTypeError); otherwise `secondary` is used.
pub fn resolve_multicomp_forced(multicomp_forced: Option<BoolArg>, secondary: BoolArg) -> Result<bool, String> {
    str_to_bool(multicomp_forced.unwrap_or(secondary))
}

/// `_stamp_pilot_header(header, configured, qa)`: `header['PILOTFIT'] = (configured, 'Secondary pilot configured')`,
/// then `header['NPILOT'] = (qa.get('count', 0), 'Number of spectra fitted with a pilot')`.
pub fn stamp_pilot_header(header: &mut Header, configured: &Value, qa_count: Option<&Value>) -> Result<(), FitsError> {
    header.set("PILOTFIT", Some(configured.clone()), Some("Secondary pilot configured"), None, None)?;
    let n = qa_count.cloned().unwrap_or(Value::Int(0));
    header.set("NPILOT", Some(n), Some("Number of spectra fitted with a pilot"), None, None)?;
    Ok(())
}

/// `dap._main(cmd_args)`: prints two lines and returns None.
pub fn dap_main() -> String { "########################################\n### Do nothing\n".into() }
