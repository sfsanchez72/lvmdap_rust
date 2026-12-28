//! `lvm-dap-yaml-edit` = `lvmdap._cmdline.additional_tools:_yaml_edit` (exact port in
//! `lvmdap_rs::yaml_edit::additional_yaml_edit`). `SystemExit(message)` prints the message to stderr with exit status
//! 1; any other uncaught exception (a Python traceback, status 1) is reported as its `Type: message` line, status 1.
use std::io::Write;
use std::process::ExitCode;
fn main() -> ExitCode {
    lvmdap_rs::version::exit_if_requested();
    let argv: Vec<String> = std::env::args_os().skip(1).map(|a| a.to_string_lossy().into_owned()).collect();
    let (r, out, err) = lvmdap_rs::yaml_edit::additional_yaml_edit("lvm-dap-yaml-edit", &argv);
    print!("{out}");
    eprint!("{err}");
    let _ = std::io::stdout().flush();
    match r {
        lvmdap_rs::info_yaml::Outcome::Exit(c) => ExitCode::from(c as u8),
        lvmdap_rs::info_yaml::Outcome::Exception(e) => {
            eprintln!("{}", e.strip_prefix("SystemExit: ").unwrap_or(&e));
            ExitCode::FAILURE
        }
    }
}
