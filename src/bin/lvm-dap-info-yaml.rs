//! `lvm-dap-info-yaml` = `lvmdap._cmdline.info_yaml:main` (exact port in `lvmdap_rs::info_yaml`). An uncaught
//! Python exception (traceback, exit status 1) is reported as its `Type: message` line with exit status 1.
use std::io::Write;
use std::process::ExitCode;
fn main() -> ExitCode {
    lvmdap_rs::version::exit_if_requested();
    let argv: Vec<String> = std::env::args_os().skip(1).map(|a| a.to_string_lossy().into_owned()).collect();
    let (r, out, err) = lvmdap_rs::info_yaml::info_yaml_main(&argv);
    print!("{out}");
    eprint!("{err}");
    let _ = std::io::stdout().flush();
    match r {
        lvmdap_rs::info_yaml::Outcome::Exit(c) => ExitCode::from(c as u8),
        lvmdap_rs::info_yaml::Outcome::Exception(e) => { eprintln!("{e}"); ExitCode::FAILURE }
    }
}
