//! `lvm-dap-yaml-set-z` = `lvmdap._cmdline.set_dap_redshift:_main` (exact port in
//! `lvmdap_rs::set_dap_redshift::set_z_main`; the program name is the basename of argv[0], as `argparse` takes it).
//! `SystemExit(message)` prints the message to stderr with status 1. An uncaught exception after argument parsing
//! without `--debug` goes through `_no_traceback`, which prints `str(value)` to stdout (status 1); otherwise Python
//! prints a traceback (status 1), reported here as its final `Type: message` line on stderr.
use std::io::Write;
use std::process::ExitCode;
fn main() -> ExitCode {
    lvmdap_rs::version::exit_if_requested();
    let mut args = std::env::args_os();
    let prog = args.next().map(|a| {
        let s = a.to_string_lossy().into_owned();
        s.rsplit('/').next().unwrap_or("").to_string()
    }).unwrap_or_default();
    let argv: Vec<String> = args.map(|a| a.to_string_lossy().into_owned()).collect();
    let r = lvmdap_rs::set_dap_redshift::set_z_main(&prog, &argv, &lvmdap_rs::set_dap_redshift::strftime_seed_now);
    print!("{}", r.stdout);
    eprint!("{}", r.stderr);
    match r.outcome {
        lvmdap_rs::info_yaml::Outcome::Exit(c) => { let _ = std::io::stdout().flush(); ExitCode::from(c as u8) }
        lvmdap_rs::info_yaml::Outcome::Exception(e) => {
            if r.hooked { println!("{}", e.split_once(": ").map_or("", |x| x.1)); } else { eprintln!("{e}"); }
            let _ = std::io::stdout().flush();
            ExitCode::FAILURE
        }
    }
}
