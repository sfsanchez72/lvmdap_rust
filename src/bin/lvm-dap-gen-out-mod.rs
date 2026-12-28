//! `lvm-dap-gen-out-mod` = `lvmdap._cmdline.gen_output_model:_main` (port in `lvmdap_rs::gen_output_model`).
//! - The program name is the basename of argv[0], as argparse takes it; the clock is `time.time()`.
//! - The help is wrapped at `$COLUMNS`, else at 80 columns (Python's fallback when stdout is not a terminal).
//! - An uncaught exception exits with status 1. Through `_no_traceback` (not `--debug`) it prints `str(value)` on
//!   stdout; with `--debug`, the traceback's final `Type: message` line goes to stderr.
use std::io::Write;
use std::process::ExitCode;
fn main() -> ExitCode {
    lvmdap_rs::version::exit_if_requested();
    let mut args = std::env::args_os();
    let argv0 = args.next().map(|a| a.to_string_lossy().into_owned()).unwrap_or_default();
    let prog = argv0.rsplit('/').next().unwrap_or("").to_string();
    let argv: Vec<String> = args.map(|a| a.to_string_lossy().into_owned()).collect();
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0);
    let columns = std::env::var("COLUMNS").ok().and_then(|c| c.trim().parse::<usize>().ok()).filter(|&c| c > 0).unwrap_or(80);
    let r = lvmdap_rs::gen_output_model::gen_output_model(&prog, &argv, now, columns);
    let _ = std::io::stdout().flush();
    match r.outcome {
        lvmdap_rs::info_yaml::Outcome::Exit(c) => ExitCode::from(c as u8),
        lvmdap_rs::info_yaml::Outcome::Exception(e) => {
            if r.hooked {
                let msg = e.split_once(": ").map_or(e.as_str(), |x| x.1);
                println!("{msg}");
                let _ = std::io::stdout().flush();
            } else {
                eprintln!("{e}");
            }
            ExitCode::FAILURE
        }
    }
}
