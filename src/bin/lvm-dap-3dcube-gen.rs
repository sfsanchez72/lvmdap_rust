//! `lvm-dap-3dcube-gen` = `lvmdap._cmdline.cube_gen:main` (port in `lvmdap_rs::cube_gen::cube_gen_main`;
//! the program name is the basename of argv[0], as `argparse` takes it). An uncaught exception prints a Python
//! traceback with status 1, reported here as its final `Type: message` line on stderr.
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
    let r = lvmdap_rs::cube_gen::cube_gen_main(&prog, &argv);
    print!("{}", r.stdout);
    eprint!("{}", r.stderr);
    let _ = std::io::stdout().flush();
    match r.outcome {
        lvmdap_rs::info_yaml::Outcome::Exit(c) => ExitCode::from(c as u8),
        lvmdap_rs::info_yaml::Outcome::Exception(e) => { eprintln!("{e}"); ExitCode::FAILURE }
    }
}
