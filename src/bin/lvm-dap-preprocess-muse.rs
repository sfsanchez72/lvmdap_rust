//! `lvm-dap-preprocess-muse` = `lvmdap._cmdline.preprocess_muse:_main` (exact port in
//! `lvmdap_rs::preprocess_muse::preprocess_muse_main`; the program name is the basename of argv[0], as `argparse`
//! takes it, and the module's `CWD` is the working directory). The console wrapper exits with `_main()`'s None
//! (status 0). An uncaught exception without `--debug` goes through `_no_traceback`, which prints `str(value)` to
//! stdout (status 1); with `--debug` Python prints a traceback (status 1), reported here as its final
//! `Type: message` line on stderr. The tqdm progress bars are not reproduced.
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
    let cwd = std::env::current_dir().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default();
    let columns = std::env::var("COLUMNS").ok().and_then(|c| c.trim().parse::<usize>().ok()).filter(|&c| c > 0).unwrap_or(80);
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0);
    let r = lvmdap_rs::preprocess_muse::preprocess_muse_main(&prog, &argv, &cwd, columns, now);
    print!("{}", r.stdout);
    eprint!("{}", r.stderr);
    use lvmdap_rs::preprocess_muse::Outcome;
    match r.outcome {
        Outcome::Done => { let _ = std::io::stdout().flush(); ExitCode::SUCCESS }
        Outcome::Exit(c) => { let _ = std::io::stdout().flush(); ExitCode::from(c as u8) }
        Outcome::Exception(e) => {
            if r.hooked { println!("{}", e.split_once(": ").map_or("", |x| x.1)); } else { eprintln!("{e}"); }
            let _ = std::io::stdout().flush();
            ExitCode::FAILURE
        }
    }
}
