use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

fn main() -> ExitCode {
    lvmdap_rs::version::exit_if_requested();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
    let (code, stdout, stderr) = lvmdap_rs::simulator_cli::simulator_main(&args, now);
    print!("{stdout}");
    eprint!("{stderr}");
    ExitCode::from(code as u8)
}
