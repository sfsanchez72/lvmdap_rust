//! `lvmdap/fiber_parallel.py`: `worker_count`, the /proc readers `_pss_kib`, `_worker_pids`, and the ordered
//! pool `fiber_results` with its worker entry points `_start_worker` / `_fit_worker` ([`fiber_results`]).
//! `two_component::run_two_component` uses the same rule for its fibre loop (see port/discrepancies.md).

/// An argument of `worker_count`: Python `None`, an int, or any other value through `str(value)`.
#[derive(Clone, Debug, PartialEq)]
pub enum WorkerArg { None, Int(i64), Text(String) }

/// `worker_count(value=None)`: `None` reads `SLURM_CPUS_PER_TASK` (default '1'; passed here as `slurm_env`).
/// `str(value).isdecimal()` and `int(value) >= 1`, else "ValueError: fiber_workers must be a positive integer".
/// Non-ASCII text and values beyond int64 are refused (Unsupported).
pub fn worker_count(value: WorkerArg, slurm_env: Option<&str>) -> Result<i64, String> {
    let err = || "ValueError: fiber_workers must be a positive integer".to_string();
    let text = match value {
        WorkerArg::None => slurm_env.unwrap_or("1").to_string(),
        WorkerArg::Int(v) => v.to_string(),
        WorkerArg::Text(s) => s,
    };
    // str.isdecimal() needs the Unicode Nd table for non-ASCII text: refused here
    if !text.is_ascii() { return Err("Unsupported: non-ASCII worker count text".into()); }
    if text.is_empty() || !text.chars().all(|c| c.is_ascii_digit()) { return Err(err()); }
    let v: i64 = text.parse().map_err(|_| "Unsupported: worker count beyond int64".to_string())?;
    if v < 1 { return Err(err()); }
    Ok(v)
}

use crate::py_textio::{iter_lines, py_int, py_split, read_all, Codec};

/// `_pss_kib(pid)` on the file at `path` (`/proc/{pid}/smaps_rollup`), opened with the locale encoding (UTF-8):
/// the integer after the first line starting with `Pss:`, 0 if there is none or on OSError. ValueError, IndexError
/// and UnicodeDecodeError are not caught: returned as `Err("ExcType: message")`.
pub fn pss_kib_at(path: &std::path::Path) -> Result<i64, String> {
    let Ok(bytes) = std::fs::read(path) else { return Ok(0) };
    let (lines, error) = iter_lines(&bytes, Codec::Utf8);
    for line in &lines {
        if line.starts_with("Pss:") {
            let f = py_split(line);
            let tok = f.get(1).ok_or_else(|| "IndexError: list index out of range".to_string())?;
            return py_int(tok);
        }
    }
    match error { Some(e) => Err(e), None => Ok(0) }
}

/// `_pss_kib(pid)`.
pub fn pss_kib(pid: i64) -> Result<i64, String> { pss_kib_at(std::path::Path::new(&format!("/proc/{pid}/smaps_rollup"))) }

/// `_worker_pids()` on the file at `path` (`/proc/{pid}/task/{pid}/children` of this process): the set of
/// integers in `open(path).read().split()` (sorted here), the empty set on OSError; ValueError and
/// UnicodeDecodeError propagate as `Err`.
pub fn worker_pids_at(path: &std::path::Path) -> Result<Vec<i64>, String> {
    let Ok(bytes) = std::fs::read(path) else { return Ok(Vec::new()) };
    let text = read_all(&bytes, Codec::Utf8)?;
    let mut out = Vec::new();
    for t in py_split(&text) { out.push(py_int(t)?); }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// `_worker_pids()`.
pub fn worker_pids() -> Result<Vec<i64>, String> {
    let pid = std::process::id();
    worker_pids_at(std::path::Path::new(&format!("/proc/{pid}/task/{pid}/children")))
}

/// The state a `_fit_worker` call runs in. In a worker, stdout goes to `os.devnull`, `LVMDAP_MEM_PROFILE` is '0'
/// (memory diagnostics off), and the thread variables are '1' with the native pools limited to one thread.
/// Fits must honour `quiet` (print nothing) and `mem_profile_off`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorkerCtx { pub quiet: bool, pub mem_profile_off: bool }

/// Result of consuming the `fiber_results` generator: the rows yielded, the exception that stopped it (if any),
/// and the text it printed itself (the `# MEM` line).
#[derive(Debug)]
pub struct FiberRun<T> { pub rows: Vec<T>, pub error: Option<String>, pub stdout: String }

/// `fiber_results(fit, count, workers, stage)`, consumed to the end.
/// - `workers == 1` or `count < 2`: `fit(index)` in the parent, in order, with its output.
/// - Otherwise `workers = min(workers, count)` (< 1: "ValueError: max_workers must be greater than 0"). The fibres
///   are evaluated in index order in the worker context ([`WorkerCtx`]), and the rows are yielded in index order,
///   as the ordered pool yields them. This equals the forked pool when `fit` depends only on its index and on
///   state it does not mutate: `Fn` lets it read shared state, while each forked worker writes to its own copy.
/// - A fit error ends the generator after the rows before it (`future.result()` re-raises it in the parent).
/// - `profile` (`memory_diagnostics.enabled()`): after a completed run, prints
///   `# MEM {stage}: sampled parent + worker peak PSS={peak/1024:.1f} MiB`. The peak is sampled from this process
///   before the first fibre and after each fibre, since no worker processes exist. Python samples the parent and its
///   forked workers every 0.1 s, so the value is a diagnostic that differs between runs (discrepancies.md).
pub fn fiber_results<T>(fit: &dyn Fn(usize, WorkerCtx) -> Result<T, String>, count: i64, workers: i64, stage: &str, profile: bool) -> FiberRun<T> {
    let mut run = FiberRun { rows: Vec::new(), error: None, stdout: String::new() };
    if workers == 1 || count < 2 {
        for i in 0..count.max(0) {
            match fit(i as usize, WorkerCtx { quiet: false, mem_profile_off: false }) {
                Ok(r) => run.rows.push(r),
                Err(e) => { run.error = Some(e); return run; }
            }
        }
        return run;
    }
    let workers = workers.min(count);
    if workers < 1 {
        run.error = Some("ValueError: max_workers must be greater than 0".into());
        return run;
    }
    let mut peak = 0i64;
    let mut sample = |peak: &mut i64| { *peak = (*peak).max(pss_kib(std::process::id() as i64).unwrap_or(0)); };
    if profile { sample(&mut peak); }
    for i in 0..count as usize {
        let r = fit(i, WorkerCtx { quiet: true, mem_profile_off: true });
        if profile { sample(&mut peak); }
        match r {
            Ok(r) => run.rows.push(r),
            Err(e) => { run.error = Some(e); return run; }
        }
    }
    if profile {
        run.stdout.push_str(&format!("# MEM {stage}: sampled parent + worker peak PSS={:.1} MiB\n", peak as f64 / 1024.0));
    }
    run
}

/// `copy_stellar_fit(master)`: `deepcopy(master, memo)` with the memo pre-seeded by the `flux_models` and
/// `wavelength` arrays of `master.models` and `master.ssp_nl_fit`, so the copy shares those arrays and owns
/// everything else. The pinned synthesis code never writes into those arrays in place (it rebinds them), so an
/// independent copy observes the same values; Rust ownership gives that copy with `clone()`.
#[cfg(feature = "openblas64")]
pub fn copy_stellar_fit(master: &crate::synthesis::StellarSynthesis) -> crate::synthesis::StellarSynthesis {
    master.clone()
}

/// `fiber_results(fit, count, workers, stage)` with a worker pool: `f(i)` for every i in 0..n on up to `workers`
/// threads, results returned in input order (the reference yields them in input order too). Each call must be
/// independent of the others (per-fibre random state and copies of the master state), so the results do not
/// depend on the number of workers or on scheduling. Worker output goes to /dev/null, as in `_fit_worker`.
pub fn ordered_parallel<T: Send>(n: usize, workers: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    ordered_parallel_profiled(n, workers, f, false).0
}

/// [`ordered_parallel`] with the `fiber_results` memory profile: when `profile`, the PSS of this process (parent and
/// worker threads) is sampled before the first fibre and every 0.1 s until the last one finishes, as the reference
/// samples its parent and forked workers while it waits on the futures; returns the peak in KiB (0 otherwise).
pub fn ordered_parallel_profiled<T: Send>(n: usize, workers: usize, f: impl Fn(usize) -> T + Sync, profile: bool) -> (Vec<T>, i64) {
    use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
    let peak = AtomicI64::new(0);
    let done = AtomicBool::new(false);
    let sample = || { let v = pss_kib(std::process::id() as i64).unwrap_or(0); peak.fetch_max(v, Ordering::Relaxed); };
    let out = std::thread::scope(|scope| {
        if profile {
            sample();
            scope.spawn(|| while !done.load(Ordering::Relaxed) { std::thread::sleep(std::time::Duration::from_millis(100)); sample(); });
        }
        let r = ordered_parallel_inner(n, workers, f);
        if profile { sample(); }
        done.store(true, Ordering::Relaxed);
        r
    });
    (out, peak.load(Ordering::Relaxed))
}

/// `f()` with the PSS of this process sampled before, every 0.1 s during and after it when `profile`: the peak in KiB
/// (0 otherwise). Used where Rust evaluates a reference fibre pool serially (Step 3 forced fit).
pub fn sample_pss_during<T>(profile: bool, f: impl FnOnce() -> T) -> (T, i64) {
    use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
    if !profile { return (f(), 0); }
    let peak = AtomicI64::new(0);
    let done = AtomicBool::new(false);
    let sample = || { let v = pss_kib(std::process::id() as i64).unwrap_or(0); peak.fetch_max(v, Ordering::Relaxed); };
    let out = std::thread::scope(|scope| {
        sample();
        scope.spawn(|| while !done.load(Ordering::Relaxed) { std::thread::sleep(std::time::Duration::from_millis(100)); sample(); });
        let r = f();
        sample();
        done.store(true, Ordering::Relaxed);
        r
    });
    (out, peak.load(Ordering::Relaxed))
}

fn ordered_parallel_inner<T: Send>(n: usize, workers: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    // per-thread state the forked workers inherit from the parent: the float32 stellar-model switch of pm_clusters
    // (the other thread-locals are per-fibre timing, the stdout switch set below, and caches)
    let f32_model = crate::pm_clusters::stellar_f32();
    let next = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<T>>> = (0..n).map(|_| Mutex::new(None)).collect();
    // `_fit_worker`: threadpool_limits(limits=1) in every worker (one native BLAS thread), restored afterwards
    #[cfg(feature = "openblas64")]
    let saved = crate::dap_threads::own_num_threads();
    #[cfg(feature = "openblas64")]
    crate::dap_threads::apply(&crate::dap_threads::Limits::All(1));
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers.clamp(1, n.max(1))).map(|_| {
            std::thread::Builder::new().stack_size(256 << 20).spawn_scoped(scope, || loop {
                let i = next.fetch_add(1, Ordering::SeqCst);
                if i >= n { break; }
                let r = crate::pyout::with_quiet(true, || crate::pm_clusters::with_stellar_f32(f32_model, || f(i)));
                *slots[i].lock().unwrap() = Some(r);
            }).expect("spawn fibre worker")
        }).collect();
        for h in handles { if let Err(e) = h.join() { std::panic::resume_unwind(e); } }
    });
    #[cfg(feature = "openblas64")]
    crate::dap_threads::apply(&crate::dap_threads::Limits::ByPrefix(vec![("libscipy_openblas64_".into(), saved.0), ("libscipy_openblas".into(), saved.1)]));
    slots.into_iter().map(|m| m.into_inner().unwrap().expect("fibre result")).collect()
}
