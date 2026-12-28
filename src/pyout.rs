//! Per-thread stdout switch for fibre pool workers. `fiber_parallel._fit_worker` runs each fibre fit inside
//! `redirect_stdout(open(os.devnull, 'w'))`, so with more than one worker the fibre fits print nothing; the parent
//! still prints the progress bars. The crate-level `println!`/`print!` (lib.rs) check this switch, so a fibre fit
//! run on a worker thread under `with_quiet(true, ..)` prints nothing, and every other print is unchanged.

use std::cell::Cell;

thread_local! {
    static QUIET: Cell<bool> = const { Cell::new(false) };
}

/// True while this thread's stdout is redirected to /dev/null.
pub fn quiet() -> bool { QUIET.with(|q| q.get()) }

/// Run `f` with this thread's stdout redirected to /dev/null (`on`) or not, restored afterwards.
pub fn with_quiet<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let old = QUIET.with(|q| q.replace(on));
    let r = f();
    QUIET.with(|q| q.set(old));
    r
}
