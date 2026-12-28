"""Replay of fiber_parallel.fiber_results / _start_worker / _fit_worker (src/fiber_parallel.rs::fiber_results).

The pinned module runs with a real fork pool (ProcessPoolExecutor, mp_context 'fork'). Its memory_diagnostics import
is a stub whose enabled() returns the case flag. Fits are on a real binned SFrame (6109), whose FLUX is loaded
by the pinned load_LVM_rss in Python and by readers::load_lvm_rss in Rust. fit(i) returns
(i, sequential float sum of the finite values of fibre i, number of finite values) and prints one line; a case can
make fibre k raise ValueError.
Cases: counts 0/1/2/5/-1; workers 1/2/3/9/0/-2; failures in sequential and pool mode; the profile line.
Compared: the rows yielded, the parent's stdout (sequential fits print, pool fits do not), the exception, and the
'# MEM' line. Only its prefix is compared, because the PSS figure changes between runs.

usage: python3 check_fiber_results.py REF
"""
import ast
import contextlib
import io
import re
import sys
import types
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.ndimage import median_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver  # noqa: E402

DATA = Path.home() / "sda2/code/python/lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"
CASES = [(0, 1, None, False), (1, 3, None, False), (2, 1, None, False), (5, 1, None, False), (5, 2, None, False),
         (5, 3, None, False), (5, 9, None, False), (5, 0, None, False), (-1, 2, None, False), (5, -2, None, False),
         (6, 2, 3, False), (6, 1, 3, False), (6, 3, 0, False), (4, 2, None, True), (7, 3, None, True)]

DRIVER = r'''
use std::io::BufRead;
use std::cell::RefCell;
use lvmdap_rs::fiber_parallel::*;
fn main() {
    let mut lines = std::io::stdin().lock().lines().map(|l| l.unwrap());
    let path = lines.next().unwrap();
    let r = lvmdap_rs::readers::load_lvm_rss(&path, &lvmdap_rs::readers::LoadOptions::default()).unwrap();
    let ncol = r.ncol;
    let flux: Vec<f64> = match &r.flux { lvmdap_rs::readers::Arr::F32(v) => v.iter().map(|&x| x as f64).collect(), lvmdap_rs::readers::Arr::F64(v) => v.clone(), _ => panic!() };
    for l in lines {
        let a: Vec<&str> = l.split('\t').collect();
        let (count, workers): (i64, i64) = (a[0].parse().unwrap(), a[1].parse().unwrap());
        let err: Option<usize> = if a[2] == "-" { None } else { Some(a[2].parse().unwrap()) };
        let profile = a[3] == "1";
        let out = RefCell::new(String::new());
        let fit = |i: usize, ctx: WorkerCtx| -> Result<(usize, f64, usize), String> {
            if Some(i) == err { return Err(format!("ValueError: bad fiber {i}")); }
            let mut s = 0.0f64; let mut n = 0usize;
            for &x in &flux[i * ncol..(i + 1) * ncol] { if x == x { s += x; n += 1; } }
            if !ctx.quiet { out.borrow_mut().push_str(&format!("fit {i} {}\n", lvmdap_rs::npcompat::py_repr_f64(s))); }
            Ok((i, s, n))
        };
        let run = fiber_results(&fit, count, workers, "stellar", profile);
        let rows: Vec<String> = run.rows.iter().map(|(i, s, n)| format!("({i}, {}, {n})", lvmdap_rs::npcompat::py_repr_f64(*s))).collect();
        let text = format!("[{}]\x1e{}\x1e{}\x1e{}", rows.join(", "), out.borrow(), run.stdout, run.error.unwrap_or("None".into()));
        println!("{}", text.replace('\n', "\\n"));
    }
}
'''


def main():
    ref = sys.argv[1]
    frame = sorted(DATA.glob("*/*/*/lvmSFrame-bin-00006109.fits"))[0]
    tsrc = Path(ref, "lvmdap/dap_tools.py").read_text()
    scope = {"np": np, "fits": fits, "median_filter": median_filter}
    for n in ast.parse(tsrc).body:
        if getattr(n, "name", "") in ("load_LVM_rss", "sky_hack_f"):
            exec(compile(ast.Module([n], []), "dap_tools.py", "exec"), scope)
    with contextlib.redirect_stdout(io.StringIO()):
        wl, flux, eflux, hdr, hdr0 = scope["load_LVM_rss"](str(frame))
    flag = {"on": False}
    md = types.ModuleType("lvmdap.memory_diagnostics")
    md.enabled = lambda: flag["on"]
    pkg = types.ModuleType("lvmdap")
    pkg.memory_diagnostics = md
    sys.modules.setdefault("lvmdap", pkg)
    sys.modules["lvmdap.memory_diagnostics"] = md
    sys.modules["lvmdap"].memory_diagnostics = md
    mod = types.ModuleType("fiber_parallel_ref")
    mod.__file__ = "fiber_parallel.py"
    sys.modules["fiber_parallel_ref"] = mod
    exec(compile(Path(ref, "lvmdap/fiber_parallel.py").read_text(), "fiber_parallel.py", "exec"), mod.__dict__)
    want = []
    for count, workers, err, profile in CASES:
        flag["on"] = profile

        def fit(i, err=err):
            if i == err:
                raise ValueError(f"bad fiber {i}")
            s, n = 0.0, 0
            for x in flux[i]:
                if x == x:
                    s += float(x)
                    n += 1
            print(f"fit {i} {s!r}")
            return (i, s, n)
        out = io.StringIO()
        rows, error = [], "None"
        try:
            with contextlib.redirect_stdout(out):
                for r in mod.fiber_results(fit, count, workers, "stellar"):
                    rows.append(r)
        except Exception as e:  # noqa: BLE001
            error = f"{type(e).__name__}: {e}"
        text = out.getvalue()
        mem = "".join(l + "\n" for l in text.splitlines() if l.startswith("# MEM"))
        fits_out = "".join(l + "\n" for l in text.splitlines() if not l.startswith("# MEM"))
        want.append((f"[{', '.join(f'({i}, {s!r}, {n})' for i, s, n in rows)}]", fits_out, mem, error))
    data = f"{frame}\n" + "".join(f"{c}\t{w}\t{'-' if e is None else e}\t{int(p)}\n" for c, w, e, p in CASES)
    with native_driver(None, DRIVER) as run:
        got = run(data.encode()).decode().split("\n")[:-1]
    bad = 0
    pat = re.compile(r"^# MEM stellar: sampled parent \+ worker peak PSS=\d+\.\d MiB\n$")
    for case, w, g in zip(CASES, want, got):
        gr, gout, gmem, gerr = g.replace("\\n", "\n").split("\x1e")
        ok = (gr, gout, gerr) == (w[0], w[1], w[3]) and (bool(w[2]) == bool(gmem)) and (not w[2] or (pat.match(w[2]) and pat.match(gmem)))
        bad += not ok
        print(f"count={case[0]} workers={case[1]} fail={case[2]} profile={case[3]}: {'identical' if ok else 'MISMATCH'}: "
              f"{len(w[0])} chars of rows, error {w[3]!r}, mem {w[2].strip()!r} / rs {gmem.strip()!r}")
        if not ok:
            print(f"   py {w!r}\n   rs {(gr, gout, gmem, gerr)!r}"[:1500])
    print(f"fiber_results: {len(CASES)} cases on {frame.name}, {bad} mismatches")
    print("PASS" if bad == 0 and len(got) == len(CASES) else "FAIL")
    sys.exit(bad != 0)


if __name__ == "__main__":
    main()
