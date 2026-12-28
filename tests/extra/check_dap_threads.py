"""Replay of dap_core._configure_lvmdap_threads and _limit_lvmdap_loaded_threadpools (src/dap_threads.rs).

The pinned functions run in-process on a controlled os.environ (the seven variables are cleared and set per case
and restored afterwards). threadpoolctl is replaced by a stub module that returns a given `threadpool_info()` pool
list and records the `threadpool_limits(limits=...)` argument, or by None (ImportError path, RuntimeWarning).
Stages per case:
- A: the module order, configure then limit (an import-time ValueError stops there);
- B: limit alone on the raw environment.
Pool lists:
- the Rust binary's own pools (NumPy ILP64 and SciPy LP64 OpenBLAS);
- a mixed list (openmp, mkl, blis, unknown API, empty prefix, repeated prefix);
- an empty list.
Compared: the resulting environment, the exception text, the limits argument and the warning text.
The Rust driver also applies positive limits to its own OpenBLAS and reads the thread counts back (a Rust-only check).

usage: python3 check_dap_threads.py REF
"""
import ast
import os
import sys
import types
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver  # noqa: E402

VARS = ("LVMDAP_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
OWN = [("openblas", "libscipy_openblas64_"), ("openblas", "libscipy_openblas")]
MIXED = [("openmp", "libgomp"), ("openblas", "libscipy_openblas64_"), ("mkl", "libmkl_rt"), ("blis", "libblis"),
         ("flexiblas", "libflexiblas"), ("openblas", ""), (None, "libx"), ("openblas", "libscipy_openblas64_")]
ENVS = [{}, {"LVMDAP_NUM_THREADS": "4"}, {"LVMDAP_NUM_THREADS": "007", "OPENBLAS_NUM_THREADS": "9"},
        {"LVMDAP_NUM_THREADS": "0"}, {"LVMDAP_NUM_THREADS": ""}, {"LVMDAP_NUM_THREADS": "+3"},
        {"LVMDAP_NUM_THREADS": " 3"}, {"LVMDAP_NUM_THREADS": "a'b"}, {"LVMDAP_NUM_THREADS": "x\\\\y\\x01"}, {"OPENBLAS_NUM_THREADS": "4", "OMP_NUM_THREADS": "4,2"},
        {"OPENBLAS_NUM_THREADS": " +2_0 ", "MKL_NUM_THREADS": "x", "BLIS_NUM_THREADS": "3"},
        {"OPENBLAS_NUM_THREADS": "-1", "OMP_NUM_THREADS": "2", "BLIS_NUM_THREADS": "0"},
        {"OPENBLAS_NUM_THREADS": "0", "MKL_NUM_THREADS": "5", "NUMEXPR_NUM_THREADS": "8"},
        {"OPENBLAS_NUM_THREADS": "1__0", "OMP_NUM_THREADS": "3_", "MKL_NUM_THREADS": "\t6\n"}]

DRIVER = r'''
use std::io::BufRead;
use lvmdap_rs::dap_threads::*;
fn main() {
    for l in std::io::stdin().lock().lines() {
        let l = l.unwrap();
        let a: Vec<&str> = l.split('\t').collect();
        let mut env = Env::new();
        for kv in a[2].split('\x1f').filter(|s| !s.is_empty()) {
            let (k, v) = kv.split_once('=').unwrap();
            env.insert(k.to_string(), v.replace("\\t", "\t").replace("\\n", "\n"));
        }
        let pools: Vec<Pool> = a[3].split('\x1f').filter(|s| !s.is_empty()).map(|p| {
            let (x, y) = p.split_once(':').unwrap();
            Pool { internal_api: if x == "-" { None } else { Some(x.to_string()) }, prefix: Some(y.to_string()) }
        }).collect();
        let mut out = String::new();
        if a[0] == "A" {
            if let Err(e) = configure_lvmdap_threads(&mut env) { println!("ERR {e}"); continue; }
            let names = ["LVMDAP_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                         "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"];
            for k in names { out.push_str(&format!("{k}={};", env.get(k).map(|s| s.replace('\t', "\\t").replace('\n', "\\n")).unwrap_or("<unset>".into()))); }
        }
        match limit_lvmdap_loaded_threadpools(&env, &pools, a[1] == "1") {
            Err(e) => println!("ERR {e}"),
            Ok((lim, warn)) => {
                let ls = match &lim { None => "None".to_string(), Some(Limits::All(n)) => format!("All({n})"),
                    Some(Limits::ByPrefix(v)) => format!("By({})", v.iter().map(|(k, n)| format!("{k}={n}")).collect::<Vec<_>>().join(",")) };
                let mut own = String::new();
                if let Some(l) = lim.as_ref().filter(|l| !matches!(l, Limits::All(n) if *n < 1)) {
                    if a[3].contains("libscipy_openblas") || matches!(l, Limits::All(_)) {
                        let before = own_num_threads();
                        apply(l);
                        let after = own_num_threads();
                        apply(&Limits::All(1));
                        own = format!(" own {before:?}->{after:?}");
                    }
                }
                println!("{out}{ls}|{}{own}", warn.unwrap_or_default());
            }
        }
    }
}
'''


def main():
    ref = sys.argv[1]
    src = Path(ref, "lvmdap/dap_core.py").read_text()
    nodes = [n for n in ast.parse(src).body
             if getattr(n, "name", "") in ("_configure_lvmdap_threads", "_limit_lvmdap_loaded_threadpools")
             or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "_LVMDAP_THREAD_ENV_VARS")]
    assert len(nodes) == 3
    ns = {"os": os}
    exec(compile(ast.Module(nodes, []), "dap_core.py", "exec"), ns)
    saved = {k: os.environ.get(k) for k in VARS}
    saved_mod = sys.modules.get("threadpoolctl", "absent")
    cases, want = [], []
    try:
        for stage in ("A", "B"):
            for tpc in (True, False):
                for pools in ((OWN, MIXED, []) if tpc else ([],)):
                    for env in ENVS:
                        cases.append((stage, tpc, pools, env))
                        for k in VARS:
                            os.environ.pop(k, None)
                        os.environ.update(env)
                        rec = {}
                        if tpc:
                            m = types.ModuleType("threadpoolctl")
                            m.threadpool_info = lambda pools=pools: [{"internal_api": a, "prefix": p} for a, p in pools]
                            m.threadpool_limits = lambda limits: rec.setdefault("limits", limits)
                            sys.modules["threadpoolctl"] = m
                        else:
                            sys.modules["threadpoolctl"] = None
                        out = ""
                        try:
                            if stage == "A":
                                ns["_configure_lvmdap_threads"]()
                                out = "".join(f"{k}={os.environ.get(k, '<unset>')};".replace("\t", "\\t").replace("\n", "\\n") for k in VARS)
                            with warnings.catch_warnings(record=True) as w:
                                warnings.simplefilter("always")
                                r = ns["_limit_lvmdap_loaded_threadpools"]()
                            lim = rec.get("limits")
                            assert (r is None) == (lim is None)
                            ls = ("None" if lim is None else f"All({lim})" if isinstance(lim, int)
                                  else "By(" + ",".join(f"{k}={v}" for k, v in lim.items()) + ")")
                            wt = "".join(f"{x.category.__name__}: {x.message}" for x in w)
                            want.append(f"{out}{ls}|{wt}")
                        except ValueError as e:
                            want.append(f"ERR ValueError: {e}")
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v
        if saved_mod == "absent":
            sys.modules.pop("threadpoolctl", None)
        else:
            sys.modules["threadpoolctl"] = saved_mod
    enc = lambda env: "\x1f".join(f"{k}={v}".replace("\t", "\\t").replace("\n", "\\n") for k, v in env.items())
    lines = "".join(f"{s}\t{int(t)}\t{enc(e)}\t" + "\x1f".join(f"{a or '-'}:{p}" for a, p in pl) + "\n"
                    for s, t, pl, e in cases)
    with native_driver(None, DRIVER) as run:
        got = run(lines.encode()).decode().split("\n")[:-1]
    bad = 0
    own_checks = 0
    for (s, t, pl, e), w, g in zip(cases, want, got):
        gp, _, own = g.partition(" own ")
        ok = gp == w
        if own:
            own_checks += 1
            before, after = own.split("->")
            lim = w.split(";")[-1].split("|")[0]
            if lim.startswith("All("):
                n = int(lim[4:-1])
                exp = (n, n)
            else:
                d = dict(x.split("=") for x in lim[3:-1].split(","))
                b = eval(before)
                exp = (int(d.get("libscipy_openblas64_", b[0])), int(d.get("libscipy_openblas", b[1])))
            ok = ok and eval(after) == exp
        bad += not ok
        if not ok:
            print(f"MISMATCH {s} tpc={t} pools={pl} env={e}\n  py {w!r}\n  rs {g!r}")
    print(f"dap_core thread configuration: {len(cases)} cases, {bad} mismatches; own OpenBLAS apply checks {own_checks}")
    print("PASS" if bad == 0 and len(got) == len(cases) else "FAIL")
    sys.exit(bad != 0 or len(got) != len(cases))


if __name__ == "__main__":
    main()
