"""Replay of fiber_parallel._limit_native_pools (src/native_pools.rs).

Part 1 (decisions): the pinned function runs with `open` returning a synthetic /proc/self/maps and `CDLL` replaced
by a stub. The stub records the opens and setter calls, has a chosen set of symbols per library, and can fail to
open a library with a chosen message. The same maps and libraries drive the Rust function through a recording Dl.
The maps cover:
- duplicated and unsorted paths, anonymous and [heap] lines, short lines, paths with spaces and ' (deleted)';
- names matching two backends, upper case, and decoys ('decomp' holds 'omp' but no backend key);
- each backend's alternative symbols, a library with no setter (RuntimeError) and an open failure (OSError).
Compared: the call log and the outcome.
Part 2 (real process): Python runs the function in a process with NumPy and SciPy loaded. The Rust driver, linked
to the same two OpenBLAS libraries, sets both to 3 threads, runs limit_native_pools() and reads both back (expected
1, 1). Python's threads are read back through scipy_openblas_get_num_threads(64_).

usage: python3 check_native_pools.py REF
"""
import ast
import io
import os
import sys
from ctypes import c_int
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver  # noqa: E402

MAPS = [
    ("""7f00-7f01 r-xp 00000000 08:01 11 /usr/lib/libscipy_openblas64_-x.so
7f02-7f03 r--p 00000000 08:01 11 /usr/lib/libscipy_openblas64_-x.so
55aa-55ab rw-p 00000000 00:00 0                          [heap]
7f04-7f05 rw-p 00000000 00:00 0
7f06-7f07 r-xp 00000000 08:01 12 /opt/a/libgomp.so.1
7f08-7f09 r-xp 00000000 08:01 13 /opt/b/_decomp_lu.cpython-312.so
7f0a-7f0b r-xp 00000000 08:01 14 /opt/my libs/LIBOPENBLAS.so.0   \n7f0c-7f0d r-xp 00000000 08:01 15 /opt/c/libiomp5.so (deleted)
short line
7f0e-7f0f r-xp 00000000 08:01 16 /opt/d/libmkl_rt.so.2\r\n7f10-7f11 r-xp 00000000 08:01 17 /opt/e/libflexiblas.so.3
""", {"/usr/lib/libscipy_openblas64_-x.so": ["scipy_openblas_set_num_threads64_"],
      "/opt/a/libgomp.so.1": ["omp_set_num_threads"], "/opt/my libs/LIBOPENBLAS.so.0": ["openblas_set_num_threads", "openblas_set_num_threads64_"],
      "/opt/c/libiomp5.so (deleted)": ["omp_set_num_threads"], "/opt/d/libmkl_rt.so.2": ["mkl_set_num_threads"],
      "/opt/e/libflexiblas.so.3": ["flexiblas_set_num_threads"], "/opt/b/_decomp_lu.cpython-312.so": []}),
    ("""1-2 r-xp 0 0 1 /z/libblis.so
3-4 r-xp 0 0 1 /a/libopenblas_libgomp.so
""", {"/z/libblis.so": [], "/a/libopenblas_libgomp.so": ["openblas_set_num_threads", "omp_set_num_threads"]}),
    ("""1-2 r-xp 0 0 1 /a/libopenblas_libgomp.so
""", {"/a/libopenblas_libgomp.so": ["scipy_openblas_set_num_threads"]}),
    ("""1-2 r-xp 0 0 1 /a/libomp.so
3-4 r-xp 0 0 1 /b/libopenblas.so
""", {"/a/libomp.so": "OPENFAIL: /a/libomp.so: cannot open shared object file: No such file or directory",
      "/b/libopenblas.so": ["openblas_set_num_threads"]}),
    ("1-2 r-xp 0 0 1 /a/libmkl_rt.so\n", {"/a/libmkl_rt.so": ["MKL_Set_Num_Threads", "mkl_set_num_threads"]}),
    ("", {}),
]

DRIVER = r'''
use std::io::BufRead;
use lvmdap_rs::native_pools::*;
struct Rec { libs: Vec<(String, String)>, log: Vec<String> }
impl Dl for Rec {
    fn open(&mut self, path: &str) -> Result<(), String> {
        self.log.push(format!("open {path}"));
        let spec = self.libs.iter().find(|(p, _)| p == path).map(|e| e.1.clone()).unwrap_or_default();
        if let Some(m) = spec.strip_prefix("OPENFAIL: ") { return Err(m.to_string()); }
        Ok(())
    }
    fn call_setter(&mut self, path: &str, symbol: &str) -> bool {
        let spec = self.libs.iter().find(|(p, _)| p == path).map(|e| e.1.clone()).unwrap_or_default();
        if spec.split(',').any(|s| s == symbol) { self.log.push(format!("call {path} {symbol}(1)")); true } else { false }
    }
}
fn main() {
    let mut lines = std::io::stdin().lock().lines().map(|l| l.unwrap());
    while let Some(l) = lines.next() {
        if l == "REAL" {
            unsafe {
                extern "C" { fn scipy_openblas_set_num_threads64_(n: i32); fn scipy_openblas_set_num_threads(n: i32); }
                scipy_openblas_set_num_threads64_(3); scipy_openblas_set_num_threads(3);
            }
            let before = lvmdap_rs::dap_threads::own_num_threads();
            let r = limit_native_pools();
            println!("REAL {before:?} {:?} {:?}", r, lvmdap_rs::dap_threads::own_num_threads());
            continue;
        }
        let maps = l.replace("\\n", "\n").replace("\\r", "\r");
        let n: usize = lines.next().unwrap().parse().unwrap();
        let libs: Vec<(String, String)> = (0..n).map(|_| { let x = lines.next().unwrap(); let (a, b) = x.split_once('\t').unwrap(); (a.to_string(), b.to_string()) }).collect();
        let mut d = Rec { libs, log: vec![] };
        let r = limit_native_pools_with(&maps, &mut d);
        println!("{}\x1e{}", d.log.join("\x1f"), match r { Ok(()) => "OK".to_string(), Err(e) => e });
    }
}
'''


def main():
    ref = sys.argv[1]
    src = Path(ref, "lvmdap/fiber_parallel.py").read_text()
    node, = [n for n in ast.parse(src).body if getattr(n, "name", "") == "_limit_native_pools"]
    want = []
    for maps, libs in MAPS:
        log = []

        class Lib:
            def __init__(self, path):
                spec = libs.get(path, [])
                if isinstance(spec, str):
                    raise OSError(spec[len("OPENFAIL: "):])
                log.append(f"open {path}")
                for sym in spec:
                    def setter(n, path=path, sym=sym):
                        log.append(f"call {path} {sym}({n})")
                    setattr(self, sym, setter)

        def cdll(path, mode=None):
            if isinstance(libs.get(path), str):
                log.append(f"open {path}")
            return Lib(path)

        g = {"os": os, "CDLL": cdll, "c_int": c_int,
             "open": lambda p: io.StringIO(maps) if p == "/proc/self/maps" else open(p)}
        exec(compile(ast.Module([node], []), "fiber_parallel.py", "exec"), g)
        try:
            g["_limit_native_pools"]()
            r = "OK"
        except Exception as e:  # noqa: BLE001
            r = f"{type(e).__name__}: {e}"
        want.append("\x1f".join(log) + "\x1e" + r)
    # io.StringIO does not translate newlines; the real open() does. Apply the translation to the stub input.
    data = ""
    for maps, libs in MAPS:
        data += maps.replace("\n", "\\n").replace("\r", "\\r") + "\n" + f"{len(libs)}\n"
        data += "".join(f"{p}\t{v if isinstance(v, str) else ','.join(v)}\n" for p, v in libs.items())
    data += "REAL\n"
    with native_driver(None, DRIVER) as run:
        got = run(data.encode()).decode().split("\n")[:-1]
    bad = 0
    for k, (w, g_) in enumerate(zip(want, got)):
        ok = w == g_
        bad += not ok
        print(f"maps case {k}: {'identical' if ok else 'MISMATCH'}: py {w[:220]!r}" + ("" if ok else f"\n   rs {g_[:400]!r}"))
    # Python real process
    import numpy  # noqa: F401
    import scipy.linalg  # noqa: F401
    from ctypes import CDLL
    g = {"os": os, "CDLL": CDLL, "c_int": c_int}
    exec(compile(ast.Module([node], []), "fiber_parallel.py", "exec"), g)
    libs = {}
    for line in open("/proc/self/maps"):
        f = line.split(maxsplit=5)
        if len(f) == 6 and "scipy_openblas" in f[5]:
            libs[f[5].strip()] = None
    for p in libs:
        lib = CDLL(p, mode=os.RTLD_NOLOAD)
        for s in ("scipy_openblas_set_num_threads64_", "scipy_openblas_set_num_threads"):
            if hasattr(lib, s):
                getattr(lib, s)(3)
    g["_limit_native_pools"]()
    py_after = []
    for p in sorted(libs):
        lib = CDLL(p, mode=os.RTLD_NOLOAD)
        for s in ("scipy_openblas_get_num_threads64_", "scipy_openblas_get_num_threads"):
            if hasattr(lib, s):
                py_after.append(getattr(lib, s)())
                break
    real = got[-1] if got else ""
    ok_real = real == "REAL (3, 3) Ok(()) (1, 1)" and py_after == [1, 1]
    bad += not ok_real
    print(f"real process: rust {real!r}; python thread counts after {py_after}: {'ok' if ok_real else 'MISMATCH'}")
    print(f"_limit_native_pools: {len(MAPS)} synthetic maps + real process, {bad} mismatches")
    print("PASS" if bad == 0 and len(got) == len(MAPS) + 1 else "FAIL")
    sys.exit(bad != 0)


if __name__ == "__main__":
    main()
