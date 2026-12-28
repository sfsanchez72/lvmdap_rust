"""Replay of scipy.optimize.brenth and analysis.plotting.contours_from_pdf (src/contours.rs).

brenth (SciPy 1.17 in py312): polynomial functions written with explicit products (no pow). Compared: the
sequence of evaluated x (bits) and the root, or the exception text:
- roots on several brackets, f(a) == 0, f(b) == 0;
- maxiter 0 and 3 (RuntimeError), sign error, NaN function value;
- xtol <= 0 and rtol < 4 eps.
contours_from_pdf (pinned source, with the verified find_confidence_interval):
- an analytic rational density (exact IEEE operations);
- a density from real data: the 2-D histogram of RSP Teff / Log_g of the DR20 6109 DAP product, looked up by
  floor((v - min) / bin). The counts come from Python; the lookup runs on both sides;
- scalar and tuple deltas, percentile sets, return_grid;
- errors: a string deltas (UnboundLocalError), a one-element tuple, and an all-zero density (sign error).
Compared: levels (bits), the grid X/Y/Z (bits), or the exception text.

usage: python3 check_contours.py REF PRODUCT.dap.fits.gz
"""
import ast
import struct
import sys
from pathlib import Path

import numpy as np
import scipy.optimize as so
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver  # noqa: E402

B = lambda v: str(struct.unpack("<Q", struct.pack("<d", float(v)))[0])  # noqa: E731
FUNCS = {"cubic": "x*x*x - 2.0*x - 5.0", "quad": "(x - 0.3)*(x + 1.7)", "flat": "x*x*x*x*x - 1e-3", "lin": "3.0*x - 1.0",
         "nan": "float('nan') if x > 0.5 else x - 0.7", "pos": "x*x + 1.0"}
RUST_F = {"cubic": "x*x*x - 2.0*x - 5.0", "quad": "(x - 0.3)*(x + 1.7)", "flat": "x*x*x*x*x - 1e-3", "lin": "3.0*x - 1.0",
          "nan": "if x > 0.5 { f64::NAN } else { x - 0.7 }", "pos": "x*x + 1.0"}
BCASES = [("cubic", 2.0, 3.0, 2e-12, 4 * np.finfo(float).eps, 100), ("quad", -1.0, 2.0, 2e-12, 4 * np.finfo(float).eps, 100),
          ("quad", -5.0, 0.0, 1e-6, 1e-10, 100), ("flat", 0.0, 2.0, 2e-12, 4 * np.finfo(float).eps, 100),
          ("lin", 1.0 / 3.0, 2.0, 2e-12, 4 * np.finfo(float).eps, 100), ("lin", -1.0, 1.0 / 3.0, 2e-12, 4 * np.finfo(float).eps, 100),
          ("cubic", 2.0, 3.0, 2e-12, 4 * np.finfo(float).eps, 3), ("cubic", 2.0, 3.0, 2e-12, 4 * np.finfo(float).eps, 0),
          ("pos", -1.0, 1.0, 2e-12, 4 * np.finfo(float).eps, 100), ("nan", 0.0, 1.0, 2e-12, 4 * np.finfo(float).eps, 100),
          ("cubic", 2.0, 3.0, 0.0, 4 * np.finfo(float).eps, 100), ("cubic", 2.0, 3.0, 2e-12, 1e-20, 100),
          ("cubic", 3.0, 2.0, 2e-12, 4 * np.finfo(float).eps, 100)]


def main():
    ref, product = sys.argv[1], sys.argv[2]
    src = Path(ref, "lvmdap/analysis/plotting.py").read_text()
    nodes = [n for n in ast.parse(src).body if getattr(n, "name", "") in ("contours_from_pdf", "find_confidence_interval")]
    ns = {"np": np, "so": so}
    exec(compile(ast.Module(nodes, []), "plotting.py", "exec"), ns)
    want = []
    for name, a, b, xtol, rtol, mi in BCASES:
        log = []
        f0 = eval("lambda x: " + FUNCS[name])

        def f(x, f0=f0, log=log):
            log.append(B(x))
            return f0(x)
        try:
            r = B(so.brenth(f, a, b, xtol=xtol, rtol=rtol, maxiter=mi))
        except Exception as e:  # noqa: BLE001
            r = f"{type(e).__name__}: {e}"
        want.append(" ".join(log) + "|" + r)
    with fits.open(product) as h:
        rsp = h["RSP"].data
        tv = np.asarray(rsp["Teff"], float) / 1000.0
        gv = np.asarray(rsp["Log_g"], float)
    ok = np.isfinite(tv) & np.isfinite(gv)
    tv, gv = tv[ok], gv[ok]
    tmin, gmin, tb, gb, nt, ng = float(tv.min()), float(gv.min()), 0.25, 0.1, 40, 40
    it = np.floor((tv - tmin) / tb).astype(int)
    ig = np.floor((gv - gmin) / gb).astype(int)
    counts = np.zeros((ng, nt))
    for a_, b_ in zip(it, ig):
        if 0 <= a_ < nt and 0 <= b_ < ng:
            counts[b_, a_] += 1.0

    def hist_pdf(x, y):
        ix = np.floor((x - tmin) / tb).astype(int)
        iy = np.floor((y - gmin) / gb).astype(int)
        inside = (ix >= 0) & (ix < nt) & (iy >= 0) & (iy < ng)
        out = np.zeros(x.shape)
        out[inside] = counts[iy[inside], ix[inside]]
        return out
    rat = lambda x, y: 1.0 / np.square(1.0 + np.square(x - 0.3) + 2.0 * np.square(y + 0.1))  # noqa: E731
    zero = lambda x, y: np.zeros(x.shape)  # noqa: E731
    CC = [("rat", (-2.0, 2.0), (-2.0, 2.0), 0.1, [68, 95, 99], False), ("rat", (-1.5, 2.5), (-1.0, 1.0), (0.05, 0.1), [50, 90], True),
          ("hist", (tmin, tmin + nt * tb), (gmin, gmin + ng * gb), (0.125, 0.05), [68, 95, 99], False),
          ("hist", (tmin - 0.5, tmin + 6.0), (gmin, gmin + 3.0), 0.1, [30, 60, 90, 99], True),
          ("rat", (-2.0, 2.0), (-2.0, 2.0), "0.1", [68], False), ("rat", (-2.0, 2.0), (-2.0, 2.0), (0.1,), [68], False),
          ("zero", (0.0, 1.0), (0.0, 1.0), 0.25, [68], False)]
    funcs = {"rat": rat, "hist": hist_pdf, "zero": zero}
    for name, rx, ry, d, pc, rg in CC:
        try:
            r = ns["contours_from_pdf"](funcs[name], rx, ry, deltas=d, percentiles=list(pc), return_grid=rg)
            if rg:
                lev, X, Y, Z = r
                s = " ".join(B(v) for v in lev) + "|" + " ".join(B(v) for v in X.ravel()) + "|" + " ".join(B(v) for v in Y.ravel()) + "|" + " ".join(B(v) for v in Z.ravel())
            else:
                s = " ".join(B(v) for v in r)
        except Exception as e:  # noqa: BLE001
            s = f"{type(e).__name__}: {e}"
        want.append(s)
    lit = lambda v: f"f64::from_bits({B(v)}u64)"  # noqa: E731
    code = ["use lvmdap_rs::contours::*;", "fn b(v: f64) -> String { v.to_bits().to_string() }", "fn main() {"]
    for name, a, bb, xtol, rtol, mi in BCASES:
        code.append(f"""{{ let mut log: Vec<String> = vec![]; let r = brenth(&mut |x: f64| {{ log.push(b(x)); Ok({RUST_F[name]}) }}, {lit(a)}, {lit(bb)}, {lit(xtol)}, {lit(rtol)}, {mi});
            println!("{{}}|{{}}", log.join(" "), match r {{ Ok(v) => b(v), Err(e) => e }}); }}""")
    cnt = "vec![" + ", ".join(lit(v) for v in counts.ravel()) + "]"
    code.append(f"let counts: Vec<f64> = {cnt};")
    code.append(f"let (tmin, gmin, tb, gb, nt, ng) = ({lit(tmin)}, {lit(gmin)}, {lit(tb)}, {lit(gb)}, {nt}i64, {ng}i64);")
    code.append("""let hist = |x: &[f64], y: &[f64]| -> Result<Vec<f64>, String> { Ok(x.iter().zip(y).map(|(&x, &y)| {
        let ix = ((x - tmin) / tb).floor() as i64; let iy = ((y - gmin) / gb).floor() as i64;
        if ix >= 0 && ix < nt && iy >= 0 && iy < ng { counts[(iy * nt + ix) as usize] } else { 0.0 } }).collect()) };
    let sq = |v: f64| v * v;
    let rat = |x: &[f64], y: &[f64]| -> Result<Vec<f64>, String> { Ok(x.iter().zip(y).map(|(&x, &y)| 1.0 / sq(1.0 + sq(x - 0.3) + 2.0 * sq(y + 0.1))).collect()) };
    let zero = |x: &[f64], _y: &[f64]| -> Result<Vec<f64>, String> { Ok(vec![0.0; x.len()]) };""")
    for name, rx, ry, d, pc, rg in CC:
        dd = (f"Deltas::Scalar({lit(d)})" if isinstance(d, float) else "Deltas::Str" if isinstance(d, str)
              else "Deltas::Seq(vec![" + ", ".join(lit(v) for v in d) + "])")
        code.append(f"""{{ let r = contours_from_pdf(&{name}, ({lit(rx[0])}, {lit(rx[1])}), ({lit(ry[0])}, {lit(ry[1])}), &{dd}, &[{', '.join(f'{p}.0' for p in pc)}], {str(rg).lower()});
            match r {{ Err(e) => println!("{{e}}"), Ok(c) => {{
                let lv = c.levels.iter().map(|&v| b(v)).collect::<Vec<_>>().join(" ");
                match c.grid {{ None => println!("{{lv}}"), Some((_, _, x, y, z)) => {{
                    let j = |v: &Vec<f64>| v.iter().map(|&q| b(q)).collect::<Vec<_>>().join(" ");
                    println!("{{lv}}|{{}}|{{}}|{{}}", j(&x), j(&y), j(&z)); }} }} }} }} }}""")
    code.append("}")
    with native_driver(None, "\n".join(code)) as run:
        got = run(b"").decode().splitlines()
    labels = [f"brenth {c[0]} [{c[1]}, {c[2]}] xtol={c[3]} rtol={c[4]} maxiter={c[5]}" for c in BCASES] + \
             [f"contours {c[0]} deltas={c[3]} percentiles={c[4]} grid={c[5]}" for c in CC]
    bad = 0
    for lab, w, g in zip(labels, want, got):
        ok = w == g
        bad += not ok
        tail = w.split("|")[-1] if lab.startswith("brenth") else w.split("|")[0]
        nvals = len(w.replace("|", " ").split())
        print(f"{lab}: {'identical' if ok else 'MISMATCH'} ({nvals} tokens) {tail[:110]!r}")
        if not ok:
            print(f"   py {w[:400]!r}\n   rs {g[:400]!r}")
    bad += len(got) != len(want)
    print(f"brenth/contours_from_pdf: {len(want)} cases, {bad} mismatches")
    print("PASS" if bad == 0 else "FAIL")
    sys.exit(bad != 0)


if __name__ == "__main__":
    main()
