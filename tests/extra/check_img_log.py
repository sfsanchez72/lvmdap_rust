"""Independent replay of analysis.img_scale.log (Claude port; worker candidates rejected) on real LVM data: fibre flux vectors
(NaN kept) and integrated-flux maps, with None/explicit limits incl. inverted and NaN limits."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames


def main():
    ref, root = sys.argv[1], sys.argv[2]
    g = {"numpy": np, "np": np, "math": __import__("math")}
    reference(ref, "lvmdap/analysis/img_scale.py", {"log"}, g)
    gen = np.random.default_rng(2229)
    stream, want, n = [], [], 0
    for name, wave, flux, err, lsf in frames(root):
        maps = [np.nansum(np.where(np.isfinite(flux), flux, 0), axis=1), flux[:, (wave > 6555) & (wave < 6570)].ravel()]
        for _ in range(80):
            fib = int(gen.integers(flux.shape[0]))
            x = flux[fib, ::int(gen.integers(5, 60))].copy() if gen.random() < 0.6 else maps[int(gen.integers(2))].copy()
            if gen.random() < 0.5:
                x = np.abs(x) + 0.5
            if gen.random() < 0.5:
                x = x[np.isfinite(x)]
            if x.size == 0:
                continue
            q = np.nanpercentile(x, [5, 95]) if np.isfinite(x).any() else [0.0, 1.0]
            lo = None if gen.random() < 0.4 else float(gen.choice([q[0], q[1], np.nan]))
            hi = None if gen.random() < 0.4 else float(gen.choice([q[1], q[0], np.nan]))
            try:
                with np.errstate(all="ignore"), __import__("contextlib").redirect_stdout(__import__("io").StringIO()):
                    r = g["log"](x, lo, hi)
                res = [1.0, *r]
            except ValueError:
                res = [0.0]
            stream += [x.size, *x, 0.0 if lo is None else 1.0, 0.0 if lo is None else lo, 0.0 if hi is None else 1.0, 0.0 if hi is None else hi]
            want += res; n += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.array(stream, float).tobytes()), dtype=float)
    want = np.array(want, float)
    bad = (got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want)) if got.size == want.size else None
    if bad is None or bad.any():
        print("mismatch", got.size, want.size); sys.exit(1)
    print(f"{n} img_scale.log calls on real LVM data matched bit-exactly ({want.size} values)")


DRIVER = r"""
use lvmdap_rs::recipe_ports::log; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let (mut i, mut o) = (0usize, Vec::<f64>::new());
    while i < v.len() {
        let n = v[i] as usize; i += 1; let x = v[i..i + n].to_vec(); i += n;
        let lo = if v[i] != 0.0 { Some(v[i + 1]) } else { None }; let hi = if v[i + 2] != 0.0 { Some(v[i + 3]) } else { None }; i += 4;
        match log(&x, lo, hi) { Some(r) => { o.push(1.0); o.extend(r); } None => o.push(0.0) }
    }
    let mut out = std::io::stdout().lock();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
