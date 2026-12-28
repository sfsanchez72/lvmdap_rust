"""Independent replay of the local (node C) candidate for dap_tools.make_radec on real LVM data.

Inputs: the real SLITMAP xpmm/ypmm fibre positions of each binned SFrame with the frame's TESCIRA/TESCIDE
pointing, position angles 0/30/-75/90/183.4/None, None ra/dec, and pointings moved to high declinations
(|dec| 70-89.9). Compared bit for bit with the pinned Python (which includes rotate)."""
import sys
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference


def main():
    ref, root = sys.argv[1], sys.argv[2]
    g = {"np": np}
    reference(ref, "lvmdap/dap_tools.py", {"rotate", "make_radec"}, g)
    stream, want, n = [], [], 0
    paths = sorted(Path(root).glob("*/*/*/lvmSFrame-bin-*.fits"))
    if not paths:
        raise SystemExit(f"FAIL: no lvmSFrame-bin-*.fits under {root}; an empty replay compares nothing")
    for path in paths:
        with fits.open(path) as h:
            x = np.asarray(h["SLITMAP"].data["xpmm"], float); y = np.asarray(h["SLITMAP"].data["ypmm"], float)
            ra0, dec0 = h[0].header.get("TESCIRA"), h[0].header.get("TESCIDE")
        for ra, dec in ((ra0, dec0), (None, None), (ra0, 89.9), (ra0 + 200.0, -70.0), (0.0, -0.0)):
            for pa in (None, 0.0, 30.0, -75.0, 90.0, 183.4):
                r = g["make_radec"](x, y, ra, dec, pa)
                flag = lambda v: (0.0, 0.0) if v is None else (1.0, float(v))
                stream += [x.size, *x, *y, *flag(ra), *flag(dec), *flag(pa)]; want += [*r[0], *r[1]]; n += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.array(stream, float).tobytes()), dtype=float)
    want = np.array(want)
    bad = (got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want)) if got.size == want.size else None
    if bad is None or bad.any():
        print("mismatch", got.size, want.size); sys.exit(1)
    print(f"make_radec: {n} calls on real SLITMAP positions and pointings matched bit-exactly ({want.size} values)")


DRIVER = r"""
use lvmdap_rs::local_candidates::make_radec::make_radec; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let (mut i, mut o) = (0usize, Vec::<f64>::new());
    while i < v.len() {
        let n = v[i] as usize; i += 1; let x = &v[i..i + n]; i += n; let y = &v[i..i + n]; i += n;
        let opt = |k: usize| if v[k] != 0.0 { Some(v[k + 1]) } else { None };
        let (ra, dec, pa) = (opt(i), opt(i + 2), opt(i + 4)); i += 6;
        let r = make_radec(x, y, ra, dec, pa); o.extend(r.0); o.extend(r.1);
    }
    let mut out = std::io::stdout().lock();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
