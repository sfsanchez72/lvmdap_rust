"""Independent replay of step3_refine.coordinates (DeepSeek candidate) on real SLITMAP positions.

pt is the real SLITMAP table of each binned SFrame (astropy Table, as passed by the pipeline), whole and in
random fibre subsets, plus the pole/origin/signed-zero positions; the n x 3 unit vectors are compared bit for bit.
"""
import sys
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference


def main():
    ref, root = sys.argv[1], sys.argv[2]
    g = {"np": np}
    reference(ref, "lvmdap/step3_refine.py", {"coordinates"}, g)
    gen = np.random.default_rng(2223)
    stream, want, n = [], [], 0
    for path in sorted(Path(root).glob("*/*/*/lvmSFrame-bin-*.fits")):
        with fits.open(path) as h:
            sm = Table(h["SLITMAP"].data)
        subsets = [np.arange(len(sm))] + [gen.choice(len(sm), int(gen.integers(1, 60)), replace=False) for _ in range(20)]
        for idx in subsets:
            pt = sm[idx]
            out = g["coordinates"](pt)
            stream += [len(pt), *np.asarray(pt["ra"], float), *np.asarray(pt["dec"], float)]
            want += list(out.ravel()); n += 1
    extra = Table({"ra": [0.0, -0.0, 360.0, 180.0, 90.0, 1e-300], "dec": [90.0, -90.0, -0.0, 0.0, 45.0, -1e-300]})
    out = g["coordinates"](extra)
    stream += [len(extra), *extra["ra"], *extra["dec"]]; want += list(out.ravel()); n += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.array(stream, float).tobytes()), dtype=float)
    want = np.array(want, float)
    bad = (got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want)) if got.size == want.size else None
    if bad is None or bad.any():
        print("mismatch", got.size, want.size, None if bad is None else np.flatnonzero(bad)[:5]); sys.exit(1)
    print(f"{n} coordinates calls on real SLITMAP positions matched bit-exactly ({want.size} values)")


DRIVER = r"""
use lvmdap_rs::local_candidates::coordinates::coordinates; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let (mut i, mut o) = (0usize, Vec::<f64>::new());
    while i < v.len() {
        let n = v[i] as usize; i += 1;
        let ra = v[i..i + n].to_vec(); i += n; let dec = v[i..i + n].to_vec(); i += n;
        o.extend(coordinates(&ra, &dec));
    }
    let mut out = std::io::stdout().lock();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
