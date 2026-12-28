"""Replay of gaia_stars.cloud_members (src/gaia_stars.rs, Claude's port with NumPy's deg2rad = x*(pi/180)) against
the pinned Python on Tables of stars around the LMC and SMC centres, at the real fibre positions of the four SFrames,
and on the 12 deg / 6 deg cloud boundaries (positions within a few ulp of the chord limit, where operation order
decides `inside`), with realistic parallaxes, errors (including 0 and NaN) and proper motions, plus absent columns
(values() -> NaN). Compared: the membership strings."""
import glob, sys
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text

ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"


def main():
    ref = sys.argv[1]
    from check_wls import native_driver, reference
    g = {"np": np}; reference(ref, "lvmdap/gaia_stars.py", {"unit_vectors", "chord", "values", "cloud_members"}, g)
    rng = np.random.default_rng(266)
    fib = []
    for p in sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits"))):
        with fits.open(p) as h:
            fib.append((np.asarray(h["SLITMAP"].data["ra"], float), np.asarray(h["SLITMAP"].data["dec"], float)))
    def boundary(ra0, dec0, rad, n):
        # points at angular distance ~rad from the centre along random bearings, nudged by a few ulp
        b = rng.uniform(0, 2 * np.pi, n); t = np.deg2rad(rad) * (1 + rng.integers(-4, 5, n) * 2.0**-52)
        d0, a0 = np.deg2rad(dec0), np.deg2rad(ra0)
        dec = np.arcsin(np.sin(d0) * np.cos(t) + np.cos(d0) * np.sin(t) * np.cos(b))
        ra = a0 + np.arctan2(np.sin(b) * np.sin(t) * np.cos(d0), np.cos(t) - np.sin(d0) * np.sin(dec))
        return np.rad2deg(ra) % 360, np.rad2deg(dec)
    want, stream, counts = [], [], {}
    for k in range(120):
        n = int(rng.integers(0, 300))
        kind = k % 6
        if kind == 0: ra, dec = 81.28 + rng.normal(0, 6, n), -69.78 + rng.normal(0, 5, n)
        elif kind == 1: ra, dec = 13.19 + rng.normal(0, 4, n), -72.83 + rng.normal(0, 3, n)
        elif kind == 2:
            fr, fd = fib[k % len(fib)]; idx = rng.integers(0, fr.size, n); ra, dec = fr[idx], fd[idx]
        elif kind == 3: ra, dec = boundary(81.28, -69.78, 12.0, n)
        elif kind == 4: ra, dec = boundary(13.19, -72.83, 6.0, n)
        else: ra, dec = rng.uniform(0, 360, n), rng.uniform(-90, -40, n)
        cols = {"ra": ra, "dec": dec, "parallax": rng.normal(0.02, 0.4, n), "parallax_error": np.abs(rng.normal(0.05, 0.05, n)),
                "pmra": rng.normal(1.6, 1.3, n), "pmdec": rng.normal(-0.4, 1.3, n)}
        cols["parallax_error"][rng.random(n) < 0.1] = 0.0
        for c in ("parallax", "parallax_error", "pmra", "pmdec"):
            cols[c][rng.random(n) < 0.05] = np.nan
        drop = [c for c in ("parallax", "parallax_error", "pmra", "pmdec") if k % 17 == 3 and rng.random() < 0.5]
        t = Table({c: v for c, v in cols.items() if c not in drop})
        r = [str(x) for x in g["cloud_members"](t)]
        for x in r: counts[x] = counts.get(x, 0) + 1
        want += [len(r)] + [y for x in r for y in text(x)]
        vals = [g["values"](t, c) for c in ("parallax", "parallax_error", "pmra", "pmdec")]
        stream += [n] + list(ra) + list(dec) + [x for v in vals for x in v]
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), np.uint64)
    want = np.asarray(want, float).view(np.uint64)
    if got.size != want.size or not np.array_equal(got, want):
        m = min(got.size, want.size); bad = np.flatnonzero(got[:m] != want[:m]); print("MISMATCH", got.size, want.size, bad[:5]); sys.exit(1)
    print(f"gaia_stars.cloud_members: 120 tables, {sum(counts.values())} stars {dict(sorted(counts.items()))} identical ({want.size} values)")


DRIVER = r"""
use std::io::{Read, Write};
fn txt(o: &mut Vec<f64>, s: &str) { o.push(s.len() as f64); o.extend(s.bytes().map(|c| c as f64)); }
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    while i < v.len() {
        let n = v[i] as usize; i += 1;
        let s: Vec<&[f64]> = (0..6).map(|k| &v[i + k * n..i + (k + 1) * n]).collect(); i += 6 * n;
        let r = lvmdap_rs::gaia_stars::cloud_members(s[0], s[1], s[2], s[3], s[4], s[5]);
        o.push(r.len() as f64); for x in r { txt(&mut o, x); }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
