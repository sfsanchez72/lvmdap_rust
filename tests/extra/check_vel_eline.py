"""Replay of Claude's port of pyFIT3D tools.vel_eline on real LVM binned SFrame spectra.

Windows around Halpha, [SII]6717, Hbeta and [OIII]5007 from random fibres of 4 SFrames (real WAVE), with nsearch 1-4,
imin in {0, 0.05, 0.3, 0.9}, both set_first_peak modes, and NaN-injected windows. Python runs the pinned vel_eline
with pinned hyperbolic_fit_par. (vel, mask_out, npeaks) are compared bit for bit."""
import ast
import sys
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
import check_batch8_audit as B

LINES = ((6540.0, 6600.0, 6562.68), (6700.0, 6745.0, 6716.47), (4840.0, 4890.0, 4861.36), (4990.0, 5030.0, 5006.84))


def main():
    ref, root = sys.argv[1], sys.argv[2]
    g = {"np": np, "print_verbose": lambda *a, **k: None}
    c = ast.parse((Path(ref) / "lvmdap/pyFIT3D/common/constants.py").read_text())
    g["__c__"] = ast.literal_eval(next(n for n in c.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "__c__").value)
    reference(ref, "lvmdap/pyFIT3D/common/stats.py", {"hyperbolic_fit_par"}, g)
    reference(ref, "lvmdap/pyFIT3D/common/tools.py", {"vel_eline"}, g)
    rng = np.random.default_rng(3303)
    want, stream, calls = [], [], 0
    for p in B.frames(root):
        with fits.open(p) as h:
            wave = np.asarray(h["WAVE"].data, dtype=np.float64); flux = h["FLUX"].data.astype(np.float64)
        for k in range(40):
            lo, hi, wr = LINES[k % 4]
            sel = (wave > lo) & (wave < hi)
            f = flux[int(rng.integers(0, flux.shape[0]))][sel].copy()
            if k % 13 == 7:
                f[int(rng.integers(0, f.size))] = np.nan
            ns, imin, first = 1 + k % 4, (0.0, 0.05, 0.3, 0.9)[k // 4 % 4], bool(k % 3 != 2)
            with np.errstate(all="ignore"):
                v, m, n = g["vel_eline"](f, wave[sel], ns, imin, wr, set_first_peak=first)
            want += [float(v), float(m), float(n)]
            stream += [[f.size, ns, imin, wr, 1.0 if first else 0.0], f, wave[sel]]
            calls += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(B.enc(stream)), dtype=float)
    want = np.array(want)
    if got.size != want.size or (got.view("u8") != want.view("u8")).any():
        d = np.flatnonzero(got.view("u8") != want.view("u8")) if got.size == want.size else []
        print(f"mismatch {len(d)} words; first {[(i, hex(got.view('u8')[i]), hex(want.view('u8')[i]), got[i - i % 3:i - i % 3 + 3], want[i - i % 3:i - i % 3 + 3]) for i in d[:3]]}"); sys.exit(1)
    nz = int((want[2::3] > 0).sum())
    print(f"vel_eline: {calls} calls on real SFrame spectra (4 lines, nsearch 1-4, 4 imin values, both set_first_peak modes, NaN-injected "
          f"windows) matched bit-exactly ({nz} calls with peaks, max npeaks {int(want[2::3].max())})")


DRIVER = r"""
use lvmdap_rs::recipe_ports::vel_eline; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut out = std::io::stdout().lock(); let mut p = 0; let mut w = |x: f64| out.write_all(&x.to_ne_bytes()).unwrap();
    while p < v.len() {
        let h = &v[p..p + 5]; p += 5; let n = h[0] as usize;
        let f = &v[p..p + n]; let wv = &v[p + n..p + 2 * n]; p += 2 * n;
        let (vel, m, np) = vel_eline(f, wv, h[1] as usize, h[2], h[3], h[4] != 0.0).unwrap();
        w(vel); w(m as f64); w(np as f64);
    }
}
"""

if __name__ == "__main__":
    main()
