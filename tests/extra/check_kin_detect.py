"""Replays of Claude's ports of two_component._kinematics and stellar_nnls.detect_lines on real LVM fibres.

_kinematics: real wavelength/LSF grids (with injected NaN/inf neighbours for np.interp's NaN retry, exact-hit
centres on grid samples, centres outside the grid), velocities/dispersions incl. NaN, zero, negative, inf.
detect_lines: real fibre flux/errors/bad pixels, the 101-pixel running median as model (and model offsets), real
LSF, strong catalogue lines plus 3-decimal rest wavelengths at rounding half-way points (round(x, 2)), redshifts,
tolerances and windows. Outputs compared bit for bit (mask, found list, kinematic tuple or None).
"""
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames
from check_flux_elines import STRONG

HALFWAY = [4614.495, 9868.365, 6359.915, 3283.575, 9762.435, 4685.685, 6562.845, 5006.845]


def main():
    ref, root = sys.argv[1], sys.argv[2]
    for f, t in (("two_component.py", "from lvmdap.component_scan import"), ("stellar_nnls.py", "C_KMS = 299792.458")):
        assert t in (Path(ref) / "lvmdap" / f).read_text(), f
    assert "C_KMS = 299792.458\n" in (Path(ref) / "lvmdap/component_scan.py").read_text()
    g = {"np": np, "C_KMS": 299792.458}
    reference(ref, "lvmdap/two_component.py", {"_kinematics"}, g)
    reference(ref, "lvmdap/stellar_nnls.py", {"detect_lines"}, g)
    gen = np.random.default_rng(2226)
    rest_all = np.array([w for w, _ in STRONG] + HALFWAY)
    stream, want = [], []
    counts = dict(kin=0, none=0, detect=0, found=0)
    for name, wave, flux, err, lsf in frames(root):
        model_all = median_filter(np.where(np.isfinite(flux), flux, 0.0), size=(1, 101), mode="nearest")
        for _ in range(200):
            fib = int(gen.integers(flux.shape[0]))
            a = int(gen.integers(0, wave.size - 300)); b = a + int(gen.integers(2, 300))
            w, l = wave[a:b], lsf[fib, a:b].copy()
            if gen.random() < 0.3:
                l[gen.random(l.size) < 0.2] = gen.choice([np.nan, np.inf, -np.inf])
            k = int(gen.integers(1, 6))
            vel = gen.uniform(-300, 300, k); disp = l[gen.integers(0, l.size, k)] * gen.uniform(0.5, 3, k)
            for arr in (vel, disp):
                m = gen.random(k) < 0.1
                arr[m] = gen.choice([np.nan, 0.0, -1.0, np.inf], m.sum())
            idx = int(gen.integers(k))
            u = gen.random()
            if u < 0.3:
                rest = float(w[int(gen.integers(w.size))]); vel[idx] = 0.0
            elif u < 0.4:
                rest = float(w[0] - gen.uniform(1, 50))
            else:
                rest = float(gen.uniform(w[0], w[-1]))
            r = g["_kinematics"](w, l, {"vel": vel, "disp": disp}, idx, rest)
            stream += [1, w.size, *w, *l, k, *vel, *disp, idx, rest]
            want += [0.0] if r is None else [1.0, float(r[0]), float(r[1])]
            counts["kin"] += 1; counts["none"] += int(r is None)
        for _ in range(100):
            fib = int(gen.integers(flux.shape[0]))
            c0 = float(gen.choice(rest_all))
            sel = (wave > c0 - 120) & (wave < c0 + 120)
            if sel.sum() < 5:
                continue
            w, f, e = wave[sel], flux[fib, sel], err[fib, sel]
            m = model_all[fib, sel] + float(gen.choice([0.0, 0.0, -2.0, 5.0]))
            bad = ~np.isfinite(f) | (gen.random(w.size) < 0.03)
            f = np.where(np.isfinite(f), f, 0.0); e = np.where(np.isfinite(e), e, 1.0)
            lsf_obs = float(np.nanmedian(lsf[fib, sel]))
            rest = gen.choice(rest_all, int(gen.integers(1, 6)))
            z = float(gen.choice([0.0, 1e-4, -3e-4]))
            tol = float(gen.choice([50.0, 300.0]))
            win = [float(w[0]), float(w[-1])] if gen.random() < 0.7 else [float(c0 - 5), float(c0 + 5)]
            mask, found = g["detect_lines"](w, f, e, m, bad, lsf_obs, rest, z, tol, win)
            stream += [2, w.size, *w, *f, *e, *m, *bad.astype(float), lsf_obs, rest.size, *rest, z, tol, *win]
            want += [*mask.astype(float), len(found), *found]
            counts["detect"] += 1; counts["found"] += len(found)
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.array(stream, float).tobytes()), dtype=float)
    want = np.array(want, float)
    bad_ = (got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want)) if got.size == want.size else None
    if bad_ is None or bad_.any():
        j = np.flatnonzero(bad_)[0]; print("mismatch at", j, repr(want[j]), repr(got[j]), "context", want[j-3:j+3], got[j-3:j+3]); sys.exit(1)
    print(f"_kinematics ({counts['kin']} calls, {counts['none']} None) and detect_lines ({counts['detect']} calls, "
          f"{counts['found']} lines found) on real LVM fibres matched bit-exactly ({want.size} values)")


DRIVER = r"""
use lvmdap_rs::recipe_ports::{kinematics, detect_lines};
use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let (mut i, mut o) = (0usize, Vec::<f64>::new());
    let take = |k: usize, i: &mut usize| { let s = v[*i..*i + k].to_vec(); *i += k; s };
    while i < v.len() {
        let kind = v[i] as i32; let n = v[i + 1] as usize; i += 2;
        if kind == 1 {
            let w = take(n, &mut i); let l = take(n, &mut i); let k = v[i] as usize; i += 1;
            let vel = take(k, &mut i); let disp = take(k, &mut i); let idx = v[i] as usize; let rest = v[i + 1]; i += 2;
            match kinematics(&w, &l, &vel, &disp, idx, rest).unwrap() { None => o.push(0.0), Some((a, s)) => { o.push(1.0); o.push(a); o.push(s); } }
        } else {
            let w = take(n, &mut i); let f = take(n, &mut i); let e = take(n, &mut i); let m = take(n, &mut i);
            let bad: Vec<bool> = take(n, &mut i).iter().map(|x| *x != 0.0).collect();
            let lsf = v[i]; let k = v[i + 1] as usize; i += 2; let rest = take(k, &mut i);
            let (z, tol) = (v[i], v[i + 1]); i += 2; let win = take(2, &mut i);
            let (mask, found) = detect_lines(&w, &f, &e, &m, &bad, lsf, &rest, z, tol, &win);
            o.extend(mask.iter().map(|x| *x as i32 as f64)); o.push(found.len() as f64); o.extend(found);
        }
    }
    let mut out = std::io::stdout().lock();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
