"""Independent replay of joint_uncertainty.analytic_errors (DeepSeek candidate) on real LVM fibres.

wave/error are real binned-SFrame fibre arrays (non-finite and non-positive errors kept); centers are strong
catalogue lines at random velocities, widths the real LSF at each center (sometimes broadened, zero or NaN),
flux the integrated gas flux near each line; chi2/dof cover inflation below/above 1, NaN chi2 and dof <= 0.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames
from check_flux_elines import STRONG


def main():
    ref, root = sys.argv[1], sys.argv[2]
    assert "C = 299792.458" in (Path(ref) / "lvmdap/joint_uncertainty.py").read_text()
    g = {"np": np, "C": 299792.458}
    reference(ref, "lvmdap/joint_uncertainty.py", {"analytic_errors"}, g)
    gen = np.random.default_rng(2220)
    rest = np.array([w for w, _ in STRONG])
    stream, want, n = [], [], 0
    for name, wave, flux, err, lsf in frames(root):
        for _ in range(150):
            fib = int(gen.integers(flux.shape[0]))
            a = int(gen.integers(0, wave.size - 600)); b = a + int(gen.integers(50, 600))
            w, e = wave[a:b], err[fib, a:b].copy()
            if gen.random() < 0.3:
                e[gen.random(e.size) < 0.05] = (np.nan, 0.0, -1.0)[int(gen.integers(3))]
            k = int(gen.integers(0, 6))
            c = gen.uniform(w[0] - 5, w[-1] + 5, k)
            if gen.random() < 0.3:
                c[: k // 2] = gen.choice(rest, k // 2) * (1 + gen.uniform(-300, 300, k // 2) / 299792.458)
            wid = np.interp(c, wave, lsf[fib]) * gen.choice([1.0, 1.0, 1.7, 3.0], k)
            if k and gen.random() < 0.2:
                wid[0] = (0.0, np.nan, -0.5)[int(gen.integers(3))]
            f = np.array([np.nansum(flux[fib][np.abs(wave - x) < 3 * max(abs(s), 0.5)]) for x, s in zip(c, np.nan_to_num(wid))])
            if k and gen.random() < 0.15:
                f[-1] = 0.0
            nw = w.size
            chi2 = float(gen.choice([0.3, 1.0, 2.5, 7.0, 1.4, np.nan])) * nw
            dof = float(gen.choice([nw - 3 * k, nw - 3 * k, nw, nw - 1, 0, -1]))
            ps = float(np.median(np.diff(w)))
            r = g["analytic_errors"](w, e, c, wid, f, ps, chi2, dof)
            stream += [nw, *w, *e, k, *c, *wid, *f, ps, chi2, dof]
            want += list(r.ravel()); n += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.array(stream, float).tobytes()), dtype=float)
    want = np.array(want, float)
    bad = (got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want)) if got.size == want.size else None
    if bad is None or bad.any():
        print("mismatch", got.size, want.size, None if bad is None else np.flatnonzero(bad)[:5]); sys.exit(1)
    print(f"{n} analytic_errors calls on real LVM fibres matched bit-exactly ({want.size} values, {int(np.isfinite(want).sum())} finite)")


DRIVER = r"""
use lvmdap_rs::local_candidates::analytic_errors::analytic_errors; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let (mut i, mut o) = (0usize, Vec::<f64>::new());
    while i < v.len() {
        let nw = v[i] as usize; i += 1;
        let w = v[i..i + nw].to_vec(); i += nw; let e = v[i..i + nw].to_vec(); i += nw;
        let k = v[i] as usize; i += 1;
        let c = v[i..i + k].to_vec(); i += k; let s = v[i..i + k].to_vec(); i += k; let f = v[i..i + k].to_vec(); i += k;
        let (ps, chi2, dof) = (v[i], v[i + 1], v[i + 2]); i += 3;
        o.extend(analytic_errors(&w, &e, &c, &s, &f, ps, chi2, dof));
    }
    let mut out = std::io::stdout().lock();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
