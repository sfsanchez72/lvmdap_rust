"""Replay of dap_tools.redshift_to_velocity (both branches) against redshift::redshift_to_velocity_opt.

z values: real redshifts of the 109 binned fibres (wavelength of the peak Halpha+-30 A pixel / 6562.85 - 1, with
float and np.float64 inputs), dense grids around 0 including +-0.0, extremes, the -1 pole, -2, inf/-inf and NaN."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames


def main():
    ref, root = sys.argv[1], sys.argv[2]
    src = (Path(ref) / "lvmdap/dap_tools.py").read_text()
    g = {"np": np, "C_KMS": 299792.458}
    assert "\nC_KMS = 299792.458" in src or "C_KMS = 299792.458\n" in src
    reference(ref, "lvmdap/dap_tools.py", {"redshift_to_velocity"}, g)
    zs = []
    for name, wave, flux, err, lsf in frames(root):
        sel = (wave > 6532) & (wave < 6593)
        f = np.where(np.isfinite(flux[:, sel]), flux[:, sel], -np.inf)
        zs += list(wave[sel][np.argmax(f, axis=1)] / 6562.85 - 1)
    gen = np.random.default_rng(2233)
    zs += list(gen.normal(0, 1e-3, 2000)) + list(gen.uniform(-0.9, 5, 2000)) + list(np.linspace(-1e-6, 1e-6, 201))
    zs += [1e200, 0.0, -0.0, -1.0, -2.0, 1e-300, 5e-324, 1e10, 1e200, np.inf, -np.inf, np.nan, -0.999999, 0.5]
    want, stream = [], []
    for k, z in enumerate(zs):
        zin = np.float64(z) if k % 2 else float(z)
        for rel in (True, False):
            try:
                with np.errstate(all="ignore"):
                    want += [1.0, float(g["redshift_to_velocity"](zin, relativistic=rel))]
            except OverflowError:
                want += [0.0, 0.0]
            stream += [float(z), 1.0 if rel else 0.0, float(k % 2)]
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.array(stream, float).tobytes()), dtype=float)
    want = np.array(want)
    bad = (got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want))
    if bad.any():
        print("mismatch", np.flatnonzero(bad)[:5]); sys.exit(1)
    print(f"redshift_to_velocity: {len(zs)} redshifts x 2 branches (relativistic True/False; real fibre peaks, grids, "
          f"edges; float and np.float64 inputs incl. the float OverflowError) matched bit-exactly ({want.size} values)")


DRIVER = r"""
use lvmdap_rs::redshift::{redshift_to_velocity_opt, redshift_to_velocity_pyfloat}; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut out = std::io::stdout().lock();
    for p in v.chunks(3) {
        let r = if p[2] != 0.0 { Ok(redshift_to_velocity_opt(p[0], p[1] != 0.0)) } else { redshift_to_velocity_pyfloat(p[0], p[1] != 0.0) };
        let o = match r { Ok(x) => [1.0, x], Err(_) => [0.0, 0.0] };
        for x in o { out.write_all(&x.to_ne_bytes()).unwrap(); }
    }
}
"""

if __name__ == "__main__":
    main()
