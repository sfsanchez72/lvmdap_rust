"""Replay of dap_tools.find_redshift_spec (src/recipe_ports.rs) against the pinned function, bit for bit,
including the '# f_peaks auto_redshift' stdout line (NumPy str of the peak fluxes) and errors. Real inputs:
binned SFrame fibres (x1e16): raw flux and flux minus a 101-pixel running median (the m_flux_bgs-like gas spectrum
of the dap.* callers), with the default Halpha window and others, default and caller-like z grids."""
import io, sys, contextlib
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames


def main():
    ref, root = sys.argv[1], sys.argv[2]
    from copy import deepcopy
    g = {"np": np, "copy": deepcopy, "sys": sys, "__sigma_to_FWHM__": 2 * (2 * np.log(2)) ** 0.5}
    reference(ref, "lvmdap/pyFIT3D/common/io.py", {"print_verbose"}, g)
    reference(ref, "lvmdap/pyFIT3D/common/stats.py", {"round_up_to_odd", "median_filter", "hyperbolic_fit_par"}, g)
    g["st_median_filter"] = g["median_filter"]
    reference(ref, "lvmdap/pyFIT3D/common/tools.py", {"peak_finder"}, g)
    reference(ref, "lvmdap/dap_tools.py", {"find_redshift", "find_redshift_spec"}, g)
    fn = g["find_redshift_spec"]
    gen = np.random.default_rng(8086)
    blob, want, nz = [], [], 0
    for name, wave, flux, err, lsf in frames(root):
        cont = median_filter(np.where(np.isfinite(flux), flux, 0.0), size=(1, 101), mode="nearest")
        for _ in range(60):
            fib = int(gen.integers(flux.shape[0]))
            spec = flux[fib] - cont[fib] if gen.random() < 0.7 else flux[fib].copy()
            if gen.random() < 0.1: spec[(wave > 6400) & (wave < 6470)] = np.nan
            wmin, wmax = [(6500, 6800), (6500, 6800), (4800, 5100), (6540, 6600), (6450, 6460), (9900, 9950), (3600, 9800)][int(gen.integers(7))]
            wref = [(6548.05, 6562.85, 6583.45, 6678.15, 6716.44, 6730.82), (6562.85,), (4861.36, 4958.91, 5006.84)][int(gen.choice(3, p=[.7, .15, .15]))]
            zmin, zmax, dz = [(0, 0.1, 0.01), (-0.001, 0.002, 0.00005), (-0.0005, 0.0005, 0.0001), (0.01, 0.01, 0.001), (np.nan, 0.1, 0.01)][int(gen.choice(5, p=[.35, .35, .2, .05, .05]))]
            try:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf), np.errstate(all="ignore"):
                    import warnings
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        z = fn(wave, spec, w_min=wmin, w_max=wmax, w_ref=wref, z_min=zmin, z_max=zmax, d_z=dz)
                want.append("%016x|%s" % (np.float64(z).view(np.uint64), buf.getvalue())); nz += 1
            except Exception as e:
                want.append(f"{type(e).__name__}: {e}")
            blob.append(np.r_[wave.size, wmin, wmax, zmin, zmax, dz, len(wref), wref, wave, spec].astype("<f8").tobytes())
    with native_driver(None, DRIVER) as run:
        got = run(b"".join(blob)).decode().split("\x00")[:-1]
    if len(got) != len(want): print("MISMATCH count", len(got), len(want)); sys.exit(1)
    for i, (a, b) in enumerate(zip(got, want)):
        if a != b: print("MISMATCH", i, "\n rust:", repr(a[:400]), "\n py:  ", repr(b[:400])); sys.exit(1)
    print(f"find_redshift_spec: {len(want)} calls on real fibres of 4 SFrames ({nz} redshifts, {len(want) - nz} errors), "
          f"z and stdout bitwise identical")


DRIVER = r"""
use std::io::{Read, Write};
fn main(){ let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
 let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
 let mut o = String::new(); let mut i = 0;
 while i < v.len() {
  let n = v[i] as usize; let (wmin, wmax, zmin, zmax, dz) = (v[i+1], v[i+2], v[i+3], v[i+4], v[i+5]); let nr = v[i+6] as usize; i += 7;
  let wref = &v[i..i+nr]; i += nr; let w = &v[i..i+n]; i += n; let s = &v[i..i+n]; i += n;
  match lvmdap_rs::recipe_ports::find_redshift_spec(w, s, wmin, wmax, wref, false, zmin, zmax, dz) {
   Ok((z, lines)) => { o.push_str(&format!("{:016x}|", z.to_bits())); for l in lines { o.push_str(&l); o.push('\n'); } }
   Err(e) => o.push_str(&e),
  }
  o.push('\0');
 }
 std::io::stdout().write_all(o.as_bytes()).unwrap(); }
"""

if __name__ == "__main__":
    main()
