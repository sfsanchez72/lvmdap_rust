"""Replay of step3_refine.chord and the two _cmdline eline functions (sim_spec_rsp, gen_output_model).

chord: the call-site radii (40 arcsec and multicomp_forced_radius values), fibre separations of the real SLITMAP
in arcsec, and edge values. eline: real binned wavelength grids (CRVAL1 + CDELT1*arange like the callers) with
line centres of the DAP emission-line list, fluxes/dispersions/velocities drawn from the real fibres' Halpha
peaks, plus zero/negative/NaN/inf parameters and a zero dispersion."""
import sys
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames


def main():
    ref, root = sys.argv[1], sys.argv[2]
    gc, g1, g2 = {"np": np}, {"np": np}, {"np": np}
    reference(ref, "lvmdap/step3_refine.py", {"chord"}, gc)
    reference(ref, "lvmdap/_cmdline/sim_spec_rsp.py", {"eline"}, g1)
    reference(ref, "lvmdap/_cmdline/gen_output_model.py", {"eline"}, g2)
    gen = np.random.default_rng(2234)
    radii = [40, 40.0, 0.0, -0.0, 1e-300, 3600.0 * 360, np.nan, np.inf, -np.inf, 35.0, 18.5, 1e12]
    for path in sorted(Path(root).glob("*/*/*/lvmSFrame-bin-*.fits")):
        with fits.open(path) as h:
            ra, dec = (np.asarray(h["SLITMAP"].data[k], float) for k in ("ra", "dec"))
        ok = np.isfinite(ra) & np.isfinite(dec)
        i, j = gen.integers(ok.sum(), size=(2, 300))
        radii += list(np.hypot((ra[ok][i] - ra[ok][j]) * np.cos(np.radians(dec[ok][i])), dec[ok][i] - dec[ok][j]) * 3600)
    want, stream = [], []
    for r in radii:
        want.append(float(gc["chord"](r))); stream += [1.0, float(r)]
    lines = [6562.85, 4861.36, 6583.45, 6548.05, 5006.84, 4958.91, 6716.44, 6730.82, 3726.03, 9068.6]
    calls = 0
    for name, wave, flux, err, lsf in frames(root):
        hdr_wave = wave[0] + (wave[1] - wave[0]) * np.arange(wave.size)
        for _ in range(60):
            W = float(gen.choice(lines)); F = np.float64(abs(gen.normal(0, 1)) * np.nanmax(flux[gen.integers(flux.shape[0])]))
            D = np.float64(gen.uniform(0.5, 6)); V = np.float64(gen.normal(0, 150)); fw = float(gen.choice([2.354, 2.355, 1.0]))
            if calls % 9 == 4:
                (F, D, V) = [(np.float64(0), np.float64(0), np.float64(0)), (F, np.float64(-1.2), V), (F, D, np.float64(np.nan)), (np.float64(np.inf), D, V)][calls // 9 % 4]
            w = hdr_wave if calls % 2 else wave
            for k, g in enumerate((g1, g2)):
                with np.errstate(all="ignore"):
                    r = g["eline"](w, W, F, D, V, dap_fwhm=fw)
                want += list(r); stream += [2.0, w.size, *w, W, float(F), float(D), float(V), fw]
            calls += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.array(stream, float).tobytes()), dtype=float)
    want = np.array(want)
    bad = (got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want)) if got.size == want.size else None
    if bad is None or bad.any():
        print("mismatch", got.size, want.size, None if bad is None else np.flatnonzero(bad)[:5]); sys.exit(1)
    print(f"step3_refine.chord ({len(radii)} radii) and eline of sim_spec_rsp/gen_output_model ({2 * calls} calls on real "
          f"wavelength grids) matched bit-exactly ({want.size} values)")


DRIVER = r"""
use lvmdap_rs::recipe_ports::{eline, step3_chord}; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let (mut i, mut o) = (0usize, Vec::<f64>::new());
    while i < v.len() {
        if v[i] == 1.0 { o.push(step3_chord(v[i + 1])); i += 2; continue; }
        let n = v[i + 1] as usize; i += 2; let w = &v[i..i + n]; i += n;
        o.extend(eline(w, v[i], v[i + 1], v[i + 2], v[i + 3], v[i + 4])); i += 5;
    }
    let mut out = std::io::stdout().lock();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
