"""Replay of gas.py `_voigt_model` / `EmissionLines._voigt_model` (astropy Voigt1D, scipy wofz; src/fit3d_gas.rs) on the
WAVE grids of the four real binned SFrames: centres from the shipped emission-line list (each grid sampled around the
line and in full), realistic and extreme Lorentzian / Gaussian widths, pure-Gaussian (sigma_L = 0) and pure-Lorentzian
(sigma_G = 0, division by zero) limits, both zero (ones), negative widths, velocities, NaN parameters, one-element
wavelength arrays near the peak (the class `_last_z` cache) and an empty array. Bitwise comparison (NaN payload
ignored); the EmissionLines method is the module function on `self.wavelength`."""
import glob, sys
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"


def main():
    ref = Path(sys.argv[1])
    sys.path.insert(0, str(ref))
    import types, ast
    src = (ref / "lvmdap/pyFIT3D/modelling/gas.py").read_text()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_voigt_model")
    from astropy.modeling.functional_models import Voigt1D
    g = {"np": np, "Voigt1D": Voigt1D, "__c__": 299792.458}
    exec(compile(ast.get_source_segment(src, node), "gas", "exec"), g)
    voigt = g["_voigt_model"]
    lines = [float(l.split()[0]) for l in (ref / "_legacy/emission_lines_long_list_LVM.txt").read_text().splitlines()
             if l.strip() and not l.startswith("#")]
    rng = np.random.default_rng(1223)
    waves = [np.asarray(fits.getdata(f, "WAVE"), dtype=float) for f in sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits")))]
    cases = []
    for k, w in enumerate(waves):
        for li, mu in enumerate(lines[k::7][:12]):
            sel = w[(w > mu - 60) & (w < mu + 60)]
            for sl, sg in ((0.5, 1.2), (2.0, 0.3), (0.0, 1.1), (0.9, 0.0), (0.0, 0.0), (-0.4, 1.0), (1e-6, 2.0), (30.0, 0.01), (0.2, -1.5)):
                cases.append((sel, [mu, rng.uniform(0.1, 50), sl, sg, rng.uniform(-300, 300), 0, 0, 0, 0]))
        cases.append((w, [6562.85, 12.0, 0.7, 1.3, 20.0, 0, 0, 0, 0]))
        cases.append((w, [6562.85, 12.0, 0.7, np.nan, 20.0]))
        cases.append((w, [np.nan, 1.0, 0.7, 1.0, 0.0]))
    for x0 in (6562.85, 6562.85 + 1e-13, 6562.9):
        for sl in (0.0, 1e-17, 1e-12, 0.5):
            cases.append((np.array([6562.85]), [x0, 3.0, sl, 1.0, 0.0]))
            cases.append((np.array([6562.85, 6562.85]), [x0, 3.0, sl, 1.0, 0.0]))
    cases.append((np.array([], dtype=float), [6562.85, 3.0, 0.5, 1.0, 0.0]))
    want = [voigt(p, w) for w, p in cases]
    code = ["use std::io::Write;", "fn main(){ let mut out = std::io::stdout().lock();"]
    blob = bytearray()
    for w, p in cases:
        blob += np.asarray([len(w), len(p)], dtype="<f8").tobytes() + w.astype("<f8").tobytes() + np.asarray(p, dtype="<f8").tobytes()
    code.append("""let mut b = Vec::new(); std::io::Read::read_to_end(&mut std::io::stdin(), &mut b).unwrap();
 let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
 let mut i = 0; while i < v.len() { let n = v[i] as usize; let m = v[i+1] as usize; i += 2;
  let w = &v[i..i+n]; i += n; let p = &v[i..i+m]; i += m;
  let r = lvmdap_rs::fit3d_gas::voigt_model(p, w).unwrap();
  for x in r { out.write_all(&x.to_le_bytes()).unwrap(); } } }""")
    from check_wls import native_driver
    with native_driver(None, "\n".join(code)) as run:
        got = np.frombuffer(run(bytes(blob)), dtype="<f8")
    wcat = np.concatenate([np.asarray(x, dtype=float) for x in want])
    same = (wcat.view(np.uint64) == got.view(np.uint64)) | (np.isnan(wcat) & np.isnan(got)) if got.size == wcat.size else None
    if same is None or not same.all():
        if same is None: print("LENGTH", got.size, wcat.size); sys.exit(1)
        bad = np.flatnonzero(~same); print("MISMATCH", bad.size, [(wcat[i], got[i]) for i in bad[:5]]); sys.exit(1)
    print(f"gas._voigt_model: {len(cases)} calls on real SFrame WAVE grids ({wcat.size} samples), bitwise identical")


if __name__ == "__main__":
    main()
