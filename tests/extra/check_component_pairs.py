"""Replay of Claude's ports of two_component.pick_pair, pick_cloud_pair and primary_component_choice on real LVM
fibres. Candidate velocities are local maxima of the real Halpha gas spectrum (flux - 101-pixel running median),
scores their real amplitudes, kinds random; real wavelength/LSF grids. NaN velocities/scores/seeds, infinite and
finite bounds, MW (-60, 60) and cloud windows (Magellanic-like and overlapping) exercise every branch."""
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames


def main():
    ref, root = sys.argv[1], sys.argv[2]
    src = (Path(ref) / "lvmdap/component_scan.py").read_text()
    assert "C_KMS = 299792.458\n" in src and "HALPHA = 6562.85\n" in src
    g = {"np": np, "C_KMS": 299792.458, "HALPHA": 6562.85}
    reference(ref, "lvmdap/two_component.py", {"pick_pair", "pick_cloud_pair", "primary_component_choice"}, g)
    gen = np.random.default_rng(2230)
    stream, want = [], []
    codes = {}
    n = 0
    for name, wave, flux, err, lsf in frames(root):
        cont = median_filter(np.where(np.isfinite(flux), flux, 0.0), size=(1, 101), mode="nearest")
        sel = (wave > 6530) & (wave < 6600)
        for _ in range(250):
            fib = int(gen.integers(flux.shape[0]))
            gsp = np.where(np.isfinite(flux[fib, sel]), flux[fib, sel] - cont[fib, sel], 0.0)
            pk = np.flatnonzero((gsp[1:-1] > gsp[:-2]) & (gsp[1:-1] >= gsp[2:])) + 1
            pk = pk[np.argsort(-gsp[pk], kind="stable")][:int(gen.integers(0, 7))]
            vel = (wave[sel][pk] / 6562.85 - 1) * 299792.458 + gen.normal(0, 3, pk.size)
            if gen.random() < 0.3:
                vel = np.r_[vel, gen.uniform(120, 300, int(gen.integers(1, 3)))]
            sc = np.r_[gsp[pk], gen.uniform(0, 5, vel.size - pk.size)]
            if vel.size and gen.random() < 0.15:
                vel[int(gen.integers(vel.size))] = np.nan
            if vel.size and gen.random() < 0.1:
                sc[int(gen.integers(vel.size))] = np.nan
            kinds = gen.random(vel.size) < 0.5
            seed = float(gen.choice([np.nan, 0.0, 15.0, -30.0, 200.0])) if gen.random() < 0.8 else float(vel[0]) if vel.size else np.nan
            bounds = [(-np.inf, np.inf), (-100.0, 100.0), (-40.0, 60.0), (100.0, 350.0), (-np.inf, 50.0)][int(gen.integers(5))]
            mw = None if gen.random() < 0.4 else [(-60.0, 60.0), (-60.0, 160.0)][int(gen.integers(2))]
            r = g["primary_component_choice"](vel, kinds, sc, seed, wave, lsf[fib], bounds, mw)
            stream += [vel.size, *vel, *kinds.astype(float), *sc, seed, *bounds, 0.0 if mw is None else 1.0, *(mw or (0.0, 0.0)), wave.size, *wave, *lsf[fib]]
            want += [float(r[0]), float(r[1]), float(bool(r[2])), float(bool(r[3])), float(r[4]), float(r[5][0]), float(r[5][1])]
            codes[int(r[4])] = codes.get(int(r[4]), 0) + 1
            n += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.array(stream, float).tobytes()), dtype=float)
    want = np.array(want, float)
    bad = (got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want)) if got.size == want.size else None
    if bad is None or bad.any():
        j = np.flatnonzero(bad)[0] if bad is not None else None
        print("mismatch", got.size, want.size, j, None if j is None else (want[j - j % 7:j - j % 7 + 7], got[j - j % 7:j - j % 7 + 7])); sys.exit(1)
    print(f"{n} primary_component_choice calls (pick_pair / pick_cloud_pair branches, codes {codes}) on real LVM fibres "
          f"matched bit-exactly ({want.size} values)")


DRIVER = r"""
use lvmdap_rs::component_pairs::primary_component_choice;
use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let (mut i, mut o) = (0usize, Vec::<f64>::new());
    let take = |k: usize, i: &mut usize| { let s = v[*i..*i + k].to_vec(); *i += k; s };
    let wave_lsf: Vec<(Vec<f64>, Vec<f64>)> = vec![];
    let _ = wave_lsf;
    while i < v.len() {
        let n = v[i] as usize; i += 1;
        let vel = take(n, &mut i); let kinds: Vec<bool> = take(n, &mut i).iter().map(|x| *x != 0.0).collect(); let sc = take(n, &mut i);
        let seed = v[i]; let bounds = (v[i + 1], v[i + 2]); let has_mw = v[i + 3] != 0.0; let mw = (v[i + 4], v[i + 5]); i += 6;
        let nw = v[i] as usize; i += 1; let w = take(nw, &mut i); let l = take(nw, &mut i);
        let r = primary_component_choice(&vel, &kinds, &sc, seed, &w, &l, bounds, if has_mw { Some(mw) } else { None }).unwrap();
        o.extend([r.0, r.1, r.2 as i32 as f64, r.3 as i32 as f64, r.4 as f64, r.5 .0, r.5 .1]);
    }
    let mut out = std::io::stdout().lock();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
