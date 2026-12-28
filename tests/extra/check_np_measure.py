"""Replay of Claude's port of two_component._np_measure on real LVM fibres.

The pinned function imports flux_elines_RSS_EW_cl locally. It is given through the hash-checked stub modules of
check_measure_np (the measurement itself is verified separately). Inputs: binned SFrame fibres in DAP units
(gas = flux - 101-pixel running median, also used as the stellar model), the strong-line catalogue with and
without 'blended', velocities, halfwidths 20/80/NaN, N_MC 12/45/30, _mc_lines True/False/per-line, direct and
header-derived names, and strip_header_whitespace on/off. Column names, values and the run-seed counter are
compared bit for bit."""
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.ndimage import median_filter
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames
from check_flux_elines import STRONG, CRVAL, CDELT
from check_measure_np import namespace, BLENDED


def main():
    ref, root = sys.argv[1], sys.argv[2]
    g = namespace(ref)
    g["Table"] = Table
    reference(ref, "lvmdap/two_component.py", {"_np_measure"}, g)
    gen = np.random.default_rng(2240)
    stream, want, texts, n = [], [], [], 0
    for name, wave, flux, err, lsf in frames(root):
        clean = np.where(np.isfinite(flux), flux, 0.0)
        ssp = median_filter(clean, size=(1, 101), mode="nearest")
        gas_all = flux - ssp
        core = (wave > 6555) & (wave < 6572)
        score = np.nansum(np.where(np.isfinite(gas_all[:, core]), gas_all[:, core], 0), axis=1)
        for q, fib in enumerate(list(np.argsort(-score)[:3]) + list(gen.choice(flux.shape[0], 2, replace=False))):
            for variant in range(3):
                cat = Table(names=("id", "wl"), dtype=("U64", "f4"))
                for w, nm in STRONG:
                    cat.add_row((nm, w))
                bl = (q + variant) % 2 == 0
                if bl:
                    cat["blended"] = np.array([nm in BLENDED for _, nm in STRONG])
                gas, er, st = gas_all[fib], err[fib], ssp[fib]
                bad = ~np.isfinite(flux[fib]); bad[::47] = True
                vel = float(gen.uniform(-30, 30))
                hw = [20.0, 80.0, np.nan][(q + variant) % 3]
                nmc = [12, 45, 30][variant]
                mc = [True, False, gen.random(len(cat)) < 0.5][(q + 2 * variant) % 3]
                direct = variant != 1
                strip = not (q == 4 and variant == 1)
                hdr = fits.Header(); hdr["CRVAL1"] = CRVAL; hdr["CDELT1"] = CDELT; hdr["NAXIS2"] = 109
                base = int(gen.integers(0, 2**32))
                mcv = np.broadcast_to(np.asarray(mc, bool), (len(cat),)).astype(float)
                stream += [len(gas), *gas, *er, *st, *bad.astype(float), len(cat), *np.asarray(cat["wl"], float), float(bl),
                           *(np.array([nm in BLENDED for _, nm in STRONG], float)), vel, hw, nmc, float(np.ndim(mc) == 0), *mcv,
                           float(direct), float(strip), base]
                token = g["run_random_seed"].set((base, 0))
                try:
                    with warnings.catch_warnings(), np.errstate(all="ignore"), fits.conf.set_temp("strip_header_whitespace", strip):
                        warnings.simplefilter("ignore")
                        t = g["_np_measure"](wave, gas, er, bad, lsf[fib], cat, vel, st, hdr, SimpleNamespace(N_MC=nmc, w_range_FE=60), hw,
                                             mc_lines=mc, direct_names=direct)
                    count = g["run_random_seed"].get()[1]
                finally:
                    g["run_random_seed"].reset(token)
                want.append(float(len(t.colnames)))
                for c in t.colnames:
                    texts.append(c); want.append(float(t[c][0]))
                want.append(float(count)); n += 1
    ids = [nm for _, nm in STRONG]
    with native_driver(None, DRIVER.replace("@IDS@", ",".join(f'"{x}"' for x in ids))) as run:
        raw = run(np.array(stream, float).tobytes())
    nt = int.from_bytes(raw[:8], "little")
    got_texts = raw[8:8 + nt].decode().split("\x00")[:-1] if nt else []
    got = np.frombuffer(raw[8 + nt:], dtype=float)
    want = np.array(want)
    if got_texts != texts:
        print("texts", len(got_texts), len(texts), [(a, b) for a, b in zip(got_texts, texts) if a != b][:3]); sys.exit(1)
    bad_ = (got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want)) if got.size == want.size else None
    if bad_ is None or bad_.any():
        idx = np.flatnonzero(bad_)[:8]
        # map value index -> column name
        names = []; k = 0; ti = 0; pos = {}
        while k < want.size:
            nc = int(want[k]); k += 1
            for _ in range(nc):
                pos[k] = texts[ti]; ti += 1; k += 1
            k += 1
        print("mismatch", [(int(j), pos.get(int(j)), want[j], got[j]) for j in idx], bad_.sum()); sys.exit(1)
    print(f"_np_measure: {n} calls on real LVM fibres matched bit-exactly ({want.size} values incl. run-seed counters, "
          f"{np.isfinite(want).sum()} finite, {len(texts)} column names)")


DRIVER = r"""
use lvmdap_rs::two_component::np_measure; use lvmdap_rs::strong_priority::MData; use lvmdap_rs::rng::RunSeed; use std::io::{Read, Write};
fn main() {
    let ids: Vec<String> = vec![@IDS@].into_iter().map(String::from).collect();
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let (mut i, mut o, mut t) = (0usize, Vec::<f64>::new(), String::new());
    let take = |k: usize, i: &mut usize| { let s = v[*i..*i + k].to_vec(); *i += k; s };
    while i < v.len() {
        let nw = v[i] as usize; i += 1;
        let gas = take(nw, &mut i); let er = take(nw, &mut i); let st = take(nw, &mut i);
        let bad: Vec<bool> = take(nw, &mut i).iter().map(|x| *x != 0.0).collect();
        let nc = v[i] as usize; i += 1; let wl = take(nc, &mut i);
        let wl: Vec<f64> = wl.iter().map(|x| *x as f32 as f64).collect();
        let with_bl = v[i] != 0.0; i += 1; let bl: Vec<bool> = take(nc, &mut i).iter().map(|x| *x != 0.0).collect();
        let (vel, hw, nmc, scalar) = (v[i], v[i + 1], v[i + 2] as i64, v[i + 3] != 0.0); i += 4;
        let mcv: Vec<bool> = take(nc, &mut i).iter().map(|x| *x != 0.0).collect();
        let mc = if scalar { vec![mcv[0]] } else { mcv };
        let (direct, strip, base) = (v[i] != 0.0, v[i + 1] != 0.0, v[i + 2] as u64); i += 3;
        let mut run = RunSeed(Some((base, 0)));
        let tab = np_measure(@CRVAL@, @CDELT@, &gas, &er, &bad, &st, &ids, &wl, if with_bl { Some(&bl) } else { None }, vel, nmc, hw, &mc, direct, strip, &mut run).unwrap();
        o.push(tab.cols.len() as f64);
        for c in &tab.cols { t.push_str(&c.name); t.push('\0'); match &c.data { MData::F64(x) => o.push(x[0]), _ => unreachable!() } }
        o.push(run.0.unwrap().1 as f64);
    }
    let mut out = std::io::stdout().lock();
    out.write_all(&(t.len() as u64).to_le_bytes()).unwrap(); out.write_all(t.as_bytes()).unwrap();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    DRIVER = DRIVER.replace("@CRVAL@", repr(float(CRVAL))).replace("@CDELT@", repr(float(CDELT)))
    main()
