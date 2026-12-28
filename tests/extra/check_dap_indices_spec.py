"""Replay of dap_tools.dap_indices_spec (src/fit3d_indices.rs) against the pinned function, bit for bit: EW array,
median and std flux, verbose stdout, errors, and one extra legacy-RNG draw after each call (np.random.seed(s) vs
LegacyRandomState::new(s)). Real inputs: binned SFrame FLUX rows with errors 1/sqrt(IVAR) on the real grid.

Tables:
- the default 6-column dap_tools.__indices__, whose OLb assignment raises IndexError in the reference;
- the pyFIT3D 8-column table passed explicitly;
- the sky table __indices_sky_ (6 columns);
- an 8-column sky table;
- a permuted _INDICES_POS;
- an empty table.
Also covered: zero spectra (unit-flux replacement), NaN pixels, redshifts, verbose 0/1/True and short grids."""
import io, sys, contextlib, warnings
from pathlib import Path
import numpy as np
from astropy.io import fits
from scipy.ndimage import median_filter
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_batch8_audit import frames


def hx(x): return "%016x" % np.float64(x).view(np.uint64)


def main():
    ref, root = sys.argv[1], sys.argv[2]
    g = {"np": np, "median_filter": median_filter, "sys": sys}
    src = (Path(ref) / "lvmdap/dap_tools.py").read_text()
    exec(src[src.index("__indices__ = {"):src.index("\n\nclass scatter")], g)
    cs = (Path(ref) / "lvmdap/pyFIT3D/common/stats.py").read_text()
    exec(cs[cs.index("_STATS_POS = {"):cs.index("def pdl_stats")], g)
    reference(ref, "lvmdap/pyFIT3D/common/stats.py", {"pdl_stats"}, g)
    reference(ref, "lvmdap/pyFIT3D/common/io.py", {"print_verbose"}, g)
    g["__sigma_to_FWHM__"] = 2 * (2 * np.log(2)) ** 0.5
    reference(ref, "lvmdap/dap_tools.py", {"dap_indices_spec"}, g)
    fn = g["dap_indices_spec"]
    sys.path.insert(0, ref)
    from lvmdap.pyFIT3D.common import constants as C
    sky8 = {k: v + [(v[2] + v[3]) / 2, (v[4] + v[5]) / 2] for k, v in g["__indices_sky_"].items()}
    perm = dict(C._INDICES_POS); perm["OL1"], perm["OL2"] = 1, 0
    tables = [None, (C.__indices__, C._INDICES_POS), (g["__indices_sky_"], g["_INDICES_POS_"]), (sky8, g["_INDICES_POS_"]),
              (C.__indices__, perm), ({}, g["_INDICES_POS_"])]
    gen = np.random.default_rng(606)
    blob, want, nok, seed = [], [], 0, 100
    for f in frames(root):
        with fits.open(f) as hd:
            flux = np.asarray(hd["FLUX"].data, float); iv = np.asarray(hd["IVAR"].data, float); wave = np.asarray(hd["WAVE"].data, float)
        err = np.where(iv > 0, 1 / np.sqrt(np.where(iv > 0, iv, 1)), np.nan)
        good = np.flatnonzero(np.isfinite(flux).all(axis=1))[:4]
        for r in good:
            for t in range(len(tables)):
                seed += 1
                fl, rs, wv = flux[r].copy(), np.nan_to_num(err[r], nan=1.0), wave
                v = int(gen.integers(4))
                if v == 1: fl[:] = 0.0
                elif v == 2: fl[gen.integers(0, fl.size, 5)] = np.nan
                elif v == 3 and t == 1: wv, fl, rs = wave[:2500], fl[:2500], rs[:2500]
                z = float(gen.choice([0.0, 0.001, 0.003])); ns = int(gen.choice([1, 3])); vb = [0, 1, True][int(gen.integers(3))]
                tab = tables[t]
                kw = {} if tab is None else {"__indices__": tab[0], "_INDICES_POS": tab[1]}
                np.random.seed(seed)
                buf = io.StringIO()
                try:
                    with contextlib.redirect_stdout(buf), np.errstate(all="ignore"), warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        ew, med, std = fn(wv, fl, rs, z, ns, verbose=vb, **kw)
                    want.append(" ".join([",".join(hx(x) for x in np.ravel(ew)), hx(med), hx(std)]) + "|" + buf.getvalue() + "|" + hx(np.random.normal())); nok += 1
                except Exception as e:
                    want.append(f"{type(e).__name__}: {e}|{hx(np.random.normal())}")
                if tab is None:
                    names, rows, pos = [], [], [0] * 8
                else:
                    names, rows = list(tab[0].keys()), list(tab[0].values())
                    pos = [tab[1][k] for k in ("OL1", "OL2", "OLb1", "OLb2", "OLr1", "OLr2", "OLb", "OLr")]
                ncol = len(rows[0]) if rows else 0
                nm = "\x1f".join(names).encode()
                head = [seed, wv.size, z, ns, int(vb), tab is not None, len(rows), ncol, *pos, len(nm)]
                blob.append(np.r_[head, wv, fl, rs, np.ravel(rows) if rows else []].astype("<f8").tobytes() + nm)
    with native_driver(None, DRIVER) as run:
        got = run(b"".join(blob)).decode().split("\x00")[:-1]
    if len(got) != len(want): print("MISMATCH count", len(got), len(want)); sys.exit(1)
    for i, (a, b) in enumerate(zip(got, want)):
        if a != b: print("MISMATCH", i, "\n rust:", a[-400:], "\n py:  ", b[-400:]); sys.exit(1)
    print(f"dap_indices_spec: {len(want)} calls on real SFrame spectra ({nok} EW arrays, {len(want) - nok} reference errors incl. "
          f"the default 6-column table), outputs, stdout and RNG state bitwise identical")


DRIVER = r"""
use std::io::{Read, Write};
use lvmdap_rs::rng::LegacyRandomState;
fn hx(x: f64) -> String { format!("{:016x}", x.to_bits()) }
fn main(){ let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
 let f = |k: usize| f64::from_le_bytes(b[k..k+8].try_into().unwrap());
 let mut o = String::new(); let mut p = 0usize;
 while p < b.len() {
  let h: Vec<f64> = (0..17).map(|k| f(p + 8*k)).collect(); p += 8*17;
  let (seed, n, z, ns, vb, has, nr, nc) = (h[0] as u32, h[1] as usize, h[2], h[3] as usize, h[4] as i64, h[5] != 0.0, h[6] as usize, h[7] as usize);
  let pos: [i64; 8] = std::array::from_fn(|k| h[8 + k] as i64); let ln = h[16] as usize;
  let rd = |p: &mut usize, m: usize| -> Vec<f64> { let v = (0..m).map(|k| f(*p + 8*k)).collect(); *p += 8*m; v };
  let w = rd(&mut p, n); let fl = rd(&mut p, n); let rs = rd(&mut p, n);
  let flat = rd(&mut p, nr * nc);
  let names: Vec<String> = if ln == 0 { vec![] } else { std::str::from_utf8(&b[p..p+ln]).unwrap().split('\x1f').map(|s| s.to_string()).collect() }; p += ln;
  let rows: Vec<Vec<f64>> = (0..nr).map(|r| flat[r*nc..(r+1)*nc].to_vec()).collect();
  let mut rng = LegacyRandomState::new(seed);
  let posd = if has { pos } else { lvmdap_rs::fit3d_indices::POS };
  let r = lvmdap_rs::fit3d_indices::dap_indices_spec(&w, &fl, &rs, z, ns, &mut rng, if has { Some((&names, &rows)) } else { None }, &posd, vb);
  match r {
   Ok((ew, med, std, log)) => { let mut s = log.join("\n"); if !s.is_empty() { s.push('\n'); }
     o.push_str(&format!("{} {} {}|{}|{}", ew.iter().map(|&x| hx(x)).collect::<Vec<_>>().join(","), hx(med), hx(std), s, hx(rng.gauss()))); }
   Err(e) => o.push_str(&format!("{}|{}", e, hx(rng.gauss()))),
  }
  o.push('\0');
 }
 std::io::stdout().write_all(o.as_bytes()).unwrap(); }
"""

if __name__ == "__main__":
    main()
