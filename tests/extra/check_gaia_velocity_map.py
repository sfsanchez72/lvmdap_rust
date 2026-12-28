"""Replay of gaia_velocity_lookup.load_velocity_map / velocity_at (src/gaia_velocity_lookup.rs) against the pinned
Python on the shipped real Gaia velocity map (_legacy/gaia_rv_map.fits, NSIDE 128, 196608 cells) and written
variants (upper-case column names, no n_stars, no ra/dec -> _pix2radec_nest centres, no NSIDE keyword -> fallback,
NSIDE=100 -> error), with min_stars thresholds that open holes (nearest-cell fallback through NumPy's BLAS), the
weighted columns, missing columns (KeyError) and no valid cell (ValueError). Queries: the real SFrame pointings,
positions inside invalid cells, random sky positions; scalar calls (gemv path) and arrays sized to give a final
one-row block; max_sep_deg on/off; full=False and full=True. Compared bit for bit."""
import glob, sys, tempfile, shutil
from pathlib import Path
import importlib.util
import numpy as np
from astropy.io import fits
from astropy.table import Table
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text

ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"


def main():
    ref = Path(sys.argv[1])
    from check_wls import native_driver
    spec = importlib.util.spec_from_file_location("pinned_gvl", ref / "lvmdap/gaia_velocity_lookup.py")
    gvl = importlib.util.module_from_spec(spec); sys.modules["pinned_gvl"] = gvl; spec.loader.exec_module(gvl)
    real = str(ref / "_legacy/gaia_rv_map.fits")
    tmp = Path(tempfile.mkdtemp())
    base = Table.read(real)
    def variant(name, mod):
        t = base.copy(); t.meta = dict(base.meta)
        if mod == "upper": t.rename_columns(t.colnames, [c.upper() for c in t.colnames])
        if mod == "nostars": t.remove_column("n_stars")
        if mod == "noradec": t.remove_columns(["ra", "dec"])
        if mod == "nonside": t.meta.pop("NSIDE", None)
        if mod == "badnside": t.meta["NSIDE"] = 100
        if mod == "noweight": t.remove_columns(["avg_vel_w", "std_vel_intr"])
        p = tmp / f"{name}.fits"; t.write(p); return str(p)
    maps = [real] + [variant(m, m) for m in ("upper", "nostars", "noradec", "nonside", "badnside", "noweight")]
    pointings = []
    for p in sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits"))):
        with fits.open(p) as h:
            s = h["SLITMAP"].data; ok = np.isfinite(s["ra"]) & np.isfinite(s["dec"])
            pointings.append((float(np.mean(s["ra"][ok])), float(np.mean(s["dec"][ok]))))
    rng = np.random.default_rng(66)
    want, stream, ncalls = [], [], 0
    def enc_res(r):
        nonlocal want
        want += [1, len(r)] + [x for row in r for x in row]
    for mp in maps:
        for (ms, vc, sc) in ((1, "avg_vel", "std_vel"), (40, "avg_vel", "std_vel"), (150, "avg_vel_w", "std_vel_intr"), (10**9, "avg_vel", "std_vel")):
            try:
                f = gvl.load_velocity_map(mp, min_stars=ms, value_col=vc, sigma_col=sc)
            except Exception as e:
                want += [2] + text(f"{type(e).__name__}: {e}"); stream += text(mp) + [ms] + text(vc) + text(sc) + [0]; continue
            want += [1, f.nside, f.npix, f.n_valid]
            # query sets
            valid_cells = np.flatnonzero(np.isfinite(f.table[[c for c in f.table.colnames if c == vc][0]]))
            inval = np.asarray(f.table["hpx"])[np.asarray(f.table["n_stars"]) < ms] if "n_stars" in f.table.colnames else np.array([], int)
            ra_c = np.asarray(f.table["ra"]) if "ra" in f.table.colnames else None
            qsets = [np.array([p[0]]) for p in pointings]
            qsets = [(np.array([p[0]]), np.array([p[1]]), True) for p in pointings]
            if inval.size and ra_c is not None:
                sel = rng.choice(inval, min(6, inval.size), replace=False)
                for s_ in sel:
                    row = np.flatnonzero(np.asarray(f.table["hpx"]) == s_)[0]
                    qsets.append((np.array([f.table["ra"][row] + rng.normal(0, 0.01)]), np.array([f.table["dec"][row] + rng.normal(0, 0.01)]), True))
            step = max(1, int(4e7 // max(f.n_valid, 1)))
            m = step + 1 if step + 1 <= 1500 else 7
            ra_q = rng.uniform(0, 360, m); dec_q = np.degrees(np.arcsin(rng.uniform(-1, 1, m)))
            if inval.size and ra_c is not None:
                pick = rng.choice(inval, m)
                rows = np.searchsorted(np.asarray(f.table["hpx"]), pick)
                ra_q = np.asarray(f.table["ra"])[rows] + rng.normal(0, 0.02, m); dec_q = np.clip(np.asarray(f.table["dec"])[rows] + rng.normal(0, 0.02, m), -90, 90)
            qsets.append((ra_q, dec_q, False)); qsets.append((ra_q[:2], dec_q[:2], False))
            nq = len(qsets)
            stream += text(mp) + [ms] + text(vc) + text(sc) + [1, nq]
            names = [c for c in f.columns]
            for ra, dec, scalar in qsets:
                for msep in (None, 0.3):
                    a = f(ra[0], dec[0], max_sep_deg=msep) if scalar else f(ra, dec, max_sep_deg=msep)
                    avg, std = (np.atleast_1d(a[0]), np.atleast_1d(a[1]))
                    want += [len(avg), *avg, *std]
                    r = f(ra[0], dec[0], max_sep_deg=msep, full=True) if scalar else f(ra, dec, max_sep_deg=msep, full=True)
                    hp = np.atleast_1d(r["hpx"]); sp = np.atleast_1d(r["sep_deg"]); ns = np.atleast_1d(r["n_stars"])
                    want += [len(hp), *hp, *sp, *ns, len(names)]
                    for n in names: want += [*np.atleast_1d(r[n]).astype(float)]
                    ncalls += 2
                stream += [len(ra), *ra, *dec]
    stream += text("END")
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), np.uint64)
    want = np.asarray(want, float).view(np.uint64)
    shutil.rmtree(tmp)
    if got.size != want.size or not np.array_equal(got, want):
        m = min(got.size, want.size); bad = np.flatnonzero(got[:m] != want[:m]); print("MISMATCH", got.size, want.size, bad[:5], got.view(np.float64)[bad[:3]], want.view(np.float64)[bad[:3]]); sys.exit(1)
    print(f"gaia_velocity_lookup: {len(maps)} maps x 4 settings, {ncalls} velocity_at calls (real map, holes, gemv/dgemm blocks) identical ({want.size} values)")


DRIVER = r"""
use std::io::{Read, Write};
use lvmdap_rs::gaia_velocity_lookup::load_velocity_map;
fn txt(o: &mut Vec<f64>, s: &str) { o.push(s.len() as f64); o.extend(s.bytes().map(|c| c as f64)); }
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let rd = |i: &mut usize| -> String { let n = v[*i] as usize; let s = String::from_utf8(v[*i + 1..*i + 1 + n].iter().map(|&c| c as u8).collect()).unwrap(); *i += 1 + n; s };
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    loop {
        let mp = rd(&mut i); if mp == "END" { break; }
        let ms = v[i] as i64; i += 1; let vc = rd(&mut i); let sc = rd(&mut i);
        let ok = v[i] != 0.0; i += 1;
        let r = load_velocity_map(&mp, ms, &vc, &sc);
        if !ok { match r { Err(e) => { assert!(!e.starts_with("Unsupported"), "{e}"); o.push(2.0); txt(&mut o, &e); continue } Ok(_) => { o.push(9.0); continue } } }
        let f = match r { Ok(f) => f, Err(e) => panic!("{e}") };
        o.extend([1.0, f.nside as f64, f.npix as f64, f.n_valid as f64]);
        let nq = v[i] as usize; i += 1;
        for _ in 0..nq {
            let n = v[i] as usize; let ra = v[i + 1..i + 1 + n].to_vec(); let dec = v[i + 1 + n..i + 1 + 2 * n].to_vec(); i += 1 + 2 * n;
            for msep in [None, Some(0.3)] {
                let (a, s) = f.velocity_at(&ra, &dec, msep).unwrap();
                o.push(a.len() as f64); o.extend(&a); o.extend(&s);
                let cells = f.velocity_at_full(&ra, &dec, msep).unwrap();
                o.push(cells.len() as f64);
                o.extend(cells.iter().map(|c| c.hpx as f64)); o.extend(cells.iter().map(|c| c.sep_deg)); o.extend(cells.iter().map(|c| c.n_stars as f64));
                let nn = f.data.len(); o.push(nn as f64);
                let mut names: Vec<&str> = f.data.iter().map(|d| d.0.as_str()).collect(); names.sort();
                for name in names { for c in &cells { o.push(c.columns.iter().find(|x| x.0 == name).unwrap().1); } }
            }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
