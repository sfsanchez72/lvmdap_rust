"""Replay of Claude's port of lvmdap.pek_tools.fit_pek_rss on real LVM fibres.

Per frame a batch of eight fibres (bright to faint Halpha): real FLUX, IVAR errors, MASK, LSF (sigma). PM and NP
tables built from the spectra (integrated fluxes, centroid velocities, LSF-based widths, EW from a real continuum
level) with NaN entries, missing errors and a missing PM line. Option sets: spectrum and catalogue LSF modes,
np_weighted and pm velocity starts, blended catalogue flags, strong members, excluded lines, fixed velocities,
map velocity bounds with spatial restarts, flux_lower_nsigma, sigma caps, the two-worker fork path, verbose and
progress output, and the validation errors. The PEK table (every column), the model and the printed text are
compared bit for bit."""
import contextlib, io, os, sys, collections
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver
from check_step3_refine import enc_table, enc_s
import check_batch8_audit as B

C = 299792.458
IDS = ["Hbeta", "OIII", "OIII", "NII", "Halpha", "NII", "HeI", "SII", "SII"]
WL = [4861.36, 4958.91, 5006.84, 6548.05, 6562.85, 6583.45, 6678.15, 6716.44, 6730.82]
STRONG = [1, 0, 1, 0, 1, 1, 0, 1, 1]
OPTS = [
    dict(lsf="spec", velocity_start="np_weighted"),
    dict(lsf="spec", velocity_start="pm", strong=True, flux_lower_nsigma=1.0, sigma_max_kms=90.0, sigma_gas=1.2),
    dict(lsf="cat", velocity_start="np_weighted", map=True, restart=True, fixed=True, excluded=True, blended=True),
    dict(lsf="spec", velocity_start="np_weighted", workers=2, verbose=True, sigma_max_kms=60.0),
    dict(lsf="spec", velocity_start="pm", verbose=True, map=True, restart=True, strong=True),
    dict(lsf="spec", velocity_start="pm", progress=False, flux_lower_nsigma=2.0, excluded=True),
    dict(lsf="spec", velocity_start="np", err="start"),
    dict(lsf="spec", velocity_start="pm", err="tol"),
]


def build(o, n, wl, fl, ef, mask, lsf, fibs):
    kw = dict(velocity_tolerance=None if o.get("err") == "tol" else 40.0, dispersion_tolerance=0.6, fit_padding=20.0,
              velocity_start=o["velocity_start"], show_progress=o.get("progress", True), verbose=o.get("verbose", False),
              fiber_workers=o.get("workers", 1), flux_lower_nsigma=o.get("flux_lower_nsigma"),
              sigma_max_kms=o.get("sigma_max_kms"), sigma_gas=o.get("sigma_gas"))
    if o["lsf"] == "spec":
        kw["lsf_spectrum"] = lsf[fibs]
    if o.get("strong"):
        kw["strong_members"] = np.array(STRONG, bool)
    if o.get("excluded"):
        ex = np.zeros((n, len(WL)), bool); ex[1, 3] = True; ex[2, 7] = True; ex[4, [3, 4, 5]] = True
        kw["excluded_lines"] = ex
    if o.get("fixed"):
        f = np.full(n, np.nan); f[3] = 5.0; f[6] = -12.0
        kw["fixed_velocity"] = f
    if o.get("map"):
        m = np.tile([-60.0, 70.0], (n, 1)); m[2] = [np.nan, 40.0]; m[5] = [20.0, 30.0]
        kw["map_velocity_bounds"] = m
    if o.get("restart"):
        r = np.full(n, np.nan); r[0] = 55.0; r[1] = -45.0; r[4] = 25.0; r[7] = 0.0
        kw["restart_velocity"] = r
    return kw


def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    import lvmdap.pek_tools as P
    stream, want, stats = [], [], collections.Counter()
    for fi, fr in enumerate(B.frames(root)):
        with fits.open(fr) as h:
            wl = np.asarray(h["WAVE"].data, float); fl = h["FLUX"].data.astype(float) * 1e16; iv = h["IVAR"].data.astype(float)
            mask = h["MASK"].data > 0; lsf = h["LSF"].data.astype(float) / 2.355
        with np.errstate(divide="ignore"):
            ef = np.where(iv > 0, 1 / np.sqrt(np.where(iv > 0, iv, 1)), np.nan) * 1e16
        core = np.abs(wl - 6565) < 25
        order = np.argsort(-np.nan_to_num(np.nansum(np.where(mask[:, core], 0, fl[:, core]), axis=1)))
        fibs = [int(order[k]) for k in (0, 1, 2, 4, 8, 16, 40, 90)]
        n = len(fibs)
        keys = [P._line_key(dict(id=i, wl=w)) for i, w in zip(IDS, WL)]
        def table(suffix, shift, scale, drop):
            t = Table()
            t["id"] = np.array([f"{fi}.{f}" for f in fibs])
            for k, key in enumerate(keys):
                if (k, suffix) in drop:
                    continue
                cols = {f: [] for f in ("flux", "e_flux", "vel", "e_vel", "disp", "e_disp", "EW", "e_EW")}
                for q, fib in enumerate(fibs):
                    sel = np.abs(wl - WL[k]) < 4
                    w8 = np.where(mask[fib][sel], 0, fl[fib][sel])
                    flux = float(np.nansum(w8)) * scale
                    with np.errstate(invalid="ignore", divide="ignore"):
                        v = (np.nansum(w8 * wl[sel]) / np.nansum(w8) - WL[k]) / WL[k] * C
                    v = float(np.clip(v, -150, 150)) + shift if np.isfinite(v) else np.nan
                    d = float(np.interp(WL[k], wl, lsf[fib])) * (1.2 + 0.05 * shift / 10)
                    cont = float(np.nanmedian(np.where(mask[fib], np.nan, fl[fib])[np.abs(wl - WL[k]) < 60]))
                    vals = dict(flux=flux, e_flux=float(np.sqrt(np.nansum(ef[fib][sel] ** 2))), vel=v, e_vel=8.0 + q, disp=d,
                                e_disp=0.08 * d, EW=-flux / cont if cont else np.nan, e_EW=0.1)
                    if (q + k) % 7 == 3: vals["e_vel"] = np.nan
                    if (q + 2 * k) % 9 == 5: vals["vel"] = np.nan
                    if (q + k) % 11 == 6: vals["disp"] = -1.0
                    if (q * 3 + k) % 13 == 4: vals["e_disp"] = 0.0
                    for f in cols: cols[f].append(vals[f])
                for f, v in cols.items():
                    t[f"{f}_{key}{suffix}"] = v
            return t
        tab_pm = table("_pm", 3.0, 0.97, {(6, "_pm")})
        tab_fe = table("", -2.0, 1.02, set())
        vel_interp = np.where(np.arange(n) % 3 == 0, np.nan, 10.0 * np.arange(n) - 20)
        disp_interp = np.full(n, 1.3); disp_interp[5] = np.nan
        for oi, o in enumerate(OPTS):
            cat = Table({"id": np.array(IDS), "wl": np.array(WL)})
            if o["lsf"] == "cat":
                cat["lsf"] = np.array([float(np.interp(w, wl, lsf[fibs[0]])) for w in WL])
            if o.get("blended"):
                cat["blended"] = np.array([0, 0, 0, 1, 0, 1, 0, 0, 0], bool)
            kw = build(o, n, wl, fl, ef, mask, lsf, fibs)
            stream += [fi, oi] + fibs + list(vel_interp) + list(disp_interp) + enc_table(cat) + enc_table(tab_pm) + enc_table(tab_fe)
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf), np.errstate(all="ignore"):
                    res, model = P.fit_pek_rss(fl[fibs], ef[fibs], vel_interp, disp_interp, cat, tab_pm, tab_fe, wl=wl,
                                               bad_pixel_mask=mask[fibs], **kw)
            except ValueError as exc:
                want += [1.0] + enc_s(str(exc)); stats["ValueError"] += 1; continue
            want += [0.0] + enc_table(res) + list(np.ravel(model)) + enc_s(buf.getvalue())
            stats[f"opt{oi}"] += 1
            filled = sum(int(np.isfinite(res[f"flux_{k}_pek"]).sum()) for k in keys)
            stats["filled line values"] += filled
            stats["invalid-fit prints"] += buf.getvalue().count("invalid fit")
            stats["conflicts"] += sum(int(np.asarray(res[c]).sum()) for c in res.colnames if c.startswith("vel_w_conflict"))
    os.environ["FRAMES"] = "|".join(map(str, B.frames(root)))
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    k = min(got.size, want.size)
    badw = np.flatnonzero((got[:k].view("u8") != want[:k].view("u8")) & ~(np.isnan(got[:k]) & np.isnan(want[:k])))
    if got.size != want.size or badw.size:
        print("mismatch: sizes", got.size, want.size, "words", badw.size, [(int(i), got[i], want[i]) for i in badw[:6]]); sys.exit(1)
    print(f"pek_tools: fit_pek_rss {dict(stats)}: {want.size} values bit-exact")


DRIVER = r"""
use lvmdap_rs::pek_tools::*; use lvmdap_rs::strong_priority::*; use lvmdap_rs::pyfits::*; use std::io::{Read, Write}; use std::path::Path;
struct R { v: Vec<f64>, i: usize }
impl R {
    fn f(&mut self) -> f64 { let x = self.v[self.i]; self.i += 1; x }
    fn n(&mut self) -> usize { self.f() as usize }
    fn vec(&mut self, k: usize) -> Vec<f64> { let s = self.v[self.i..self.i + k].to_vec(); self.i += k; s }
    fn s(&mut self) -> String { let k = self.n(); String::from_utf8(self.vec(k).iter().map(|x| *x as u8).collect()).unwrap() }
    fn table(&mut self) -> MTable {
        let len = self.n(); let nc = self.n(); let mut cols = vec![];
        for _ in 0..nc {
            let name = self.s(); let kind = self.n(); let masked = self.f() != 0.0;
            let mask = if masked { Some(self.vec(len).iter().map(|x| *x != 0.0).collect()) } else { None };
            let data = match kind {
                0 => MData::F64(self.vec(len)), 1 => MData::F32(self.vec(len).iter().map(|x| *x as f32).collect()),
                2 => MData::I64(self.vec(len).iter().map(|x| *x as i64).collect()),
                3 => MData::Bool(self.vec(len).iter().map(|x| *x != 0.0).collect()),
                _ => MData::Str((0..len).map(|_| self.s()).collect()),
            };
            cols.push(MCol { name, data, mask });
        }
        MTable { len, cols }
    }
}
fn put_s(o: &mut Vec<f64>, s: &str) { let b = s.as_bytes(); o.push(b.len() as f64); o.extend(b.iter().map(|&b| b as f64)); }
fn put_table(o: &mut Vec<f64>, t: &MTable) {
    o.push(t.len as f64); o.push(t.cols.len() as f64);
    for c in &t.cols {
        put_s(o, &c.name);
        let kind = match &c.data { MData::F64(_) => 0, MData::F32(_) => 1, MData::I64(_) => 2, MData::Bool(_) => 3, MData::Str(_) => 4 };
        o.push(kind as f64); o.push(c.mask.is_some() as i32 as f64);
        if let Some(m) = &c.mask { o.extend(m.iter().map(|b| *b as i32 as f64)); }
        match &c.data {
            MData::F64(v) => o.extend(v), MData::F32(v) => o.extend(v.iter().map(|x| *x as f64)),
            MData::I64(v) => o.extend(v.iter().map(|x| *x as f64)), MData::Bool(v) => o.extend(v.iter().map(|x| *x as i32 as f64)),
            MData::Str(v) => for s in v { put_s(o, s); },
        }
    }
}
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let frames: Vec<String> = std::env::var("FRAMES").unwrap().split('|').map(String::from).collect();
    let load = |p: &str| {
        let h = read_hdus(Path::new(p)).unwrap();
        let get = |name: &str| -> Vec<f64> { let x = h.iter().find(|x| matches!(x.header.get("EXTNAME"), Some(Value::Str(s)) if s.trim_end() == name)).unwrap();
            match &x.data.as_ref().unwrap().pixels { Pixels::F32(v) => v.iter().map(|&a| a as f64).collect(), Pixels::F64(v) => v.clone(),
                Pixels::U8(v) => v.iter().map(|&a| a as f64).collect(), Pixels::I16(v) => v.iter().map(|&a| a as f64).collect(),
                Pixels::I32(v) => v.iter().map(|&a| a as f64).collect(), Pixels::I64(v) => v.iter().map(|&a| a as f64).collect() } };
        let wave = get("WAVE"); let n = wave.len();
        let rows = |a: Vec<f64>| a.chunks(n).map(|c| c.to_vec()).collect::<Vec<_>>();
        let flux: Vec<Vec<f64>> = rows(get("FLUX")).iter().map(|r| r.iter().map(|&x| (x as f32 as f64) * 1e16).collect()).collect();
        let ef: Vec<Vec<f64>> = rows(get("IVAR")).iter().map(|r| r.iter().map(|&i| (if i > 0.0 { 1.0 / i.sqrt() } else { f64::NAN }) * 1e16).collect()).collect();
        let mask: Vec<Vec<bool>> = rows(get("MASK")).iter().map(|r| r.iter().map(|&m| m > 0.0).collect()).collect();
        let lsf: Vec<Vec<f64>> = rows(get("LSF")).iter().map(|r| r.iter().map(|&x| x / 2.355).collect()).collect();
        (wave, flux, ef, mask, lsf)
    };
    let data: Vec<_> = frames.iter().map(|f| load(f)).collect();
    let strong = vec![true, false, true, false, true, true, false, true, true];
    let mut r = R { v, i: 0 }; let mut out: Vec<f64> = Vec::new();
    while r.i < r.v.len() {
        let fi = r.n(); let oi = r.n();
        let fibs: Vec<usize> = (0..8).map(|_| r.n()).collect(); let n = fibs.len();
        let vi = r.vec(n); let di = r.vec(n);
        let cat = r.table(); let tab_pm = r.table(); let tab_fe = r.table();
        let (wl, fl, ef, mask, lsf) = &data[fi];
        let mut o = PekOptions::default();
        o.velocity_tolerance = if oi == 7 { None } else { Some(40.0) }; o.dispersion_tolerance = Some(0.6); o.fit_padding = 20.0;
        o.velocity_start = ["np_weighted", "pm", "np_weighted", "np_weighted", "pm", "pm", "np", "pm"][oi].to_string();
        o.show_progress = oi != 5; o.verbose = oi == 3 || oi == 4; o.fiber_workers = if oi == 3 { 2 } else { 1 };
        o.flux_lower_nsigma = match oi { 1 => Some(1.0), 5 => Some(2.0), _ => None };
        o.sigma_max_kms = match oi { 1 => Some(90.0), 3 => Some(60.0), _ => None };
        o.sigma_gas = if oi == 1 { Some(1.2) } else { None };
        if oi != 2 { o.lsf_spectrum = Some(fibs.iter().map(|&f| lsf[f].clone()).collect()); }
        if oi == 1 || oi == 4 { o.strong_members = Some(strong.clone()); }
        if oi == 2 || oi == 5 {
            let mut ex = vec![vec![false; 9]; n]; ex[1][3] = true; ex[2][7] = true; ex[4][3] = true; ex[4][4] = true; ex[4][5] = true;
            o.excluded_lines = Some(ex);
        }
        if oi == 2 { let mut f = vec![f64::NAN; n]; f[3] = 5.0; f[6] = -12.0; o.fixed_velocity = Some(f); }
        if oi == 2 || oi == 4 {
            let mut m = vec![[-60.0, 70.0]; n]; m[2] = [f64::NAN, 40.0]; m[5] = [20.0, 30.0]; o.map_velocity_bounds = Some(m);
            let mut rs = vec![f64::NAN; n]; rs[0] = 55.0; rs[1] = -45.0; rs[4] = 25.0; rs[7] = 0.0; o.restart_velocity = Some(rs);
        }
        o.bad_pixel_mask = Some(fibs.iter().map(|&f| mask[f].clone()).collect());
        let gas: Vec<Vec<f64>> = fibs.iter().map(|&f| fl[f].clone()).collect();
        let err: Vec<Vec<f64>> = fibs.iter().map(|&f| ef[f].clone()).collect();
        match fit_pek_rss(&gas, &err, &vi, &di, &cat, &tab_pm, &tab_fe, wl, &o) {
            Err(PekError::Value(m)) => { out.push(1.0); put_s(&mut out, &m); }
            Err(e) => panic!("{e:?}"),
            Ok(p) => {
                out.push(0.0); put_table(&mut out, &p.result);
                for row in &p.model { out.extend(row); }
                put_s(&mut out, &p.printed.concat());
            }
        }
    }
    std::io::stdout().lock().write_all(&out.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
