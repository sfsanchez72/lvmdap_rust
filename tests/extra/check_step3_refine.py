"""Replay of Claude's port of lvmdap.step3_refine.refine (with store_measurement, store_refinement_errors,
spectrum_columns and status_hdu's signed-column encoding) on real LVM fibres.

Per frame the eight brightest Halpha fibres: real IVAR errors, MASK, LSF (sigma); the gas spectrum is the real FLUX
plus an injected second component (Halpha, [NII], [SII] at v0 + dv, 40% of the primary peak); the stellar
continuum is a smooth real-flux level. BEST/PEK tables (primary and secondary, id_fib) carry per-line flux, e_flux,
vel and disp from the spectra, with missing/NaN/non-positive widths, best_method text columns and a PEK table that
lacks one fibre. The faintest fibre has its Halpha region blanked (no joint fit -> refined = -1). pt carries second flags, a NaN secondary velocity filled from second_vel_det, an ineligible large
dv and a fixed (window 0) component. Option sets: no LSF (joint_fit only), LSF (overlapping_pair for the [SII] /
[OII] doublets), flux_lower_nsigma with and without the scipy velocity experiment, analytic errors, a systematic
flux calibration, custom doublet bounds and an invalid calibration. Every table (all columns incl. created ones),
the pt outputs, the QA rows and the progress-bar text compared bit for bit."""
import contextlib, io, os, sys
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table, MaskedColumn
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver
import check_batch8_audit as B

C = 299792.458
IDS = ["OII", "OII", "Hbeta", "OIII", "NII", "Halpha", "NII", "SII", "SII"]
WL = [3726.03, 3728.82, 4861.36, 5006.84, 6548.05, 6562.85, 6583.45, 6716.44, 6730.82]
SECOND = {4: 0.4, 5: 0.4, 6: 0.4, 7: 0.4, 8: 0.4}


def kind(col):
    if col.dtype.kind == "U":
        return 4
    if col.dtype.kind in "iu":
        return 2
    return {"float64": 0, "float32": 1, "bool": 3}[col.dtype.name]


def enc_s(s):
    b = s.encode(); return [len(b), *b]


def enc_table(t):
    s = [len(t), len(t.colnames)]
    for name in t.colnames:
        col = t[name]; k = kind(col)
        s += enc_s(name) + [k, float(isinstance(col, MaskedColumn))]
        if isinstance(col, MaskedColumn):
            s += list(np.asarray(col.mask, bool).astype(float))
        data = np.asarray(col.data if isinstance(col, MaskedColumn) else col)
        if k == 4:
            for v in data:
                s += enc_s(str(v))
        else:
            s += list(data.astype(float))
    return s


ERR = ["ValueError", "FloatingPointError", "LinAlgError", "KeyError", "IndexError"]


def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    import lvmdap.step3_refine as S3
    from lvmdap.strong_priority import line_keys
    catalog = Table({"id": np.array(IDS), "wl": np.array(WL, float)})
    keys = line_keys(catalog)
    opts = [
        dict(lsf=False, nsig=None, scipy=False, analytic=False, scale=None, syst=None, sii=None),
        dict(lsf=True, nsig=None, scipy=False, analytic=True, scale=None, syst=None, sii=None),
        dict(lsf=True, nsig=1.0, scipy=False, analytic=True, scale=1.2, syst=0.05, sii=(0.5, 1.3)),
        dict(lsf=False, nsig=1.0, scipy=True, analytic=True, scale=None, syst=None, sii=None),
        dict(lsf=False, nsig=None, scipy=False, analytic=True, scale=1.1, syst=0.0, sii=None),
        dict(lsf=True, nsig=None, scipy=False, analytic=False, scale=-1.0, syst=None, sii=None),
    ]
    stream, want, stats = [], [], {}
    frames = B.frames(root)
    for fi, fr in enumerate(frames):
        with fits.open(fr) as h:
            wl = np.asarray(h["WAVE"].data, float); fl = h["FLUX"].data.astype(float) * 1e16; iv = h["IVAR"].data.astype(float)
            mask = h["MASK"].data > 0; lsf = h["LSF"].data.astype(float) / 2.355
        with np.errstate(divide="ignore"):
            ef = np.where(iv > 0, 1 / np.sqrt(np.where(iv > 0, iv, 1)), np.nan) * 1e16
        core = np.abs(wl - 6565) < 25
        order = np.argsort(-np.nan_to_num(np.nansum(np.where(mask[:, core], 0, fl[:, core]), axis=1)))
        fibs = [int(x) for x in order[:7]] + [int(order[60])]
        n = len(fibs)
        gas = np.zeros((n, wl.size)); stellar = np.zeros((n, wl.size)); v0 = np.zeros(n); dv = np.zeros(n)
        for q, fib in enumerate(fibs):
            sel = np.abs(wl - 6562.85) < 8
            with np.errstate(invalid="ignore", divide="ignore"):
                c = (np.nansum(fl[fib][sel] * wl[sel]) / np.nansum(fl[fib][sel]) - 6562.85) / 6562.85 * C
            v0[q] = 0.0 if not np.isfinite(c) or abs(c) > 400 else round(float(c), 1)
            dv[q] = [150.0, 230.0, 310.0, 120.0, 900.0, 260.0, 190.0, 340.0][q]
            peak = float(np.nanmax(np.where(core & ~mask[fib], fl[fib], np.nan)))
            sd = float(np.nanmedian(lsf[fib][core]))
            g = fl[fib].copy()
            for k, a in SECOND.items():
                cen = WL[k] * (1 + (v0[q] + dv[q]) / C)
                g = g + a * peak * (0.3 if k in (4, 7, 8) else 1.0) * np.exp(-0.5 * ((wl - cen) / (1.2 * sd)) ** 2)
            if q == 7:
                g[np.abs(wl - 6565) < 40] = np.nan  # Halpha group unfittable: joint_fit None -> refined = -1
            gas[q] = g
            level = float(np.nanmedian(np.where(mask[fib], np.nan, fl[fib])))
            stellar[q] = level * (0.6 + 0.4 * (wl - wl[0]) / (wl[-1] - wl[0]))
        def lines_table(comp, suffix, rows, pek=False):
            t = Table()
            if comp == 1 or pek:
                t["id_fib"] = np.array(rows, np.int64)
            for k, key in enumerate(keys):
                fx, ex, vv, ds = [], [], [], []
                for q in rows:
                    fib = fibs[q]; vel = v0[q] + (dv[q] if comp else 0.0)
                    cen = WL[k] * (1 + vel / C); win = np.abs(wl - cen) < 4
                    f = float(np.nansum(np.where(mask[fib][win], 0, gas[q][win] - stellar[q][win]))) * (0.4 if comp else 1.0)
                    fx.append(f); ex.append(float(np.sqrt(np.nansum(ef[fib][win] ** 2)))); vv.append(vel)
                    d = float(np.interp(cen, wl, lsf[fib])) * (1.15 + 0.1 * comp)
                    if (q + k + comp) % 7 == 3:
                        d = np.nan
                    elif (q + k) % 11 == 5:
                        d = -1.0
                    ds.append(d)
                if comp == 1 and k in (0, 1) and suffix == "_best":
                    continue  # secondary BEST lacks [OII]
                t[f"flux_{key}{suffix}"] = fx; t[f"e_flux_{key}{suffix}"] = ex; t[f"vel_{key}{suffix}"] = vv; t[f"disp_{key}{suffix}"] = ds
                if suffix == "_best" and k in (5, 7, 8):
                    t[f"best_method_{key}_best"] = np.array(["PEK"] * len(rows), dtype="U8")
            return t
        sec_rows = [q for q in range(n) if q != 6]
        pek_rows = [q for q in sec_rows if q != 2]
        base = dict(best=lines_table(0, "_best", range(n)), pek=lines_table(0, "_pek", range(n)),
                    sec=lines_table(1, "_best", sec_rows), spek=lines_table(1, "_pek", pek_rows, True))
        p = np.full((5, n), np.nan); p[0] = v0
        s = np.full((5, n), np.nan); s[0] = v0 + dv; s[0][3] = np.nan
        second = np.ones(n, bool); second[6] = False
        det = v0 + dv
        win = np.tile([30.0, 40.0], (n, 1)); win[1, 0] = 0.0; win[5, 1] = 0.0
        capped = np.zeros(n, bool); capped[2] = True
        for oi, o in enumerate(opts):
            tabs = {k: v.copy(copy_data=True) for k, v in base.items()}
            pt = Table({"id": np.array([f"{fi}.{f}" for f in fibs]), "second": second, "second_vel_det": det})
            args = type("A", (), dict(multicomp_refine_dv=700.0, pek_max_cluster_span=60.0, pek_max_adjacent_distance=30.0,
                                      pek_fit_padding=30.0, pek_flux_lower_nsigma=o["nsig"],
                                      multicomp_scipy_experiment=o["scipy"], multicomp_analytic_errors=o["analytic"]))()
            if o["scale"] is not None: args.joint_flux_error_scale = o["scale"]
            if o["syst"] is not None: args.joint_flux_error_systematic = o["syst"]
            if o["sii"] is not None: args.sii_doublet_ratio = o["sii"]
            stream += [fi, oi, n] + fibs + list(gas.ravel()) + list(stellar.ravel()) + list(v0) + list(dv)
            for k in ("best", "pek", "sec", "spek"):
                stream += enc_table(base[k])
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf), np.errstate(all="ignore"):
                    qa = S3.refine(wl, gas, ef[fibs], mask[fibs], stellar, pt, catalog, tabs["best"], tabs["pek"],
                                   {"BEST": tabs["sec"], "PEK": tabs["spek"]}, p, s, win, capped, args,
                                   lsf=lsf[fibs] if o["lsf"] else None)
            except Exception as exc:
                want += [1.0, float(ERR.index(type(exc).__name__))]; stats[f"opt{oi} {type(exc).__name__}"] = 1; continue
            want.append(0.0)
            for k in ("best", "pek", "sec", "spek"):
                want += enc_table(tabs[k])
            want += list(np.asarray(pt["refined"], float)) + list(np.ravel(pt["refine_vwin"])) + list(pt["refine_dv"])
            want += list(pt["refine_rho_halpha"]) + list(np.asarray(pt["refine_vbound"], float)) + list(np.asarray(pt["refine_vcap"], float))
            want.append(float(len(qa)))
            for r in qa:
                want += enc_s(str(r["id"])) + [float(r["cluster"]), float(r["chi2"]), float(r["vbound"]), float(r["p_min"]),
                                               float(r["p_max"]), float(r["s_min"]), float(r["s_max"])]
            want += enc_s(buf.getvalue())
            # status_hdu signed-column encoding of pt['refined']
            hdu = S3.status_hdu(pt, "PT")
            col = hdu.columns.names.index("refined")
            want += list(np.asarray(hdu.data.base["refined"] if hasattr(hdu.data, "base") else hdu.data["refined"]).view("u1").astype(float))
            want.append(float(hdu.header[f"TZERO{col + 1}"]))
            flags = np.asarray(pt["refined"])
            stats[f"opt{oi}"] = stats.get(f"opt{oi}", 0) + 1
            for fl_ in (-1, 0, 1, 2):
                stats[f"refined={fl_}"] = stats.get(f"refined={fl_}", 0) + int((flags == fl_).sum())
            stats["qa rows"] = stats.get("qa rows", 0) + len(qa)
        # spectrum_columns: slice(None) and np.flatnonzero rows, a one-row table broadcast, a shape error
        sc_cases = [(base["best"], "_best", n, None), (base["sec"], "_best", n, np.flatnonzero(second)),
                    (base["pek"], "_pek", n, None), (base["best"][:1], "_best", 1, None), (base["best"][:1], "_best", n, np.array([0, 3, 5])),
                    (None, "_best", n, None), (base["sec"], "_best", n, np.arange(3)), (base["sec"], "_xx", n, None)]
        for t, suffix, nn, rows in sc_cases:
            stream += [999.0] + enc_table(t if t is not None else Table()) + [float(t is None)] + enc_s(suffix) + [nn]
            stream += [-1.0] if rows is None else [float(len(rows))] + list(map(float, rows))
            try:
                d = S3.spectrum_columns(t, suffix, nn, slice(None) if rows is None else rows)
                want += [0.0] + list(np.ravel(d)); stats["spectrum_columns"] = stats.get("spectrum_columns", 0) + 1
            except ValueError:
                want += [1.0]; stats["spectrum_columns ValueError"] = stats.get("spectrum_columns ValueError", 0) + 1
    os.environ["FRAMES"] = "|".join(map(str, frames))
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    k = min(got.size, want.size)
    bad = np.flatnonzero((got[:k].view("u8") != want[:k].view("u8")) & ~(np.isnan(got[:k]) & np.isnan(want[:k])))
    if got.size != want.size or bad.size:
        print("mismatch: sizes", got.size, want.size, "words", bad.size, [(int(i), got[i], want[i]) for i in bad[:6]]); sys.exit(1)
    print(f"step3_refine: refine/store_*/status_hdu {stats}: {want.size} values bit-exact")


DRIVER = r"""
use lvmdap_rs::step3_refine::*; use lvmdap_rs::strong_priority::*; use lvmdap_rs::pyfits::*; use std::io::{Read, Write}; use std::path::Path;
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
fn put_s(o: &mut Vec<f64>, s: &str) { o.push(s.len() as f64); o.extend(s.bytes().map(|b| b as f64)); }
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
        let ef: Vec<Vec<f64>> = rows(get("IVAR")).iter().map(|r| r.iter().map(|&i| (if i > 0.0 { 1.0 / i.sqrt() } else { f64::NAN }) * 1e16).collect()).collect();
        let mask: Vec<Vec<bool>> = rows(get("MASK")).iter().map(|r| r.iter().map(|&m| m > 0.0).collect()).collect();
        let lsf: Vec<Vec<f64>> = rows(get("LSF")).iter().map(|r| r.iter().map(|&x| x / 2.355).collect()).collect();
        (wave, ef, mask, lsf)
    };
    let data: Vec<_> = frames.iter().map(|f| load(f)).collect();
    let ids: Vec<String> = ["OII", "OII", "Hbeta", "OIII", "NII", "Halpha", "NII", "SII", "SII"].iter().map(|s| s.to_string()).collect();
    let wlc = [3726.03, 3728.82, 4861.36, 5006.84, 6548.05, 6562.85, 6583.45, 6716.44, 6730.82];
    let errs = ["ValueError", "FloatingPointError", "LinAlgError", "KeyError", "IndexError"];
    let opts: [(bool, Option<f64>, bool, bool, Option<f64>, Option<f64>, Option<(f64, f64)>); 6] = [
        (false, None, false, false, None, None, None), (true, None, false, true, None, None, None),
        (true, Some(1.0), false, true, Some(1.2), Some(0.05), Some((0.5, 1.3))), (false, Some(1.0), true, true, None, None, None),
        (false, None, false, true, Some(1.1), Some(0.0), None), (true, None, false, false, Some(-1.0), None, None)];
    let mut r = R { v, i: 0 }; let mut o: Vec<f64> = Vec::new();
    while r.i < r.v.len() {
        let fi = r.n();
        if fi == 999 {
            let t = r.table(); let none = r.f() != 0.0; let suffix = r.s(); let nn = r.n(); let k = r.f();
            let rows = if k < 0.0 { Rows::All } else { let k = k as usize; Rows::Index((0..k).map(|_| r.n()).collect()) };
            match spectrum_columns(if none { None } else { Some(&t) }, &suffix, nn, &rows) {
                Ok(d) => { o.push(0.0); for row in d.iter() { o.extend(row); } }
                Err(m) => { assert!(m.starts_with("ValueError"), "{m}"); o.push(1.0); }
            }
            continue;
        }
        let oi = r.n(); let n = r.n();
        let fibs: Vec<usize> = (0..n).map(|_| r.n()).collect();
        let (wl, ef, mask, lsf) = &data[fi]; let nw = wl.len();
        let gas: Vec<Vec<f64>> = (0..n).map(|_| r.vec(nw)).collect();
        let stellar: Vec<Vec<f64>> = (0..n).map(|_| r.vec(nw)).collect();
        let v0 = r.vec(n); let dv = r.vec(n);
        let mut best = r.table(); let mut pek = r.table(); let mut sec = r.table(); let mut spek = r.table();
        let (use_lsf, nsig, scipy, analytic, scale, syst, sii) = opts[oi];
        let args = RefineArgs { multicomp_refine_dv: 700.0, pek_max_cluster_span: 60.0, pek_max_adjacent_distance: 30.0, pek_fit_padding: 30.0,
            pek_flux_lower_nsigma: nsig, multicomp_scipy_experiment: scipy, multicomp_analytic_errors: analytic,
            joint_flux_error_scale: scale, joint_flux_error_systematic: syst, doublets: DoubletArgs { oii: None, sii } };
        let e: Vec<Vec<f64>> = fibs.iter().map(|&f| ef[f].clone()).collect();
        let bad: Vec<Vec<bool>> = fibs.iter().map(|&f| mask[f].clone()).collect();
        let l: Vec<Vec<f64>> = fibs.iter().map(|&f| lsf[f].clone()).collect();
        let mut p: [Vec<f64>; 5] = std::array::from_fn(|_| vec![f64::NAN; n]); p[0] = v0.clone();
        let mut s: [Vec<f64>; 5] = std::array::from_fn(|_| vec![f64::NAN; n]); s[0] = (0..n).map(|q| v0[q] + dv[q]).collect(); s[0][3] = f64::NAN;
        let mut second = vec![true; n]; second[6] = false;
        let det: Vec<f64> = (0..n).map(|q| v0[q] + dv[q]).collect();
        let mut win = vec![[30.0, 40.0]; n]; win[1][0] = 0.0; win[5][1] = 0.0;
        let mut capped = vec![false; n]; capped[2] = true;
        let pt_id: Vec<String> = fibs.iter().map(|f| format!("{fi}.{f}")).collect();
        match refine(wl, &gas, &e, &bad, &stellar, &pt_id, &second, Some(&det), &ids, &wlc, &mut best, Some(&mut pek), Some(&mut sec), Some(&mut spek),
                     &p, &s, &win, &capped, &args, if use_lsf { Some(&l) } else { None }) {
            Err(msg) => { o.push(1.0); o.push(errs.iter().position(|c| msg.starts_with(c)).unwrap_or_else(|| panic!("{msg}")) as f64); }
            Ok(out) => {
                o.push(0.0);
                for t in [&best, &pek, &sec, &spek] { put_table(&mut o, t); }
                o.extend(out.refined.iter().map(|&x| x as f64)); o.extend(out.refine_vwin.iter().flatten()); o.extend(&out.refine_dv);
                o.extend(&out.refine_rho_halpha); o.extend(out.refine_vbound.iter().map(|&x| x as i32 as f64)); o.extend(out.refine_vcap.iter().map(|&x| x as i32 as f64));
                o.push(out.qa.len() as f64);
                for q in &out.qa { put_s(&mut o, &q.0); o.extend([q.1 as f64, q.2, q.3 as i32 as f64, q.4, q.5, q.6, q.7]); }
                let text: String = out.progress.iter().map(|(t, e)| format!("{t}{e}")).collect();
                put_s(&mut o, &text);
                let refined: Vec<i64> = out.refined.iter().map(|&x| x as i64).collect();
                let cols = status_columns(&["id", "second", "second_vel_det", "refined", "refine_vwin", "refine_dv", "refine_rho_halpha", "refine_vbound", "refine_vcap"], &[], &|_| refined.clone());
                o.extend(cols[0].1.iter().map(|&x| x as f64)); o.push(-128.0);
            }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
