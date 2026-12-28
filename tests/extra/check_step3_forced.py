"""Replay of Claude's port of lvmdap.step3_refine._forced_catalog and forced_fit on real LVM frames.

Real residual spectra (FLUX minus a running median), IVAR errors, MASK, LSF and SLITMAP positions; the reference
strong-line catalogue and sky-line list from the pinned repository (_legacy/emission_lines_strong.LVM,
_legacy/emission_lines_sky.LVM). Primary/secondary Halpha measurements come from the real spectra; individual
secondary flags from their S/N. Anchor S/N, velocity tolerance, k, radius and minimum-anchor settings cover the
global (status 3), spatial (2), individual (1), failed (-1) and no-anchor (0) branches. Status, velocities,
dispersions, anchor counts, fluxes, scaled errors, pixel counts, the float32 model, the null scale record, the
warnings and the column keys bit for bit; the missing-line catalogue error is replayed too."""
import os
import sys
import warnings
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.ndimage import median_filter
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
import check_batch8_audit as B

C = 299792.458
SCRATCH = os.environ.get("CHECK_SCRATCH", "/tmp")


def measure(wl, fl, ef, rest, half=8.0):
    sel = np.abs(wl - rest) < half
    f, e, w = fl[:, sel], ef[:, sel], wl[sel]
    with np.errstate(invalid="ignore", divide="ignore"):
        tot = np.nansum(f, axis=1); cen = np.nansum(f * w, axis=1) / tot
        v = (cen - rest) / rest * C; etot = np.sqrt(np.nansum(e ** 2, axis=1)); ev = C * etot / np.abs(tot) * half / rest
        disp = np.sqrt(np.abs(np.nansum(f * (w - cen[:, None]) ** 2, axis=1) / tot))
    return np.array([v, ev, tot, etot, disp])


def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    from scipy.spatial import cKDTree
    import lvmdap.strong_priority  # noqa: F401  (forced_fit imports line_keys)
    g = {"np": np, "C": C, "warnings": warnings, "cKDTree": cKDTree, "Table": Table}
    import lvmdap.step3_refine as S3
    g["LINE_IDS"], g["LINE_HINTS"] = S3.LINE_IDS, S3.LINE_HINTS
    reference(ref, "lvmdap/step3_refine.py", {"chord", "profiles", "_fit_fixed", "_forced_catalog", "forced_fit", "coordinates"}, g)
    forced_fit, coordinates = g["forced_fit"], g["coordinates"]
    sky = os.path.join(ref, "_legacy/emission_lines_sky.LVM")
    cat_rows = [l.split() for l in open(os.path.join(ref, "_legacy/emission_lines_strong.LVM")) if l.strip() and not l.startswith("#")]
    cat = Table(dict(wl=[float(r[0]) for r in cat_rows], id=[r[1] for r in cat_rows]))
    inp, want, stats = [], [], {}
    def bump(k):
        stats[k] = stats.get(k, 0) + 1
    def enc(sv):
        return [float(len(sv))] + [float(ord(ch)) for ch in sv]
    # missing-line catalogue error
    try:
        g["_forced_catalog"](cat[cat["id"] != "[SII]"]); want.append(0.0)
    except ValueError as exc:
        want += [1.0] + enc(str(exc))
    for fi, fr in enumerate(B.frames(root)):
        with fits.open(fr) as h:
            wl = np.asarray(h["WAVE"].data, float); fl = h["FLUX"].data.astype(float); iv = h["IVAR"].data.astype(float)
            mask = h["MASK"].data > 0; lsf = h["LSF"].data.astype(float) / 2.355; sm = h["SLITMAP"].data
            pt_pos = {"ra": np.asarray(sm["ra"], float), "dec": np.asarray(sm["dec"], float)}
        with np.errstate(divide="ignore"):
            ef = np.where(iv > 0, 1 / np.sqrt(iv), np.nan)
        res = np.array([r - median_filter(np.nan_to_num(r), 61) for r in fl])
        p = measure(wl, fl, ef, 6562.85); s = measure(wl, fl, ef, 6583.45)
        s[0] = p[0] + 40.0 + 10 * np.sin(np.arange(len(p[0])))
        xyz = coordinates(pt_pos); xyz[5] = np.nan
        mask[7] = True  # no fitted line -> status -1
        if fi == 3:
            p[4][:] = np.nan  # no null samples -> "Fewer than 100" warning
        with np.errstate(invalid="ignore"):
            second = np.nan_to_num(s[2] / s[3]) > 8
        for k, (sn, dv, kk, rad, mina) in enumerate([(3.0, 300.0, 7, 400.0, 3), (3.0, 300.0, 5, 60.0, 2), (5.0, 50.0, 12, 900.0, 6), (1e9, 300.0, 7, 400.0, 3)]):
            if fi % 2 and k == 2:
                continue
            pt = Table(dict(id=np.arange(len(second)), second=second))
            args = type("A", (), dict(multicomp_forced_anchor_sn=sn, multicomp_forced_anchor_dv=dv, multicomp_forced_k=kk,
                                      multicomp_forced_radius=rad, multicomp_forced_min_anchors=mina, emission_lines_file_sky=sky))()
            with warnings.catch_warnings(record=True) as wr:
                warnings.simplefilter("always")
                table, model, rec = forced_fit(wl, res, ef, mask, lsf, pt, cat, p, s, xyz, args)
            wmsg = [str(x.message) for x in wr if "forced-secondary" in str(x.message)]
            inp += [float(fi), sn, dv, float(kk), rad, float(mina)]
            keys = [c[len("flux_"):-len("_forced")] for c in table.colnames if c.startswith("flux_")]
            st = np.asarray(table["forced_status"])
            want += list(st.astype(float)) + list(table["forced_vel"]) + list(table["forced_disp"]) + list(np.asarray(table["forced_n_anchors"], float))
            for key in keys:
                want += list(table[f"flux_{key}_forced"]) + list(table[f"e_flux_{key}_forced"]) + list(np.asarray(table[f"npix_{key}_forced"], float))
            want += list(np.asarray(model, np.float64).ravel()) + [rec["forced_err_scale"], float(rec["forced_null_n"]), float(rec["forced_anchor_n"])]
            want += [float(len(wmsg))] + sum((enc(m) for m in wmsg), []) + [float(len(keys))] + sum((enc(kx) for kx in keys), [])
            for code in np.unique(st):
                bump(f"status {code}")
            bump(f"scale {'nan' if not np.isfinite(rec['forced_err_scale']) else 'ok'}")
            for m in wmsg:
                bump(m[:24])
        arrs = [res, ef, mask.astype(float), lsf, second.astype(float)[None, :], p, s, xyz.T]
        np.save(f"{SCRATCH}/forced_{fi}.npy", np.concatenate([a.reshape(-1) for a in arrs]))
        np.save(f"{SCRATCH}/forced_wave_{fi}.npy", wl)
    os.environ["SKY"] = sky
    os.environ["CAT"] = "|".join(f"{r[1]}={r[0]}" for r in cat_rows)
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(inp, float).tobytes()), dtype=float)
    want = np.asarray(want, float)
    if got.size != want.size or (got.view("u8") != want.view("u8")).any():
        d = np.flatnonzero(got.view("u8") != want.view("u8")) if got.size == want.size else []
        print(f"mismatch: sizes {got.size}/{want.size}, {len(d)} words; first {[(int(i), got[i], want[i]) for i in d[:6]]}"); sys.exit(1)
    print(f"step3_refine: forced_fit {stats}: {want.size} values bit-exact")


DRIVER = r"""
use lvmdap_rs::step3_refine::*; use std::io::{Read, Write};
fn enc(s: &str, o: &mut Vec<f64>) { let c: Vec<char> = s.chars().collect(); o.push(c.len() as f64); o.extend(c.iter().map(|&ch| ch as u32 as f64)); }
fn npy(path: &str) -> Vec<f64> {
    let b = std::fs::read(path).unwrap();
    let hl = u16::from_le_bytes([b[8], b[9]]) as usize;
    b[10 + hl..].chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
}
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let sky = std::env::var("SKY").unwrap();
    let (ids, wl): (Vec<String>, Vec<f64>) = std::env::var("CAT").unwrap().split('|').map(|t| { let (a, b) = t.split_once('=').unwrap(); (a.to_string(), b.parse::<f64>().unwrap()) }).unzip();
    let mut o: Vec<f64> = Vec::new();
    let keep: Vec<usize> = (0..ids.len()).filter(|&k| ids[k] != "[SII]").collect();
    match forced_catalog(&keep.iter().map(|&k| ids[k].clone()).collect::<Vec<_>>(), &keep.iter().map(|&k| wl[k]).collect::<Vec<_>>()) {
        Ok(_) => o.push(0.0), Err(e) => { o.push(1.0); enc(e.trim_start_matches("ValueError: "), &mut o); }
    }
    let mut p = 0usize;
    let mut cache: Option<(usize, Vec<f64>)> = None;
    let wave_all: Vec<Vec<f64>> = (0..4).map(|fi| npy(&format!("{}/forced_wave_{fi}.npy", std::env::var("CHECK_SCRATCH").unwrap()))).collect();
    while p < v.len() {
        let fi = v[p] as usize; let (sn, dv, kk, rad, mina) = (v[p + 1], v[p + 2], v[p + 3] as i64, v[p + 4], v[p + 5]); p += 6;
        if cache.as_ref().map(|c| c.0) != Some(fi) { cache = Some((fi, npy(&format!("{}/forced_{fi}.npy", std::env::var("CHECK_SCRATCH").unwrap())))); }
        let a = &cache.as_ref().unwrap().1;
        let w = &wave_all[fi]; let nw = w.len(); let n = 109usize;
        let mut q = 0usize;
        let mut take = |k: usize| { let r = a[q..q + k].to_vec(); q += k; r };
        let rows = |x: Vec<f64>| x.chunks(nw).map(|c| c.to_vec()).collect::<Vec<_>>();
        let res = rows(take(n * nw)); let ef = rows(take(n * nw));
        let bad: Vec<Vec<bool>> = rows(take(n * nw)).iter().map(|r| r.iter().map(|&m| m != 0.0).collect()).collect();
        let lsf = rows(take(n * nw)); let second: Vec<bool> = take(n).iter().map(|&x| x != 0.0).collect();
        let pr: [Vec<f64>; 5] = (0..5).map(|_| take(n)).collect::<Vec<_>>().try_into().unwrap();
        let sr: [Vec<f64>; 5] = (0..5).map(|_| take(n)).collect::<Vec<_>>().try_into().unwrap();
        let xt: Vec<Vec<f64>> = (0..3).map(|_| take(n)).collect();
        let xyz: Vec<f64> = (0..n).flat_map(|i| [xt[0][i], xt[1][i], xt[2][i]]).collect();
        let args = ForcedArgs { anchor_sn: sn, anchor_dv: dv, k: kk, radius: rad, min_anchors: mina, sky_file: sky.clone().into() };
        let r = forced_fit(w, &res, &ef, &bad, &lsf, &second, &ids, &wl, &pr, &sr, &xyz, &args).unwrap();
        o.extend(r.status.iter().map(|&x| x as f64)); o.extend(&r.vel); o.extend(&r.disp); o.extend(r.count.iter().map(|&x| x as f64));
        for j in 0..r.keys.len() {
            o.extend(r.flux.iter().map(|row| row[j])); o.extend(r.error.iter().map(|row| row[j])); o.extend(r.pixels.iter().map(|row| row[j] as f64));
        }
        for row in &r.model { o.extend(row.iter().map(|&x| x as f64)); }
        o.extend([r.err_scale, r.null_n as f64, r.anchor_n as f64]);
        o.push(r.warnings.len() as f64); for m in &r.warnings { enc(m, &mut o); }
        o.push(r.keys.len() as f64); for k in &r.keys { enc(k, &mut o); }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
