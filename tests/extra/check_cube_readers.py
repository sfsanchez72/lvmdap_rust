"""Replay of Claude's ports of the pyFIT3D packed-cube readers read_SSP, read_ELINES, read_SFH, read_flux_elines
and read_indices.

The packed cubes follow pyFIT3D conventions (FILE_i/DESC_i/UNITS_i/ID_i, NAMEi/WAVEi/UNITi, INDEXi). Their
planes are real LVM SFrame fluxes (108 fibres -> 12x9 maps) stored as float32, and some are gzipped. Cases:
- duplicate names (ordered-dict overwrite);
- read_flux_elines from the header, from a lines file (text keys, a single-token line, comments) and in RSS
  mode;
- the missing-WAVE None return;
- read_SFH's character-set strips and literal 'UNITS_{i}' lookup.
Every returned key, id, unit, description and plane value is compared."""
import gzip, sys, tempfile
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text


def enc_planes(d):
    out = [len(d)]
    for k, v in d.items():
        out += text(str(k)) + [np.asarray(v).size] + list(np.asarray(v, float).ravel())
    return out


def enc_map(d):
    out = [len(d)]
    for k, v in d.items(): out += text(str(k)) + (text(str(v)) if isinstance(v, str) or v is None else [float(v)])
    return out


def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    from lvmdap.pyFIT3D.common import tools
    from check_wls import native_driver
    from check_batch8_audit import frames
    f = list(map(str, frames(root)))[0]
    with fits.open(f) as hd: flux = np.asarray(hd["FLUX"].data, np.float32)
    ny, nx = 12, 9
    pl = lambda k: np.nan_to_num(flux[: ny * nx, 1000 + 37 * k]).reshape(ny, nx)
    want, stream = [], []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        def write(name, cube, cards, gz=False):
            h = fits.Header(cards); p = tmp / (name + (".gz" if gz else ""))
            fits.PrimaryHDU(cube, header=h).writeto(p); return p
        ssp_files = ["map.CS.NGC1_V_ssp.fits.gz", "map.CS.NGC1_cont_seg.fits.gz", "map.CS.NGC1_scale_seg.fits.gz", "map.CS.NGC1_Av_ssp.fits.gz",
                     "map.CS.NGC1_age_lw_ssp.fits.gz", "map.CS.NGC1_age_lw_ssp.fits.gz", "map.CS.NGC1_e_met_mw_ssp.fits.gz"]
        cards = []
        for i, fn in enumerate(ssp_files): cards += [(f"FILE_{i}", fn), (f"DESC_{i}", f" desc {i} "), (f"UNITS_{i}", " mag " if i % 2 else "dex")]
        p_ssp = write("ssp.fits", np.stack([pl(k) for k in range(len(ssp_files))]), cards, gz=True)
        el_desc = ["v Halpha", "disp Halpha", "flux [OII]3727", "flux Hbeta", "flux [OII]3727 dup", "e_flux Halpha"]
        cards = []
        for i, dsc in enumerate(el_desc): cards += [(f"DESC_{i}", dsc + " "), (f"UNITS_{i}", "km/s" if i < 2 else "1e-16")]
        p_el = write("elines.fits", np.stack([pl(10 + k) for k in range(len(el_desc))]), cards)
        names = ["flux [OII]3727", "vel [OII]3727", "flux Hbeta", "flux [OIII]5007", "flux Hbeta", "bad"]
        waves = [3727.4, 3727.4, 4861.32, 5006.84, 4861.32, 0.0]
        cards = []
        for i, (nm, w) in enumerate(zip(names, waves)): cards += [(f"NAME{i}", nm), (f"WAVE{i}", w)] + ([(f"UNIT{i}", "1e-16 erg")] if i % 2 == 0 else [])
        p_fe = write("fe.fits", np.stack([pl(20 + k) for k in range(len(names))]), cards)
        p_fe_rss = write("fe_rss.fits", np.stack([pl(20 + k).ravel() for k in range(len(names))]).T.copy(), cards)
        p_fe_nowave = write("fe_nw.fits", np.stack([pl(20 + k) for k in range(len(names))]), [(f"NAME{i}", nm) for i, nm in enumerate(names)])
        lines = tmp / "lines.txt"; lines.write_text("# wl name\n3727.4 [OII]\n3727.4 [OII]\n4861.32 Hbeta\nX\n4861.32 Hbeta\n6562.85000000000000001234 Ha\n")
        idx_names = ["Hd", "Hb", "Mgb", "Fe5270", "Hb"]
        p_ix = write("ind.fits", np.stack([pl(30 + k) for k in range(len(idx_names))]), [(f"INDEX{i}", n) for i, n in enumerate(idx_names)])
        sfh_files, sfh_desc = [], []
        ages, mets = ["00.0010", "01.0000", "12.5893"], ["0.0040", "0.0190"]
        for m_i, (a, z) in enumerate([(a, z) for a in ages for z in mets]):
            sfh_files.append(f"map.CS.NGC1_NORM_{m_i}_ssp.fits.gz"); sfh_desc.append(f"Luminosity Fraction for age-met {a}-{z} SSP")
        for a in ages: sfh_files.append(f"map.CS.NGC1_{a}_NORM_age.fits.gz"); sfh_desc.append(f"Luminosity Fraction for age {a} SSP")
        for z in mets: sfh_files.append(f"map.CS.NGC1_{z}_NORM_met.fits.gz"); sfh_desc.append(f"Luminosity Fraction for met {z} SSP")
        cards = [("OBJECT", "NGC1 ")]
        for i, (fn, dsc) in enumerate(zip(sfh_files, sfh_desc)): cards += [(f"FILE_{i}", fn), (f"ID_{i}", i + 1)] + ([(f"DESC_{i}", dsc)] if i != 7 else [])
        p_sfh = write("sfh.fits", np.stack([pl(40 + k) for k in range(len(sfh_files))]), cards)
        cards[1 + 3 * 7 + 2] = ("DESC_8", "Luminosity Fraction for age-met 1-2-3 SSP")
        def run_py(kind, path, extra=None):
            try:
                if kind == "ssp": r = tools.read_SSP(str(path)); return [1] + enc_planes(r[0]) + enc_map(r[2]) + enc_map(r[3]) + enc_map(r[4])
                if kind == "el": r = tools.read_ELINES(str(path)); return [1] + enc_planes(r[0]) + enc_map(r[2]) + enc_map(r[3]) + enc_map(r[4])
                if kind == "ix": r = tools.read_indices(str(path)); return [1] + enc_planes(r[0]) + enc_map(r[2]) + text(str(r[3]))
                if kind.startswith("fe"):
                    r = tools.read_flux_elines(str(path), filename_lines=str(extra) if extra else None, cube=(kind != "fe_rss"))
                    if r is None: return [0]
                    o = [1, len(r[0])]
                    for wl in r[0]:
                        o += text(str(wl)) + enc_planes(r[0][wl]) + enc_map(r[2][wl]) + enc_map(r[3][wl]) + enc_map(r[4][wl])
                    return o
                if kind == "sfh":
                    r = tools.read_SFH(str(path)); S, ids, desc, units, meta = r[0], r[2], r[3], r[4], r[5]
                    o = [1]
                    for g in ("models", "age", "met"):
                        o += [len(S[g])] + list(np.asarray(S[g]).ravel()) + [len(ids[g])] + list(map(float, ids[g])) + sum((text(str(x)) for x in desc[g]), []) + sum((text(x) for x in units[g]), [])
                    o += [len(meta[0])] + sum((text("|".join(x)) for x in meta[0]), [])
                    for ia, im in meta[1]: o += [len(ia), *ia, len(im), *im]
                    o += [len(meta[2]), *meta[2], len(meta[3]), *meta[3]]
                    return o
            except Exception as e:
                return [2] + text(f"{type(e).__name__}: {e}")
        jobs = [("ssp", p_ssp, None), ("el", p_el, None), ("ix", p_ix, None), ("fe", p_fe, None), ("fe", p_fe, lines), ("fe_rss", p_fe_rss, None), ("fe", p_fe_nowave, None), ("sfh", p_sfh, None)]
        p_sfh_bad = write("sfh_bad.fits", np.stack([pl(40 + k) for k in range(len(sfh_files))]), cards)
        jobs.append(("sfh", p_sfh_bad, None))
        codes = {"ssp": 0, "el": 1, "ix": 2, "fe": 3, "fe_rss": 4, "sfh": 5}
        for kind, path, extra in jobs:
            want += run_py(kind, path, extra)
            stream += [codes[kind]] + text(str(path)) + text(str(extra) if extra else "")
        with native_driver(None, DRIVER) as run:
            got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    if got.size != want.size or not np.array_equal(got, want, equal_nan=True):
        n = min(got.size, want.size); k = np.flatnonzero(~((got[:n] == want[:n]) | (np.isnan(got[:n]) & np.isnan(want[:n]))))
        print("mismatch", got.size, want.size, k[:4], bytes(np.clip(got[max(0, k[0] - 60):k[0] + 40], 0, 255).astype(np.uint8)) if k.size else "",
              bytes(np.clip(want[max(0, k[0] - 60):k[0] + 40], 0, 255).astype(np.uint8)) if k.size else ""); sys.exit(1)
    print(f"tools: read_SSP/read_ELINES/read_indices/read_flux_elines/read_SFH on {len(jobs)} packed real-flux cubes "
          f"(gzip, duplicates, lines file, RSS, missing WAVE, SFH unpack error): {want.size} values identical")


DRIVER = r"""
use lvmdap_rs::fit3d_cube_readers::*; use lvmdap_rs::pyfits::Pixels; use std::io::{Read, Write}; use std::path::Path;
fn text(o: &mut Vec<f64>, s: &str) { let b = s.as_bytes(); o.push(b.len() as f64); o.extend(b.iter().map(|&x| x as f64)); }
fn px(p: &Pixels) -> Vec<f64> { match p { Pixels::F32(v) => v.iter().map(|&x| x as f64).collect(), Pixels::F64(v) => v.clone(), _ => panic!() } }
fn planes(o: &mut Vec<f64>, d: &[(String, Pixels)]) { o.push(d.len() as f64); for (k, v) in d { text(o, k); let v = px(v); o.push(v.len() as f64); o.extend(v); } }
fn planes64(o: &mut Vec<f64>, d: &[(String, Vec<f64>)]) { o.push(d.len() as f64); for (k, v) in d { text(o, k); o.push(v.len() as f64); o.extend(v); } }
fn smap(o: &mut Vec<f64>, d: &[(String, String)]) { o.push(d.len() as f64); for (k, v) in d { text(o, k); text(o, v); } }
fn omap(o: &mut Vec<f64>, d: &[(String, Option<String>)]) { o.push(d.len() as f64); for (k, v) in d { text(o, k); text(o, v.as_deref().unwrap_or("None")); } }
fn imap(o: &mut Vec<f64>, d: &[(String, i64)]) { o.push(d.len() as f64); for (k, v) in d { text(o, k); o.push(*v as f64); } }
fn key(k: &WlKey) -> String { match k { WlKey::F(x) => lvmdap_rs::npcompat::py_repr_f64(*x), WlKey::S(s) => s.clone() } }
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0;
    let s = |i: &mut usize| { let n = v[*i] as usize; let t = String::from_utf8(v[*i + 1..*i + 1 + n].iter().map(|&x| x as u8).collect()).unwrap(); *i += 1 + n; t };
    let mut o: Vec<f64> = Vec::new();
    while i < v.len() {
        let kind = v[i] as u8; i += 1; let p = s(&mut i); let extra = s(&mut i);
        let r: Result<(), String> = (|| {
            let mut w = Vec::new();
            match kind {
                0 | 1 => { let r = if kind == 0 { read_ssp(Path::new(&p))? } else { read_elines(Path::new(&p))? };
                           w.push(1.0); planes(&mut w, &r.planes); imap(&mut w, &r.ids); smap(&mut w, &r.desc); smap(&mut w, &r.units); }
                2 => { let (pl, _, ids, desc) = read_indices(Path::new(&p))?; w.push(1.0); planes(&mut w, &pl); imap(&mut w, &ids); text(&mut w, desc.as_deref().unwrap_or("None")); }
                3 | 4 => {
                    let lf = if extra.is_empty() { None } else { Some(Path::new(&extra)) };
                    match read_flux_elines(Path::new(&p), lf, kind == 3)? {
                        None => w.push(0.0),
                        Some(r) => {
                            w.push(1.0); w.push(r.flux.len() as f64);
                            for (j, (k, fl)) in r.flux.iter().enumerate() {
                                text(&mut w, &key(k)); planes64(&mut w, fl); imap(&mut w, &r.ids[j].1); omap(&mut w, &r.desc[j].1); omap(&mut w, &r.units[j].1);
                            }
                        }
                    }
                }
                _ => {
                    let r = read_sfh(Path::new(&p))?; w.push(1.0);
                    for (g, st) in [&r.models, &r.age, &r.met].iter().enumerate() {
                        w.push(st.len() as f64); for pl in st.iter() { w.extend(pl); }
                        w.push(r.ids[g].len() as f64); w.extend(r.ids[g].iter().map(|&x| x as f64));
                        for d in &r.desc[g] { text(&mut w, d.as_deref().unwrap_or("None")); }
                        for u in &r.units[g] { text(&mut w, u); }
                    }
                    w.push(r.age_met_models.len() as f64); for x in &r.age_met_models { text(&mut w, &x.join("|")); }
                    for (a, m) in &r.age_met_index { w.push(a.len() as f64); w.extend(a.iter().map(|&x| x as f64)); w.push(m.len() as f64); w.extend(m.iter().map(|&x| x as f64)); }
                    w.push(r.age_models.len() as f64); w.extend(&r.age_models); w.push(r.met_models.len() as f64); w.extend(&r.met_models);
                }
            }
            o.extend(w); Ok(())
        })();
        if let Err(e) = r { o.push(2.0); text(&mut o, &e); }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
