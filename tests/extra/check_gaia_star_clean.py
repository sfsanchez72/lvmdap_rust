"""Replay of magellanic_star_cleaning.clean_gaia_star_fibers (src/gaia_star_clean.rs) against the pinned function.

Inputs are real:
- the four binned SFrames: FLUX, IVAR (error = 1/sqrt), MASK, WAVE, and the SLITMAP with nmember radii;
- their real Gaia DR4 cache catalogues (/storage/LVM/lvmdap/gaia_cache, read-only);
- the DESI cl-36 RSP library.

The pointing table is the SLITMAP fiberid/ra/dec.

Variants:
- method interpolate and subtract (verbose and not), and two seeing values;
- parallax errors scaled down, which turns more stars into Milky Way foreground;
- teff removed for half the stars (missing parameters);
- emission-line masks in fibre-dependent windows;
- an invalid seeing (ValueError).

Compared:
- the returned replaced flags and the pt columns;
- flux and error after cleaning, bitwise;
- the printed text, and the exception text.
"""
import contextlib
import glob
import io
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver

ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"
RSP = "/storage/LVM/lvmdap/desi_templates/desi-d48ts-obs-cl-36.fits"



def emission_windows(i):
    lines = [4861.3, 5006.8, 6562.8, 6583.4, 6716.4] + ([4958.9, 6730.8] if i % 2 else [])
    return [(l - 6.0, l + 6.0) for l in lines]


def main():
    ref = sys.argv[1]
    sys.path.insert(0, ref)
    import lvmdap.gaia_stars as gs
    from lvmdap.magellanic_star_cleaning import clean_gaia_star_fibers as ref_fn
    frames = sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits")))
    tmp = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
    cases, base = [], {}
    for fi, fr in enumerate(frames):
        with fits.open(fr) as h:
            flux = h["FLUX"].data.astype(float)
            ivar = h["IVAR"].data.astype(float)
            with np.errstate(divide="ignore", invalid="ignore"):
                err = 1.0 / np.sqrt(ivar)
            bad = h["MASK"].data > 0
            wave = np.asarray(h["WAVE"].data, float)
            slit = Table(h["SLITMAP"].data)
        sci = np.char.strip(np.asarray(slit["targettype"]).astype(str)) == "science"
        pt0 = Table({"fiberid": np.asarray(slit["fiberid"][sci], dtype=np.int64), "ra": np.asarray(slit["ra"][sci], float),
                     "dec": np.asarray(slit["dec"][sci], float)})
        flux, err, bad = flux[sci], err[sci], bad[sci]
        cat0 = Table.read(glob.glob(f"/storage/LVM/lvmdap/gaia_cache/{Path(fr).stem[-8:]}_*.ecsv")[0])
        nf, nw = flux.shape
        np.asarray(wave).tofile(tmp / f"w{fi}.bin")
        np.asarray(flux).tofile(tmp / f"f{fi}.bin"); np.asarray(err).tofile(tmp / f"e{fi}.bin")
        np.asarray(bad, float).tofile(tmp / f"b{fi}.bin")
        base[fi] = (fr, nf, nw)
        variants = [dict(method="interpolate", seeing=1.5), dict(method="subtract", seeing=1.5, verbose=True),
                    dict(method="subtract", seeing=3.0, pscale=0.2), dict(method="interpolate", seeing=2.5, pscale=0.2),
                    dict(method="subtract", seeing=2.0, pscale=0.3, noteff=True, verbose=True)]
        if fi == 0:
            variants.append(dict(method="interpolate", seeing=-1.0))
        for v in variants:
            cat = cat0.copy()
            if v.get("pscale"):
                cat["parallax_error"] = np.asarray(cat["parallax_error"], float) * v["pscale"]
            if v.get("noteff"):
                tcol = np.asarray(gs.values(cat, "teff_gspphot"), float).copy(); tcol[::2] = np.nan; cat["teff_gspphot"] = tcol
            pt = pt0.copy()
            fl, er = flux.copy(), err.copy()
            em = [np.any([(wave >= lo) & (wave <= hi) for lo, hi in emission_windows(i)], axis=0) for i in range(nf)]
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    rep = ref_fn(fr, cat, pt, fl, er, bad, v["seeing"], method=v["method"], wave=wave, rsp_file=RSP,
                                 emission_mask=lambda i: em[i], verbose=bool(v.get("verbose")))
                want = dict(ok=True, rep=[bool(x) for x in rep], mw=[bool(x) for x in pt["gaia_mw_star"]],
                            cl=[bool(x) for x in pt["cleaned"]], warn=[int(x) for x in pt["gaia_clean_warning"]],
                            out=buf.getvalue(), flux=fl, err=er)
            except Exception as ex:
                want = dict(ok=False, exc=f"{type(ex).__name__}: {ex}", out=buf.getvalue())
            catv = {k: np.asarray(gs.values(cat, k), float) for k in ("parallax", "parallax_error", "teff_gspphot", "logg_gspphot", "azero_gspphot")}
            catv["ra"] = np.asarray(cat["ra"], float); catv["dec"] = np.asarray(cat["dec"], float)
            cases.append(dict(fi=fi, v=v, cat=catv, pt=pt0, want=want))
    code = [r"""
use lvmdap_rs::gaia_star_clean::{clean_gaia_star_fibers, GaiaCatalog};
use std::path::Path;
fn rd(p:&str)->Vec<f64>{ std::fs::read(p).unwrap().chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect() }
fn rows(v:&[f64], nf:usize, nw:usize)->Vec<Vec<f64>>{ (0..nf).map(|r| v[r*nw..(r+1)*nw].to_vec()).collect() }
fn hx(s:&str)->String{ s.bytes().map(|b| format!("{:02x}",b)).collect() }
fn main(){ let etc = std::env::var("ETC").unwrap();
"""]
    for ci, c in enumerate(cases):
        fr, nf, nw = base[c["fi"]]
        d = tmp / f"c{ci}"
        cv = c["cat"]
        np.concatenate([cv[k] for k in ("ra", "dec", "parallax", "parallax_error", "teff_gspphot", "logg_gspphot", "azero_gspphot")]).tofile(f"{d}_cat.bin")
        ncat = len(cv["ra"])
        np.concatenate([np.asarray(c["pt"]["ra"], float), np.asarray(c["pt"]["dec"], float)]).tofile(f"{d}_pt.bin")
        fids = ",".join(str(int(x)) for x in c["pt"]["fiberid"])
        v = c["v"]
        fi = c["fi"]
        code.append(f"""{{ println!("@@CASE");
 let cv = rd("{d}_cat.bin"); let n={ncat}; let g=|k:usize| cv[k*n..(k+1)*n].to_vec();
 let cat = GaiaCatalog{{ra:g(0),dec:g(1),parallax:g(2),parallax_error:g(3),teff:g(4),logg:g(5),azero:g(6)}};
 let p = rd("{d}_pt.bin"); let (pra, pdec) = (p[..{nf}].to_vec(), p[{nf}..].to_vec());
 let wave = rd("{tmp}/w{fi}.bin"); let mut fl = rows(&rd("{tmp}/f{fi}.bin"),{nf},{nw}); let mut er = rows(&rd("{tmp}/e{fi}.bin"),{nf},{nw});
 let bad: Vec<Vec<bool>> = rows(&rd("{tmp}/b{fi}.bin"),{nf},{nw}).iter().map(|r| r.iter().map(|&x| x != 0.0).collect()).collect();
 let em = |i: usize| -> Vec<bool> {{ let mut l = vec![4861.3, 5006.8, 6562.8, 6583.4, 6716.4]; if i % 2 == 1 {{ l.push(4958.9); l.push(6730.8); }}
     wave.iter().map(|&w| l.iter().any(|&c| w >= c - 6.0 && w <= c + 6.0)).collect() }};
 let mut out = String::new();
 let r = clean_gaia_star_fibers("{fr}", &cat, &[{fids}], "int64", &pra, &pdec, &mut fl, &mut er, &bad, {float(v['seeing'])!r}, "{v['method']}",
     &wave, "{RSP}", &em, {str(bool(v.get('verbose'))).lower()}, Path::new(&etc), &mut out);
 println!("@@OUT {{}}", hx(&out));
 match r {{ Ok((rep, cols)) => {{
     let b = |v: &[bool]| v.iter().map(|&x| if x {{'1'}} else {{'0'}}).collect::<String>();
     println!("@@REP {{}} {{}} {{}} {{}}", b(&rep), b(&cols.gaia_mw_star), b(&cols.cleaned), cols.gaia_clean_warning.iter().map(|x| x.to_string()).collect::<String>());
     let mut bytes = Vec::new(); for r in fl.iter().chain(er.iter()) {{ for x in r {{ bytes.extend_from_slice(&x.to_ne_bytes()); }} }}
     std::fs::write("{d}_out.bin", bytes).unwrap(); }}
   Err(e) => println!("@@ERR {{e}}") }} }}
""")
    code.append('println!("@@END"); }')
    os.environ["ETC"] = str(Path(ref) / "lvmdap/etc")
    with native_driver(None, "".join(code)) as run:
        out = run(b"").decode()
    blocks = out.split("@@CASE")[1:]
    assert len(blocks) == len(cases), (len(blocks), out[-3000:])
    nbad = 0
    tot_rep = 0
    for ci, (blk, c) in enumerate(zip(blocks, cases)):
        lines = {l.split(" ", 1)[0]: (l.split(" ", 1) + [""])[1] for l in blk.split("@@END")[0].splitlines() if l.startswith("@@")}
        w = c["want"]
        problems = []
        got_out = bytes.fromhex(lines.get("@@OUT", "")).decode()
        if got_out != w["out"]:
            problems.append(f"stdout differs:\n rs {got_out[-400:]!r}\n py {w['out'][-400:]!r}")
        if w["ok"]:
            if "@@REP" not in lines:
                problems.append(f"rust error {lines.get('@@ERR')}")
            else:
                b = lambda v: "".join("1" if x else "0" for x in v)
                exp = f"{b(w['rep'])} {b(w['mw'])} {b(w['cl'])} {''.join(str(x) for x in w['warn'])}"
                if lines["@@REP"] != exp:
                    problems.append("flags differ")
                got = np.fromfile(tmp / f"c{ci}_out.bin", dtype=float)
                want_arr = np.concatenate([w["flux"].ravel(), w["err"].ravel()])
                if got.size != want_arr.size or (got.view("u8") != want_arr.view("u8")).any():
                    dif = np.flatnonzero(got.view("u8") != want_arr.view("u8")) if got.size == want_arr.size else []
                    problems.append(f"spectra differ: {len(dif)} values, first {[(int(i), got[i], want_arr[i]) for i in dif[:4]]}")
                tot_rep += sum(w["rep"])
        else:
            if lines.get("@@ERR") != w["exc"]:
                problems.append(f"exception differs: rs {lines.get('@@ERR')} py {w['exc']}")
        status = "ok" if not problems else "DIFF"
        print(f"case {ci} frame {c['fi']} {c['v']}: {status} " + (f"replaced {sum(w['rep'])}/{sum(w['mw'])}" if w["ok"] else w["exc"]))
        for p in problems:
            print("   ", p)
        nbad += bool(problems)
    assert nbad == 0, f"{nbad} mismatching cases"
    print(f"magellanic_star_cleaning.clean_gaia_star_fibers: {len(cases)} cases on 4 real binned SFrames with their Gaia DR4 "
          f"catalogues ({tot_rep} fibres cleaned): flags, flux/error, stdout and exceptions identical")


if __name__ == "__main__":
    main()
