"""Replay of magellanic_star_cleaning.clean_magellanic_star_fibers (src/gaia_star_clean.rs) against the pinned function.

Inputs are real:
- the four binned SFrames. Three lie outside the Magellanic footprint and give the "ignored" path; exposure 9379 is
  in the LMC;
- the real Gaia DR4 cache catalogue rows of 9379, copied into a scratch cache directory with the QUERY metadata
  regenerated for the current exposure geometry. The Gaia TAP URL is a closed local port, so the test never goes
  online;
- the DESI cl-36 RSP library.

Variants:
- methods interpolate and subtract, verbose or not, with online-mode cache hits (lock written in the scratch
  directory) and offline-mode cache hits;
- an offline cache miss (RuntimeError printed as unavailable catalogue);
- invalid acquire limits (printed);
- a footprint from another exposure (ValueError) and an empty footprint;
- an invalid method;
- header seeing removed, zero, bool True, a string and negative (option fallback rules), on scratch copies of the
  9379 frame.

Compared: the return value, the pt columns, flux/error bitwise, stdout and the exception text.
"""
import contextlib, glob, io, os, shutil, sys, tempfile
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver

ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"
RSP = "/storage/LVM/lvmdap/desi_templates/desi-d48ts-obs-cl-36.fits"
LINES = [4861.3, 5006.8, 6562.8]


def main():
    ref = sys.argv[1]
    sys.path.insert(0, ref)
    import lvmdap.gaia_live as gl
    from lvmdap.magellanic_star_cleaning import clean_magellanic_star_fibers as ref_fn
    tmp = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
    cache = tmp / "cache"; cache.mkdir()
    frames = sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits")))
    lmc = [f for f in frames if "00009379" in f][0]
    # The real cached rows of 9379 were fetched for a slightly different query centre. Rewrite the QUERY metadata for
    # the centre exposure_geometry gives now, so that the reference finds an exact cache hit. Otherwise it would
    # query the Gaia archive. gaia_tap_url also points at a closed local port, so a miss fails locally and shows up
    # as a mismatch.
    e9, ra9, dec9, _ = gl.exposure_geometry(lmc)
    src = glob.glob("/storage/LVM/lvmdap/gaia_cache/00009379_g16.0_r0.2683333333_n20000_*.ecsv")[0]
    t9 = Table.read(src, format="ascii.ecsv")
    t9.meta["QUERY"] = gl.query(ra9, dec9, 16.0, 20000, round(0.2683333333, 10))
    t9.write(cache / Path(src).name, format="ascii.ecsv")
    assert gl.cache_hit(cache, e9, ra9, dec9, 16.0, round(0.2683333333, 10), 20000) is not None
    other = [f for f in frames if "00006109" in f][0]
    copies = {}
    for name, val in [("noseeing", None), ("zero", 0.0), ("booltrue", True), ("text", "fast"), ("negative", -2.0)]:
        p = tmp / f"lmc_{name}.fits"
        with fits.open(lmc) as h:
            if val is None:
                del h[0].header["HIERARCH GDRCOADD FWHMMED"]
            else:
                h[0].header["HIERARCH GDRCOADD FWHMMED"] = val
            h.writeto(p)
        copies[name] = str(p)
    base_opts = dict(gaia_star_gmax=16.0, gaia_star_nmax=20000, gaia_radius=0.2683333333, gaia_refresh=False, gaia_offline=False,
                     gaia_cache_dir=str(cache), gaia_tap_url="https://127.0.0.1:9/tap", gaia_timeout=300.0, gaia_footprint=None,
                     gaia_star_seeing_arcsec=2.2, verbose=False)
    specs = [(f, "interpolate", {}) for f in frames if f != lmc]
    specs += [(lmc, "interpolate", {}), (lmc, "subtract", dict(verbose=True)), (lmc, "subtract", dict(gaia_offline=True)),
              (lmc, "interpolate", dict(gaia_offline=True, gaia_star_gmax=17.0)), (lmc, "interpolate", dict(gaia_star_nmax=0)),
              (lmc, "interpolate", dict(gaia_footprint=other)), (lmc, "subtract", dict(gaia_footprint="")),
              (lmc, "median", {})]
    specs += [(copies[k], m, dict(gaia_star_seeing_arcsec=s)) for k, m, s in
              [("noseeing", "interpolate", 1.1), ("zero", "subtract", 3.3), ("booltrue", "interpolate", 2.0), ("text", "interpolate", 4.0),
               ("negative", "subtract", 1.7)]]
    cases = []
    for ci, (fr, method, mod) in enumerate(specs):
        opts = dict(base_opts, **mod)
        with fits.open(fr) as h:
            flux = h["FLUX"].data.astype(float)
            with np.errstate(divide="ignore", invalid="ignore"):
                err = 1.0 / np.sqrt(h["IVAR"].data.astype(float))
            bad = h["MASK"].data > 0
            wave = np.asarray(h["WAVE"].data, float)
            slit = Table(h["SLITMAP"].data)
        sci = np.char.strip(np.asarray(slit["targettype"]).astype(str)) == "science"
        pt = Table({"fiberid": np.asarray(slit["fiberid"][sci], dtype=np.int64), "ra": np.asarray(slit["ra"][sci], float),
                    "dec": np.asarray(slit["dec"][sci], float)})
        flux, err, bad = flux[sci], err[sci], bad[sci]
        nf, nw = flux.shape
        d = tmp / f"c{ci}"
        np.asarray(wave).tofile(f"{d}_w.bin"); flux.tofile(f"{d}_f.bin"); err.tofile(f"{d}_e.bin"); bad.astype(float).tofile(f"{d}_b.bin")
        np.concatenate([pt["ra"], pt["dec"]]).tofile(f"{d}_pt.bin")
        em = [np.any([np.abs(wave - l) <= 5.0 for l in LINES], axis=0) for _ in range(nf)]
        fl, er, ptc = flux.copy(), err.copy(), pt.copy()
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                r = ref_fn(fr, opts, ptc, fl, er, bad, "2.1.6", method=method, wave=wave, rsp_file=RSP, emission_mask=lambda i: em[i])
            if r is None:
                want = dict(kind="none", out=buf.getvalue())
            else:
                want = dict(kind="ok", out=buf.getvalue(), rep=list(map(bool, r)), mw=list(map(bool, ptc["gaia_mw_star"])),
                            cl=list(map(bool, ptc["cleaned"])), warn=list(map(int, ptc["gaia_clean_warning"])), arr=np.concatenate([fl.ravel(), er.ravel()]))
        except Exception as ex:
            want = dict(kind="err", out=buf.getvalue(), exc=f"{type(ex).__name__}: {ex}")
        cases.append(dict(fr=fr, method=method, opts=opts, nf=nf, nw=nw, d=d, fids=list(map(int, pt["fiberid"])), want=want))
    code = [r"""
use lvmdap_rs::gaia_star_clean::clean_magellanic_star_fibers;
use lvmdap_rs::gaia_live::AcquireArgs;
use lvmdap_rs::pyyaml_dump::PyVal;
use std::path::Path;
fn rd(p:&str)->Vec<f64>{ std::fs::read(p).unwrap().chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect() }
fn rows(v:&[f64], nf:usize, nw:usize)->Vec<Vec<f64>>{ (0..nf).map(|r| v[r*nw..(r+1)*nw].to_vec()).collect() }
fn hx(s:&str)->String{ s.bytes().map(|b| format!("{:02x}",b)).collect() }
fn main(){ let etc = std::env::var("ETC").unwrap();
"""]
    for c in cases:
        o, d, nf, nw = c["opts"], c["d"], c["nf"], c["nw"]
        fp = "None" if o["gaia_footprint"] is None else f'Some("{o["gaia_footprint"]}")'
        code.append(f"""{{ println!("@@CASE");
 let a = AcquireArgs{{gaia_star_gmax:{float(o['gaia_star_gmax'])!r}, gaia_star_nmax:{int(o['gaia_star_nmax'])}, gaia_radius:{float(o['gaia_radius'])!r},
   gaia_refresh:{str(o['gaia_refresh']).lower()}, gaia_offline:{str(o['gaia_offline']).lower()}, gaia_cache_dir:PyVal::Str("{o['gaia_cache_dir']}".into()),
   gaia_tap_url:"{o['gaia_tap_url']}".into(), gaia_timeout:{float(o['gaia_timeout'])!r}}};
 let p = rd("{d}_pt.bin"); let (pra, pdec) = (p[..{nf}].to_vec(), p[{nf}..].to_vec());
 let wave = rd("{d}_w.bin"); let mut fl = rows(&rd("{d}_f.bin"),{nf},{nw}); let mut er = rows(&rd("{d}_e.bin"),{nf},{nw});
 let bad: Vec<Vec<bool>> = rows(&rd("{d}_b.bin"),{nf},{nw}).iter().map(|r| r.iter().map(|&x| x != 0.0).collect()).collect();
 let em = |_i: usize| -> Vec<bool> {{ wave.iter().map(|&w| {LINES}.iter().any(|&l: &f64| (w - l).abs() <= 5.0)).collect() }};
 let mut out = String::new();
 let r = clean_magellanic_star_fibers("{c['fr']}", {fp}, &a, None, {float(o['gaia_star_seeing_arcsec'])!r}, {str(o['verbose']).lower()},
   &{c['fids']}, "int64", &pra, &pdec, &mut fl, &mut er, &bad, "2.1.6", "{c['method']}", &wave, "{RSP}", &em, Path::new(&etc), &mut out);
 println!("@@OUT {{}}", hx(&out));
 match r {{ Ok(None) => println!("@@NONE"),
   Ok(Some((rep, cols))) => {{ let b = |v: &[bool]| v.iter().map(|&x| if x {{'1'}} else {{'0'}}).collect::<String>();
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
    for ci, (blk, c) in enumerate(zip(blocks, cases)):
        lines = {l.split(" ", 1)[0]: (l.split(" ", 1) + [""])[1] for l in blk.split("@@END")[0].splitlines() if l.startswith("@@")}
        w = c["want"]; probs = []
        got_out = bytes.fromhex(lines.get("@@OUT", "")).decode()
        if got_out != w["out"]:
            probs.append(f"stdout:\n rs {got_out[-300:]!r}\n py {w['out'][-300:]!r}")
        if w["kind"] == "none" and "@@NONE" not in lines:
            probs.append(f"expected None, rust {lines}")
        if w["kind"] == "err" and lines.get("@@ERR") != w["exc"]:
            probs.append(f"exception rs {lines.get('@@ERR')} py {w['exc']}")
        if w["kind"] == "ok":
            b = lambda v: "".join("1" if x else "0" for x in v)
            if lines.get("@@REP") != f"{b(w['rep'])} {b(w['mw'])} {b(w['cl'])} {''.join(map(str, w['warn']))}":
                probs.append(f"flags differ (rust {lines.get('@@ERR', 'flags')})")
            else:
                got = np.fromfile(f"{c['d']}_out.bin", dtype=float)
                if got.size != w["arr"].size or (got.view("u8") != w["arr"].view("u8")).any():
                    probs.append("spectra differ")
        desc = {"none": "None", "err": w.get("exc", ""), "ok": f"replaced {sum(w['rep']) if w['kind'] == 'ok' else 0}"}[w["kind"]]
        print(f"case {ci} {Path(c['fr']).name} {c['method']}: {'ok' if not probs else 'DIFF'} {desc} | {w['out'].strip().splitlines()[-1] if w['out'].strip() else ''}"[:240])
        for p in probs:
            print("   ", p)
        nbad += bool(probs)
    shutil.rmtree(tmp, ignore_errors=True)
    assert nbad == 0, f"{nbad} mismatching cases"
    print(f"magellanic_star_cleaning.clean_magellanic_star_fibers: {len(cases)} cases on the 4 real binned SFrames (LMC exposure 9379 "
          f"cleaned), real Gaia DR4 cache catalogues: results, pt columns, flux/error, stdout and exceptions identical")


if __name__ == "__main__":
    main()
