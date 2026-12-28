"""Replay of dap_clean_st_mw.archive_mw_component (src/mw_archive.rs) against the pinned function.

The pinned function is extracted by AST. Its helpers come from the pinned package. The inputs come from a real
two-component LVM-DAP product of the binned exposure 6109 (90 fibres: DAP tables and the 10-plane float32
MODEL). They are given read-only, as path arguments.
- First-pass product: the refit product with compact `_C02` / `_C03` emission tables. These are the real NP, PEK
  and BEST tables with real column values, rows shuffled or sparse, and component-tagged column names.
- PT: a permutation of the refit fibre ids, with real-shaped Gaia flags (bool, bool, int16).
- observed / mw_model: real MODEL planes (org_spec, gas_model_best) in first-pass order, float64 and float32.
- Foreground tables: real BEST/NP/PEK line columns, with id_fib present or absent, an int8 fbound column, a
  masked column and a float32 column.

Variants:
- components 2 and 3; precision 64 and 32; .fits.gz and .fits products;
- PT with and without `second` and the Gaia flags, and with only some flags (in-place assignment, then
  `from_columns`: astropy keeps the old logical values);
- a wavelength-subset MODEL and the full-resolution MODEL; float32 and float64 mw_model (dtype promotion);
- every error path: duplicate ids, sets differ, existing FIRSTPASS / foreground extension, foreground out of
  order, unclassifiable column, missing PT flag, grid/unit mismatch, existing MODEL plane.

Compared: both output files (the decompressed FITS stream for .gz, as for the other gzip products) byte for
byte, or the exception text.
"""
import gzip, os, shutil, sys, tempfile
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table, MaskedColumn
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference

ROOT = Path(__file__).resolve().parents[3]
PRODUCT = ROOT / "lvmdap_corrs/outputs/preview-00006109-two-component.29a5e3e/results/preview-00006109-two-component-retry"


def stream(p):
    b = Path(p).read_bytes()
    return ("gz", gzip.decompress(b)) if b[:2] == b"\x1f\x8b" else ("raw", b)


def rs_str(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def main():
    ref = sys.argv[1]
    sys.path.insert(0, ref)
    import mpl_stub; mpl_stub.install()
    import re
    from os.path import relpath
    from tempfile import TemporaryDirectory
    from lvmdap.dap_core import split_fe_table, split_fits_emission_hdus
    from lvmdap.output_precision import cast_output_table
    from lvmdap.production_products import MODEL_COMPONENT_NAMES, compact_extension_name, component_column
    g = {"np": np, "fits": fits, "re": re, "Path": Path, "relpath": relpath, "TemporaryDirectory": TemporaryDirectory,
         "split_fe_table": split_fe_table, "split_fits_emission_hdus": split_fits_emission_hdus,
         "cast_output_table": cast_output_table, "MODEL_COMPONENT_NAMES": MODEL_COMPONENT_NAMES,
         "compact_extension_name": compact_extension_name, "component_column": component_column}
    reference(ref, "lvmdap/_cmdline/dap_clean_st_mw.py", {"archive_mw_component"}, g)
    mpl_stub.arm()
    tmp = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
    gen = np.random.default_rng(20261225)
    src_dir = tmp / "src"; src_dir.mkdir()

    with fits.open(f"{PRODUCT}.dap.fits.gz") as h:
        refit_ids = np.asarray(h["PT"].data["id"], dtype=str)
        tabs = {x.name: Table(x.data) for x in h if x.name.endswith(("ELINES_B", "ELINES_B2", "ELINES_R", "ELINES_I"))}
        shutil.copyfile(f"{PRODUCT}.dap.fits.gz", src_dir / "refit.dap.fits.gz")
        # refit variants: no `second`, Gaia flags present, already-archived FIRSTPASS extension
        pt = h["PT"]
        cols = [c for c in pt.columns if c.name != "second"]
        v = fits.HDUList([x.copy() for x in h]); v["PT"] = fits.BinTableHDU.from_columns(cols, header=pt.header, name="PT")
        v.writeto(src_dir / "nosecond.dap.fits")
        n = len(pt.data)
        flags = fits.ColDefs([fits.Column(name="gaia_mw_star", format="L", array=gen.random(n) < 0.3),
                              fits.Column(name="cleaned", format="L", array=gen.random(n) < 0.5),
                              fits.Column(name="gaia_clean_warning", format="I", array=(gen.random(n) < 0.2).astype(np.int16))])
        v = fits.HDUList([x.copy() for x in h]); v["PT"] = fits.BinTableHDU.from_columns(pt.columns + flags, header=pt.header, name="PT")
        v.writeto(src_dir / "flags.dap.fits.gz")
        # no `second`; gaia_mw_star (L) and gaia_clean_warning (I) present, cleaned absent: in-place then rebuild
        part = fits.ColDefs([flags["gaia_mw_star"], flags["gaia_clean_warning"]])
        v = fits.HDUList([x.copy() for x in h]); v["PT"] = fits.BinTableHDU.from_columns(fits.ColDefs(cols) + part, header=pt.header, name="PT")
        v.writeto(src_dir / "partial.dap.fits")
        v = fits.HDUList([x.copy() for x in h]); d = v["NP_ELINES_I"].copy(); d.name = "FIRSTPASS_NP_ELINES_B_1_C02"; v.append(d)
        v.writeto(src_dir / "dupfp.dap.fits.gz")
        v = fits.HDUList([x.copy() for x in h]); d = v["NP_ELINES_I"].copy(); d.name = "BEST_ELINES_R_1_C02"; v.append(d)
        v.writeto(src_dir / "dupfg.dap.fits.gz")
        prim, pt_hdu = h[0].copy(), h["PT"].copy()
    nfib = len(refit_ids)
    perm = gen.permutation(nfib)
    first_ids = refit_ids[perm]

    def tagged(t, ncols, sfx, rows):
        keep = [c for c in t.colnames if c in ("id", "id_fib")] + [c for c in t.colnames if c not in ("id", "id_fib", "X_sq", "RMS")][:ncols]
        out = t[keep][rows]
        for c in keep:
            if c not in ("id", "id_fib"):
                out.rename_column(c, c + sfx)
        return out

    def first_product(path, dup=False):
        hl = [prim.copy(), pt_hdu.copy()]
        r1 = gen.permutation(nfib)
        sparse = np.sort(gen.choice(nfib, 30, replace=False))
        spec = [("NP_ELINES_B", "NP_ELINES_B_C02", 120, "_C02", r1), ("NP_ELINES_B2", "NP_ELINES_B_2_C02", 50, "_C02", sparse),
                ("PEK_ELINES_R", "PEK_ELINES_R_C03", 80, "_C03", gen.permutation(nfib)),
                ("BEST_ELINES_I", "BEST_ELINES_I_C03", 60, "_C03", sparse[::-1]),
                ("BEST_ELINES_R", "BEST_ELINES_R_2_C02", 40, "_C02", np.arange(nfib)),
                ("PEK_ELINES_I", "PEK_ELINES_I_SEC_C02", 10, "_C02", np.arange(5)),
                ("NP_ELINES_R", "NP_ELINES_X_C02", 10, "_C02", np.arange(5))]
        for srcname, name, nc, sfx, rows in spec:
            t = tagged(tabs[srcname], nc, sfx, rows)
            if dup and name == "NP_ELINES_B_C02":
                t["id"][1] = t["id"][0]
            hl.append(fits.BinTableHDU(t, name=name))
        fits.HDUList(hl).writeto(path)

    first_product(src_dir / "first.dap.fits.gz")
    first_product(src_dir / "firstdup.dap.fits", dup=True)

    with fits.open(f"{PRODUCT}.model.fits.gz") as m:
        mhdr = m[0].header.copy()
        full = m[0].data.copy()
    names = {mhdr[f"NAME{i}"]: i for i in range(full.shape[0])}
    NW = 1500
    small = fits.PrimaryHDU(full[:, :, :NW], header=mhdr)
    small.writeto(src_dir / "small.model.fits.gz")
    shutil.copyfile(f"{PRODUCT}.model.fits.gz", src_dir / "full.model.fits.gz")
    h2 = mhdr.copy(); h2["NAME9"] = "gas_model_best_C02"
    fits.PrimaryHDU(full[:, :, :NW], header=h2).writeto(src_dir / "hasc02.model.fits")
    # MODEL with ERROR and MASK extensions
    fits.HDUList([fits.PrimaryHDU(full[:, :, :NW], header=mhdr), fits.ImageHDU(np.abs(full[0, :, :NW]) * 0.1, name="ERROR"),
                  fits.ImageHDU((gen.random((nfib, NW)) < 0.05).astype(np.uint8), name="MASK")]).writeto(src_dir / "ext.model.fits.gz")

    def planes_first(nw, f64=False):
        obs = np.asarray(full[names["org_spec"], :, :nw], dtype=float)[perm] * gen.uniform(0.9, 1.1)
        obs[gen.random(obs.shape) < 0.002] = np.nan
        mw = full[names["gas_model_best"], :, :nw][perm].copy()
        return obs, (mw.astype(np.float64) * 1.0000001 if f64 else mw)

    def foreground(order_ok=True, unknown=False):
        out = {}
        for method, src, idfib in (("NP", "BEST", True), ("PEK", "PEK", False), ("BEST", "BEST", True)):
            t = Table()
            t["id"] = first_ids.copy() if order_ok or method != "PEK" else first_ids[::-1].copy()
            if idfib:
                t["id_fib"] = np.arange(nfib, dtype=np.int64)[perm] + 1000
            t["X_sq"] = gen.random(nfib)
            for band in "BRI":
                bt = tabs[f"{src}_ELINES_{band}"]
                idx = {k: i for i, k in enumerate(np.asarray(bt["id"], dtype=str))}
                rows = [idx[k] for k in first_ids]
                for c in [c for c in bt.colnames if c not in ("id", "id_fib", "X_sq", "RMS")][:25]:
                    t[c] = np.asarray(bt[c])[rows]
            t["fbound_flux_Halpha_6562.85"] = (gen.random(nfib) < 0.3).astype(np.int8)
            t["e_flux_[NII]_6583.45"] = MaskedColumn(gen.random(nfib), mask=gen.random(nfib) < 0.2)
            t["EW_[SII]_6716.44"] = gen.random(nfib).astype(np.float32)
            if unknown and method == "BEST":
                t["no_wavelength"] = gen.random(nfib)
            out[method] = t
        return out

    def pt_table(missing=None):
        t = Table()
        t["id"] = first_ids.copy()
        t["gaia_mw_star"] = gen.random(nfib) < 0.25
        t["cleaned"] = gen.random(nfib) < 0.5
        t["gaia_clean_warning"] = (gen.random(nfib) < 0.15).astype(np.int16)
        if missing:
            del t[missing]
        return t

    cases = []

    def case(label, first="first.dap.fits.gz", refit="refit.dap.fits.gz", model="small.model.fits.gz", comp=2, nw=NW,
             f64=False, prec=64, scale=1e16, hdr=None, fg=None, pt=None, ids=None, out_ext=None):
        cases.append(dict(label=label, first=first, refit=refit, model=model, comp=comp, nw=nw, f64=f64, prec=prec, scale=scale,
                          hdr=hdr, fg=fg if fg is not None else foreground(), pt=pt if pt is not None else pt_table(), ids=ids,
                          out_ext=out_ext))

    case("C02 64-bit gz, PT with second")
    case("C03 32-bit, PT without second, plain .fits", refit="nosecond.dap.fits", comp=3, prec=32, scale=3.7)
    case("Gaia flags already in PT, float64 mw_model (promotion)", refit="flags.dap.fits.gz", f64=True)
    case("PT: L and I flags in place, then rebuild (logical assignment lost)", refit="partial.dap.fits", prec=32)
    case("MODEL with ERROR and MASK", model="ext.model.fits.gz", comp=3)
    case("full-resolution MODEL", model="full.model.fits.gz", nw=full.shape[2])
    case("duplicate first-pass ids", first="firstdup.dap.fits")
    case("PT id sets differ", ids="drop")
    case("refit already has FIRSTPASS", refit="dupfp.dap.fits.gz")
    case("refit already has a foreground extension", refit="dupfg.dap.fits.gz", comp=3)
    case("foreground out of PT order", fg=foreground(order_ok=False))
    case("foreground column without wavelength", fg=foreground(unknown=True))
    case("missing PT flag", pt=pt_table("cleaned"))
    h = mhdr.copy(); h["CDELT1"] = 0.25
    case("MODEL grid differs", hdr=h)
    h = mhdr.copy(); h["BUNIT"] = "erg"
    case("MODEL unit differs", hdr=h)
    case("MODEL already contains gas_model_best_C02", model="hasc02.model.fits")

    code = [r"""
use lvmdap_rs::mw_archive::{archive_mw_component, PtInput, Plane};
use lvmdap_rs::fits_table::OutCol;
use std::path::Path;
fn rb(p:&str)->Vec<u8>{ std::fs::read(p).unwrap() }
fn f64s(p:&str)->Vec<f64>{ rb(p).chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect() }
fn f32s(p:&str)->Vec<f32>{ rb(p).chunks(4).map(|c| f32::from_ne_bytes(c.try_into().unwrap())).collect() }
fn i64s(p:&str)->Vec<i64>{ rb(p).chunks(8).map(|c| i64::from_ne_bytes(c.try_into().unwrap())).collect() }
fn i16s(p:&str)->Vec<i16>{ rb(p).chunks(2).map(|c| i16::from_ne_bytes(c.try_into().unwrap())).collect() }
fn bools(p:&str)->Vec<bool>{ rb(p).iter().map(|&b| b != 0).collect() }
fn txt(p:&str)->Vec<String>{ let s = String::from_utf8(rb(p)).unwrap(); if s.is_empty() { vec![] } else { s.split('\n').map(|x| x.to_string()).collect() } }
fn mk(p:&str)->Option<Vec<bool>>{ if Path::new(p).exists() { Some(bools(p)) } else { None } }
fn main(){
"""]
    for k, c in enumerate(cases):
        d = tmp / f"in{k}"; d.mkdir()
        obs, mw = planes_first(c["nw"], c["f64"])
        model_rows = gen.random(nfib) < 0.7
        pt = c["pt"]
        if c["ids"] == "drop":
            pt = pt.copy(); pt["id"][3] = "X-1"
        obs.tofile(d / "obs.bin"); np.ascontiguousarray(mw, dtype=mw.dtype.newbyteorder("=")).tofile(d / "mw.bin")
        model_rows.astype(np.uint8).tofile(d / "rows.bin")
        (d / "ids.txt").write_text("\n".join(np.asarray(pt["id"], dtype=str)))
        for n in ("gaia_mw_star", "cleaned", "gaia_clean_warning"):
            if n in pt.colnames:
                np.asarray(pt[n]).astype(np.uint8 if n != "gaia_clean_warning" else np.int16).tofile(d / f"{n}.bin")
        hdr = c["hdr"] if c["hdr"] is not None else mhdr
        fits.PrimaryHDU(header=hdr).writeto(d / "hdr.fits")
        fg_code = []
        for mi, (method, t) in enumerate(c["fg"].items()):
            cols = []
            for ci, name in enumerate(t.colnames):
                col = t[name]; base = f"{d}/fg{mi}_{ci}"
                mask = getattr(col, "mask", None)
                mlit = f'mk("{base}.m")'
                if mask is not None and np.any(mask):
                    np.asarray(mask).astype(np.uint8).tofile(base + ".m")
                arr = np.asarray(col.data if hasattr(col, "mask") else col)
                if arr.dtype.kind == "U":
                    Path(base).write_text("\n".join(arr.tolist()))
                    cols.append(f'({rs_str(name)}.to_string(), OutCol::TextW(txt("{base}"), {arr.dtype.itemsize // 4}))')
                    continue
                kinds = {"f8": ("F64", "f64s"), "f4": ("F32", "f32s"), "i8": ("I64", "i64s"), "i2": ("I16", "i16s"), "b1": ("Bool", "bools"), "i1": ("I8", None)}
                kind, rd = kinds[arr.dtype.kind + str(arr.dtype.itemsize)]
                np.ascontiguousarray(arr, dtype=arr.dtype.newbyteorder("=")).tofile(base)
                if kind == "I8":
                    cols.append(f'({rs_str(name)}.to_string(), OutCol::I8(rb("{base}").iter().map(|&b| b as i8).collect()))')
                else:
                    cols.append(f'({rs_str(name)}.to_string(), OutCol::{kind}({rd}("{base}"), {mlit}))')
            fg_code.append(f'({rs_str(method)}.to_string(), vec![{", ".join(cols)}])')
        for side in ("py", "rs"):
            o = tmp / f"{side}{k}"; o.mkdir()
            ext = ".fits.gz" if c["refit"].endswith(".gz") else ".fits"
            shutil.copyfile(src_dir / c["refit"], o / f"lv.dap{ext}")
            mext = ".fits.gz" if c["model"].endswith(".gz") else ".fits"
            shutil.copyfile(src_dir / c["model"], o / f"lv.model{mext}")
            c["dap_out"], c["model_out"] = f"lv.dap{ext}", f"lv.model{mext}"
        try:
            g["archive_mw_component"](src_dir / c["first"], tmp / f"py{k}" / c["dap_out"], tmp / f"py{k}" / c["model_out"], c["comp"], pt,
                                      obs, mw, model_rows, hdr, c["fg"], c["prec"], c["scale"])
            want = "@@OK"
        except Exception as e:
            want = f"@@E {type(e).__name__}: {e}"
        c["want"] = want
        mwk = "F64(f64s" if mw.dtype.itemsize == 8 else "F32(f32s"
        flag = lambda n, f: f'if Path::new("{d}/{n}.bin").exists() {{ Some({f}("{d}/{n}.bin")) }} else {{ None }}'
        code.append(f"""{{ println!("@@CASE");
 let pt = PtInput {{ id: txt("{d}/ids.txt"), gaia_mw_star: {flag("gaia_mw_star", "bools")}, cleaned: {flag("cleaned", "bools")}, gaia_clean_warning: {flag("gaia_clean_warning", "i16s")} }};
 let hdr = lvmdap_rs::pyfits::read_hdus_raw(Path::new("{d}/hdr.fits")).unwrap().remove(0).0;
 let fg: Vec<(String, Vec<(String, OutCol)>)> = vec![{", ".join(fg_code)}];
 let r = archive_mw_component(Path::new("{src_dir / c['first']}"), Path::new("{tmp}/rs{k}/{c['dap_out']}"), Path::new("{tmp}/rs{k}/{c['model_out']}"), {c['comp']}, &pt,
   &f64s("{d}/obs.bin"), &Plane::{mwk}("{d}/mw.bin")), {c['nw']}, &bools("{d}/rows.bin"), &hdr, &fg, {c['prec']}, {float(c['scale'])!r}_f64, 1.8e9);
 match r {{ Ok(()) => println!("@@OK"), Err(x) => println!("@@E {{x}}") }} }}
""")
    code.append('println!("@@END"); }')
    with native_driver(None, "".join(code)) as run:
        out = run(b"").decode()
    blocks = out.split("@@CASE")[1:]
    assert len(blocks) == len(cases)
    nbad = nfile = 0
    for k, (blk, c) in enumerate(zip(blocks, cases)):
        got = [l for l in blk.split("@@END")[0].splitlines() if l.startswith("@@")][0]
        ok = got == c["want"]
        note = ""
        for f in ("dap_out", "model_out"):
            a, b = stream(tmp / f"rs{k}" / c[f]), stream(tmp / f"py{k}" / c[f])
            same = a == b
            if not same:
                x, y = a[1], b[1]
                i = next((i for i in range(min(len(x), len(y))) if x[i] != y[i]), None)
                note += f" {f} differs ({a[0]}/{b[0]}, sizes {len(x)}/{len(y)}, first byte {i}: rs {x[i-40:i+40] if i is not None else b''!r} py {y[i-40:i+40] if i is not None else b''!r})"
            ok &= same
            nfile += same and got == "@@OK"
        print(f"case {k} {c['label']}: {'ok' if ok else 'DIFF'} {c['want'][:150]}{note}")
        if got != c["want"]:
            print(f"   rs {got}\n   py {c['want']}")
        nbad += not ok
    shutil.rmtree(tmp, ignore_errors=True)
    assert nbad == 0, f"{nbad} mismatches"
    print(f"dap_clean_st_mw.archive_mw_component: {len(cases)} cases on the real 6109 two-component product; "
          f"{nfile} output files identical (decompressed stream for .gz); exceptions identical")


if __name__ == "__main__":
    main()
