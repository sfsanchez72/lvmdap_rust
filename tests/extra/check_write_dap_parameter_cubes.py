"""Replay of the Rust port of lvmdap.cube_io.write_dap_parameter_cubes against the pinned reference.

Inputs:
- an LVMCUBE reconstructed by the pinned lvm-dap-3dcube-gen from binned SFrame 6109, and its PT from the pinned
  load_3dcubegen_cube;
- parameter tables taken from a real production DAP product (RSP, COEFFS, NP_ELINES_B/R/I; PM_ELINES in its own set), re-keyed to
  the cube spaxel ids. NP_ELINES_R_SEC is a sparse 60 % subset of NP_ELINES_R, units are kept, masks are filled;
- the product's primary header and INFO table, synthetic AVG_PARAM_STATS/AVG_EL_FIT_QA, GAIA_* and step-3 tables,
  and a random bad-pixel mask.
Both sides read the same staged FITS inputs.

Cases: full and compact profiles; precision 64 and 32; plain and .gz destinations; MWRESULT present; no primary
header. Error paths: duplicate PT ids, PT outside the cube, duplicate spaxels, an unknown secondary id, a bad-mask
shape, and a missing source cube.

Compared: the decompressed FITS byte stream (every header card and data byte), or the exception class and message.
The .gz container bytes are not compared, because Python's gzip header records a random temporary file name.

usage: python3 check_write_dap_parameter_cubes.py REF BIN_ROOT DAP_PRODUCT.dap.fits.gz
"""
import contextlib
import glob
import gzip
import io
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver  # noqa: E402

DRIVER = r'''
use std::io::{BufRead, Write};
use lvmdap_rs::cube_write::{write_dap_parameter_cubes, CubeProducts, UTable};
use lvmdap_rs::fits_table::OutCol;
use lvmdap_rs::pt_tables::GCol;
use lvmdap_rs::pyfits::{read_hdus_raw, Header, Value};
use lvmdap_rs::strong_priority::{MCol, MData, MTable};
use std::path::Path;

fn trimmed(h: &Header, raw: &[u8]) -> Vec<u8> {
    let i = |k: &str| match h.get(k) { Some(Value::Int(v)) => *v as usize, _ => 0 };
    let n = if i("NAXIS") == 0 { 0 } else { (1..=i("NAXIS")).map(|a| i(&format!("NAXIS{a}"))).product::<usize>() * (i("BITPIX") as i64).unsigned_abs() as usize / 8 + i("PCOUNT") };
    raw[..n.min(raw.len())].to_vec()
}
fn units(h: &Header) -> Vec<(String, String)> {
    let n = match h.get("TFIELDS") { Some(Value::Int(v)) => *v as usize, _ => 0 };
    (1..=n).filter_map(|j| match (h.get(&format!("TTYPE{j}")), h.get(&format!("TUNIT{j}"))) {
        (Some(Value::Str(t)), Some(Value::Str(u))) => Some((t.trim_end().to_string(), u.trim_end().to_string())), _ => None }).collect()
}
fn table(h: &Header, raw: &[u8]) -> Vec<(String, GCol)> { lvmdap_rs::pt_tables::read_bintable(h, raw, "t").unwrap() }
fn utable(h: &Header, raw: &[u8]) -> UTable {
    let u = units(h);
    table(h, raw).into_iter().map(|(n, c)| {
        let o = match c {
            GCol::Int(v, ">i4") => OutCol::I32(v.iter().map(|&x| x as i32).collect(), None),
            GCol::Int(v, ">i2") => OutCol::I16(v.iter().map(|&x| x as i16).collect(), None),
            GCol::Int(v, "uint8") => OutCol::U8(v.iter().map(|&x| x as u8).collect(), None),
            GCol::Int(v, _) => OutCol::I64(v, None),
            GCol::Bool(v) => OutCol::Bool(v, None),
            GCol::F32(v, _) => OutCol::F32(v, None),
            GCol::F64(v, _) => OutCol::F64(v, None),
            GCol::Str(v, w) => OutCol::TextW(v, w),
        };
        let unit = u.iter().find(|(k, _)| *k == n).map(|(_, v)| v.clone());
        (n, o, unit)
    }).collect()
}
fn mtable(h: &Header, raw: &[u8]) -> MTable {
    let cols: Vec<MCol> = table(h, raw).into_iter().map(|(n, c)| {
        let data = match c {
            GCol::Int(v, _) => MData::I64(v), GCol::Bool(v) => MData::Bool(v), GCol::F32(v, _) => MData::F32(v),
            GCol::F64(v, _) => MData::F64(v), GCol::Str(v, _) => MData::Str(v),
        };
        // Table.read(mask_invalid=True): NaN floats and empty strings are masked
        let mask: Vec<bool> = match &data { MData::F32(v) => v.iter().map(|x| x.is_nan()).collect(), MData::F64(v) => v.iter().map(|x| x.is_nan()).collect(),
                                            MData::Str(v) => v.iter().map(|x| x.is_empty()).collect(), _ => vec![] };
        MCol { name: n, data, mask: if mask.iter().any(|&m| m) { Some(mask) } else { None } }
    }).collect();
    MTable { len: cols.first().map(|c| match &c.data { MData::I64(v) => v.len(), MData::Bool(v) => v.len(), MData::F32(v) => v.len(),
                                                         MData::F64(v) => v.len(), MData::Str(v) => v.len() }).unwrap_or(0), cols }
}
fn hdus(p: &str) -> Vec<(Header, Vec<u8>)> {
    if p == "-" { return vec![]; }
    read_hdus_raw(Path::new(p)).unwrap().into_iter().skip(1).map(|(h, r)| { let t = trimmed(&h, &r); (h, t) }).collect()
}
fn name(h: &Header) -> String { match h.get("EXTNAME") { Some(Value::Str(s)) => s.trim_end().to_string(), _ => String::new() } }
fn main() {
    for l in std::io::stdin().lock().lines() {
        let l = l.unwrap();
        let a: Vec<&str> = l.split('\t').collect();
        let side = std::fs::read_to_string(format!("{}.units", a[2])).unwrap();
        let tabs: Vec<(String, MTable, Vec<(String, String)>)> = hdus(a[2]).iter().map(|(h, r)| {
            let n = name(h);
            let u = side.lines().filter_map(|l| { let f: Vec<&str> = l.split('\t').collect(); (f[0] == n).then(|| (f[1].to_string(), f[2].to_string())) }).collect();
            (n, mtable(h, r), u)
        }).collect();
        let pt = { let x = hdus(a[3]); utable(&x[0].0, &x[0].1) };
        let primary = if a[4] == "-" { None } else { Some(read_hdus_raw(Path::new(a[4])).unwrap().remove(0).0) };
        let info = hdus(a[5]).into_iter().next();
        let avg = hdus(a[6]);
        let ps = avg.iter().find(|h| name(&h.0) == "AVG_PARAM_STATS").map(|(h, r)| utable(h, r));
        let qa = avg.iter().find(|h| name(&h.0) == "AVG_EL_FIT_QA").map(|(h, r)| utable(h, r));
        let bad: Option<(Vec<bool>, usize)> = if a[7] == "-" { None } else {
            let x = read_hdus_raw(Path::new(a[7])).unwrap().remove(0);
            let nw = match x.0.get("NAXIS1") { Some(Value::Int(v)) => *v as usize, _ => 0 };
            let n = match x.0.get("NAXIS2") { Some(Value::Int(v)) => *v as usize, _ => 0 };
            Some((x.1[..n * nw].iter().map(|&b| b != 0).collect(), n))
        };
        let gaia = hdus(a[10]); let step3 = hdus(a[11]);
        // Table.read meta: every non-structural header card, here EXTNAME of the staged HDU
        let meta = |p: &str, ext: &str| -> Vec<(String, Value)> { if p == "-" { vec![] } else { vec![("EXTNAME".to_string(), Value::Str(ext.to_string()))] } };
        let (ptm, psm, qam) = (meta(a[3], "PT"), meta(a[6], "AVG_PARAM_STATS"), meta(a[6], "AVG_EL_FIT_QA"));
        let p = CubeProducts { pt_meta: &ptm, avg_param_stats_meta: &psm, avg_el_fit_qa_meta: &qam, pt: &pt, tables: &tabs, primary_header: primary.as_ref(), info: info.as_ref(), avg_param_stats: ps.as_ref(),
                               avg_el_fit_qa: qa.as_ref(), bad_pixel_mask: bad.as_ref().map(|(b, n)| (b.as_slice(), *n)),
                               gaia_hdus: &gaia, step3_hdus: &step3 };
        match write_dap_parameter_cubes(Path::new(a[0]), Path::new(a[1]), &p, a[8].parse().unwrap(), a[9], 0.0) {
            Ok(_) => println!("OK"),
            Err(e) => println!("ERR\t{}", e.replace('\n', " ")),
        }
        std::io::stdout().flush().unwrap();
    }
}
'''


def stage(ref, root, product, tmp):
    sys.path.insert(0, str(ref))
    from lvmdap._cmdline.cube_gen import main as cube_gen
    from lvmdap.cube_io import load_3dcubegen_cube
    frame = next(f for f in sorted(glob.glob(str(root / "*/*/*/lvmSFrame-bin-*.fits"))) if "6109" in Path(f).name)
    full = tmp / "cube_full.fits"
    with contextlib.redirect_stdout(io.StringIO()):
        cube_gen([frame, "--output", str(full)])
    with fits.open(full) as h:      # a 60-pixel wavelength crop keeps the inputs small (the writer reads headers only)
        hl = fits.HDUList([fits.PrimaryHDU(header=h[0].header.copy())] +
                          [fits.ImageHDU(np.array(x.data[:60]), header=x.header.copy(), name=x.name) if x.data is not None and x.data.ndim == 3
                           else fits.ImageHDU(np.array(x.data[:60]), header=x.header.copy(), name=x.name) if x.name == "WAVE" else x.copy()
                           for x in h[1:]])
        hl.writeto(tmp / "cube.fits")
    full.unlink()
    with contextlib.redirect_stdout(io.StringIO()):
        r = load_3dcubegen_cube(tmp / "cube.fits")
    pt = r[6]
    fits.BinTableHDU(pt, name="PT").writeto(tmp / "pt.fits")
    with fits.open(product) as h:
        dap_ids = [str(x).strip() for x in h["PT"].data["id"]]
        primary = h[0].header.copy()
        info = h["INFO"].copy() if "INFO" in h else None
        names = [x.name for x in h[1:] if x.name in ("RSP", "COEFFS", "NP_ELINES_B", "NP_ELINES_R", "NP_ELINES_I", "PM_ELINES")]
        raw = {n: Table.read(h[n]) for n in names}
    m = dict(zip(dap_ids, [str(x) for x in pt["id"]]))
    rng = np.random.default_rng(6109)
    tables = []
    for n in names:
        t = raw[n]
        t = t.filled() if t.has_masked_columns else t
        keep = np.array([str(x).strip() in m for x in t["id"]])
        t = t[keep]
        t["id"] = [m[str(x).strip()] for x in t["id"]]
        tables.append(fits.BinTableHDU(t, name=n))
        if n == "NP_ELINES_R":      # a sparse secondary component built from the real rows
            tables.append(fits.BinTableHDU(t[rng.random(len(t)) < 0.6], name="NP_ELINES_R_SEC"))
    plain = [x for x in tables if x.name != "PM_ELINES"]
    fits.HDUList([fits.PrimaryHDU()] + plain).writeto(tmp / "tables.fits")
    fits.HDUList([fits.PrimaryHDU()] + [x.copy() for x in tables]).writeto(tmp / "tables_pm.fits")
    tables = plain
    nounit = []
    for x in tables:
        y = x.copy()
        for j in range(1, int(y.header["TFIELDS"]) + 1):
            y.header.remove(f"TUNIT{j}", ignore_missing=True)
        nounit.append(y)
    fits.HDUList([fits.PrimaryHDU()] + nounit).writeto(tmp / "tables_nounit.fits")
    fits.PrimaryHDU(header=primary).writeto(tmp / "prim.fits")
    p2 = primary.copy(); p2["MWRESULT"] = 1
    fits.PrimaryHDU(header=p2).writeto(tmp / "prim_mw.fits")
    if info is not None:
        fits.HDUList([fits.PrimaryHDU(), info]).writeto(tmp / "info.fits")
    src = np.array(["NP", "PM", "NP", "RSP", "NP", "NP"]); par = np.array(["flux_Ha", "flux_Hb", "X_sq_b", "RMS_x", "vel_seq", "disp"])
    ps = Table(dict(source=src, parameter=par, mean=rng.normal(size=6), median=rng.normal(size=6).astype(np.float32), n=np.arange(6)))
    ps["mean"].unit = "km/s"
    qa = Table(dict(group=np.array(["B", "R"]), chi2=rng.normal(size=2), n=np.array([3, 4], dtype=np.int32)))
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(ps, name="AVG_PARAM_STATS"), fits.BinTableHDU(qa, name="AVG_EL_FIT_QA")]).writeto(tmp / "avg.fits")
    g = lambda n: fits.BinTableHDU(Table(dict(id=np.arange(4), x=rng.normal(size=4), y=rng.normal(size=4).astype(np.float32))), name=n)
    fits.HDUList([fits.PrimaryHDU(), g("GAIA_FIBER"), g("GAIA_PT"), g("GAIA_OTHER")]).writeto(tmp / "gaia.fits")
    fits.HDUList([fits.PrimaryHDU(), g("FORCED_SEC"), g("STEP3_EXTRA")]).writeto(tmp / "step3.fits")
    bad = (rng.random((len(pt), 60)) < 0.1).astype(np.uint8)
    fits.PrimaryHDU(bad).writeto(tmp / "bad.fits")
    fits.PrimaryHDU(bad[:-1]).writeto(tmp / "bad_short.fits")
    # PT error variants
    def pt_variant(name, edit):
        t = Table.read(tmp / "pt.fits"); edit(t); fits.BinTableHDU(t, name="PT").writeto(tmp / name)
    pt_variant("pt_dupid.fits", lambda t: t["id"].__setitem__(1, t["id"][0]))
    pt_variant("pt_out.fits", lambda t: t["xpix"].__setitem__(2, 39))
    pt_variant("pt_dupxy.fits", lambda t: (t["xpix"].__setitem__(1, t["xpix"][0]), t["ypix"].__setitem__(1, t["ypix"][0])))
    with fits.open(tmp / "tables.fits") as h:
        hl = fits.HDUList([fits.PrimaryHDU()] + [x.copy() for x in h[1:]])
        hl["NP_ELINES_R_SEC"].data["id"][0] = "999999"
        hl.writeto(tmp / "tables_badid.fits")
        hl["NP_ELINES_R_SEC"].data["id"][0] = hl["NP_ELINES_R_SEC"].data["id"][1]
        hl.writeto(tmp / "tables_dupsec.fits")
    for n in ("tables.fits", "tables_nounit.fits", "tables_badid.fits", "tables_pm.fits", "tables_dupsec.fits"):
        write_units(tmp / n)
    return info is not None


def write_units(path):
    """`str(column.unit)` of every column with a unit, as Table.read gives it (the Rust API takes these strings)."""
    with fits.open(path) as h, open(str(path) + ".units", "w") as out:
        for x in h[1:]:
            t = Table.read(x)
            for c in t.colnames:
                if t[c].unit is not None:
                    out.write(f"{x.name}\t{c}\t{t[c].unit}\n")


def reference(ref, a):
    sys.path.insert(0, str(ref))
    from lvmdap.cube_io import write_dap_parameter_cubes
    out, cube, tabs, ptf, prim, info, avg, bad, prec, prof, gaia, step3 = a
    try:
        with fits.open(tabs) as h:
            tables = {x.name: Table.read(x) for x in h[1:]}
        pt = Table.read(ptf)
        assert list(pt.meta) == ["EXTNAME"], pt.meta          # the Rust driver passes exactly this meta
        kw = dict(primary_header=None if prim == "-" else fits.getheader(prim), output_precision=int(prec), output_profile=prof)
        hl = []
        if info != "-":
            hi = fits.open(info); hl.append(hi); kw["info"] = hi[1]
        if avg != "-":
            ha = fits.open(avg); hl.append(ha); kw["avg_param_stats"] = Table.read(ha["AVG_PARAM_STATS"]); kw["avg_el_fit_qa"] = Table.read(ha["AVG_EL_FIT_QA"])
            assert all(list(kw[k].meta) == ["EXTNAME"] for k in ("avg_param_stats", "avg_el_fit_qa"))
        if bad != "-":
            kw["bad_pixel_mask"] = fits.getdata(bad).astype(bool)
        if gaia != "-":
            hg = fits.open(gaia); hl.append(hg); kw["gaia_hdus"] = list(hg[1:])
        if step3 != "-":
            hs = fits.open(step3); hl.append(hs); kw["step3_hdus"] = list(hs[1:])
        with contextlib.redirect_stdout(io.StringIO()):
            write_dap_parameter_cubes(out, cube, pt, tables, **kw)
        for x in hl:
            x.close()
    except Exception as exc:  # noqa: BLE001
        return f"ERR\t{type(exc).__name__}: {exc}"
    return "OK"


def read_fits_bytes(p):
    b = Path(p).read_bytes()
    return gzip.decompress(b) if str(p).endswith(".gz") else b


def main():
    ref, root, product = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    if not glob.glob(str(root / "*/*/*/lvmSFrame-bin-*6109*.fits")) or not product.is_file():
        raise SystemExit("FAIL: binned SFrame 6109 or DAP product not found")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        has_info = stage(ref, root, product, tmp)
        t = lambda n: str(tmp / n)
        info = t("info.fits") if has_info else "-"
        base = [t("cube.fits"), t("tables.fits"), t("pt.fits"), t("prim.fits"), info, t("avg.fits"), t("bad.fits"), "64", "full", t("gaia.fits"), t("step3.fits")]
        def case(name, **ch):
            a = list(base)
            keys = ["cube", "tables", "pt", "prim", "info", "avg", "bad", "prec", "prof", "gaia", "step3"]
            for k, v in ch.items():
                a[keys.index(k)] = v
            return [name] + a
        cases = [case("full64.fits"), case("full32.fits.gz", prec="32"), case("noprim.fits", prim="-", info="-", avg="-", bad="-", gaia="-", step3="-"),
                 case("compact64.fits", prof="compact"),
                 case("compact32.fits.gz", prof="compact", prec="32", tables=t("tables_nounit.fits")),
                 case("mw_full.fits", prim=t("prim_mw.fits")), case("mw_compact.fits", prim=t("prim_mw.fits"), prof="compact", tables=t("tables_nounit.fits")),
                 case("e_dupid.fits", pt=t("pt_dupid.fits")), case("e_out.fits", pt=t("pt_out.fits")), case("e_dupxy.fits", pt=t("pt_dupxy.fits")),
                 case("e_badid.fits", tables=t("tables_badid.fits")), case("e_dupsec.fits", tables=t("tables_dupsec.fits")), case("e_badmask.fits", bad=t("bad_short.fits")),
                 case("e_nocube.fits", cube=t("missing.fits")), case("e_pm_full.fits", tables=t("tables_pm.fits")),
                 case("pm_compact.fits", tables=t("tables_pm.fits"), prof="compact")]
        lines = []
        for c in cases:
            lines.append("\t".join([str(tmp / ("rs_" + c[0]))] + c[1:]))
        with native_driver(None, DRIVER) as drv:
            outs = drv(("\n".join(lines) + "\n").encode()).decode().splitlines()
        same = values = 0
        for c, rs in zip(cases, outs):
            py = reference(ref, [str(tmp / ("py_" + c[0]))] + c[1:])
            if py.startswith("ERR") or rs.startswith("ERR"):
                if py != rs:
                    raise SystemExit(f"FAIL {c[0]}: Python {py!r} Rust {rs!r}")
                print(f"same-err {c[0]}: {py[4:]}")
                same += 1
                continue
            a, b = read_fits_bytes(tmp / ("py_" + c[0])), read_fits_bytes(tmp / ("rs_" + c[0]))
            if a != b:
                i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
                raise SystemExit(f"FAIL {c[0]}: FITS bytes differ at {i} (sizes {len(a)} / {len(b)}):\n"
                                 f"Python {a[i - i % 80:i - i % 80 + 160]!r}\nRust   {b[i - i % 80:i - i % 80 + 160]!r}")
            with fits.open(io.BytesIO(a)) as h:
                print(f"same     {c[0]}: {len(a)} bytes, {len(h)} HDUs: {','.join(x.name for x in h[1:])}")
            same += 1
            values += len(a)
        print(f"write_dap_parameter_cubes: {same} of {len(cases)} cases identical, {values} FITS bytes compared")
        if same != len(cases) or values == 0:
            raise SystemExit("FAIL: incomplete replay")


if __name__ == "__main__":
    main()
