"""Replay of the Rust ports of lvmdap.dap_tools.read_RSS_PT and read_MaStar_PT against the pinned reference.

Inputs are built from a real binned SFrame's SLITMAP, which supplies all its columns: text targettype, int
fiberid/fibstatus, float ra/dec/xpmm/ypmm and the rest. They are written as a `PT` extension (read_RSS_PT) and as a
`CATALOGUE` extension with ID/RA/DEC (read_MaStar_PT). Python and Rust read the same files. Variants:
- read_RSS_PT: with and without a `fiberid` column (the try/except branch); `id` as int, float, text and logical;
  pre-existing `mask`/`exposure` columns (replaced in place); a lower-case EXTNAME; slices and exposures;
- read_MaStar_PT: `ID` as int64/int16/uint8/float32/float64/text/logical; pre-existing `ra`/`dec`/`id` columns;
- errors: a missing file, a missing extension, missing id/ID/RA/DEC columns.
Empty tables are refused by the port (listed refusal).
Compared: column names and order, dtypes, and every value (floats as bit patterns), or the exception class.

usage: python3 check_read_pt_tables.py REF BINNED_SFRAME.fits
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference  # noqa: E402

DRIVER = r'''
use std::io::BufRead;
use lvmdap_rs::pt_tables::{GCol, read_mastar_pt, read_rss_pt};
fn main() {
    for l in std::io::stdin().lock().lines() {
        let l = l.unwrap();
        let a: Vec<&str> = l.split('\t').collect();
        let ny = if a[3] == "-" { None } else { Some((a[3].parse().unwrap(), a[4].parse().unwrap())) };
        let p = std::path::Path::new(a[1]);
        let r = if a[0] == "rss" { read_rss_pt(p, a[2].parse().unwrap(), ny) } else { read_mastar_pt(p, a[2].parse().unwrap(), ny) };
        match r {
            Ok(t) => {
                let cols: Vec<String> = t.iter().map(|(k, c)| {
                    let vals: Vec<String> = match c {
                        GCol::Int(v, _) => v.iter().map(|x| x.to_string()).collect(),
                        GCol::Bool(v) => v.iter().map(|x| (*x as u8).to_string()).collect(),
                        GCol::F32(v, _) => v.iter().map(|x| format!("{:08x}", x.to_bits())).collect(),
                        GCol::F64(v, _) => v.iter().map(|x| format!("{:016x}", x.to_bits())).collect(),
                        GCol::Str(v, _) => v.clone(),
                    };
                    format!("{k}|{}|{}", c.dtype(), vals.join(","))
                }).collect();
                println!("OK\x1e{}", cols.join("\x1e"));
            }
            Err(e) => println!("ERR\x1e{}", e.split(':').next().unwrap()),
        }
    }
}
'''


def summarise(tab):
    out = []
    for k in tab.colnames:
        a = np.asarray(tab[k])
        dt = str(a.dtype)
        if a.dtype.kind in "fiu":
            a = a.astype(a.dtype.newbyteorder("="))
        if a.dtype.kind == "f":
            vals = [f"{v:08x}" if a.dtype.itemsize == 4 else f"{v:016x}" for v in a.view(np.uint32 if a.dtype.itemsize == 4 else np.uint64)]
        elif a.dtype.kind == "b":
            vals = [str(int(v)) for v in a]
        elif a.dtype.kind in "iu":
            vals = [str(int(v)) for v in a]
        else:
            vals = [str(v) for v in a]
        out.append(f"{k}|{dt}|{','.join(vals)}")
    return "OK\x1e" + "\x1e".join(out)


def main():
    ref, frame = sys.argv[1], sys.argv[2]
    ns = reference(ref, "lvmdap/dap_tools.py", {"read_RSS_PT", "read_MaStar_PT"}, {"np": np, "fits": fits, "Table": Table})
    with fits.open(frame) as h:
        sm = h["SLITMAP"]
        base = [c for c in sm.columns if c.format[-1] in "KJIBLEDA" and (c.format[-1] == "A" or c.format.rstrip("KJIBLED") in ("", "1"))]
        data = sm.data
        cols = {c.name: fits.Column(c.name, format=c.format, array=np.array(data[c.name])) for c in base}
        expnum = int(h[0].header["EXPOSURE"])
    n = len(data)
    print(f"frame {Path(frame).name}: SLITMAP {n} rows, columns used {[c.name + ':' + c.format for c in base]}")
    fid = np.array(data["fiberid"])
    with tempfile.TemporaryDirectory() as tmp:
        def make(name, columns, extname):
            p = Path(tmp) / f"{name}.fits"
            hdus = [fits.PrimaryHDU()]
            if columns is not None:
                hdus.append(fits.BinTableHDU.from_columns(columns, name=extname))
            fits.HDUList(hdus).writeto(p)
            return str(p)

        others = [c for k, c in cols.items() if k not in ("fiberid", "ra", "dec")]
        sl = [cols["fiberid"], cols["ra"], cols["dec"], *others]
        idc = lambda fmt, arr: fits.Column("id", format=fmt, array=arr)  # noqa: E731
        rss = {
            "rss_fiberid": make("rss_fiberid", [idc("K", fid + 1000), *sl], "PT"),
            "rss_nofiberid": make("rss_nofiberid", [idc("K", fid + 1000), cols["ra"], cols["dec"], *others], "PT"),
            "rss_floatid": make("rss_floatid", [idc("E", (fid / 3).astype(np.float32)), cols["ra"], cols["dec"]], "PT"),
            "rss_textid": make("rss_textid", [idc("6A", np.array([f"f{i}" for i in fid])), *sl], "PT"),
            "rss_boolid": make("rss_boolid", [idc("L", fid % 2 == 0), cols["ra"]], "PT"),
            "rss_premask": make("rss_premask", [fits.Column("exposure", format="E", array=np.zeros(n, np.float32)), idc("J", fid),
                                                fits.Column("mask", format="I", array=np.zeros(n, np.int16)), *sl], "PT"),
            "rss_lower": make("rss_lower", [idc("K", fid), *sl], "pt"),
            "rss_noid": make("rss_noid", sl, "PT"), "rss_noext": make("rss_noext", sl, "SLITMAP"),
            "rss_empty": make("rss_empty", [fits.Column("id", format="K", array=np.zeros(0, np.int64))], "PT"),
            "missing": str(Path(tmp) / "missing.fits"),
        }
        cat = lambda idcol, extra=(), drop=(): [idcol] + [fits.Column(k.upper(), format=cols[k].format, array=np.array(data[k]))  # noqa: E731
                                                    for k in ("ra", "dec") if k.upper() not in drop] + list(extra) + others
        mastar = {
            "m_K": make("m_K", cat(fits.Column("ID", format="K", array=fid)), "CATALOGUE"),
            "m_I": make("m_I", cat(fits.Column("ID", format="I", array=fid.astype(np.int16))), "CATALOGUE"),
            "m_B": make("m_B", cat(fits.Column("ID", format="B", array=(fid % 256).astype(np.uint8))), "CATALOGUE"),
            "m_E": make("m_E", cat(fits.Column("ID", format="E", array=(fid / 7).astype(np.float32))), "CATALOGUE"),
            "m_D": make("m_D", cat(fits.Column("ID", format="D", array=np.r_[fid[:-3] / 7, 1e20, np.nan, -0.0])), "CATALOGUE"),
            "m_A": make("m_A", cat(fits.Column("ID", format="5A", array=np.array([f"s{i}" for i in fid]))), "CATALOGUE"),
            "m_L": make("m_L", cat(fits.Column("ID", format="L", array=fid % 3 == 0)), "CATALOGUE"),
            "m_pre": make("m_pre", cat(fits.Column("ID", format="K", array=fid), extra=[cols["ra"], cols["dec"], idc("J", fid)]), "CATALOGUE"),
            "m_lower": make("m_lower", cat(fits.Column("ID", format="K", array=fid)), "catalogue"),
            "m_noID": make("m_noID", cat(fits.Column("Id", format="K", array=fid)), "CATALOGUE"),
            "m_noRA": make("m_noRA", cat(fits.Column("ID", format="K", array=fid), drop=("RA",)), "CATALOGUE"),
            "m_noDEC": make("m_noDEC", cat(fits.Column("ID", format="K", array=fid), drop=("DEC",)), "CATALOGUE"),
            "m_noext": make("m_noext", cat(fits.Column("ID", format="K", array=fid)), "PT"),
            "m_empty": make("m_empty", [fits.Column("ID", format="K", array=np.zeros(0, np.int64))], "CATALOGUE"),
            "missing": str(Path(tmp) / "missing.fits"),
        }
        cases = [("rss", k, 666, None) for k in rss] + [("mastar", k, 666, None) for k in mastar]
        for ny in ((0, 10), (-5, 500), (50, 10), (3, -3)):
            cases += [("rss", "rss_fiberid", expnum, ny), ("rss", "rss_nofiberid", 666, ny), ("mastar", "m_E", expnum, ny)]
        cases += [("rss", "rss_nofiberid", -1, None), ("mastar", "m_K", 123456789, (0, 4))]
        refusals = {"rss_empty", "m_empty"}
        want = []
        for kind, name, expo, ny in cases:
            path = (rss if kind == "rss" else mastar)[name]
            try:
                if kind == "rss":
                    t = ns["read_RSS_PT"](path, ny_range=list(ny) if ny else None, exposure=expo)
                else:
                    t = ns["read_MaStar_PT"](path, None, ny_range=list(ny) if ny else None, exposure=expo)
                want.append(summarise(t))
            except Exception as e:  # noqa: BLE001
                want.append(f"ERR\x1e{type(e).__name__}")
        lines = [f"{kind}\t{(rss if kind == 'rss' else mastar)[nm]}\t{ex}\t{'-' if ny is None else ny[0]}\t{'-' if ny is None else ny[1]}"
                 for kind, nm, ex, ny in cases]
        with native_driver(None, DRIVER) as run:
            got = run(("\n".join(lines) + "\n").encode()).decode().split("\n")[:-1]
    bad = refused = 0
    for (kind, name, expo, ny), w, g in zip(cases, want, got):
        if g != w and name in refusals and g == "ERR\x1eUnsupported":
            refused += 1
            print(f"  {kind} {name}: listed refusal (Python: {w.split(chr(30))[0]})")
            continue
        ok = g == w
        bad += not ok
        f = w.split("\x1e")
        desc = f[1] if f[0] == "ERR" else " ".join(c.split("|")[0] + ":" + c.split("|")[1] for c in f[1:])[:150]
        print(f"  {kind} {name} exp={expo} ny={ny}: {'ok' if ok else 'MISMATCH'} {desc}")
        if not ok:
            wc, gc = w.split("\x1e"), g.split("\x1e")
            for a, b in zip(wc, gc):
                if a != b:
                    print("    py", a[:240], "\n    rs", b[:240])
                    break
            else:
                print("    lengths", len(wc), len(gc))
    print(f"read_RSS_PT/read_MaStar_PT: {len(cases)} cases on a {n}-row real SLITMAP; columns, dtypes and values "
          f"identical except {refused} listed refusals; mismatches {bad}")
    sys.exit(1 if bad or len(got) != len(cases) else 0)


if __name__ == "__main__":
    main()
