"""Byte-for-byte comparison of src/fits_table.rs with astropy 7.2: BinTableHDU(Table) for every column type LVM-DAP
writes (masked and unmasked), and dap_core.split_fits_emission_hdus on NP/PM emission tables measured on the real
m_lvmSCFrame-00006109 fibres (real LVM catalogue names, int8 fbound flags), including its error paths."""
import io
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table, MaskedColumn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_dap_stats import lit, rs_str
from check_best_lines import make_tables


def rs_mask(c):
    m = getattr(c, "mask", None)
    if not isinstance(c, MaskedColumn):
        return "None"
    return "Some(vec![" + ",".join("true" if b else "false" for b in np.asarray(m)) + "])"


def rs_outcol(c):
    k, d = c.dtype.kind, np.asarray(c.data if hasattr(c, "data") else c)
    if c.ndim == 2:
        return f"OutCol::F64Vec(vec![{','.join(lit(x) for x in d.ravel())}], {d.shape[1]})"
    if k == "U":
        return f"OutCol::Text(vec![{','.join(rs_str(str(x)) for x in d)}], {rs_mask(c)})"
    if k == "b":
        return f"OutCol::Bool(vec![{','.join('true' if x else 'false' for x in d)}], {rs_mask(c)})"
    ints = {"int8": "I8", "uint8": "U8", "int16": "I16", "int32": "I32", "int64": "I64"}
    if d.dtype.name in ints:
        t = ints[d.dtype.name]
        body = f"vec![{','.join(str(int(x)) for x in d)}]"
        return f"OutCol::I8({body})" if t == "I8" else f"OutCol::{t}({body}, {rs_mask(c)})"
    if d.dtype.name == "float32":
        return f"OutCol::F32(vec![{','.join(lit(x) + ' as f32' for x in d)}], {rs_mask(c)})"
    return f"OutCol::F64(vec![{','.join(lit(x) for x in d)}], {rs_mask(c)})"


def rs_cols(t):
    return "vec![" + ",".join(f"({rs_str(n)}, {rs_outcol(t[n])})" for n in t.colnames) + "]"


def main():
    ref = sys.argv[1]
    g = {"np": np, "fits": fits}
    reference(ref, "lvmdap/dap_core.py", {"split_fits_emission_hdus"}, g)
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    F = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    E = np.asarray(fits.getdata(data / "e_m_lvmSCFrame-00006109.fits"), float)
    wl = 3600.0 + 0.5 * np.arange(F.shape[1])
    rng = np.random.default_rng(9)
    # generic table
    t = Table()
    t["id"] = np.array(["f0", "fibre_1", ""]); t["n"] = np.array([1, -2, 3], dtype=np.int64)
    t["x"] = np.array([F[0, 5000], np.nan, -np.inf]); t["f"] = np.array([1.5, F[1, 6000], 2.0], dtype=np.float32)
    t["b"] = np.array([True, False, True]); t["i8"] = np.array([0, -128, 5], dtype=np.int8)
    t["i16"] = np.array([-1, 3, 32767], dtype=np.int16); t["i32"] = np.array([-1, 3, 7], dtype=np.int32)
    t["u8"] = np.array([1, 3, 255], dtype=np.uint8)
    t["mf"] = MaskedColumn([1.0, 2.0, E[0, 100]], mask=[False, True, False])
    t["mi"] = MaskedColumn([1, 2, 3], mask=[False, True, False]); t["m16"] = MaskedColumn(np.array([1, 2, 3], dtype=np.int16), mask=[0, 1, 0])
    t["m32"] = MaskedColumn(np.array([1, 2, 3], dtype=np.int32), mask=[0, 1, 0]); t["mu8"] = MaskedColumn(np.array([1, 2, 3], dtype=np.uint8), mask=[0, 1, 0])
    t["mf32"] = MaskedColumn(np.array([1, 2, 3], dtype=np.float32), mask=[0, 1, 0])
    t["ms"] = MaskedColumn(["xy", "z", "w"], mask=[False, True, False]); t["mb"] = MaskedColumn([True, False, False], mask=[False, True, False])
    t["v"] = F[:, :4].repeat(2, axis=0)[:3]; t["e"] = np.array(["", "", ""])
    t["a_very_long_column_name_for_the_ttype_card_flux_[OIII]_5006.84_pm"] = E[0, :3]
    cases = [("GEN", t)]
    nf = 6
    gas = np.vstack([(F[i % 2] - np.nanmedian(F[i % 2])) * (1.0 + 0.15 * (i // 2)) for i in range(nf)])
    tabs = make_tables(gas, np.vstack([E[i % 2] for i in range(nf)]), wl, rng)
    for m in ("NP", "PM"):
        tb = tabs[m].copy()
        tb["id"] = np.array([f"fib{i}" for i in range(nf)])
        cases.append((f"{m}_EL", tb))
    want, calls = [], []
    tmp = Path(tempfile.mkdtemp())
    hdus_all = []
    for k, (name, tb) in enumerate(cases):
        configs = [(None, 999)] if name == "GEN" else [(None, 999), (None, 50), (None, 7), (None, 3)]
        for _, mc in configs:
            if name == "GEN":
                hdus = [fits.BinTableHDU(tb, name="TEST")]
                calls.append(f'{{ let c:Vec<(String,OutCol)>={rs_cols(tb)}; let (h,d)=bintable_hdu(&c, Some("TEST")).unwrap(); files.push(vec![(h,d)]); }}')
            else:
                hdus = g["split_fits_emission_hdus"](tb, name, mc)
                calls.append(f'{{ let c:Vec<(String,OutCol)>={rs_cols(tb)}; files.push(split_fits_emission_hdus(&c, "{name}", {mc}).unwrap()); }}')
            buf = io.BytesIO(); fits.HDUList([fits.PrimaryHDU(), *hdus]).writeto(buf)
            want.append(buf.getvalue()); hdus_all.append(len(hdus))
    errs = []
    nid = tabs["NP"].copy(); nid.remove_column("id")
    for tb, mc in ((tabs["NP"], 0), (nid, 10), (tabs["NP"], 2), (tabs["NP"], 1000)):
        try:
            g["split_fits_emission_hdus"](tb, "EL", mc); errs.append("ok")
        except (ValueError, KeyError) as exc:
            errs.append(f"{type(exc).__name__}: {exc}" if isinstance(exc, ValueError) else f"KeyError: {exc}")
        calls.append(f'{{ let c:Vec<(String,OutCol)>={rs_cols(tb)}; println!("{{}}", match split_fits_emission_hdus(&c, "EL", {mc}) {{ Ok(_)=>"ok".to_string(), Err(e)=>e }}); }}')
    code = f"""use lvmdap_rs::fits_table::*;
fn main(){{ let mut files:Vec<Vec<(lvmdap_rs::pyfits::Header,Vec<u8>)>>=Vec::new();
{chr(10).join(calls)}
 for (k,f) in files.iter().enumerate() {{ write_tables(std::path::Path::new(&format!("{tmp}/rs{{k}}.fits")), f, true).unwrap(); }} }}
"""
    with native_driver(None, code) as run:
        sout = run(b"").decode().splitlines()
    assert sout == errs, (sout, errs)
    nbytes = 0
    for k, w in enumerate(want):
        got = (tmp / f"rs{k}.fits").read_bytes()
        if got != w:
            i = next((j for j in range(min(len(got), len(w))) if got[j] != w[j]), min(len(got), len(w)))
            raise SystemExit(f"MISMATCH file {k} ({len(got)} vs {len(w)} bytes) at byte {i}: py {w[i-40:i+40]!r} rs {got[i-40:i+40]!r}")
        nbytes += len(w)
        fits.open(tmp / f"rs{k}.fits").verify("exception")
    print(f"fits_table: {len(want)} FITS files ({sum(hdus_all)} BinTable HDUs, {nbytes} bytes) byte-identical to astropy "
          f"(all column types incl. masks/vectors; split_fits_emission_hdus on real-fibre NP/PM tables, max_columns 999/50/7/3); "
          f"error paths identical: {errs}")


if __name__ == "__main__":
    main()
