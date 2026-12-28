"""Replay of gas_width.correct_degenerate_best_groups (src/gas_width_degen.rs) against the pinned function.

Inputs:
- Gas spectra are real LVM fibre residuals: SCFrame 6109 minus a 51-pixel median filter, with scaled variants.
- The LSF varies per row, and the bad-pixel masks are random.
- BEST tables hold the strong-line keys, including the close [OII] and [NII]/Halpha blends. Fluxes, velocities
  and widths are random, with opposite-sign fluxes so that degenerate groups occur.

Variants:
- masked columns and an integer column;
- missing vel/e_flux/EW columns, the last of which raises KeyError;
- an existing degen column and NaN anchor velocities;
- sigma_gas None/NaN/finite, and several n_resolution/n_width/n_sigma values.

Compared: the returned count, every table column (names, order, dtype kind, values bitwise, masks) and the exception
class and message.
"""
import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import MaskedColumn, Table
from scipy.ndimage import median_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver

HEAD = r"""
use lvmdap_rs::dap_models::{Tab, TabCol};
use lvmdap_rs::gas_width_degen::correct_degenerate_best_groups;
fn rd(p:&str)->Vec<f64>{ std::fs::read(p).unwrap().chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect() }
fn fb(x:f64)->String{ if x.is_nan() {"nan".into()} else {format!("f{}",x.to_bits())} }
fn hx(s:&str)->String{ s.bytes().map(|b| format!("{:02x}",b)).collect() }
fn dump(t:&Tab){ for (n,c) in t.names.iter().zip(&t.cols) {
    let m = |i:usize, mk:&Option<Vec<bool>>| mk.as_ref().is_some_and(|m| m[i]);
    let s: Vec<String> = match c {
      TabCol::Num(v,mk)=> v.iter().enumerate().map(|(i,x)| if m(i,mk) {"M".into()} else {fb(*x)}).collect(),
      TabCol::Int(v,mk)=> v.iter().enumerate().map(|(i,x)| if m(i,mk) {"M".into()} else {format!("i{x}")}).collect(),
      TabCol::Text(v)=> v.iter().map(|s| format!("s{}",hx(s))).collect(), TabCol::Other=> vec!["?".into()] };
    println!("@@COL {} {}", hx(n), s.join(",")); } }
"""


def fb(x):
    x = float(x)
    return "nan" if np.isnan(x) else f"f{np.float64(x).view(np.uint64)}"


def pydump(t):
    out = []
    for n in t.colnames:
        c = t[n]
        a = np.asarray(c)
        mask = np.asarray(c.mask, bool) if hasattr(c, "mask") else np.zeros(len(c), bool)
        vals = []
        for i in range(len(c)):
            if mask[i]:
                vals.append("M")
            elif a.dtype.kind == "f":
                vals.append(fb(a[i]))
            elif a.dtype.kind in "iub":
                vals.append(f"i{int(a[i])}")
            else:
                vals.append("s" + str(a[i]).encode().hex())
        out.append(f"@@COL {n.encode().hex()} {','.join(vals)}")
    return out


def rl(x):
    x = float(x)
    return "f64::NAN" if np.isnan(x) else ("f64::INFINITY" if x == np.inf else ("f64::NEG_INFINITY" if x == -np.inf else repr(x)))


def tab_lit(t):
    cols = []
    for n in t.colnames:
        c = t[n]
        a = np.asarray(c)
        m = ("Some(vec![" + ",".join("true" if b else "false" for b in np.asarray(c.mask, bool)) + "])") if hasattr(c, "mask") else "None"
        if a.dtype.kind == "f":
            cols.append("TabCol::Num(vec![" + ",".join(rl(x) for x in a) + f"],{m})")
        else:
            cols.append("TabCol::Int(vec![" + ",".join(str(int(x)) for x in a) + f"],{m})")
    names = "vec![" + ",".join(json.dumps(n) + ".to_string()" for n in t.colnames) + "]"
    return f"Tab{{names:{names},cols:vec![{','.join(cols)}],len:{len(t)}}}"


def main():
    ref = sys.argv[1]
    sys.path.insert(0, ref)
    from lvmdap.gas_width import correct_degenerate_best_groups as ref_fn
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    F = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    E = np.asarray(fits.getdata(data / "e_m_lvmSCFrame-00006109.fits"), float)
    wl = 3600.0 + 0.5 * np.arange(F.shape[1])
    keys_all = ["[OII]_3726.03", "[OII]_3728.82", "Hbeta_4861.36", "[NII]_6548.05", "Halpha_6562.85", "[NII]_6583.45",
                "[SII]_6716.44", "[SII]_6730.82", "HeI_6678.15"]
    fields = ("flux", "e_flux", "vel", "e_vel", "disp", "e_disp", "EW", "e_EW", "sigma_kms")
    gen = np.random.default_rng(20261225)
    cases = []
    variants = [dict(), dict(masked=True), dict(intcol=True), dict(drop="vel_[SII]_6716.44_best"), dict(degen=True),
                dict(sg=None), dict(sg=np.nan), dict(nres=1.0, nwid=2.0, nsig=1.0), dict(nres=6.0, nsig=0.5),
                dict(drop="EW_Halpha_6562.85_best"), dict(nanv=True), dict(extra_key=True), dict(drop="e_flux_[NII]_6583.45_best"),
                dict(oii_int=True), dict(oii_drop=True), dict(oii_int=True, oii_sign=True)]
    for vi, v in enumerate(variants):
        nrow = 24
        rows = gen.integers(0, F.shape[0], nrow)
        gas = np.empty((nrow, len(wl))); err = np.empty_like(gas); lsf = np.empty_like(gas)
        for r, fib in enumerate(rows):
            f = np.nan_to_num(F[fib]) * (0.5 + gen.random())
            gas[r] = f - median_filter(f, 51, mode="reflect")
            err[r] = np.where(np.isfinite(E[fib]) & (E[fib] > 0), E[fib], 0.0) * (0.5 + gen.random())
            lsf[r] = 0.8 + 0.3 * gen.random() + 1e-5 * (wl - 3600)
        bad = gen.random(gas.shape) < 0.02
        t = Table()
        t["id"] = np.arange(nrow)
        for k in keys_all:
            rest = float(k.rsplit("_", 1)[1])
            sign = np.where(gen.random(nrow) < 0.4, -1.0, 1.0)
            t[f"flux_{k}_best"] = sign * gen.uniform(5, 200, nrow)
            t[f"vel_{k}_best"] = gen.normal(0, 30, nrow)
            t[f"disp_{k}_best"] = gen.uniform(0.6, 3.0, nrow)
            for fld in ("e_flux", "e_vel", "e_disp", "EW", "e_EW", "sigma_kms"):
                t[f"{fld}_{k}_best"] = gen.uniform(0.1, 10, nrow)
            nanrow = gen.random(nrow) < 0.15
            t[f"flux_{k}_best"][nanrow] = np.nan
        if v.get("masked"):
            col = "flux_Halpha_6562.85_best"
            t[col] = MaskedColumn(t[col], mask=gen.random(nrow) < 0.3)
            col = "disp_[NII]_6583.45_best"
            t[col] = MaskedColumn(t[col], mask=gen.random(nrow) < 0.3)
        if v.get("intcol"):
            t["e_EW_Halpha_6562.85_best"] = np.round(np.asarray(t["e_EW_Halpha_6562.85_best"])).astype(np.int64)
        if v.get("oii_sign"):
            t["flux_[OII]_3726.03_best"] = np.abs(t["flux_[OII]_3726.03_best"]) * 1.0
            t["flux_[OII]_3728.82_best"] = -np.abs(t["flux_[OII]_3728.82_best"])
        if v.get("oii_int"):
            t["e_vel_[OII]_3726.03_best"] = np.round(np.asarray(t["e_vel_[OII]_3726.03_best"])).astype(np.int64)
        if v.get("oii_drop"):
            t.remove_columns(["e_flux_[OII]_3726.03_best", "e_flux_[OII]_3728.82_best"])
        if v.get("degen"):
            t["degen_Halpha_6562.85_best"] = np.full(nrow, 7, dtype=np.int8)
        if "drop" in v:
            t.remove_column(v["drop"])
        keys = list(keys_all) + (["Nonexistent_5000.0"] if v.get("extra_key") else [])
        anchor = gen.normal(0, 20, nrow)
        if v.get("nanv"):
            anchor[::3] = np.nan
        sg = v.get("sg", 1.2)
        limits = (gen.uniform(150, 400), sg)
        nres, nwid, nsig = v.get("nres", 3.0), v.get("nwid", 3.0), v.get("nsig", 2.0)
        t_in = t.copy(copy_data=True)
        tp = t.copy(copy_data=True)
        try:
            n_rep = ref_fn(tp, keys, wl, gas, err, bad, lsf, anchor, limits, n_resolution=nres, n_width=nwid, n_sigma=nsig)
            out = [f"@@N {n_rep}"] + pydump(tp)
        except Exception as ex:
            out = [f"@@ERR {type(ex).__name__}: {ex}"]
        cases.append(dict(t=t_in, keys=keys, gas=gas, err=err, bad=bad, lsf=lsf, anchor=anchor, limits=limits,
                          nres=nres, nwid=nwid, nsig=nsig, want=out))
    import tempfile
    code = [HEAD, "fn main(){"]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        np.asarray(wl).tofile(tmp / "wl.bin")
        for ci, c in enumerate(cases):
            np.r_[c["gas"].ravel(), c["err"].ravel(), c["lsf"].ravel(), c["bad"].ravel().astype(float), c["anchor"]].tofile(tmp / f"c{ci}.bin")
            nrow = len(c["anchor"])
            sg = "None" if c["limits"][1] is None else f"Some({rl(c['limits'][1])})"
            keys = "vec![" + ",".join(json.dumps(k) + ".to_string()" for k in c["keys"]) + "]"
            code.append(f"""{{println!("@@CASE"); let wl=rd({json.dumps(str(tmp / 'wl.bin'))}); let nw=wl.len(); let v=rd({json.dumps(str(tmp / f'c{ci}.bin'))});
 let nr={nrow}; let rows=|o:usize| (0..nr).map(|r| v[o+r*nw..o+(r+1)*nw].to_vec()).collect::<Vec<_>>();
 let gas=rows(0); let err=rows(nr*nw); let lsf=rows(2*nr*nw);
 let bad:Vec<Vec<bool>>=rows(3*nr*nw).iter().map(|r| r.iter().map(|&x| x!=0.0).collect()).collect(); let anchor=v[4*nr*nw..].to_vec();
 let mut t={tab_lit(c['t'])};
 match correct_degenerate_best_groups(&mut t,&{keys},&wl,&gas,&err,&bad,&lsf,&anchor,({float(c['limits'][0])!r},{sg}),{float(c['nres'])!r},{float(c['nwid'])!r},{float(c['nsig'])!r}) {{
   Ok(n)=>{{ println!("@@N {{n}}"); dump(&t); }} Err(e)=>println!("@@ERR {{e}}") }} }}
""")
        code.append('println!("@@END");}')
        with native_driver(None, "".join(code)) as run:
            out = run(b"").decode()
    blocks = out.split("@@CASE")[1:]
    assert len(blocks) == len(cases)
    bad = 0
    total = 0
    for ci, (blk, c) in enumerate(zip(blocks, cases)):
        got = [l for l in blk.split("@@END")[0].splitlines() if l.startswith("@@")]
        if got != c["want"]:
            bad += 1
            for a, b in zip(got + [""] * 5, c["want"] + [""] * 5):
                if a != b:
                    print(f"case {ci}: differs\n rs {a[:200]}\n py {b[:200]}")
                    break
        else:
            total += int(c["want"][0].split()[1]) if c["want"][0].startswith("@@N") else 0
        print(f"case {ci}: {c['want'][0]}")
    assert bad == 0, f"{bad} mismatches"
    print(f"gas_width.correct_degenerate_best_groups: {len(cases)} cases ({total} degenerate groups replaced), "
          f"tables and errors identical")


if __name__ == "__main__":
    main()
