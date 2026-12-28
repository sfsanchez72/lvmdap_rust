"""Replay of dap_clean_st_mw.mw_component and subtract_line_groups (src/mw_line_groups.rs) against the pinned functions.

The pinned functions are extracted with `reference()` and bound to the real lvmdap.gas_width and dap_tools.eline;
the module itself imports astroquery, which is not installed.

subtract_line_groups:
- Real inputs from the LMC binned SFrame 9379: WAVE, LSF, MASK, and IVAR errors (variance = error²).
- BEST tables with two components and the strong lines, including the [OII] / [NII]+Hα / [SII] blends.
  Fluxes, velocities and widths are random.
- Variants:
  - missing or NaN/negative e_flux (the masked-line branch and its printout);
  - masked cells and an integer column;
  - sigma_gas None / NaN / finite, the scales, and n_resolution/n_width/n_sigma;
  - model_rows subsets;
  - a missing vel column (KeyError) and an unparsable rest wavelength (ValueError).

mw_component:
- Primary headers and BEST_ELINES_Cnn extensions written to scratch FITS files and reopened.
- Variants:
  - MWRULE LMC/SMC/MagBridge/other;
  - MWRESULT int/str/float/bool/missing/bad;
  - MW markers unique/none/duplicate/non-numeric;
  - Hα velocity tables with and without pt['second'], masked cells, equal velocities and a missing component.

Compared: the results, the exception texts, the stdout, and mw_model/variance/bad bitwise.
"""
import contextlib, glob, io, json, os, sys, tempfile
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import MaskedColumn, Table
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference

ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"
KEYS = ["[OII]_3726.03", "[OII]_3728.82", "Hbeta_4861.36", "[OIII]_4958.91", "[OIII]_5006.84", "[NII]_6548.05",
        "Halpha_6562.85", "[NII]_6583.45", "[SII]_6716.44", "[SII]_6730.82"]


def rl(x):
    x = float(x)
    return "f64::NAN" if np.isnan(x) else ("f64::INFINITY" if x == np.inf else ("f64::NEG_INFINITY" if x == -np.inf else repr(x)))


def tab_lit(t):
    cols = []
    for n in t.colnames:
        c = t[n]; a = np.asarray(c)
        m = ("Some(vec![" + ",".join("true" if b else "false" for b in np.asarray(c.mask, bool)) + "])") if hasattr(c, "mask") else "None"
        if a.dtype.kind == "f":
            cols.append("TabCol::Num(vec![" + ",".join(rl(x) for x in a) + f"],{m})")
        else:
            cols.append("TabCol::Int(vec![" + ",".join(str(int(x)) for x in a) + f"],{m})")
    names = "vec![" + ",".join(json.dumps(n) + ".to_string()" for n in t.colnames) + "]"
    return f"Tab{{names:{names},cols:vec![{','.join(cols)}],len:{len(t)}}}"


def fb(a):
    return "".join(f"{np.float64(x).view(np.uint64):016x}" for x in np.ravel(a))


def main():
    ref = sys.argv[1]
    sys.path.insert(0, ref)
    import mpl_stub; mpl_stub.install()
    import lvmdap.gas_width as G
    from lvmdap.dap_tools import eline
    g = {"np": np, "C_KMS": 299792.458, "eline": eline, "gas_sigma_max_observed": G.gas_sigma_max_observed,
         "blend_groups": G.blend_groups, "group_window": G.group_window, "aperture_flux": G.aperture_flux,
         "aperture_error": G.aperture_error}
    reference(ref, "lvmdap/_cmdline/dap_clean_st_mw.py", {"mw_component", "subtract_line_groups"}, g)
    mpl_stub.arm()
    tmp = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
    fr = [f for f in glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits")) if "00009379" in f][0]
    with fits.open(fr) as h:
        wave = np.asarray(h["WAVE"].data, float); lsf = h["LSF"].data.astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            err = 1.0 / np.sqrt(h["IVAR"].data.astype(float))
        bad0 = h["MASK"].data > 0
    nf, nw = err.shape
    np.asarray(wave).tofile(tmp / "w.bin"); lsf.tofile(tmp / "l.bin"); err.tofile(tmp / "e.bin"); bad0.astype(float).tofile(tmp / "b.bin")
    gen = np.random.default_rng(20261228)
    code = [r"""
use lvmdap_rs::dap_models::{Tab, TabCol};
use lvmdap_rs::mw_line_groups::{mw_component, subtract_line_groups};
fn rd(p:&str)->Vec<f64>{ std::fs::read(p).unwrap().chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect() }
fn rows(v:&[f64], nf:usize, nw:usize)->Vec<Vec<f64>>{ (0..nf).map(|r| v[r*nw..(r+1)*nw].to_vec()).collect() }
fn hx(s:&str)->String{ s.bytes().map(|b| format!("{:02x}",b)).collect() }
fn fbs(v:&[Vec<f64>])->String{ v.iter().flat_map(|r| r.iter().map(|x| format!("{:016x}", x.to_bits()))).collect() }
fn hdus(p:&str)->(lvmdap_rs::pyfits::Header, Vec<(String, lvmdap_rs::pyfits::Header)>){
  let all = lvmdap_rs::pyfits::read_hdus_raw(std::path::Path::new(p)).unwrap();
  let names: Vec<(String, lvmdap_rs::pyfits::Header)> = all.iter().enumerate().map(|(k,(h,_))| {
     let n = match h.get("EXTNAME") { Some(lvmdap_rs::pyfits::Value::Str(s)) => s.trim_end().to_uppercase(), _ => if k == 0 {"PRIMARY".into()} else {"".into()} };
     (n, h.clone()) }).collect();
  (all[0].0.clone(), names) }
fn main(){
 let wave = rd("TMP/w.bin"); let lsf = rows(&rd("TMP/l.bin"),NF,NW); let err = rows(&rd("TMP/e.bin"),NF,NW);
 let bad0: Vec<Vec<bool>> = rows(&rd("TMP/b.bin"),NF,NW).iter().map(|r| r.iter().map(|&x| x != 0.0).collect()).collect();
""".replace("TMP", str(tmp)).replace("NF", str(nf)).replace("NW", str(nw))]
    want = []
    # subtract_line_groups cases
    specs = [dict(), dict(comp=2, scale=0.01), dict(sg=None), dict(sg=np.nan, smax=150.0), dict(nres=1.0, nwid=2.0, nsig=0.5),
             dict(noerr="Hbeta_4861.36"), dict(nanerr=0.2), dict(masked=True), dict(intcol=True), dict(rows=0.3), dict(nsig=20.0),
             dict(dropvel=True), dict(badrest=True), dict(nres=6.0, sg=3.0)]
    for si, s in enumerate(specs):
        comp = s.get("comp", 1); suffix = f"_best_C{comp:02d}"
        t = Table(); t["id"] = np.arange(nf)
        if s.get("badrest"):
            t[f"flux_HeII_abc{suffix}"] = gen.uniform(1, 10, nf); t[f"vel_HeII_abc{suffix}"] = np.zeros(nf); t[f"disp_HeII_abc{suffix}"] = np.ones(nf)
        for k in KEYS:
            t[f"flux_{k}{suffix}"] = gen.uniform(-20, 400, nf) * (1.0 if s.get("scale") is None else 0.01)
            t[f"vel_{k}{suffix}"] = gen.normal(0, 25, nf)
            t[f"disp_{k}{suffix}"] = gen.uniform(0.5, 3.5, nf)
            if k != s.get("noerr"):
                e = gen.uniform(0.5, 30, nf) * (1.0 if s.get("scale") is None else 0.01)
                if s.get("nanerr"):
                    e[gen.random(nf) < s["nanerr"]] = np.nan; e[gen.random(nf) < 0.05] = -1.0
                t[f"e_flux_{k}{suffix}"] = e
            t[f"flux_{k}{suffix}"][gen.random(nf) < 0.1] = np.nan
            t[f"disp_{k}{suffix}"][gen.random(nf) < 0.05] = 0.0
        t[f"flux_Halpha_6562.85_best_C{3 - comp:02d}"] = gen.uniform(1, 50, nf)  # other component ignored
        if s.get("masked"):
            for c in (f"flux_Halpha_6562.85{suffix}", f"vel_[NII]_6583.45{suffix}", f"e_flux_[SII]_6716.44{suffix}"):
                t[c] = MaskedColumn(t[c], mask=gen.random(nf) < 0.25)
        if s.get("intcol"):
            t[f"disp_[OIII]_5006.84{suffix}"] = np.round(np.asarray(t[f"disp_[OIII]_5006.84{suffix}"])).astype(np.int64)
        if s.get("dropvel"):
            t.remove_column(f"vel_[SII]_6730.82{suffix}")
        scale = s.get("scale", 1.0)
        rows_m = gen.random(nf) < s.get("rows", 1.0)
        limits = (s.get("smax", 300.0), s.get("sg", 1.2))
        nres, nwid, nsig = s.get("nres", 3.0), s.get("nwid", 3.0), s.get("nsig", 2.0)
        mw_model = np.full((nf, nw), -7.0); variance = err ** 2; bad = bad0.copy()
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                kd = g["subtract_line_groups"](wave, mw_model, err, variance, bad, t, comp, scale, rows_m, lsf, limits,
                                               n_resolution=nres, n_width=nwid, n_sigma=nsig)
            want.append(f"@@R {kd[0]} {kd[1]} {buf.getvalue().encode().hex()} " + str(abs(hash(fb(mw_model) + fb(variance) + "".join("1" if b else "0" for b in bad.ravel())))))
            np.concatenate([mw_model.ravel(), variance.ravel(), bad.ravel().astype(float)]).tofile(tmp / f"s{si}_want.bin")
        except Exception as ex:
            want.append(f"@@E {type(ex).__name__}: {ex}")
        sg = "None" if limits[1] is None else f"Some({rl(limits[1])})"
        code.append(f"""{{ println!("@@CASE"); let t = {tab_lit(t)};
 let mut mw = vec![vec![-7.0f64; {nw}]; {nf}]; let mut var: Vec<Vec<f64>> = err.iter().map(|r| r.iter().map(|x| x*x).collect()).collect(); let mut bad = bad0.clone();
 let rows_m = vec![{",".join("true" if b else "false" for b in rows_m)}]; let mut out = String::new();
 match subtract_line_groups(&wave, &mut mw, &err, &mut var, &mut bad, &t, {comp}, {rl(scale)}, &rows_m, &lsf, ({rl(limits[0])}, {sg}), {rl(nres)}, {rl(nwid)}, {rl(nsig)}, &mut out) {{
   Ok((k, d)) => {{ println!("@@R {{k}} {{d}} {{}}", hx(&out));
       let mut bytes = Vec::new(); for r in mw.iter().chain(var.iter()) {{ for x in r {{ bytes.extend_from_slice(&x.to_ne_bytes()); }} }}
       for r in &bad {{ for &b in r {{ bytes.extend_from_slice(&(if b {{1.0f64}} else {{0.0}}).to_ne_bytes()); }} }}
       std::fs::write("{tmp}/s{si}_got.bin", bytes).unwrap(); }}
   Err(e) => println!("@@E {{e}}") }} }}
""")
    nsub = len(specs)
    # mw_component cases
    def ext(name, mw):
        h = fits.ImageHDU(name=name)
        if mw is not None:
            h.header["MW"] = mw
        return h
    mspecs = []
    for rule in ("LMC", "SMC", "MagBridge"):
        for res in (1, 2, "2", 2.9, True, None, 0, "x", 3):
            mspecs.append(dict(rule=rule, res=res, ext=[("BEST_ELINES_C01", True), ("BEST_ELINES_C02", False)]))
    mspecs += [dict(rule="LMC", res=None, ext=[("BEST_ELINES_C01", False), ("BEST_ELINES_C02", 1)]),
               dict(rule="LMC", res=0, ext=[("BEST_ELINES_C01", True), ("BEST_ELINES_C02", True)]),
               dict(rule="SMC", res=0, ext=[("BEST_ELINES_C01", None), ("BEST_ELINES_C02", None)]),
               dict(rule="SMC", res=0, ext=[("BEST_ELINES_XX", True)]),
               dict(rule="SMC", res=0, ext=[("BEST_ELINES_C01", True), ("OTHER_C02", True)])]
    for v1, v2, second, mask in [(-3.0, 210.0, False, False), (250.0, 4.0, False, False), (12.0, -40.0, True, False), (5.0, 5.0, False, False),
                                 (8.0, None, False, False), (30.0, -2.0, True, True), (np.nan, 3.0, False, False)]:
        mspecs.append(dict(rule="MW" if v1 != 30.0 else None, v=(v1, v2), second=second, mask=mask))
    for mi, m in enumerate(mspecs):
        p = tmp / f"m{mi}.fits"
        ph = fits.PrimaryHDU()
        if m.get("rule"):
            ph.header["MWRULE"] = m["rule"]
        if m.get("res") is not None:
            ph.header["MWRESULT"] = m["res"]
        fits.HDUList([ph] + [ext(n, w) for n, w in m.get("ext", [])]).writeto(p)
        t = Table(); pt = Table(); pt["id"] = np.arange(nf)
        if "v" in m:
            for c, v in ((1, m["v"][0]), (2, m["v"][1])):
                if v is None:
                    continue
                vals = gen.normal(v, 3.0, nf)
                vals[gen.random(nf) < 0.2] = np.nan
                t[f"vel_Halpha_6562.85_best_C{c:02d}"] = MaskedColumn(vals, mask=gen.random(nf) < 0.3) if m["mask"] else vals
            if m["second"]:
                pt["second"] = (gen.random(nf) < 0.5).astype(int)
        if not t.colnames:
            t["id"] = np.arange(nf)
        with fits.open(p) as hd:
            try:
                want.append(f"@@C {g['mw_component'](hd[0].header, hd, pt, t)}")
            except Exception as ex:
                want.append(f"@@E {type(ex).__name__}: {ex}")
        second = ("Some(&[" + ",".join(f"{float(x)!r}" for x in pt["second"]) + "][..])") if "second" in pt.colnames else "None"
        code.append(f"""{{ println!("@@CASE"); let t = {tab_lit(t)}; let (h, hs) = hdus("{p}");
 match mw_component(&h, &hs[1..], {second}, &t) {{ Ok(c) => println!("@@C {{c}}"), Err(e) => println!("@@E {{e}}") }} }}
""")
    code.append('println!("@@END"); }')
    assert not mpl_stub.USED, mpl_stub.USED
    with native_driver(None, "".join(code)) as run:
        out = run(b"").decode()
    blocks = out.split("@@CASE")[1:]
    assert len(blocks) == len(want), (len(blocks), len(want))
    nbad = 0; groups = 0
    for ci, (blk, w) in enumerate(zip(blocks, want)):
        got = [l for l in blk.split("@@END")[0].splitlines() if l.startswith("@@")][0]
        ok = True
        if w.startswith("@@R"):
            wp, gp = w.split(" "), got.split(" ")
            ok = gp[:4] == wp[:4] if len(gp) >= 4 else (gp[:3] == wp[:3] and wp[3] == "")
            if ok:
                a = np.fromfile(tmp / f"s{ci}_got.bin", dtype=float); b = np.fromfile(tmp / f"s{ci}_want.bin", dtype=float)
                ok = a.size == b.size and not (a.view("u8") != b.view("u8")).any()
                if not ok:
                    d = np.flatnonzero(a.view("u8") != b.view("u8")); print(f"  {len(d)} values differ, first {[(int(i), a[i], b[i]) for i in d[:4]]}")
                groups += int(wp[1]) + int(wp[2])
        else:
            ok = got == w
        label = "subtract_line_groups" if ci < nsub else "mw_component"
        print(f"case {ci} {label}: {'ok' if ok else 'DIFF'} {w[:110] if not w.startswith('@@R') else ' '.join(w.split(' ')[:3])}")
        if not ok:
            print(f"   rs {got[:200]}\n   py {w[:200]}")
        nbad += not ok
    import shutil; shutil.rmtree(tmp, ignore_errors=True)
    assert nbad == 0, f"{nbad} mismatches"
    print(f"dap_clean_st_mw.subtract_line_groups: {nsub} cases on the real LMC frame 9379 ({groups} line groups tested), "
          f"mw_component: {len(want) - nsub} cases; results, stdout, arrays and exceptions identical")


if __name__ == "__main__":
    main()
