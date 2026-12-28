"""Data parity of dap_tools.PDF_plot / PDF_plot_cl (matplotlib) and src/plot_pdf.rs.

Inputs: float32 cubes (nz, ny, nx) cut from the FLUX of the four real binned SFrames (raw, with negative values,
and absolute values), in many shapes, with integer and float CRVAL/CDELT. PDF_plot uses the real COEFFS table of
the shipped DAP output (_examples/output_dap/dap-4-00006109.dap.fits.gz): its id_fib and COEFF columns, with nz
equal to the fibre's template count. Variants: marginal panels on/off, a weight-length mismatch, zero weights,
a flat map (levels not increasing), a (1, n) plane (matplotlib TypeError), PDF_plot_cl with negative and
out-of-range plane indices, Spectral/plasma/viridis colormaps, c_cut 0.8 and 1.0, and an empty fibre list.
Matplotlib comes from a read-only conda environment (MPL_PY, default lvmdap-2.1.5).
Every figure is also rendered with kuva (src/plot_pdf.rs::render; each SVG must render).
Compared exactly: the error text, or every imshow/contour/contourf call (data, levels, colours, alpha, label,
extent, origin), the axis labels, the final limits, lines and axis switch of every Axes, and PDF_plot's return value.
Usage: check_plot_pdf.py REF BIN_ROOT
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits

from check_wls import native_driver

MPL_PY = os.environ.get("MPL_PY", str(Path.home() / "miniconda3/envs/lvmdap-2.1.5/bin/python3"))
HERE = Path(__file__).resolve().parent

RUST = r"""
use lvmdap_rs::plot_pdf::*;
use std::path::Path;
fn rb(p:&str)->Vec<u8>{ std::fs::read(p).unwrap() }
fn f32s(p:&str)->Vec<f32>{ rb(p).chunks(4).map(|c| f32::from_ne_bytes(c.try_into().unwrap())).collect() }
fn f64s(p:&str)->Vec<f64>{ rb(p).chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect() }
fn i64s(p:&str)->Vec<i64>{ rb(p).chunks(8).map(|c| i64::from_ne_bytes(c.try_into().unwrap())).collect() }
fn js(s:&str)->String{ let mut o=String::from("\""); for ch in s.chars(){ match ch { '"'=>o.push_str("\\\""), '\\'=>o.push_str("\\\\"), c=>o.push(c) } } o.push('"'); o }
fn on(s:&Option<String>)->String{ s.as_ref().map(|v| js(v)).unwrap_or("null".into()) }
fn b(v:&[f64])->String{ format!("[{}]", v.iter().map(|x| format!("\"{:016x}\"", x.to_bits())).collect::<Vec<_>>().join(",")) }
fn emit(r: Result<PdfFigure,String>) {
    let f = match r { Err(e) => { println!("{{\"err\":{}}}", js(&e)); return; } Ok(f) => f };
    let svgs = render(&f);
    assert!(svgs.len() == 1 + f.top.is_some() as usize + f.right.is_some() as usize && svgs.iter().all(|s| s.starts_with("<svg")));
    let mut calls = vec![format!("{{\"k\":\"imshow\",\"img\":{},\"shape\":[{},{}],\"extent\":{},\"cmap\":\"Greys\",\"origin\":\"lower\",\"aspect\":\"auto\"}}",
        b(&f.image), f.ny, f.nx, b(&f.extent))];
    for c in &f.contours {
        let col = match &c.color { Color::Name(n) => format!("[\"name\",{}]", js(n)), Color::Rgba(v) => format!("[\"rgba\",{}]", b(v)) };
        calls.push(format!("{{\"k\":\"{}\",\"z\":{},\"levels\":{},\"color\":{},\"origin\":\"lower\",\"extent\":{},\"alpha\":{},\"label\":{}}}",
            if c.filled {"contourf"} else {"contour"}, b(&c.z), b(&c.levels), col, b(&f.extent),
            c.alpha.map(|a| format!("{a:?}")).unwrap_or("null".into()), on(&c.label)));
    }
    calls.push(format!("{{\"k\":\"set_xlabel\",\"v\":{},\"main\":true}}", on(&f.xlabel)));
    calls.push(format!("{{\"k\":\"set_ylabel\",\"v\":{},\"main\":true}}", on(&f.ylabel)));
    let mut axes = vec![format!("{{\"main\":true,\"xlim\":{},\"ylim\":{},\"on\":true,\"lines\":[]}}", b(&f.extent[..2]), b(&f.extent[2..]))];
    for p in [&f.top, &f.right].into_iter().flatten() {
        axes.push(format!("{{\"main\":false,\"xlim\":{},\"ylim\":{},\"on\":false,\"lines\":[[{},{},\"COLOR\"]]}}", b(&[p.xlim.0,p.xlim.1]), b(&[p.ylim.0,p.ylim.1]), b(&p.x), b(&p.y)));
    }
    let ret = f.returned.as_ref().map(|r| b(r)).unwrap_or("null".into());
    println!("{{\"calls\":[{}],\"axes\":[{}],\"ret\":{}}}", calls.join(","), axes.join(","), ret);
}
fn main(){
"""


def main():
    ref, bin_root = sys.argv[1], sys.argv[2]
    tmp = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
    with fits.open(Path(ref) / "_examples/output_dap/dap-4-00006109.dap.fits.gz") as h:
        id_fib = np.asarray(h["COEFFS"].data["id_fib"], np.int64); coeff = np.asarray(h["COEFFS"].data["COEFF"], float)
    counts = {int(k): int((id_fib == k).sum()) for k in np.unique(id_fib)}
    fibs = sorted(counts)
    rng = np.random.default_rng(20261226)
    arrays, cases = {}, []
    frames = sorted(glob.glob(str(Path(bin_root) / "*/*/*/lvmSFrame-bin-*.fits")))
    shapes = [(20, 30), (12, 15), (2, 2), (7, 3), (16, 16), (3, 40)]
    for fi, fr in enumerate(frames):
        flux = np.asarray(fits.getdata(fr, "FLUX"), np.float32)
        for k in range(9):
            ny, nx = shapes[(fi + k) % len(shapes)]
            fib = fibs[(fi * 9 + k) % len(fibs)]
            nz = counts[fib] if k < 6 else int(rng.choice([1, 3, 9, 130]))
            rows = rng.integers(0, flux.shape[0], nz); start = int(rng.integers(0, flux.shape[1] - ny * nx))
            d = flux[rows, start:start + ny * nx].reshape(nz, ny, nx)
            if k % 2 == 0:
                d = np.abs(d)
            name = f"d{len(arrays)}"; arrays[name] = d
            ints = k % 3 == 0
            hdr = dict(CRVAL1=8 if ints else 8.25, CDELT1=1 if ints else 0.05, CRVAL2=-2 if ints else -1.5, CDELT2=1 if ints else 0.2)
            if k < 6:
                cases.append(dict(fn="PDF_plot", data=name, **hdr, xlabel="log(age/yr)", ylabel="[Z/H]" if k % 2 else None, n_fib=fib,
                                  id_fib="id_fib", coeff="coeff", color=["tomato", "steelblue", "#ff8800"][k % 3], px=k % 2 == 0, py=k % 3 != 1))
            else:
                n_fibs = [int(x) for x in rng.integers(-nz, nz, int(rng.integers(0, 5)))]
                cases.append(dict(fn="PDF_plot_cl", data=name, **hdr, xlabel="x", ylabel=None, n_fibs=n_fibs,
                                  cmap=["Spectral", "plasma", "viridis"][k % 3], c_cut=0.8 if k != 8 else 1.0))
    # error paths
    arrays["flat"] = np.ones((counts[fibs[0]], 5, 6), np.float32)
    arrays["row"] = np.abs(arrays["d0"][:, :1, :]).copy()
    hdr = dict(CRVAL1=0.0, CDELT1=1.0, CRVAL2=0.0, CDELT2=1.0)
    base = dict(fn="PDF_plot", xlabel=None, ylabel=None, id_fib="id_fib", coeff="coeff", color="tomato", px=True, py=True, **hdr)
    cases.append(dict(base, data="d6", n_fib=fibs[0]))  # weight length (130 planes)
    arrays["zc"] = np.zeros_like(coeff)
    cases.append(dict(base, data="d0", n_fib=cases[0]["n_fib"], coeff="zc"))  # zero weights
    cases.append(dict(base, data="flat", n_fib=fibs[0]))  # levels not increasing
    cases.append(dict(base, data="row", n_fib=cases[0]["n_fib"]))  # (1, n) plane
    cases.append(dict(fn="PDF_plot_cl", data="d1", xlabel=None, ylabel=None, n_fibs=[0, 99], cmap="Spectral", c_cut=0.8, **hdr))
    cases.append(dict(fn="PDF_plot_cl", data="flat", xlabel=None, ylabel=None, n_fibs=[0], cmap="Spectral", c_cut=0.8, **hdr))
    arrays["id_fib"], arrays["coeff"] = id_fib, coeff
    npz = tmp / "cases.npz"
    np.savez(npz, cases=json.dumps(cases), **arrays)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg")
    py = json.loads(subprocess.check_output([MPL_PY, "-I", "-W", "ignore", str(HERE / "plot_capture_pdf.py"), ref, str(npz)], env=env))
    code = [RUST]
    for k, c in enumerate(cases):
        d = arrays[c["data"]]
        p = tmp / f"d{k}.bin"; d.astype(np.float32).tofile(p)
        nz, ny, nx = d.shape
        lab = lambda v: "None" if v is None else f"Some({json.dumps(v)})"
        hv = f"({float(c['CRVAL1'])!r}_f64, {float(c['CRVAL2'])!r}_f64), ({float(c['CDELT1'])!r}_f64, {float(c['CDELT2'])!r}_f64)"
        if c["fn"] == "PDF_plot":
            arrays[c["id_fib"]].astype(np.int64).tofile(tmp / f"i{k}.bin"); arrays[c["coeff"]].astype(float).tofile(tmp / f"c{k}.bin")
            code.append(f'emit(pdf_plot(&f32s("{p}"), {nz}, {ny}, {nx}, {hv}, {lab(c["xlabel"])}, {lab(c["ylabel"])}, {c["n_fib"]}, &i64s("{tmp}/i{k}.bin"), '
                        f'&f64s("{tmp}/c{k}.bin"), {json.dumps(c["color"])}, {str(c["px"]).lower()}, {str(c["py"]).lower()}));\n')
        else:
            code.append(f'emit(pdf_plot_cl(&f32s("{p}"), {nz}, {ny}, {nx}, {hv}, {lab(c["xlabel"])}, {lab(c["ylabel"])}, &[{",".join(f"{v}i64" for v in c["n_fibs"])}], '
                        f'{json.dumps(c["cmap"])}, {float(c["c_cut"])!r}));\n')
    code.append("}\n")
    with native_driver(None, "".join(code), features="openblas64 plots") as run:
        out = run(b"").decode().splitlines()
    assert len(out) == len(cases) == len(py)
    nbad = nfig = 0
    for k, (line, want, c) in enumerate(zip(out, py, cases)):
        got = json.loads(line)
        if "err" in want:
            exp = {"err": want["err"]}
        else:
            exp = {"calls": want["calls"], "axes": want["axes"], "ret": want["ret"]}
            for a in got["axes"]:
                for l in a["lines"]:
                    l[2] = c.get("color")
            nfig += 1
        ok = got == exp
        if not ok:
            for key in exp:
                if got.get(key) != exp[key]:
                    print(f"   case {k} differs in {key}: rs {str(got.get(key))[:600]}\n      py {str(exp[key])[:600]}")
        print(f"case {k} {c['fn']} {c['data']} {arrays[c['data']].shape}: {'ok' if ok else 'DIFF'} {exp.get('err', '')}")
        nbad += not ok
    shutil.rmtree(tmp, ignore_errors=True)
    assert nbad == 0, f"{nbad} mismatches"
    print(f"dap_tools.PDF_plot / PDF_plot_cl (matplotlib vs src/plot_pdf.rs): {len(cases)} cases on real SFrame cubes and the real COEFFS table; "
          f"{nfig} figures identical (calls, final axes, return values), errors identical")


if __name__ == "__main__":
    main()
