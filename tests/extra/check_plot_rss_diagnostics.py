"""Data parity of dap_core.plot_first_last_rss_diagnostics (matplotlib) and src/plot_rss_diagnostics.rs::figures.

Inputs: real WAVE, FLUX, 1/sqrt(IVAR) and MASK of six fibres of each binned SFrame. The MODEL planes are built from
those fibres (a running median as the stellar plane; NP/PM planes from the residual), as float32 (the DAP MODEL
dtype) or float64; PEK float64 or None; BEST float32, float64 or None. Also: a wavelength subset with empty views,
output paths, fig_type, and the three shape errors. Matplotlib comes from a read-only conda environment (MPL_PY,
default lvmdap-2.1.5); both it and the pinned py312 use NumPy 2 (NEP 50 promotion).
Compared exactly: the returned list, then per figure the path, size, every line (x/y bits, RGBA, linewidth, alpha,
label), axis labels, title, legend fontsize and ncol; or the error text.
Usage: check_plot_rss_diagnostics.py REF BIN_ROOT
"""
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.ndimage import median_filter

from check_wls import native_driver

MPL_PY = os.environ.get("MPL_PY", str(Path.home() / "miniconda3/envs/lvmdap-2.1.5/bin/python3"))
HERE = Path(__file__).resolve().parent

RUST = r"""
use lvmdap_rs::plot_rss_diagnostics::*;
fn rd(p: &str) -> Vec<f64> { std::fs::read(p).unwrap().chunks_exact(8).map(|b| f64::from_ne_bytes(b.try_into().unwrap())).collect() }
fn rd32(p: &str) -> Vec<f32> { std::fs::read(p).unwrap().chunks_exact(4).map(|b| f32::from_ne_bytes(b.try_into().unwrap())).collect() }
fn hx(s: &str) -> String { format!("x{}", s.bytes().map(|b| format!("{b:02x}")).collect::<String>()) }
fn st(s: &str) -> String { String::from_utf8((1..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()).unwrap() }
fn bits(v: &[f64]) -> String { v.iter().map(|x| format!("{:016x}", x.to_bits())).collect::<Vec<_>>().join(",") }
fn arr(kind: &str, p: &str) -> Option<Arr> { match kind { "N" => None, "f32" => Some(Arr::F32(rd32(p))), _ => Some(Arr::F64(rd(p))) } }
fn main() {
    let inp = std::fs::read_to_string(std::env::var("CASES").unwrap()).unwrap();
    for l in inp.lines() {
        let p: Vec<&str> = l.split(' ').collect();
        let (nf, nw, np_): (usize, usize, usize) = (p[1].parse().unwrap(), p[2].parse().unwrap(), p[3].parse().unwrap());
        let d = p[0];
        let wl = rd(&format!("{d}/wl.f64")); let flux = rd(&format!("{d}/flux.f64")); let err = rd(&format!("{d}/err.f64"));
        let bad: Vec<bool> = std::fs::read(format!("{d}/bad.u8")).unwrap().iter().map(|&b| b != 0).collect();
        let planes = arr(p[4], &format!("{d}/planes.bin")).unwrap();
        let pek = if p[5] == "N" { None } else { Some(rd(&format!("{d}/pek.f64"))) };
        let best = arr(p[6], &format!("{d}/best.bin"));
        match figures(&wl, &flux, &err, &bad, (nf, nw), &planes, np_, pek.as_deref(), &st(p[7]), &st(p[8]), &st(p[9]), best.as_ref()) {
            Err(e) => println!("ERR {}", hx(&e)),
            Ok(fs) => {
                println!("OK {}", fs.len());
                for f in &fs {
                    let svg = render(&f);
                    assert!(svg.starts_with("<svg"));
                    println!("F {} {} {} {} {} {} {} {}", hx(&f.filename), bits(&[f.figsize.0, f.figsize.1]), hx(&f.xlabel), hx(&f.ylabel),
                             hx(&f.title), bits(&[f.legend_fontsize]), f.legend_ncol, f.lines.len());
                    for ln in &f.lines {
                        println!("L {} {} {} {} {} {}", bits(&ln.x), bits(&ln.y), hx(&ln.color), bits(&[ln.lw]),
                                 ln.alpha.map(|a| bits(&[a])).unwrap_or("N".into()), hx(&ln.label));
                    }
                }
            }
        }
    }
}
"""


def hb(v):
    return f"{struct.unpack('=Q', struct.pack('=d', float(v)))[0]:016x}"


def unhex(s):
    return bytes.fromhex(s[1:]).decode()


def main():
    ref, root = sys.argv[1], sys.argv[2]
    frames = sorted(Path(root).glob("*/*/*/lvmSFrame-bin-*.fits"))
    data = []
    for p in frames:
        with fits.open(p) as h:
            wl = np.asarray(h["WAVE"].data, float)
            F = np.asarray(h["FLUX"].data, float)[10:16]
            with np.errstate(divide="ignore"):
                E = 1.0 / np.sqrt(np.asarray(h["IVAR"].data, float)[10:16])
            B = np.asarray(h["MASK"].data)[10:16] != 0
        data.append((wl, F, E, B))
    rng = np.random.default_rng(1225)

    def planes_of(F, dtype, n=9):
        st = median_filter(np.nan_to_num(F), size=(1, 51))
        res = np.nan_to_num(F) - st
        P = np.zeros((n,) + F.shape)
        P[1] = st; P[0] = F
        if n > 7:
            P[6] = 0.8 * res; P[7] = 0.9 * res
        return P.astype(dtype)

    specs = []
    for k, (wl, F, E, B) in enumerate(data):
        specs.append(dict(d=(wl, F, E, B), planes=planes_of(F, np.float32), pek=None, best=None, out="figs", label=f"f{k}", ft="png"))
        specs.append(dict(d=(wl, F, E, B), planes=planes_of(F, np.float32), pek=planes_of(F, np.float64)[6] * 1.1,
                          best=(planes_of(F, np.float32)[7] * 0.95).astype(np.float32), out="", label=f"g{k}", ft="pdf"))
    wl, F, E, B = data[2]
    specs.append(dict(d=(wl, F, E, B), planes=planes_of(F, np.float64), pek=None, best=planes_of(F, np.float64)[6], out="a/b/", label="f64", ft="png"))
    sub = (wl > 4700) & (wl < 6550)          # 6700 view empty, 6500 view partial
    specs.append(dict(d=(wl[sub], F[:, sub], E[:, sub], B[:, sub]), planes=planes_of(F[:, sub], np.float32), pek=None,
                      best=planes_of(F[:, sub], np.float64)[7], out="o", label="sub", ft="png"))
    specs.append(dict(d=(wl, F, E, B), planes=planes_of(F, np.float32, n=7), pek=None, best=None, out="o", label="x", ft="png"))
    specs.append(dict(d=(wl, F, E, B), planes=planes_of(F, np.float32), pek=np.zeros((2, 3)), best=None, out="o", label="x", ft="png"))
    specs.append(dict(d=(wl, F, E, B), planes=planes_of(F, np.float32), pek=None, best=np.zeros((2, 3), np.float32), out="o", label="x", ft="png"))

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cases, lines = [], []
        for i, s in enumerate(specs):
            d = tmp / f"c{i}"; d.mkdir()
            wl, F, E, B = s["d"]
            c = {"output_path": s["out"], "label": s["label"], "fig_type": s["ft"]}
            for k, v in (("wl", wl), ("flux", F), ("err", E), ("bad", B), ("planes", s["planes"]), ("pek", s["pek"]), ("best", s["best"])):
                if v is None:
                    c[k] = None; continue
                np.save(d / f"{k}.npy", v); c[k] = str(d / f"{k}.npy")
            np.asarray(wl, float).tofile(d / "wl.f64"); np.asarray(F, float).tofile(d / "flux.f64"); np.asarray(E, float).tofile(d / "err.f64")
            np.asarray(B, np.uint8).tofile(d / "bad.u8"); s["planes"].tofile(d / "planes.bin")
            pk = "N"
            if s["pek"] is not None:
                np.asarray(s["pek"], float).tofile(d / "pek.f64"); pk = "Y"
            bk = "N"
            if s["best"] is not None:
                s["best"].tofile(d / "best.bin"); bk = "f32" if s["best"].dtype == np.float32 else "f64"
            h = lambda t: "x" + t.encode().hex()
            nf, nw = F.shape
            # shape-error cases: the arrays carry their own sizes; Rust gets the element counts through (nf, nw, nplanes)
            lines.append(" ".join([str(d), str(nf), str(nw), str(s["planes"].shape[0]), "f32" if s["planes"].dtype == np.float32 else "f64",
                                   pk, bk, h(s["out"]), h(s["label"]), h(s["ft"])]))
            cases.append(c)
        cj = tmp / "cases.json"; cj.write_text(json.dumps(cases))
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
        env["MPLBACKEND"] = "Agg"; env["MPLCONFIGDIR"] = str(tmp)
        py = json.loads(subprocess.check_output([MPL_PY, "-I", str(HERE / "plot_capture_diag.py"), ref, str(cj)], env=env))
        (tmp / "cases.txt").write_text("\n".join(lines) + "\n")
        os.environ["CASES"] = str(tmp / "cases.txt")
        with native_driver(None, RUST, features="openblas64 plots") as run:
            out = run(b"").decode().splitlines()
    rs, q = [], 0
    while q < len(out):
        h = out[q].split(" "); q += 1
        if h[0] == "ERR":
            rs.append({"err": unhex(h[1])}); continue
        figs = []
        for _ in range(int(h[1])):
            f = out[q].split(" "); q += 1
            fig = {"path": unhex(f[1]), "size": f[2].split(","), "xlabel": unhex(f[3]), "ylabel": unhex(f[4]), "title": unhex(f[5]),
                   "lsize": f[6], "ncol": int(f[7]), "lines": []}
            for _ in range(int(f[8])):
                l = out[q].split(" "); q += 1
                fig["lines"].append({"x": l[1].split(","), "y": l[2].split(","), "color": unhex(l[3]), "lw": l[4],
                                     "alpha": None if l[5] == "N" else l[5], "label": unhex(l[6])})
            figs.append(fig)
        rs.append({"figs": figs})
    colors = sorted({l["color"] for r in rs if "figs" in r for f in r["figs"] for l in f["lines"]})
    conv = json.loads(subprocess.check_output([MPL_PY, "-I", "-c",
        "import json,sys,struct,matplotlib.colors as m;print(json.dumps({c:[f\"{struct.unpack('=Q',struct.pack('=d',float(v)))[0]:016x}\" for v in m.to_rgba(c)] for c in json.loads(sys.argv[1])}))",
        json.dumps(colors)], env=env))
    bad = nvals = nfigs = 0
    for i, (p, r) in enumerate(zip(py, rs)):
        d = []
        if "err" in p or "err" in r:
            if p.get("err") != r.get("err"): d.append(f"py {p.get('err')} rs {r.get('err')}")
        else:
            if p["saved"] != [f["path"] for f in r["figs"]]: d.append("saved list")
            if len(p["figs"]) != len(r["figs"]): d.append("nfigs")
            for k, (a, b) in enumerate(zip(p["figs"], r["figs"])):
                nfigs += 1
                if a["path"] != b["path"]: d.append(f"fig{k}.path")
                if [hb(v) for v in a["size"]] != b["size"]: d.append(f"fig{k}.size")
                for key in ("xlabel", "ylabel", "title"):
                    if a[key] != b[key]: d.append(f"fig{k}.{key}")
                if a["legend"] is None or hb(a["legend"]["size"]) != b["lsize"] or a["legend"]["ncol"] != b["ncol"]: d.append(f"fig{k}.legend")
                if len(a["lines"]) != len(b["lines"]): d.append(f"fig{k}.nlines"); continue
                for n, (la, lb) in enumerate(zip(a["lines"], b["lines"])):
                    exp = {"x": lb["x"], "y": lb["y"], "rgba": conv[lb["color"]], "lw": lb["lw"], "alpha": lb["alpha"], "label": lb["label"]}
                    for key, v in exp.items():
                        if la[key] != v: d.append(f"fig{k}.line{n}.{key}")
                    nvals += len(la["x"]) + len(la["y"])
        if d:
            bad += 1; print(f"case {i}: MISMATCH {d[:6]}")
        else:
            print(f"case {i}: identical ({p.get('err') or str(len(p['figs'])) + ' figures'})")
    print(f"plot_first_last_rss_diagnostics (matplotlib vs kuva input): {len(specs)} cases, {nfigs} figures, {nvals} values "
          f"{'identical' if bad == 0 else 'DIFFER'}; {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
