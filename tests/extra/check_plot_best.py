"""Data parity of StPopSynt.plot_best / plot_last (matplotlib) and src/plot_stpop.rs::plot_best_figure /
plot_last_figure (the kuva input). plot_last cases pass chi_sq / z / sigma / AV and also compare the patched
self.max_flux / self.min_flux (non-finite -> 1000 / -10).

Inputs: real WAVE, FLUX and 1/sqrt(IVAR) of fibres of the four binned SFrames; the model is a running median of the
flux scaled per case; `sel` the finite positive-flux pixels inside a wavelength window (the sel_nl_wl shape); best
AV / z / sigma, n_models and max/min flux vary. Branches: plot 0, 1 (interactive: refused in Rust), 2 with and
without a filename, 3; empty selection; NaN wavelength in the selection; NaN max_flux.
Matplotlib comes from a read-only conda environment (MPL_PY, default lvmdap-2.1.5).
Compared exactly: error text, whether a figure is saved, its path, dpi, size, title, every line as drawn (x/y bits
with masked samples NaN, RGBA, alpha, lw, label), legend loc/frameon and the limits.
Usage: check_plot_best.py REF BIN_ROOT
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
use lvmdap_rs::plot_stpop::*;
use lvmdap_rs::plot_spectra_ax::render_ax;
fn rd(p: &str) -> Vec<f64> { std::fs::read(p).unwrap().chunks_exact(8).map(|b| f64::from_ne_bytes(b.try_into().unwrap())).collect() }
fn f1(s: &str) -> f64 { f64::from_bits(u64::from_str_radix(s, 16).unwrap()) }
fn hx(s: &str) -> String { format!("x{}", s.bytes().map(|b| format!("{b:02x}")).collect::<String>()) }
fn st(s: &str) -> String { String::from_utf8((1..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()).unwrap() }
fn bits(v: &[f64]) -> String { v.iter().map(|x| format!("{:016x}", x.to_bits())).collect::<Vec<_>>().join(",") }
fn main() {
    let inp = std::fs::read_to_string(std::env::var("CASES").unwrap()).unwrap();
    for l in inp.lines() {
        let p: Vec<&str> = l.split(' ').collect();
        let d = p[0];
        let sel: Vec<bool> = std::fs::read(format!("{d}/sel.u8")).unwrap().iter().map(|&b| b != 0).collect();
        let fname = if p[2] == "N" { None } else { Some(st(p[2])) };
        if p[p.len() - 1] == "L" {
            let r = plot_last_figure(p[1].parse().unwrap(), fname.as_deref(), &rd(&format!("{d}/wave.f64")), &rd(&format!("{d}/flux.f64")),
                                     &rd(&format!("{d}/model.f64")), &sel, f1(p[4]), f1(p[5]), f1(p[6]), f1(p[7]), f1(p[8]), f1(p[9]));
            match r {
                Err(e) => println!("ERR {}", hx(&e)),
                Ok((fig, mm)) => {
                    println!("MM {}", bits(&[mm.0, mm.1]));
                    match fig {
                        None => println!("NONE"),
                        Some(f) => {
                            let svg = render_ax(&f.ax, "", ""); assert!(svg.starts_with("<svg"));
                            let a = &f.ax;
                            println!("FIG {} {} {} {} {} {} {} {}", hx(&f.filename), bits(&[f.dpi]), bits(&[f.figsize.0, f.figsize.1]), hx(&a.title),
                                     a.legend, bits(&[a.xlim.unwrap().0, a.xlim.unwrap().1]), bits(&[a.ylim.unwrap().0, a.ylim.unwrap().1]), a.lines.len());
                            for ln in &a.lines {
                                println!("L {} {} {} {} {} {}", bits(&ln.x), bits(&ln.y), hx(&ln.color), bits(&[ln.alpha]), bits(&[ln.lw]), hx(&ln.label));
                            }
                        }
                    }
                }
            }
            continue;
        }
        let r = plot_best_figure(p[1].parse().unwrap(), fname.as_deref(), &rd(&format!("{d}/wave.f64")), &rd(&format!("{d}/flux.f64")),
                                 &rd(&format!("{d}/sigma.f64")), &rd(&format!("{d}/model.f64")), &sel, p[3].parse().unwrap(),
                                 f1(p[4]), f1(p[5]), f1(p[6]), f1(p[7]), f1(p[8]));
        match r {
            Err(e) => println!("ERR {}", hx(&e)),
            Ok(None) => println!("NONE"),
            Ok(Some(f)) => {
                let svg = render_ax(&f.ax, "", "");
                assert!(svg.starts_with("<svg"));
                let a = &f.ax;
                println!("FIG {} {} {} {} {} {} {} {}", hx(&f.filename), bits(&[f.dpi]), bits(&[f.figsize.0, f.figsize.1]), hx(&a.title),
                         a.legend, bits(&[a.xlim.unwrap().0, a.xlim.unwrap().1]), bits(&[a.ylim.unwrap().0, a.ylim.unwrap().1]), a.lines.len());
                for ln in &a.lines {
                    println!("L {} {} {} {} {} {}", bits(&ln.x), bits(&ln.y), hx(&ln.color), bits(&[ln.alpha]), bits(&[ln.lw]), hx(&ln.label));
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
    rng = np.random.default_rng(1226)
    specs = []
    for k, p in enumerate(sorted(Path(root).glob("*/*/*/lvmSFrame-bin-*.fits"))):
        with fits.open(p) as h:
            wl = np.asarray(h["WAVE"].data, float)
            rows = [20 + 7 * k, 40 + 3 * k]
            F = np.asarray(h["FLUX"].data, float)[rows]
            with np.errstate(divide="ignore"):
                E = 1.0 / np.sqrt(np.asarray(h["IVAR"].data, float)[rows])
        for j in range(2):
            f = F[j]; e = np.where(np.isfinite(E[j]), E[j], 0.0)
            model = median_filter(np.nan_to_num(f), size=31) * rng.uniform(0.9, 1.1)
            w0, w1 = [(3800., 7000.), (4500., 9000.)][(k + j) % 2]
            sel = np.isfinite(f) & (f > 0) & (wl > w0) & (wl < w1)
            mx, mn = np.nanmax(f[sel]), np.nanmin(f[sel])
            base = dict(wave=wl, flux=f, sigma=e, model=model, sel=sel, n_models=int(rng.integers(3, 300)),
                        best=[rng.uniform(0, 2), rng.normal(0.004, 0.003), rng.uniform(20, 300)], maxmin=[mx, mn])
            specs.append(dict(base, plot=2, filename=f"best_{['redshift', 'sigma'][j]}.png"))
            if k == 0 and j == 0:
                specs += [dict(base, plot=0, filename="best_redshift.png"), dict(base, plot=2, filename=None),
                          dict(base, plot=3, filename="best_sigma.png"), dict(base, plot=1, filename="best_sigma.png"),
                          dict(base, plot=2, filename="x.png", sel=np.zeros_like(sel)),
                          dict(base, plot=0, filename="x.png", sel=np.zeros_like(sel)),
                          dict(base, plot=2, filename="x.png", maxmin=[np.nan, mn]),
                          dict(base, plot=2, filename="x.png", wave=np.where(sel, np.nan, wl)),
                          dict(base, plot=2, filename="x.png", best=[0.0, -0.0, np.inf])]
            L = dict(base, fn="last", best=[rng.uniform(0.5, 5), rng.normal(0.004, 0.003), rng.uniform(20, 300), rng.uniform(0, 2)])
            specs.append(dict(L, plot=2, filename=f"last_{k}{j}.png"))
            if k == 0 and j == 0:
                specs += [dict(L, plot=0, filename="l.png"), dict(L, plot=2, filename=None), dict(L, plot=3, filename="l.png"),
                          dict(L, plot=1, filename="l.png"), dict(L, plot=2, filename="l.png", sel=np.zeros_like(sel)),
                          dict(L, plot=0, filename="l.png", sel=np.zeros_like(sel)), dict(L, plot=2, filename="l.png", maxmin=[np.nan, mn]),
                          dict(L, plot=2, filename="l.png", maxmin=[np.inf, -np.inf]), dict(L, plot=0, filename="l.png", maxmin=[np.nan, np.nan]),
                          dict(L, plot=3, filename="l.png", maxmin=[np.nan, np.nan]),
                          dict(L, plot=2, filename="l.png", wave=np.where(sel, np.nan, wl)), dict(L, plot=2, filename="l.png", best=[np.nan, -0.0, np.inf, 1e-7])]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cases, lines = [], []
        h = lambda t: "x" + t.encode().hex()
        for i, s in enumerate(specs):
            d = tmp / f"c{i}"; d.mkdir()
            c = {"plot": s["plot"], "filename": s["filename"], "n_models": s["n_models"], "fn": s.get("fn", "best"),
                 "best": [float(v).hex() for v in s["best"]], "maxmin": [float(v).hex() for v in s["maxmin"]]}
            for key in ("wave", "flux", "sigma", "model", "sel"):
                np.save(d / f"{key}.npy", s[key]); c[key] = str(d / f"{key}.npy")
                if key == "sel":
                    np.asarray(s[key], np.uint8).tofile(d / "sel.u8")
                else:
                    np.asarray(s[key], float).tofile(d / f"{key}.f64")
            cases.append(c)
            lines.append(" ".join([str(d), str(s["plot"]), "N" if s["filename"] is None else h(s["filename"]), str(s["n_models"]),
                                   *[hb(v) for v in s["best"]], *[hb(v) for v in s["maxmin"]], "L" if s.get("fn") == "last" else "B"]))
        cj = tmp / "cases.json"; cj.write_text(json.dumps(cases))
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
        env["MPLBACKEND"] = "Agg"; env["MPLCONFIGDIR"] = str(tmp)
        py = json.loads(subprocess.check_output([MPL_PY, "-I", str(HERE / "plot_capture_best.py"), ref, str(cj)], env=env))
        (tmp / "cases.txt").write_text("\n".join(lines) + "\n")
        os.environ["CASES"] = str(tmp / "cases.txt")
        with native_driver(None, RUST, features="openblas64 plots") as run:
            out = run(b"").decode().splitlines()
    rs, q = [], 0
    while q < len(out):
        t = out[q].split(" "); q += 1
        mm = None
        if t[0] == "MM":
            mm = t[1].split(","); t = out[q].split(" "); q += 1
        if t[0] == "ERR": rs.append({"err": unhex(t[1])}); continue
        if t[0] == "NONE": rs.append({"none": True, "mm": mm}); continue
        fig = {"path": unhex(t[1]), "dpi": t[2], "size": t[3].split(","), "title": unhex(t[4]), "legend": t[5] == "true",
               "xlim": t[6].split(","), "ylim": t[7].split(","), "lines": []}
        for _ in range(int(t[8])):
            l = out[q].split(" "); q += 1
            fig["lines"].append({"x": l[1].split(","), "y": l[2].split(","), "color": unhex(l[3]), "alpha": l[4], "lw": l[5], "label": unhex(l[6])})
        rs.append({"fig": fig, "mm": mm})
    colors = sorted({l["color"] for r in rs if "fig" in r for l in r["fig"]["lines"]})
    conv = json.loads(subprocess.check_output([MPL_PY, "-I", "-c",
        "import json,sys,struct,matplotlib.colors as m;print(json.dumps({c:[f\"{struct.unpack('=Q',struct.pack('=d',float(v)))[0]:016x}\" for v in m.to_rgba(c)] for c in json.loads(sys.argv[1])}))",
        json.dumps(colors)], env=env))
    bad = refusals = nfig = nvals = 0
    for i, (p, r) in enumerate(zip(py, rs)):
        d = []
        if r.get("err", "").startswith("Unsupported"):
            refusals += 1; print(f"case {i}: refused ({r['err']}); python {p}"); continue
        if "err" in p or "err" in r:
            if p.get("err") != r.get("err"): d.append(f"py {p.get('err')} rs {r.get('err')}")
        elif "none" in p or "none" in r:
            if not ("none" in p and "none" in r): d.append("figure presence")
            elif specs[i].get("fn") == "last" and p["mm"] != r["mm"]: d.append(f"max/min flux {p['mm']} {r['mm']}")
        else:
            nfig += 1; a, b = p["fig"], r["fig"]
            if specs[i].get("fn") == "last" and p["mm"] != r["mm"]: d.append(f"max/min flux {p['mm']} {r['mm']}")
            if a["nsaved"] != 1: d.append("nsaved")
            if a["path"] != b["path"]: d.append("path")
            if hb(a["dpi"]) != b["dpi"]: d.append("dpi")
            for key in ("size", "title", "xlim", "ylim"):
                if a[key] != b[key]: d.append(f"{key} {a[key]} {b[key]}")
            if a["legend"] != ([2, False] if b["legend"] else None): d.append("legend")
            if len(a["lines"]) != len(b["lines"]): d.append("nlines")
            for n, (la, lb) in enumerate(zip(a["lines"], b["lines"])):
                exp = {"x": lb["x"], "y": lb["y"], "rgba": conv[lb["color"]], "alpha": lb["alpha"], "lw": lb["lw"], "label": lb["label"]}
                for key, v in exp.items():
                    if la[key] != v: d.append(f"line{n}.{key}")
                nvals += len(la["x"]) + len(la["y"])
        if d:
            bad += 1; print(f"case {i}: MISMATCH {d[:6]}")
        else:
            print(f"case {i}: identical ({p.get('err') or ('none' if 'none' in p else 'figure')})")
    print(f"StPopSynt.plot_best / plot_last (matplotlib vs kuva input): {len(specs)} cases, {nfig} figures, {nvals} values; "
          f"{len(specs) - bad - refusals} identical, {refusals} refused, {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
