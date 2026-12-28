"""Data parity of dap_tools.plot_spec_simple / plot_spectra_simple (matplotlib) and src/plot_spec_simple.rs::simple_figure.

Inputs (read-only): the pinned reference's example m_dap-4-00006109.output.fits with its one-row
m_dap-4-00006109.rsp.txt (defaults, no_model, no_st, log, wavelength windows, figsize), the three-row
dap-4-00006109.rsp.txt with (3, 6, nx) cubes built from fibres of the four binned SFrames for plot_spectra_simple
(n_sp 0, 1, 2, -1; table and cube index errors), 6-row files from the binned SFrames, a missing RSP and a missing file.
Matplotlib comes from a read-only conda environment (MPL_PY, default lvmdap-2.1.5); capture in plot_capture_simple.py.
Compared exactly: error text, savefig path and kwargs, figure size, gridspec arguments, panel slots and sharing, ax2
axis off, limits, every ax0/ax1 line (x/y bits, RGBA from vel_map_CLC or the named colour, lw with None = rcParams
default, alpha, label), spans, the fill_between arguments, minor locator, hidden x axis, legend, every text with
position, font size and colour, labels and y scale.
Usage: check_plot_spec_simple.py REF BIN_ROOT
"""
import json
import os
import shutil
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
use std::io::Read;
use lvmdap_rs::plot_spec::PText;
use lvmdap_rs::plot_spec_simple::*;
fn f1(s: &str) -> f64 { f64::from_bits(u64::from_str_radix(s, 16).unwrap()) }
fn hx(s: &str) -> String { format!("x{}", s.bytes().map(|b| format!("{b:02x}")).collect::<String>()) }
fn st(s: &str) -> String { String::from_utf8((1..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()).unwrap() }
fn bits(v: &[f64]) -> String { v.iter().map(|x| format!("{:016x}", x.to_bits())).collect::<Vec<_>>().join(",") }
fn col(c: &SColor) -> String { match c { SColor::Name(n) => format!("N{}", hx(n)), SColor::Rgba(v) => format!("R{}", bits(v)) } }
fn pl(tag: &str, l: &SLine) {
    println!("{tag} {} {} {} {} {} {}", bits(&l.x), bits(&l.y), col(&l.color), l.lw.map(|w| bits(&[w])).unwrap_or("N".into()),
             l.alpha.map(|w| bits(&[w])).unwrap_or("N".into()), l.label.as_deref().map(hx).unwrap_or("N".into()));
}
fn pt(tag: &str, t: &PText) { println!("{tag} {} {} {}", bits(&[t.x, t.y]), hx(&t.text), t.fontsize.map(|w| bits(&[w])).unwrap_or("N".into())); }
fn main() {
    let mut inp = String::new(); std::io::stdin().read_to_string(&mut inp).unwrap();
    for l in inp.lines() {
        let p: Vec<&str> = l.split(' ').collect();
        let b = |s: &str| s == "1";
        let mut a = SimpleArgs::default();
        a.n_sp = if p[0] == "S" { None } else { Some(p[0].parse().unwrap()) };
        a.dir = st(p[1]); a.file = st(p[2]); a.x_min = f1(p[3]); a.x_max = f1(p[4]); a.y_min = f1(p[5]); a.y_max = f1(p[6]);
        a.text = st(p[7]); a.file_ssp = st(p[8]); a.no_st = b(p[9]); a.no_model = b(p[10]); a.log = b(p[11]); a.output = st(p[12]);
        a.figsize = (f1(p[13]), f1(p[14]));
        match simple_figure(&a) {
            Err(e) => println!("ERR {}", hx(&e)),
            Ok(f) => {
                let svg = render(&f); assert!(svg.starts_with("<svg"));
                println!("FIG {} {} {} {} {} {} {} {} {} {}", hx(&f.output), bits(&[f.figsize.0, f.figsize.1]), bits(&[f.xlim.0, f.xlim.1]),
                         bits(&[f.ylim0.0, f.ylim0.1]), bits(&[f.ylim1.0, f.ylim1.1]), f.log,
                         f.legend.iter().map(|s| hx(s)).collect::<Vec<_>>().join(","), f.ax0_lines.len(), f.ax1_lines.len(), f.ax2_texts.len());
                println!("LAB {} {} {} {}", hx(&f.ylabel0), hx(&f.ylabel1), hx(&f.xlabel), f.spans.iter().map(|s| bits(&[s.0, s.1])).collect::<Vec<_>>().join("|"));
                println!("FILL {} {} {} {} {}", bits(&f.fill.0), bits(&f.fill.1), bits(&f.fill.2), bits(&f.fill.3), bits(&[f.fill.4]));
                pt("T0", &f.ax0_text);
                for x in &f.ax0_lines { pl("L0", x); }
                for x in &f.ax1_lines { pl("L1", x); }
                for t in &f.ax2_texts { pt("T2", t); }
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
    ex = Path(ref) / "_examples/output_dap"
    fit = str(ex / "m_dap-4-00006109.output.fits")
    rsp_m, rsp3 = str(ex / "m_dap-4-00006109.rsp.txt"), str(ex / "dap-4-00006109.rsp.txt")
    rng = np.random.default_rng(5150)
    tmp = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
    made, cubes = [], []
    for k, p in enumerate(sorted(Path(root).glob("*/*/*/lvmSFrame-bin-*.fits"))):
        with fits.open(p) as h:
            wl = np.asarray(h["WAVE"].data, float); F = np.asarray(h["FLUX"].data, float)
        rows = rng.choice(np.arange(5, 100), 3, replace=False)
        f = np.nan_to_num(F[rows]) + 1.0
        model = median_filter(f, size=(1, 41))
        cube = np.stack([f, model, model + 0.1 * (f - model), f - 0.05 * model, 0.02 * f, 0.97 * f], axis=1)  # (3, 6, nx)
        hdr = fits.Header(); hdr["CRVAL1"] = float(wl[0]); hdr["CDELT1"] = float(wl[1] - wl[0]); hdr["CRPIX1"] = 1
        out = tmp / f"cube{k}.fits"; fits.PrimaryHDU(cube, hdr).writeto(out); cubes.append(str(out))
        out = tmp / f"bin{k}.fits"; fits.PrimaryHDU(cube[0], hdr).writeto(out); made.append(str(out))
        if k == 0:
            fits.PrimaryHDU(cube[:2], hdr).writeto(tmp / "cube_two.fits")
    S = dict(fn="plot_spec_simple", dir="", file=fit, file_ssp=rsp_m, text="dap-4-00006109", output="o/simple.pdf", y_min=-0.5, y_max=30)
    specs = [dict(S), dict(S, no_model=True), dict(S, no_st=True), dict(S, log=True, y_min=0.05), dict(S, x_min=6500, x_max=6600),
             dict(S, x_min=4800, x_max=5030, figsize=(19, 9)), dict(fn="plot_spec_simple", dir="", file=fit, file_ssp=rsp_m),
             dict(S, file_ssp="no_such.rsp"), dict(S, file="no_such.fits")]
    for m in made:
        specs.append(dict(fn="plot_spec_simple", dir=str(Path(m).parent), file=Path(m).name, file_ssp=rsp_m, text="bin", y_min=-0.5, y_max=3))
    for j, c in enumerate(cubes):
        P = dict(fn="plot_spectra_simple", dir=str(Path(c).parent), file=Path(c).name, file_ssp=rsp3, text="cube", y_min=-0.5, y_max=3,
                 output=f"o/sp{j}.png")
        specs += [dict(P, n_sp=n) for n in ((0, 1, 2, -1) if j == 0 else (j % 3,))]
        if j == 0:
            specs += [dict(P, n_sp=1, no_model=True, log=True, y_min=0.01), dict(P, n_sp=3), dict(P, n_sp=-4)]
    specs.append(dict(fn="plot_spectra_simple", dir=str(tmp), file="cube_two.fits", file_ssp=rsp3, n_sp=2))
    defaults = dict(dir='output/', file='output.m_lvmSCFrame-00006109.fits.gz', x_min=3600, x_max=9400, y_min=-0.2, y_max=2, text='',
                    file_ssp='output/m_lvmSCFrame-00006109', no_st=False, no_model=False, log=False, output='junk.pdf', figsize=(22, 12), n_sp=0)
    h = lambda s: "x" + s.encode().hex()
    b = lambda v: "1" if v else "0"
    cases, lines = [], []
    for s in specs:
        a = {**defaults, **s}
        cases.append({"fn": s["fn"], "kw": {k: v for k, v in s.items() if k != "fn"}})
        lines.append(" ".join(["S" if s["fn"] == "plot_spec_simple" else str(a["n_sp"]), h(a["dir"]), h(a["file"]), hb(a["x_min"]), hb(a["x_max"]),
                               hb(a["y_min"]), hb(a["y_max"]), h(a["text"]), h(a["file_ssp"]), b(a["no_st"]), b(a["no_model"]), b(a["log"]),
                               h(a["output"]), hb(a["figsize"][0]), hb(a["figsize"][1])]))
    cj = tmp / "cases.json"; cj.write_text(json.dumps(cases))
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env["MPLBACKEND"] = "Agg"; env["MPLCONFIGDIR"] = str(tmp)
    py = json.loads(subprocess.check_output([MPL_PY, "-I", str(HERE / "plot_capture_simple.py"), ref, str(cj)], env=env))
    with native_driver(None, RUST, features="openblas64 plots") as run:
        out = run(("\n".join(lines) + "\n").encode()).decode().splitlines()
    rs, q = [], 0

    def rl(t):
        return {"x": t[1].split(","), "y": t[2].split(","), "color": t[3], "lw": None if t[4] == "N" else t[4],
                "alpha": None if t[5] == "N" else t[5], "label": None if t[6] == "N" else unhex(t[6])}

    def rt(t):
        return [t[1].split(","), unhex(t[2]), None if t[3] == "N" else t[3]]
    while q < len(out):
        t = out[q].split(" "); q += 1
        if t[0] == "ERR":
            rs.append({"err": unhex(t[1])}); continue
        f = {"path": unhex(t[1]), "size": t[2].split(","), "xlim": t[3].split(","), "ylim0": t[4].split(","), "ylim1": t[5].split(","),
             "log": t[6] == "true", "legend": [unhex(x) for x in t[7].split(",")]}
        n0, n1, n2 = int(t[8]), int(t[9]), int(t[10])
        lb = out[q].split(" "); q += 1
        f["ylabel0"], f["ylabel1"], f["xlabel"], f["spans"] = unhex(lb[1]), unhex(lb[2]), unhex(lb[3]), [x.split(",") for x in lb[4].split("|")]
        fl = out[q].split(" "); q += 1
        f["fill"] = [fl[1].split(","), fl[2].split(","), fl[3].split(","), fl[4].split(","), fl[5]]
        f["text0"] = rt(out[q].split(" ")); q += 1
        f["lines0"] = [rl(out[q + i].split(" ")) for i in range(n0)]; q += n0
        f["lines1"] = [rl(out[q + i].split(" ")) for i in range(n1)]; q += n1
        f["texts2"] = [rt(out[q + i].split(" ")) for i in range(n2)]; q += n2
        rs.append({"fig": f})
    names = sorted({l["color"][1:] for r in rs if "fig" in r for l in r["fig"]["lines0"] + r["fig"]["lines1"] if l["color"][0] == "N"} | {"x" + b"black".hex()})
    conv = json.loads(subprocess.check_output([MPL_PY, "-I", "-c",
        "import json,sys,struct,matplotlib.colors as m;B=lambda t:[f\"{struct.unpack('=Q',struct.pack('=d',float(v)))[0]:016x}\" for v in t];"
        "a=json.loads(sys.argv[1]);print(json.dumps({c:B(m.to_rgba(bytes.fromhex(c[1:]).decode())) for c in a} | {'grey1':B(m.to_rgba('grey',1.0))}))",
        json.dumps(names)], env=env))
    black = conv["x" + b"black".hex()]
    bad = nfig = nvals = 0
    for i, (p, r) in enumerate(zip(py, rs)):
        d = []
        if "err" in p or "err" in r:
            if p.get("err") != r.get("err"): d.append(f"py {p.get('err')} rs {r.get('err')}")
        elif ("fig" in p) != ("fig" in r):
            d.append("figure presence")
        else:
            nfig += 1; a, e = p["fig"], r["fig"]
            lwd = hb(a["lw_default"]); fsd = hb(a["fs_default"])

            def cmp_lines(pa, ra, tag):
                if len(pa) != len(ra): d.append(f"{tag}.n {len(pa)}/{len(ra)}"); return 0
                n = 0
                for k, (x, y) in enumerate(zip(pa, ra)):
                    rgba = conv[y["color"][1:]] if y["color"][0] == "N" else y["color"][1:].split(",")
                    exp = {"x": y["x"], "y": y["y"], "rgba": rgba, "lw": y["lw"] or lwd, "alpha": y["alpha"], "ls": "-", "label": y["label"]}
                    for key, v in exp.items():
                        if x[key] != v: d.append(f"{tag}{k}.{key}")
                    n += len(x["x"]) + len(x["y"])
                return n
            if a["path"] != e["path"]: d.append("path")
            if a["skw"] != {"transparent": "False", "facecolor": "white", "edgecolor": "white"} or a["nsaved"] != 1: d.append("savefig kwargs")
            if a["size"] != e["size"]: d.append("size")
            if a["gridspec"] != {"nrows": "5", "ncols": "7", "left": "0.075", "right": "0.97", "hspace": "0.0", "wspace": "0.05",
                                 "bottom": "0.12", "top": "0.99"}: d.append("gridspec")
            if a["slots"] != [[0, 4, 0, 6], [4, 5, 0, 6], [0, 5, 6, 7]] or not a["shared"] or a["ax2_on"]: d.append("panels")
            if a["xlim0"] != e["xlim"] or a["xlim1"] != e["xlim"]: d.append("xlim")
            if a["ylim0"] != e["ylim0"] or a["ylim1"] != e["ylim1"]: d.append(f"ylim {a['ylim0']} {e['ylim0']}")
            nvals += cmp_lines(a["lines0"], e["lines0"], "ax0.") + cmp_lines(a["lines1"], e["lines1"], "ax1.")
            if a["spans0"] != [[s, conv["grey1"], 10] for s in e["spans"]]: d.append("spans")
            ef = e["fill"]
            if a["fills"] != [[ef[0], ef[1], ef[2], ef[3], ef[4], ["alpha", "color"]]]: d.append("fill_between")
            nvals += len(ef[0]) * 3
            if a["minor"] != hb(100) or a["xvis0"]: d.append("x axis")
            lg = a["legend"]
            if lg is None or lg["texts"] != e["legend"] or lg["loc"] != [0.5, 0.7] or lg["frameon"] or lg["handlelength"] != 1.5 \
                    or lg["ncols"] != 2 or lg["columnspacing"] != 0.15 or lg["size"] != 22.0: d.append("legend")
            if a["texts0"] != [e["text0"][:2] + [e["text0"][2], black]]: d.append("text0")
            if a["texts1"] != []: d.append("texts1")
            if a["texts2"] != [[t[0], t[1], t[2] or fsd, black] for t in e["texts2"]]: d.append(f"texts2 {[t[1] for t in a['texts2']][:3]} {[t[1] for t in e['texts2']][:3]}")
            if a["ylabel0"] != [e["ylabel0"], 23.0] or a["ylabel1"] != [e["ylabel1"], 23.0] or a["xlabel1"] != [e["xlabel"], 23.0]: d.append("labels")
            if a["yscale"] != ("log" if e["log"] else "linear"): d.append("yscale")
        if d:
            bad += 1; print(f"case {i}: MISMATCH {d[:8]}")
        else:
            print(f"case {i}: identical ({p.get('err') or 'figure'})")
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"plot_spec_simple / plot_spectra_simple (matplotlib vs kuva input): {len(specs)} cases, {nfig} figures, {nvals} values; "
          f"{len(specs) - bad} identical, {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
