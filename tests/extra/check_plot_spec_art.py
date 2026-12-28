"""Data parity of dap_tools.plot_spec_art / plot_spec_art_hdu (matplotlib) and src/plot_spec_art.rs::art_figure.

Also plot_spec_art_working (archival variant: read_rsp first, np.median normalisation, try/except polyfit, raw
powers): the 16-inset call, the defaults (polyfit), gamma 1 / 0.5, show_scale False, a missing RSP, a 7-row file
and the binned files.
Inputs (read-only): the pinned reference's example m_dap-4-00006109.output.fits with the dap.py / dap_v120 call
(16 insets, plot_el on the long emission-line list, gamma 0.5, y_min -0.5 through CPython's complex power, plot_res,
n_ord 2), as a file (plot_spec_art) and as an in-memory HDU in float64 and float32 (plot_spec_art_hdu; the dap.py
average HDU is float32); 6-row files built from fibres of the four binned SFrames. Variants: the defaults (gamma 0.3,
y_min -0.2, show_scale, n_ord 11 with the ratio polyfit when S/N > 3), gamma 1, positive y_min with log, no_st,
no_model, do_legend False; hdu=None (returns 0); a 7-row file (UnboundLocalError); a missing file; the float32 polyfit
branch (refused).
Matplotlib comes from a read-only conda environment (MPL_PY, default lvmdap-2.1.5); capture in plot_capture_art.py.
Compared exactly: printed lines, return value, error text, savefig path and kwargs, figure size, gridspec arguments
and panel rows, ax2 ticks, limits, every ax0 and inset line (x/y bits, RGBA, lw with None = rcParams default, alpha,
label), spans, minor locator, legend, inset bounds / limits / y labels / texts with their box, texts, labels and font
sizes, y scale, and no zoom indicators.
Usage: check_plot_spec_art.py REF BIN_ROOT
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
use lvmdap_rs::plot_spec::{InsetArg, PLine, PText};
use lvmdap_rs::plot_spec_art::*;
fn f1(s: &str) -> f64 { f64::from_bits(u64::from_str_radix(s, 16).unwrap()) }
fn fv(s: &str) -> Vec<f64> { s.split(',').map(f1).collect() }
fn hx(s: &str) -> String { format!("x{}", s.bytes().map(|b| format!("{b:02x}")).collect::<String>()) }
fn st(s: &str) -> String { String::from_utf8((1..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()).unwrap() }
fn bits(v: &[f64]) -> String { v.iter().map(|x| format!("{:016x}", x.to_bits())).collect::<Vec<_>>().join(",") }
fn pl(tag: &str, l: &PLine) {
    println!("{tag} {} {} {} {} {} {}", bits(&l.x), bits(&l.y), hx(&l.color), l.lw.map(|w| bits(&[w])).unwrap_or("N".into()),
             l.alpha.map(|w| bits(&[w])).unwrap_or("N".into()), l.label.as_deref().map(hx).unwrap_or("N".into()));
}
fn pt(tag: &str, t: &PText) { println!("{tag} {} {} {}", bits(&[t.x, t.y]), hx(&t.text), t.fontsize.map(|w| bits(&[w])).unwrap_or("N".into())); }
fn main() {
    let mut inp = String::new(); std::io::stdin().read_to_string(&mut inp).unwrap();
    for l in inp.lines() {
        let p: Vec<&str> = l.split(' ').collect();
        let b = |s: &str| s == "1";
        let source = match p[0] {
            "F" => ArtSource::File { dir: st(p[1]), file: st(p[2]) },
            "HN" => ArtSource::Hdu(None),
            k => {
                let h = lvmdap_rs::pyfits::read_hdus(std::path::Path::new(&st(p[2]))).unwrap();
                let img = h[0].data.as_ref().unwrap();
                let lvmdap_rs::pyfits::Pixels::F64(v) = &img.pixels else { panic!("f64 file expected") };
                let num = |key: &str| match h[0].header.get(key) { Some(lvmdap_rs::pyfits::Value::Int(v)) => *v as f64,
                    Some(lvmdap_rs::pyfits::Value::Float(v)) => *v, o => panic!("{key} {o:?}") };
                let d = if k == "H32" { ArtData::F32(v.iter().map(|&x| x as f32).collect()) } else { ArtData::F64(v.clone()) };
                ArtSource::Hdu(Some((d, img.shape[0], img.shape[1], num("CRVAL1"), num("CDELT1"), num("CRPIX1"))))
            }
        };
        let mut a = ArtArgs::new(source);
        a.x_min = f1(p[3]); a.x_max = f1(p[4]); a.y_min = f1(p[5]); a.y_max = f1(p[6]); a.text = st(p[7]); a.no_st = b(p[8]);
        a.no_model = b(p[9]); a.log = b(p[10]); a.output = st(p[11]); a.do_legend = b(p[12]);
        a.insets = if p[13] == "N" { None } else { Some(p[13].split('|').map(|q| { let v: Vec<&str> = q.split(';').collect(); let n = fv(v[0]);
            InsetArg { rect: [n[0], n[1], n[2], n[3]], xlim: (n[4], n[5]), ylim: (n[6], n[7]), label: st(v[1]) } }).collect()) };
        a.y0_d = f1(p[14]); a.y1_d = f1(p[15]); a.plot_el = b(p[16]);
        a.tab_el_wl = if p[17] == "N" { None } else { Some(lvmdap_rs::lines::read_tab_el(&st(p[17])).unwrap().iter().map(|r| r.wl).collect()) };
        a.plot_res = b(p[18]); a.show_scale = b(p[19]); a.n_ord = p[20].parse().unwrap(); a.gamma = f1(p[21]);
        a.working = if p[22] == "N" { None } else { Some(st(p[22])) };
        match art_figure(&a) {
            Err(e) => println!("ERR {}", hx(&e)),
            Ok(o) => {
                let pr = if o.printed.is_empty() { "-".to_string() } else { o.printed.iter().map(|s| hx(s)).collect::<Vec<_>>().join(",") };
                if let Some(e) = &o.error { println!("ERRP {pr} {}", hx(e)); continue; }
                let Some(f) = o.fig else { println!("NONE {pr}"); continue };
                let svg = render(&f); assert!(svg.starts_with("<svg"));
                println!("FIG {pr} {} {} {} {} {} {} {} {} {}", hx(&f.output), bits(&[f.figsize.0, f.figsize.1]), bits(&[f.xlim.0, f.xlim.1]),
                         bits(&[f.ylim0.0, f.ylim0.1]), bits(&[f.ylim2.0, f.ylim2.1]), f.log,
                         f.legend.as_ref().map(|v| v.iter().map(|s| hx(s)).collect::<Vec<_>>().join(",")).unwrap_or("N".into()),
                         f.insets.len(), f.lines.len());
                println!("LAB {} {} {}", hx(&f.ylabel), hx(&f.xlabel), f.spans.iter().map(|s| bits(&[s.0, s.1])).collect::<Vec<_>>().join("|"));
                pt("T0", &f.text);
                for x in &f.lines { pl("L0", x); }
                for i in &f.insets {
                    println!("INS {} {} {} {} {} {} {}", bits(&i.rect), bits(&[i.xlim.0, i.xlim.1]), bits(&[i.ylim.0, i.ylim.1]),
                             i.ylabel.as_deref().map(hx).unwrap_or("N".into()), i.lines.len(), i.texts.len(),
                             format!("{};{};{}", hx(&i.label_box.0), hx(&i.label_box.1), bits(&[i.label_box.2])));
                    for x in &i.lines { pl("IL", x); }
                    for t in &i.texts { pt("IT", t); }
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
    ex = Path(ref) / "_examples/output_dap"
    fit = str(ex / "m_dap-4-00006109.output.fits")
    el = str(Path(ref) / "_legacy/emission_lines_long_list.LVM")
    rng = np.random.default_rng(1230)
    tmp = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
    made = []
    for k, p in enumerate(sorted(Path(root).glob("*/*/*/lvmSFrame-bin-*.fits"))):
        with fits.open(p) as h:
            wl = np.asarray(h["WAVE"].data, float); F = np.asarray(h["FLUX"].data, float)
        r = int(rng.integers(5, 100)); f = np.nan_to_num(F[r]) + 1.0
        model = median_filter(f, size=41)
        d = np.vstack([f, model, model + 0.1 * (f - model), f - 0.05 * model, 0.02 * f, 0.97 * f])
        hdr = fits.Header(); hdr["CRVAL1"] = float(wl[0]); hdr["CDELT1"] = float(wl[1] - wl[0]); hdr["CRPIX1"] = 1
        out = tmp / f"bin{k}.fits"; fits.PrimaryHDU(d, hdr).writeto(out); made.append(str(out))
        if k == 0:
            fits.PrimaryHDU(np.vstack([d, d[:1]]), hdr).writeto(tmp / "seven.fits")
    y_off, y_off2 = -1.09, -2.18
    ins = [(0.00, y_off, 0.09, 0.9, 3715, 3739, -1, 35, '[OII]'), (0.107, y_off, 0.09, 0.9, 4088, 4118, -0.5, 10, r'H$\delta$'),
           (0.213, y_off, 0.09, 0.9, 4324, 4357, -0.5, 18, r'H$\gamma$'), (0.320, y_off, 0.09, 0.9, 4851, 4872, -1.0, 38, r'H$\beta$'),
           (0.425, y_off, 0.09, 0.9, 4998, 5015, -1.0, 50, '[OIII]'), (0.530, y_off, 0.155, 0.9, 6543, 6590, -2, 220, r'H$\alpha$+[NII]'),
           (0.700, y_off, 0.09, 0.9, 6709, 6737, -0.5, 20, '[SII]'), (0.807, y_off, 0.09, 0.9, 9062, 9076, -1.0, 28, '[SIII]'),
           (0.910, y_off, 0.09, 0.9, 9526, 9537, -1.5, 82, '[SIII]'), (0.00, y_off2, 0.22, 0.9, 3801, 4099, -0.5, 3.2, '3800-4100'),
           (0.23, y_off2, 0.22, 0.9, 4801, 5099, -0.2, 2.8, '4800-5100'), (0.46, y_off2, 0.10, 0.9, 4363 - 8.1, 4363 + 7.9, -0.25, 0.8, '[OIII]'),
           (0.57, y_off2, 0.10, 0.9, 4472 - 8.1, 4472 + 7.9, -0.25, 0.8, 'HeI'), (0.68, y_off2, 0.10, 0.9, 7320 - 8, 7320 + 8, -0.2, 1.7, '[OII]'),
           (0.79, y_off2, 0.10, 0.9, 5755 - 6, 5755 + 6, -0.25, 2.5, '[NII]'), (0.90, y_off2, 0.10, 0.9, 6312 - 6, 6312 + 6, -0.25, 2.5, '[SIII]')]
    dap = dict(name="lab", text="lab", output="o/output_m.lab.png", c_map='CMRmap', insets=[list(i) for i in ins], y_min=-0.5, y_max=30,
               y0_d=0.3, y1_d=2.9, x_min=3600, x_max=9600, plot_el=True, tab_el=el, plot_res=True, show_scale=False, n_ord=2, gamma=0.5)
    specs = [dict(dap, fn="plot_spec_art", dir="", file=fit),
             dict(dap, fn="plot_spec_art_hdu", dir="", hdu_file=fit, hdu_dtype="float64"),
             dict(dap, fn="plot_spec_art_hdu", dir="", hdu_file=fit, hdu_dtype="float32", output="o/output_avg.lab.png"),
             dict(fn="plot_spec_art", dir="", file=fit),
             dict(fn="plot_spec_art_hdu", dir="", hdu_file=fit, hdu_dtype="float64"),
             dict(fn="plot_spec_art_hdu", dir="", hdu_file=fit, hdu_dtype="float32"),
             dict(fn="plot_spec_art", dir="", file=fit, gamma=1.0, no_st=True),
             dict(fn="plot_spec_art", dir="", file=fit, y_min=0.05, log=True, no_model=True, do_legend=False),
             dict(fn="plot_spec_art_hdu", dir="", hdu_file=None),
             dict(fn="plot_spec_art", dir=str(tmp), file="seven.fits"),
             dict(fn="plot_spec_art", dir="", file="no_such.fits")]
    for m in made:
        specs.append(dict(dap, fn="plot_spec_art", dir=str(Path(m).parent), file=Path(m).name, insets=[list(i) for i in ins[:3]]))
        specs.append(dict(fn="plot_spec_art_hdu", dir="", hdu_file=m, hdu_dtype="float32", gamma=0.5, y_min=-0.5, y_max=6, n_ord=2,
                          plot_res=True))
        specs.append(dict(fn="plot_spec_art", dir=str(Path(m).parent), file=Path(m).name, n_ord=11, show_scale=False))
    specs.append(dict(fn="plot_spec_art_hdu", dir="", hdu_file=made[0], hdu_dtype="float32"))
    rsp = str(ex / "m_dap-4-00006109.rsp.txt")
    W = dict(fn="plot_spec_art_working", file_ssp=rsp)
    specs += [dict(dap, **W, dir="", file=fit), dict(W, dir="", file=fit), dict(W, dir="", file=fit, gamma=1.0, show_scale=False),
              dict(W, dir="", file=fit, gamma=0.5, n_ord=2, plot_res=True, no_model=True), dict(W, dir="", file=fit, file_ssp="no_such.rsp"),
              dict(W, dir=str(tmp), file="seven.fits"), dict(W, dir="", file="no_such.fits")]
    for m in made:
        specs.append(dict(dap, **W, dir=str(Path(m).parent), file=Path(m).name, insets=[list(i) for i in ins[3:6]], y_max=6))
        specs.append(dict(W, dir=str(Path(m).parent), file=Path(m).name, show_scale=False, y_min=0.01, log=True))
    defaults = dict(x_min=3600, x_max=9600, y_min=-0.2, y_max=2, text='', no_st=False, no_model=False, log=False, output='junk.pdf',
                    do_legend=True, insets=None, y0_d=0.5, y1_d=2.5, plot_el=False, tab_el=None, plot_res=False, show_scale=True, n_ord=11,
                    gamma=0.3, dir='output/', file='output.m_lvmSCFrame-00006109.fits.gz', file_ssp=None)
    h = lambda s: "x" + s.encode().hex()
    b = lambda v: "1" if v else "0"
    cases, lines = [], []
    for s in specs:
        a = {**defaults, **s}
        kw = {k: v for k, v in s.items() if k not in ("tab_el", "fn", "hdu_file", "hdu_dtype")}
        if s["fn"] == "plot_spec_art_hdu":
            kw.pop("file", None)
        cases.append({"kw": kw, "tab_el": s.get("tab_el"), "fn": s["fn"], "hdu_file": s.get("hdu_file"), "hdu_dtype": s.get("hdu_dtype")})
        if s["fn"] in ("plot_spec_art", "plot_spec_art_working"):
            src = ["F", h(a["dir"]), h(a["file"])]
        elif s.get("hdu_file") is None:
            src = ["HN", "-", "-"]
        else:
            src = ["H32" if s["hdu_dtype"] == "float32" else "H64", "-", h(s["hdu_file"])]
        insv = "N" if a["insets"] is None else "|".join(",".join(hb(v) for v in i[:8]) + ";" + h(i[8]) for i in a["insets"])
        lines.append(" ".join(src + [hb(a["x_min"]), hb(a["x_max"]), hb(a["y_min"]), hb(a["y_max"]), h(a["text"]), b(a["no_st"]),
                                     b(a["no_model"]), b(a["log"]), h(a["output"]), b(a["do_legend"]), insv, hb(a["y0_d"]), hb(a["y1_d"]),
                                     b(a["plot_el"]), "N" if a["tab_el"] is None else h(a["tab_el"]), b(a["plot_res"]), b(a["show_scale"]),
                                     str(a["n_ord"]), hb(a["gamma"]), "N" if s["fn"] != "plot_spec_art_working" else h(a["file_ssp"])]))
    cj = tmp / "cases.json"; cj.write_text(json.dumps(cases))
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env["MPLBACKEND"] = "Agg"; env["MPLCONFIGDIR"] = str(tmp)
    py = json.loads(subprocess.check_output([MPL_PY, "-I", str(HERE / "plot_capture_art.py"), ref, str(cj)], env=env))
    with native_driver(None, RUST, features="openblas64 plots") as run:
        out = run(("\n".join(lines) + "\n").encode()).decode().splitlines()
    rs, q = [], 0

    def rl(t):
        return {"x": t[1].split(","), "y": t[2].split(","), "color": unhex(t[3]), "lw": None if t[4] == "N" else t[4],
                "alpha": None if t[5] == "N" else t[5], "label": None if t[6] == "N" else unhex(t[6])}

    def rt(t):
        return [t[1].split(","), unhex(t[2]), None if t[3] == "N" else t[3]]
    while q < len(out):
        t = out[q].split(" "); q += 1
        if t[0] == "ERR":
            rs.append({"err": unhex(t[1]), "printed": []}); continue
        if t[0] == "ERRP":
            rs.append({"err": unhex(t[2]), "printed": [] if t[1] == "-" else [unhex(x) for x in t[1].split(",")]}); continue
        pr = [] if t[1] == "-" else [unhex(x) for x in t[1].split(",")]
        if t[0] == "NONE":
            rs.append({"printed": pr}); continue
        f = {"printed": pr, "path": unhex(t[2]), "size": t[3].split(","), "xlim": t[4].split(","), "ylim0": t[5].split(","),
             "ylim2": t[6].split(","), "log": t[7] == "true", "legend": None if t[8] == "N" else [unhex(x) for x in t[8].split(",")]}
        ni, n0 = int(t[9]), int(t[10])
        lb = out[q].split(" "); q += 1
        f["ylabel"], f["xlabel"], f["spans"] = unhex(lb[1]), unhex(lb[2]), [x.split(",") for x in lb[3].split("|")]
        f["text0"] = rt(out[q].split(" ")); q += 1
        f["lines0"] = [rl(out[q + i].split(" ")) for i in range(n0)]; q += n0
        f["insets"] = []
        for _ in range(ni):
            t2 = out[q].split(" "); q += 1
            bx = t2[7].split(";")
            ins_ = {"rect": t2[1].split(","), "xlim": t2[2].split(","), "ylim": t2[3].split(","), "ylabel": None if t2[4] == "N" else unhex(t2[4]),
                    "box": [unhex(bx[0]), unhex(bx[1]), np.uint64(int(bx[2], 16)).view(np.float64).item()]}
            ins_["lines"] = [rl(out[q + i].split(" ")) for i in range(int(t2[5]))]; q += int(t2[5])
            ins_["texts"] = [rt(out[q + i].split(" ")) for i in range(int(t2[6]))]; q += int(t2[6])
            f["insets"].append(ins_)
        rs.append({"fig": f})
    colors = sorted({l["color"] for r in rs if "fig" in r for l in r["fig"]["lines0"] + [x for i in r["fig"]["insets"] for x in i["lines"]]}
                    | {"black"})
    conv = json.loads(subprocess.check_output([MPL_PY, "-I", "-c",
        "import json,sys,struct,matplotlib.colors as m;B=lambda t:[f\"{struct.unpack('=Q',struct.pack('=d',float(v)))[0]:016x}\" for v in t];"
        "a=json.loads(sys.argv[1]);print(json.dumps({c:B(m.to_rgba(c)) for c in a[0]} | {'grey07':B(m.to_rgba('grey',0.7))} | {f'{c}@{al}':B(m.to_rgba(c,al)) for c,al in a[1]}))",
        json.dumps([colors, sorted({(c, i["box"][2]) for r in rs if "fig" in r for i in r["fig"]["insets"] for c in i["box"][:2]})])], env=env))
    bad = refusals = nfig = nvals = 0
    for i, (p, r) in enumerate(zip(py, rs)):
        d = []
        if r.get("err", "").startswith("Unsupported"):
            refusals += 1; print(f"case {i}: refused ({r['err']}); python {'figure' if 'fig' in p else p.get('err')}"); continue
        if "err" in p or "err" in r:
            if p.get("err") != r.get("err"): d.append(f"py {p.get('err')} rs {r.get('err')}")
            elif p["printed"] != r["printed"]: d.append(f"printed before error {p['printed']} {r['printed']}")
        else:
            if p["printed"] != (r["fig"]["printed"] if "fig" in r else r["printed"]): d.append(f"printed {p['printed']} {r}"[:300])
            if ("fig" in p) != ("fig" in r): d.append("figure presence")
            elif "fig" not in p:
                if p["ret"] != "0": d.append(f"return {p['ret']}")
            else:
                nfig += 1; a, e = p["fig"], r["fig"]
                if p["ret"] != "None": d.append("return")
                lwd = hb(a["lw_default"])

                def cmp_lines(pa, ra, tag):
                    if len(pa) != len(ra): d.append(f"{tag}.n {len(pa)}/{len(ra)}"); return 0
                    n = 0
                    for k, (x, y) in enumerate(zip(pa, ra)):
                        exp = {"x": y["x"], "y": y["y"], "rgba": conv[y["color"]], "lw": y["lw"] or lwd, "alpha": y["alpha"], "ls": "-", "label": y["label"]}
                        got = dict(x, label=None if x["label"].startswith("_child") else x["label"])
                        for key, v in exp.items():
                            if got[key] != v:
                                d.append(f"{tag}{k}.{key}")
                                if key == "y" and os.environ.get("ART_DEBUG"):
                                    diff = [(j, a_, b_) for j, (a_, b_) in enumerate(zip(got[key], v)) if a_ != b_]
                                    print("DEBUG", tag, k, len(diff), diff[:4], file=sys.stderr)
                        n += len(x["x"]) + len(x["y"])
                    return n
                if a["path"] != e["path"]: d.append("path")
                if a["skw"] != {"transparent": "False", "facecolor": "white", "edgecolor": "white"} or a["nsaved"] != 1: d.append("savefig kwargs")
                if a["size"] != e["size"]: d.append("size")
                if a["gridspec"] != {"nrows": "10", "ncols": "6", "left": "0.075", "right": "0.97", "hspace": "0.0", "wspace": "0.05",
                                     "bottom": "0.15", "top": "0.9"}: d.append("gridspec")
                if a["rows"] != [[0, 10], [0, 3]] or a["ax2ticks"] != [[], []]: d.append("panels")
                for key, ek in (("xlim0", "xlim"), ("ylim0", "ylim0"), ("ylim2", "ylim2")):
                    if a[key] != e[ek]: d.append(f"{key} {a[key]} {e[ek]}")
                nvals += cmp_lines(a["lines0"], e["lines0"], "ax0.")
                if a["spans0"] != [[s, conv["grey07"], 10] for s in e["spans"]]: d.append("spans")
                if a["minor"] != hb(100): d.append("minor")
                if e["legend"] is None:
                    if a["legend"] is not None: d.append("legend presence")
                elif a["legend"] is None or a["legend"]["texts"] != e["legend"] or a["legend"]["loc"] != [0.03, 1.01] or not a["legend"]["frameon"] \
                        or a["legend"]["handlelength"] != 1.5 or a["legend"]["ncols"] != 5 or a["legend"]["columnspacing"] != 0.15 or a["legend"]["size"] != 22.0:
                    d.append("legend")
                if len(a["insets"]) != len(e["insets"]) or a["zooms"] != 0: d.append("insets")
                for k, (x, y) in enumerate(zip(a["insets"], e["insets"])):
                    if x["bounds"] != y["rect"] or x["xlim"] != y["xlim"] or x["ylim"] != y["ylim"]: d.append(f"inset{k}.geometry")
                    if x["ylabel"] != ([y["ylabel"], 23.0] if y["ylabel"] else ["", 10.0]): d.append(f"inset{k}.ylabel {x['ylabel']}")
                    if any(t != "" for t in x["yticklabels"]): d.append(f"inset{k}.yticklabels")
                    nvals += cmp_lines(x["lines"], y["lines"], f"inset{k}.")
                    box = [conv[f"{y['box'][0]}@{y['box'][2]}"], conv[f"{y['box'][1]}@{y['box'][2]}"]]
                    expt = [[t[0], t[1], t[2] or hb(10.0), conv["black"], box] for t in y["texts"]]
                    if x["texts"] != expt: d.append(f"inset{k}.texts")
                if a["texts0"] != [e["text0"][:2] + [e["text0"][2], conv["black"], None]]: d.append("text0")
                if a["ylabel"] != [e["ylabel"], 23.0] or a["xlabel"] != [e["xlabel"], 23.0]: d.append("labels")
                if a["yscale"] != ("log" if e["log"] else "linear"): d.append("yscale")
        if d:
            bad += 1; print(f"case {i}: MISMATCH {d[:8]}")
        else:
            print(f"case {i}: identical ({p.get('err') or ('figure' if 'fig' in p else 'returned ' + p['ret'])})")
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"plot_spec_art / plot_spec_art_hdu / plot_spec_art_working (matplotlib vs kuva input): {len(specs)} cases, {nfig} figures, {nvals} values; "
          f"{len(specs) - bad - refusals} identical, {refusals} refused, {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
