"""Data parity of dap_tools.plot_spec, plot_spectra and plot_spec_no_sc (matplotlib) and src/plot_spec.rs::spec_figure (the kuva input).

Inputs (read-only): the pinned reference's example DAP outputs (_examples/output_dap: m_dap-4-00006109.output.fits
and the .rsp.txt tables) with the four dap_v120 calls (output_m_simple with insets and plot_el on the long emission
line list, output_m_6500 / 6700 / 5000), and 6-row output files built in a scratch directory from fibres of the four
binned SFrames (observed flux, a running-median model and derived planes; CRVAL1/CDELT1 from WAVE, integer CRPIX1).
Branches: dir non-empty, n_ord 2, show_scale False, no_st, no_model, plot_res, do_legend False, log, a zero in the
observed row (polyfit on inf), a 7-row file (UnboundLocalError on 'smooth'), a missing file.
plot_spectra: 3-fibre cubes from the binned SFrames with the dap_v120 calls (n_sp first/last), n_ord 2, plot_res,
show_scale False, no_model, a 7-plane cube and an out-of-range n_sp.
Matplotlib comes from a read-only conda environment (MPL_PY, default lvmdap-2.1.5).
Compared exactly: error text, savefig path and kwargs, figure size, gridspec arguments and panel rows, shared x, all
limits, every line (x/y bits, RGBA, lw with None = rcParams default, alpha, style, label), ax1 spans, minor locator,
legend (texts, loc, frameon, handlelength, ncols, columnspacing, size), insets (bounds, limits, empty y tick labels,
lines, texts, zoom indicator), texts, labels and font sizes, y scale.
Usage: check_plot_spec.py REF BIN_ROOT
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
use lvmdap_rs::plot_spec::*;
fn f1(s: &str) -> f64 { f64::from_bits(u64::from_str_radix(s, 16).unwrap()) }
fn fv(s: &str) -> Vec<f64> { s.split(',').map(f1).collect() }
fn hx(s: &str) -> String { format!("x{}", s.bytes().map(|b| format!("{b:02x}")).collect::<String>()) }
fn st(s: &str) -> String { String::from_utf8((1..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()).unwrap() }
fn bits(v: &[f64]) -> String { v.iter().map(|x| format!("{:016x}", x.to_bits())).collect::<Vec<_>>().join(",") }
fn pl(tag: &str, l: &PLine) {
    println!("{tag} {} {} {} {} {} {} {}", bits(&l.x), bits(&l.y), hx(&l.color), l.lw.map(|w| bits(&[w])).unwrap_or("N".into()),
             l.alpha.map(|w| bits(&[w])).unwrap_or("N".into()), l.solid, l.label.as_deref().map(hx).unwrap_or("N".into()));
}
fn pt(tag: &str, t: &PText) { println!("{tag} {} {} {} {}", bits(&[t.x, t.y]), hx(&t.text), t.fontsize.map(|w| bits(&[w])).unwrap_or("N".into()),
                                       t.color.as_deref().map(hx).unwrap_or("N".into())); }
fn main() {
    let mut inp = String::new(); std::io::stdin().read_to_string(&mut inp).unwrap();
    for l in inp.lines() {
        let p: Vec<&str> = l.split(' ').collect();
        let b = |s: &str| s == "1";
        let mut a = PlotSpecArgs::default();
        a.dir = st(p[0]); a.file = st(p[1]); a.x_min = f1(p[2]); a.x_max = f1(p[3]); a.y_min = f1(p[4]); a.y_max = f1(p[5]);
        a.text = st(p[6]); a.file_ssp = st(p[7]); a.no_st = b(p[8]); a.no_model = b(p[9]); a.log = b(p[10]); a.output = st(p[11]);
        a.do_legend = b(p[12]);
        a.insets = if p[13] == "N" { None } else { Some(p[13].split('|').map(|q| { let v: Vec<&str> = q.split(';').collect(); let n = fv(v[0]);
            InsetArg { rect: [n[0], n[1], n[2], n[3]], xlim: (n[4], n[5]), ylim: (n[6], n[7]), label: st(v[1]) } }).collect()) };
        a.y0_d = f1(p[14]); a.y1_d = f1(p[15]); a.plot_el = b(p[16]);
        a.tab_el_wl = if p[17] == "N" { None } else { Some(lvmdap_rs::lines::read_tab_el(&st(p[17])).unwrap().iter().map(|r| r.wl).collect()) };
        a.plot_res = b(p[18]); a.show_scale = b(p[19]); a.n_ord = p[20].parse().unwrap();
        if p[21] == "N" { a.variant = Variant::NoSc; } else if p[21] != "S" { a.variant = Variant::Spectra { n_sp: p[21].parse().unwrap() }; }
        match spec_figure(&a) {
            Err(e) => println!("ERR {}", hx(&e)),
            Ok(f) => {
                let svg = render(&f); assert!(svg.starts_with("<svg"));
                println!("FIG {} {} {} {} {} {} {} {} {} {}", hx(&f.output), bits(&[f.figsize.0, f.figsize.1]), bits(&[f.xlim.0, f.xlim.1]),
                         bits(&[f.ylim0.0, f.ylim0.1]), bits(&[f.ylim1.0, f.ylim1.1]), f.log,
                         f.legend.as_ref().map(|v| if v.is_empty() { "-".to_string() } else { v.iter().map(|s| hx(s)).collect::<Vec<_>>().join(",") }).unwrap_or("N".into()),
                         f.insets.len(), f.ax0_lines.len(), f.ax1_lines.len());
                println!("LAB {} {}", hx(&f.ylabel), hx(&f.xlabel));
                pt("T0", &f.ax0_text);
                println!("SP {}", f.ax1_spans.iter().map(|s| bits(&[s.0, s.1])).collect::<Vec<_>>().join("|"));
                for x in &f.ax0_lines { pl("L0", x); }
                for x in &f.ax1_lines { pl("L1", x); }
                for i in &f.insets {
                    // the test compares the indicator against to_rgba('black', 0.5)
                    assert!(i.zoom_edge == ("black".to_string(), 0.5));
                    println!("INS {} {} {} {} {}", bits(&i.rect), bits(&[i.xlim.0, i.xlim.1]), bits(&[i.ylim.0, i.ylim.1]), i.lines.len(), i.texts.len());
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
    fit, rsp_m, rsp = str(ex / "m_dap-4-00006109.output.fits"), str(ex / "m_dap-4-00006109.rsp.txt"), str(ex / "dap-4-00006109.rsp.txt")
    el = str(Path(ref) / "_legacy/emission_lines_long_list.LVM")
    rng = np.random.default_rng(1229)
    tmp = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
    made = []
    for k, p in enumerate(sorted(Path(root).glob("*/*/*/lvmSFrame-bin-*.fits"))):
        with fits.open(p) as h:
            wl = np.asarray(h["WAVE"].data, float); F = np.asarray(h["FLUX"].data, float)
        r = int(rng.integers(5, 100)); f = np.nan_to_num(F[r]) + 1.0
        model = median_filter(f, size=41)
        d = np.vstack([f, model, model + 0.1 * (f - model), f - 0.05 * model, 0.02 * f, 0.97 * f])
        out = tmp / f"bin{k}.fits"
        hdr = fits.Header(); hdr["CRVAL1"] = float(wl[0]); hdr["CDELT1"] = float(wl[1] - wl[0]); hdr["CRPIX1"] = 1
        fits.PrimaryHDU(d, hdr).writeto(out)
        made.append(str(out))
        if k == 0:
            z = d.copy(); z[0, 100] = 0.0
            fits.PrimaryHDU(z, hdr).writeto(tmp / "zero.fits"); made.append(str(tmp / "zero.fits"))
            fits.PrimaryHDU(np.vstack([d, d[:1]]), hdr).writeto(tmp / "seven.fits"); made.append(str(tmp / "seven.fits"))
    cubes = []
    for k, p in enumerate(sorted(Path(root).glob("*/*/*/lvmSFrame-bin-*.fits"))):
        with fits.open(p) as h:
            wl = np.asarray(h["WAVE"].data, float); F = np.asarray(h["FLUX"].data, float)
        rows = rng.choice(F.shape[0], 3, replace=False)
        f = np.nan_to_num(F[rows]) + 1.0
        model = median_filter(f, size=(1, 41))
        cube = np.stack([f, model, model + 0.1 * (f - model), f - 0.05 * model, 0.02 * f, 0.97 * f])
        hdr = fits.Header(); hdr["CRVAL1"] = float(wl[0]); hdr["CDELT1"] = float(wl[1] - wl[0]); hdr["CRPIX1"] = 1
        out = tmp / f"cube{k}.fits"; fits.PrimaryHDU(cube, hdr).writeto(out); cubes.append(str(out))
        if k == 0:
            out = tmp / "cube7.fits"; fits.PrimaryHDU(np.concatenate([cube, cube[:1]]), hdr).writeto(out); cubes.append(str(out))
    ins_simple = [[0.25, 0.5, 0.22, 0.47, 4840, 5020, -0.5, 16, ''], [0.01, 0.5, 0.22, 0.47, 3851, 3999, -0.5, 3, ''],
                  [0.52, 0.5, 0.22, 0.47, 6303, 6322, 0.5, 2, '[SIII]6312'], [0.76, 0.5, 0.22, 0.47, 9055, 9083, -0.5, 10, '[SIII]9069']]
    lab = "dap-4-00006109"
    v120 = [dict(dir='', file=fit, file_ssp=rsp_m, name=lab, text=lab, output=f"o/output_m_simple.{lab}.pdf", insets=ins_simple,
                 y_min=-3, y_max=66, y0_d=0.3, y1_d=2.9, x_min=3600, x_max=9600, plot_el=True, tab_el=el)]
    for lo, hi in ((6500, 6600), (6700, 6750), (4800, 5030)):
        v120.append(dict(dir='', file=fit, file_ssp=rsp_m, x_min=lo, x_max=hi, y_min=-0.2, y_max=15.5, name=lab, text=lab,
                         output=f"o/output_m_{lo}.{lab}.pdf"))
    specs = list(v120)
    specs += [dict(v120[1], file_ssp=rsp, n_ord=2), dict(v120[1], show_scale=False), dict(v120[2], no_st=True),
              dict(v120[3], no_model=True, plot_res=True), dict(v120[1], do_legend=False, log=True, y_min=0.05),
              dict(v120[0], plot_res=True, no_model=True)]
    for m in made:
        specs.append(dict(dir=str(Path(m).parent), file=Path(m).name, file_ssp=rsp_m, text="bin", output="x/b.png", y_min=-0.5, y_max=3.0,
                          insets=[[0.3, 0.5, 0.2, 0.4, 6540, 6590, 0.0, 3.0, 'Ha']], plot_el=True, tab_el=el))
    specs.append(dict(v120[1], file="no_such_file.fits"))
    for j, cfile in enumerate(cubes):
        for n_sp in ((0, 2) if j == 0 else (2,)):
            base = dict(fn="plot_spectra", dir="", file=cfile, n_sp=n_sp, file_ssp=rsp_m, name="cube", text="cube")
            specs.append(dict(base, output=f"o/output_first.c{j}.png", insets=ins_simple, y_min=-3, y_max=66, y0_d=0.3, y1_d=2.9,
                              x_min=3600, x_max=9600, plot_el=True, tab_el=el))
            if j == 0:
                specs += [dict(base, x_min=6500, x_max=6600, y_min=-0.2, y_max=15.5, output="o/f6500.png"),
                          dict(base, n_ord=2, plot_res=True, insets=ins_simple[2:], plot_el=True, tab_el=el, output="o/r.png"),
                          dict(base, n_ord=2, show_scale=False, no_model=True, output="o/s.png")]
    specs.append(dict(fn="plot_spectra", dir="", file=cubes[0], n_sp=3, output="o/x.png"))
    with fits.open(made[0]) as hh:
        fits.PrimaryHDU(np.concatenate([hh[0].data, hh[0].data[:1]]), hh[0].header).writeto(tmp / "seven2d.fits")
    N = dict(fn="plot_spec_no_sc")
    specs += [dict(v120[0], **N), dict(v120[1], **N), dict(v120[1], **N, show_scale=False), dict(v120[0], **N, show_scale=False, plot_res=True, no_model=True),
              dict(v120[3], **N, file_ssp=rsp, n_ord=2), dict(N, dir=str(tmp), file="seven2d.fits", file_ssp=rsp_m, show_scale=False),
              dict(v120[1], **N, file="no_such_file.fits"), dict(v120[1], **N, file_ssp="no_such.rsp")]
    for m in made:
        specs.append(dict(N, dir=str(Path(m).parent), file=Path(m).name, file_ssp=rsp_m, text="bin", output="x/n.png", y_min=-0.5, y_max=3.0,
                          show_scale=False, insets=[[0.3, 0.5, 0.2, 0.4, 6540, 6590, 0.0, 3.0, 'Ha']], plot_el=True, tab_el=el))
    defaults = dict(dir='output/', file='output.m_lvmSCFrame-00006109.fits.gz', x_min=3600, x_max=9600, y_min=-0.2, y_max=2, text='',
                    file_ssp='output/m_lvmSCFrame-00006109', no_st=False, no_model=False, log=False, output='junk.pdf', do_legend=True,
                    insets=None, y0_d=0.5, y1_d=2.5, plot_el=False, tab_el=None, plot_res=False, show_scale=True, n_ord=11,
                    fn="plot_spec", n_sp=0)
    h = lambda s: "x" + s.encode().hex()
    b = lambda v: "1" if v else "0"
    cases, lines = [], []
    for s in specs:
        a = {**defaults, **({"x_max": 9400} if s.get("fn") == "plot_spectra" else {}), **s}
        kw = {k: v for k, v in s.items() if k not in ("tab_el", "fn")}
        cases.append({"kw": kw, "tab_el": s.get("tab_el"), "fn": a["fn"]})
        ins = "N" if a["insets"] is None else "|".join(",".join(hb(v) for v in i[:8]) + ";" + h(i[8]) for i in a["insets"])
        lines.append(" ".join([h(a["dir"]), h(a["file"]), hb(a["x_min"]), hb(a["x_max"]), hb(a["y_min"]), hb(a["y_max"]), h(a["text"]),
                               h(a["file_ssp"]), b(a["no_st"]), b(a["no_model"]), b(a["log"]), h(a["output"]), b(a["do_legend"]), ins,
                               hb(a["y0_d"]), hb(a["y1_d"]), b(a["plot_el"]), "N" if a["tab_el"] is None else h(a["tab_el"]),
                               b(a["plot_res"]), b(a["show_scale"]), str(a["n_ord"]), {"plot_spec": "S", "plot_spec_no_sc": "N"}.get(a["fn"], str(a["n_sp"]))]))
    cj = tmp / "cases.json"; cj.write_text(json.dumps(cases))
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env["MPLBACKEND"] = "Agg"; env["MPLCONFIGDIR"] = str(tmp)
    py = json.loads(subprocess.check_output([MPL_PY, "-I", str(HERE / "plot_capture_spec.py"), ref, str(cj)], env=env))
    with native_driver(None, RUST, features="openblas64 plots") as run:
        out = run(("\n".join(lines) + "\n").encode()).decode().splitlines()
    rs, q = [], 0

    def rl(t):
        return {"x": t[1].split(","), "y": t[2].split(","), "color": unhex(t[3]), "lw": None if t[4] == "N" else t[4],
                "alpha": None if t[5] == "N" else t[5], "solid": t[6] == "true", "label": None if t[7] == "N" else unhex(t[7])}

    def rt(t):
        return [t[1].split(","), unhex(t[2]), None if t[3] == "N" else t[3], "black" if t[4] == "N" else unhex(t[4])]
    while q < len(out):
        t = out[q].split(" "); q += 1
        if t[0] == "ERR":
            rs.append({"err": unhex(t[1])}); continue
        f = {"path": unhex(t[1]), "size": t[2].split(","), "xlim": t[3].split(","), "ylim0": t[4].split(","), "ylim1": t[5].split(","),
             "log": t[6] == "true", "legend": None if t[7] == "N" else ([] if t[7] == "-" else [unhex(x) for x in t[7].split(",")])}
        ni, n0, n1 = int(t[8]), int(t[9]), int(t[10])
        lb = out[q].split(" "); q += 1
        f["ylabel"], f["xlabel"] = unhex(lb[1]), unhex(lb[2])
        f["text0"] = rt(out[q].split(" ")); q += 1
        f["spans"] = [x.split(",") for x in out[q].split(" ")[1].split("|")]; q += 1
        f["lines0"] = [rl(out[q + i].split(" ")) for i in range(n0)]; q += n0
        f["lines1"] = [rl(out[q + i].split(" ")) for i in range(n1)]; q += n1
        f["insets"] = []
        for _ in range(ni):
            t2 = out[q].split(" "); q += 1
            ins = {"rect": t2[1].split(","), "xlim": t2[2].split(","), "ylim": t2[3].split(",")}
            ins["lines"] = [rl(out[q + i].split(" ")) for i in range(int(t2[4]))]; q += int(t2[4])
            ins["texts"] = [rt(out[q + i].split(" ")) for i in range(int(t2[5]))]; q += int(t2[5])
            f["insets"].append(ins)
        rs.append({"fig": f})
    colors = sorted({l["color"] for r in rs if "fig" in r for l in r["fig"]["lines0"] + r["fig"]["lines1"] +
                     [x for i in r["fig"]["insets"] for x in i["lines"]]} | {"black", "darkorange"})
    conv = json.loads(subprocess.check_output([MPL_PY, "-I", "-c",
        "import json,sys,struct,matplotlib.colors as m;print(json.dumps({c:[f\"{struct.unpack('=Q',struct.pack('=d',float(v)))[0]:016x}\" for v in m.to_rgba(c)] for c in json.loads(sys.argv[1])} | {k:[f\"{struct.unpack('=Q',struct.pack('=d',float(v)))[0]:016x}\" for v in m.to_rgba(c,a)] for k,c,a in (('grey03','grey',0.3),('black05','black',0.5))}))",
        json.dumps(colors)], env=env))
    bad = nfig = nvals = 0
    for i, (p, r) in enumerate(zip(py, rs)):
        d = []
        if "err" in p or "err" in r:
            if p.get("err") != r.get("err"): d.append(f"py {p.get('err')} rs {r.get('err')}")
        else:
            nfig += 1; a, e = p["fig"], r["fig"]
            lwd = hb(a["lw_default"])

            def cmp_lines(pa, ra, tag):
                if len(pa) != len(ra): d.append(f"{tag}.n {len(pa)}/{len(ra)}"); return 0
                n = 0
                for k, (x, y) in enumerate(zip(pa, ra)):
                    exp = {"x": y["x"], "y": y["y"], "rgba": conv[y["color"]], "lw": y["lw"] or lwd, "alpha": y["alpha"], "ls": "-",
                           "label": y["label"]}
                    got = dict(x, label=None if x["label"].startswith("_child") else x["label"])
                    for key, v in exp.items():
                        if got[key] != v: d.append(f"{tag}{k}.{key}")
                    n += len(x["x"]) + len(x["y"])
                return n
            if a["path"] != e["path"]: d.append("path")
            if a["skw"] != {"transparent": "False", "facecolor": "white", "edgecolor": "white"} or a["nsaved"] != 1: d.append("savefig kwargs")
            if [hb(v) for v in a["size"]] != e["size"] and a["size"] != e["size"]: d.append("size")
            if a["gridspec"] != {"nrows": "5", "ncols": "6", "left": "0.075", "right": "0.97", "hspace": "0.0", "wspace": "0.05",
                                 "bottom": "0.15", "top": "0.9"} or a["ngs"] != 1: d.append(f"gridspec {a['gridspec']}")
            if a["geom0"] != [0, 4] or a["geom1"] != [4, 5] or not a["shared"]: d.append("panels")
            for key, ek in (("xlim0", "xlim"), ("xlim1", "xlim"), ("ylim0", "ylim0"), ("ylim1", "ylim1")):
                if a[key] != e[ek]: d.append(key)
            nvals += cmp_lines(a["lines0"], e["lines0"], "ax0.")
            nvals += cmp_lines(a["lines1"], e["lines1"], "ax1.")
            if a["spans1"] != [[s, conv["grey03"], 10] for s in e["spans"]]: d.append("spans")
            if a["minor"] != hb(100): d.append("minor")
            if e["legend"] is None:
                if a["legend"] is not None: d.append("legend presence")
            elif a["legend"] is None or a["legend"]["texts"] != e["legend"] or a["legend"]["loc"] != [0.03, 1.01] or not a["legend"]["frameon"] \
                    or a["legend"]["handlelength"] != 1.5 or a["legend"]["ncols"] != 5 or a["legend"]["columnspacing"] != 0.15 or a["legend"]["size"] != 22.0:
                d.append(f"legend {a['legend']}")
            if len(a["insets"]) != len(e["insets"]) or a["zooms"] != [conv["black05"]] * len(e["insets"]): d.append("insets/zooms")
            for k, (x, y) in enumerate(zip(a["insets"], e["insets"])):
                if x["bounds"] != y["rect"] or x["xlim"] != y["xlim"] or x["ylim"] != y["ylim"]: d.append(f"inset{k}.geometry")
                if any(t != "" for t in x["yticklabels"]): d.append(f"inset{k}.yticklabels")
                nvals += cmp_lines(x["lines"], y["lines"], f"inset{k}.")
                if [[t[0], t[1], t[2], t[3]] for t in x["texts"]] != [[t[0], t[1], t[2] or hb(10.0), conv[t[3]]] for t in y["texts"]]:
                    d.append(f"inset{k}.texts {x['texts']} {y['texts']}")
            if a["texts0"] != [e["text0"][:3] + [conv[e["text0"][3]]]]: d.append("text0")
            if a["ylabel"] != [e["ylabel"], 23.0] or a["xlabel"] != [e["xlabel"], 23.0]: d.append("labels")
            if a["yscale"] != ("log" if e["log"] else "linear"): d.append("yscale")
        if d:
            bad += 1; print(f"case {i}: MISMATCH {d[:8]}")
        else:
            print(f"case {i}: identical ({p.get('err') or 'figure'})")
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"plot_spec, plot_spectra and plot_spec_no_sc (matplotlib vs kuva input): {len(specs)} cases, {nfig} figures, {nvals} values; {len(specs) - bad} identical, {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
