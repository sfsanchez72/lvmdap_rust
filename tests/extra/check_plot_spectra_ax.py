"""Data parity of pyFIT3D io.plot_spectra_ax (matplotlib) and src/plot_spectra_ax.rs::spectra_ax_spec (the kuva input).

Real spectra: WAVE and FLUX rows (every 25th pixel) of the four binned SFrames. Matplotlib and seaborn come from a
read-only conda environment (MPL_PY, default lvmdap-2.1.5); the routine itself is loaded from the pinned source.
Compared exactly: title, every line in order (x/y float64 bits, RGBA colour as matplotlib converts it, alpha,
linewidth, label; matplotlib's own "_child{n}" stand-in for an empty label is read as the '' the routine passed), the legend (present, loc 2, frameon False) and explicitly set limits; or the error text.
Paths: default seaborn colorblind palette (more spectra than colours too), one colour string, a short colour list
(first entry repeated), a full list of names/hex, scalar and list alpha/lw, labels (legend) or none, xlim/ylim,
fewer waves than spectra (first wave reused), one spectrum with two waves (zip truncation), unequal list lengths,
an empty spectra list, and a non-colorblind cmap (refused by Rust).
Usage: check_plot_spectra_ax.py REF BIN_ROOT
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

from check_wls import native_driver

MPL_PY = os.environ.get("MPL_PY", str(Path.home() / "miniconda3/envs/lvmdap-2.1.5/bin/python3"))
HERE = Path(__file__).resolve().parent

RUST = r"""
use std::io::Read;
use lvmdap_rs::plot_spectra_ax::*;
fn hx(s: &str) -> Vec<u8> { (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect() }
fn st(s: &str) -> String { String::from_utf8(hx(&s[1..])).unwrap() }
fn fv(s: &str) -> Vec<f64> { if s == "-" { vec![] } else { s.split(',').map(|x| f64::from_bits(u64::from_str_radix(x, 16).unwrap())).collect() } }
fn bits(v: &[f64]) -> String { v.iter().map(|x| format!("{:016x}", x.to_bits())).collect::<Vec<_>>().join(",") }
fn sl(s: &str) -> Vec<String> { if s == "-" { vec![] } else { s.split(',').map(st).collect() } }
fn main() {
    let mut inp = String::new(); std::io::stdin().read_to_string(&mut inp).unwrap();
    let mut it = inp.lines();
    let n: usize = it.next().unwrap().parse().unwrap();
    for _ in 0..n {
        let nw: usize = it.next().unwrap().parse().unwrap();
        let waves: Vec<Vec<f64>> = (0..nw).map(|_| fv(it.next().unwrap())).collect();
        let ns: usize = it.next().unwrap().parse().unwrap();
        let specs: Vec<Vec<f64>> = (0..ns).map(|_| fv(it.next().unwrap())).collect();
        let mut o = SpectraAxOpts::default();
        o.title = st(it.next().unwrap());
        let l = it.next().unwrap(); if l != "N" { o.labels_list = Some(sl(&l[1..])); }
        let c = it.next().unwrap();
        o.color = match &c[..1] { "N" => PerSpec::None, "1" => PerSpec::One(st(&c[1..])), _ => PerSpec::List(sl(&c[1..])) };
        let m = it.next().unwrap(); if m != "N" { o.cmap = Some(st(m)); }
        let x = it.next().unwrap(); if x != "N" { let v = fv(x); o.xlim = Some((v[0], v[1])); }
        let y = it.next().unwrap(); if y != "N" { let v = fv(y); o.ylim = Some((v[0], v[1])); }
        for slot in 0..2 {
            let a = it.next().unwrap();
            let p = match &a[..1] { "N" => PerSpec::None, "1" => PerSpec::One(fv(&a[1..])[0]), _ => PerSpec::List(fv(&a[1..])) };
            if slot == 0 { o.alpha = p; } else { o.lw = p; }
        }
        match spectra_ax_spec(&waves, &specs, &o) {
            Ok(s) => {
                println!("OK {} {} {} {} {}", s.lines.len(), if s.legend {1} else {0},
                         s.xlim.map(|(a, b)| bits(&[a, b])).unwrap_or("N".into()), s.ylim.map(|(a, b)| bits(&[a, b])).unwrap_or("N".into()),
                         s.title.bytes().map(|b| format!("{b:02x}")).collect::<String>() + "x");
                for ln in &s.lines {
                    println!("L {} {} {} {} x{} x{}", bits(&ln.x), bits(&ln.y), bits(&[ln.alpha]), bits(&[ln.lw]),
                             ln.color.bytes().map(|b| format!("{b:02x}")).collect::<String>(),
                             ln.label.bytes().map(|b| format!("{b:02x}")).collect::<String>());
                }
            }
            Err(e) => println!("ERR x{}", e.bytes().map(|b| format!("{b:02x}")).collect::<String>()),
        }
    }
}
"""


def bits(a):
    return [f"{struct.unpack('=Q', struct.pack('=d', float(v)))[0]:016x}" for v in np.asarray(a, float).ravel()]


def hexs(s):
    return "x" + s.encode().hex()


def unhex(s):
    return bytes.fromhex(s[1:]).decode()


def enc_case(c):
    kw = c["kw"]
    out = [str(len(c["waves"]))] + [",".join(bits(w)) or "-" for w in c["waves"]]
    out += [str(len(c["specs"]))] + [",".join(bits(f)) or "-" for f in c["specs"]]
    out.append(hexs(kw.get("title", "")))
    lab = kw.get("labels_list")
    out.append("N" if lab is None else "L" + (",".join(hexs(x) for x in lab) or "-"))
    col = kw.get("color")
    out.append("N" if col is None else ("1" + hexs(col) if isinstance(col, str) else "L" + (",".join(hexs(x) for x in col) or "-")))
    out.append("N" if kw.get("cmap") is None else hexs(kw["cmap"]))
    for k in ("xlim", "ylim"):
        out.append("N" if kw.get(k) is None else ",".join(bits(kw[k])))
    for k in ("alpha", "lw"):
        v = kw.get(k)
        out.append("N" if v is None else ("L" + (",".join(bits(v)) or "-") if isinstance(v, list) else "1" + bits([v])[0]))
    return out


def main():
    ref, root = sys.argv[1], sys.argv[2]
    W, F = [], []
    for p in sorted(Path(root).glob("*/*/*/lvmSFrame-bin-*.fits")):
        with fits.open(p) as h:
            w = np.asarray(h["WAVE"].data, float)[::25]
            f = np.asarray(h["FLUX"].data, float)[:, ::25]
        W.append(w); F.append(f)
    w0, F0 = W[0], F[0]
    sp = lambda k, n: [F[k][i].tolist() for i in range(n)]
    cases = [
        dict(waves=[w0.tolist()], specs=sp(0, 1), kw={}),
        dict(waves=[W[1].tolist()] * 3, specs=sp(1, 3), kw=dict(title="LVM 6101", labels_list=["a", "b", "c"])),
        dict(waves=[W[2].tolist()], specs=sp(2, 12), kw=dict(title="twelve, palette cycles")),
        dict(waves=[W[3].tolist()] * 2, specs=sp(3, 2), kw=dict(color="k", alpha=0.5, lw=2)),
        dict(waves=[w0.tolist()] * 3, specs=sp(0, 3), kw=dict(color=["r"], alpha=[0.2, 0.4, 0.6], lw=[1, 2, 3])),
        dict(waves=[w0.tolist()] * 3, specs=sp(0, 3), kw=dict(color=["#123456", "orange", "C2"], labels_list=["x", "", "z"])),
        dict(waves=[w0.tolist()] * 2, specs=sp(0, 2), kw=dict(xlim=[5000.0, 7000.0], ylim=[-1e-14, 3e-13])),
        dict(waves=[w0.tolist(), W[1].tolist()], specs=sp(0, 3), kw=dict(title="fewer waves")),
        dict(waves=[w0.tolist(), W[1].tolist()], specs=sp(0, 1), kw={}),
        dict(waves=[w0.tolist()] * 3, specs=sp(0, 3), kw=dict(labels_list=["only one"], alpha=[1.0, 0.5])),
        dict(waves=[], specs=[], kw=dict(title="empty")),
        dict(waves=[w0.tolist()] * 2, specs=sp(0, 2), kw=dict(cmap="deep")),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        cj = Path(tmp) / "cases.json"
        cj.write_text(json.dumps(cases))
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
        env["MPLBACKEND"] = "Agg"; env["MPLCONFIGDIR"] = tmp
        py = json.loads(subprocess.check_output([MPL_PY, "-I", str(HERE / "plot_capture_mpl.py"), ref, str(cj)], env=env))
        stdin = "\n".join([str(len(cases))] + [x for c in cases for x in enc_case(c)]) + "\n"
        with native_driver(None, RUST, features="openblas64 plots") as run:
            out = run(stdin.encode()).decode().splitlines()
    # Rust results and the colours to convert with matplotlib
    rs, q = [], 0
    while q < len(out):
        h = out[q].split(" "); q += 1
        if h[0] == "ERR":
            rs.append({"err": unhex(h[1])}); continue
        nl = int(h[1])
        r = {"legend": h[2] == "1", "xlim": None if h[3] == "N" else h[3].split(","), "ylim": None if h[4] == "N" else h[4].split(","),
             "title": bytes.fromhex(h[5][:-1]).decode(), "lines": []}
        for _ in range(nl):
            p = out[q].split(" "); q += 1
            r["lines"].append({"x": [] if p[1] == "" else p[1].split(","), "y": [] if p[2] == "" else p[2].split(","),
                               "alpha": p[3], "lw": p[4], "color": unhex(p[5]), "label": unhex(p[6])})
        rs.append({"ok": r})
    colors = sorted({l["color"] for r in rs if "ok" in r for l in r["ok"]["lines"]})
    conv = json.loads(subprocess.check_output([MPL_PY, "-I", "-c",
        "import json,sys,struct,matplotlib.colors as m;print(json.dumps({c:[f\"{struct.unpack('=Q',struct.pack('=d',float(v)))[0]:016x}\" for v in m.to_rgba(c)] for c in json.loads(sys.argv[1])}))",
        json.dumps(colors)], env=env))
    bad = refused = nvals = 0
    for i, (p, r) in enumerate(zip(py, rs)):
        if "err" in r and r["err"].startswith("Unsupported"):
            refused += 1
            print(f"case {i}: refused by Rust ({r['err']}); reference {'ok' if 'ok' in p else p['err']}")
            continue
        if "err" in p or "err" in r:
            same = p.get("err") == r.get("err")
            if not same: print(f"case {i}: py {p} rs {r}")
            bad += not same; continue
        a, b = p["ok"], r["ok"]
        diffs = []
        if a["title"] != b["title"]: diffs.append("title")
        if (a["legend"] is not None) != b["legend"] or (a["legend"] and (a["legend"]["loc"] != 2 or a["legend"]["frameon"])): diffs.append("legend")
        if a["xlim"] != b["xlim"]: diffs.append("xlim")
        if a["ylim"] != b["ylim"]: diffs.append("ylim")
        if len(a["lines"]) != len(b["lines"]): diffs.append(f"nlines {len(a['lines'])}/{len(b['lines'])}")
        for k, (la, lb) in enumerate(zip(a["lines"], b["lines"])):
            # matplotlib's add_line renames a falsy label to f"_child{index}" (no legend entry); the routine passed ''
            lab = "" if la["label"] == f"_child{k}" else la["label"]
            if lab != lb["label"]: diffs.append(f"line{k}.label")
            for key in ("x", "y", "lw"):
                if la[key] != lb[key]: diffs.append(f"line{k}.{key}")
            if la["alpha"] != lb["alpha"]: diffs.append(f"line{k}.alpha")
            if la["rgba"] != conv[lb["color"]]: diffs.append(f"line{k}.color")
            nvals += len(la["x"]) + len(la["y"]) + 6
        if diffs:
            bad += 1; print(f"case {i}: MISMATCH {diffs[:8]}")
        else:
            print(f"case {i}: identical, {len(a['lines'])} lines")
    print(f"plot_spectra_ax (matplotlib vs kuva input): {len(cases)} cases, {nvals} values "
          f"{'identical' if bad == 0 else 'DIFFER'}; {refused} refused; {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
