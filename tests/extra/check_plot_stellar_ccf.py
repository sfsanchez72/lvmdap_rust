"""Data parity of dap_core._plot_stellar_ccf (matplotlib) and src/plot_stellar_ccf.rs::ccf_figure (the kuva input).

The CCF results are real: the pinned stellar_ccf.measure_stellar_ccf on fibres of the four binned SFrames and on
synthetic stellar spectra built from DESI templates on those fibres (the check_stellar_ccf.py set-up), plus its
early-return branches (no curve, NaN curve, curve without 'ccf', curve without calibration). Both sides get the
same dicts; matplotlib comes from a read-only conda environment (MPL_PY, default lvmdap-2.1.5).
Compared exactly: whether a figure is made, its size and width ratios, the span (xmin and the stored width xmax - xmin, RGBA,
label), every line
(x/y bits, RGBA, linewidth with None = rcParams default, linestyle, marker, label), axis labels, title text and size,
legend texts and size, and the savefig path and dpi (None when shown).
Usage: check_plot_stellar_ccf.py REF
"""
import glob
import json
import os
import subprocess
import sys
import tempfile
import types
import zlib
from pathlib import Path

import numpy as np
from astropy.io import fits
from numpy.polynomial import Legendre
from scipy.interpolate import UnivariateSpline
from scipy.ndimage import gaussian_filter1d

from check_wls import native_driver, reference
from check_stellar_ccf import ROOT, LIBS, hx

MPL_PY = os.environ.get("MPL_PY", str(Path.home() / "miniconda3/envs/lvmdap-2.1.5/bin/python3"))
HERE = Path(__file__).resolve().parent

RUST = r"""
use std::io::Read;
use lvmdap_rs::stellar_ccf::{CcfResult, CurveEntry, CcfCurve};
use lvmdap_rs::plot_stellar_ccf::*;
fn f1(s: &str) -> f64 { f64::from_bits(u64::from_str_radix(s, 16).unwrap()) }
fn fv(s: &str) -> Vec<f64> { if s.is_empty() || s == "-" { vec![] } else { s.split(',').map(f1).collect() } }
fn st(s: &str) -> String { String::from_utf8((1..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()).unwrap() }
fn hx(s: &str) -> String { format!("x{}", s.bytes().map(|b| format!("{b:02x}")).collect::<String>()) }
fn bits(v: &[f64]) -> String { v.iter().map(|x| format!("{:016x}", x.to_bits())).collect::<Vec<_>>().join(",") }
fn main() {
    let mut inp = String::new(); std::io::stdin().read_to_string(&mut inp).unwrap();
    for l in inp.lines() {
        let p: Vec<&str> = l.split(' ').collect();
        let curve = match p[5] {
            "absent" => CurveEntry::Absent, "nan" => CurveEntry::Nan,
            c => { let q: Vec<&str> = c.split('|').collect();
                   CurveEntry::Curve(CcfCurve { velocity: fv(q[0]), z_centre: f1(q[1]), search_kms: (f1(q[2]), f1(q[3])),
                       ccf: if q[4] == "-" { None } else { Some(fv(q[4])) }, centre: f1(q[5]), width: f1(q[6]),
                       calibration: if q[7] == "-" { None } else { let (a, b) = q[7].split_once(';').unwrap(); Some((fv(a), fv(b))) } }) }
        };
        let r = CcfResult { ccf_vel: f1(p[0]), e_ccf_vel: f1(p[1]), ccf_disp: f1(p[2]), e_ccf_disp: f1(p[3]), ccf_peak: f1(p[4]),
                            ccf_valid: None, unresolved_sigma_limit: f64::NAN, curve };
        let fig = ccf_figure(&r, f1(p[6]), &st(p[7]), &st(p[8]), &st(p[9]), p[10] == "1");
        match fig {
            None => println!("NONE"),
            Some(f) => {
                let svg = render(&f);
                assert!(svg.starts_with("<svg") && svg.contains("</svg>"), "kuva render failed");
                if std::env::var("CCF_SVG").is_ok() { std::fs::write(std::env::var("CCF_SVG").unwrap(), &svg).unwrap(); }
                println!("FIG {} {} {}", bits(&[f.figsize.0, f.figsize.1]), bits(&[f.width_ratios.0, f.width_ratios.1]),
                         f.output.as_deref().map(hx).unwrap_or("N".into()));
                for a in &f.axes {
                    println!("AX {} {} {} {} {}", hx(&a.xlabel), hx(&a.ylabel),
                             a.title.as_ref().map(|t| format!("{} {}", hx(&t.0), bits(&[t.1]))).unwrap_or("N N".into()),
                             bits(&[a.legend_fontsize]), a.lines.len());
                    match &a.span { Some((x0, x1, c, lab)) => println!("SPAN {} {} {}", bits(&[*x0, *x1]), hx(c), hx(lab)), None => println!("SPAN N") }
                    for ln in &a.lines {
                        let (k, x, y) = match &ln.kind { LineKind::Data(x, y) => ("D", bits(x), bits(y)),
                            LineKind::HLine(v) => ("H", bits(&[*v]), "-".into()), LineKind::VLine(v) => ("V", bits(&[*v]), "-".into()) };
                        println!("L {k} {x} {y} {} {} {} {} {}", hx(&ln.color), ln.lw.map(|w| bits(&[w])).unwrap_or("N".into()),
                                 hx(&ln.ls), ln.marker.as_deref().map(hx).unwrap_or("N".into()), hx(&ln.label));
                    }
                }
            }
        }
    }
}
"""


def bits(a):
    return [hx(v) for v in np.asarray(a, float).ravel()]


def unhex(s):
    return bytes.fromhex(s[1:]).decode()


def ccf_results(ref):
    g = {"np": np, "UnivariateSpline": UnivariateSpline, "Legendre": Legendre, "warnings": __import__("warnings")}
    reference(ref, "lvmdap/dap_tools.py", {"median_fit_spectrum"}, g)
    sys.path.insert(0, ref)
    stub = types.ModuleType("lvmdap.dap_tools"); stub.median_fit_spectrum = g["median_fit_spectrum"]
    import lvmdap; sys.modules["lvmdap.dap_tools"] = stub
    import lvmdap.stellar_ccf as S
    rng = np.random.default_rng(4242)
    temps = []
    for lib in LIBS:
        with fits.open(lib) as h:
            spec = np.asarray(h[0].data, float); hd = h[0].header
            tw = hd["CRVAL1"] + hd["CDELT1"] * (np.arange(spec.shape[1]) + 1 - hd["CRPIX1"])
            for _ in range(2):
                temps.append((tw, rng.dirichlet(np.ones(spec.shape[0])) @ spec))
    out = []
    for fi, f in enumerate(sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits")))):
        with fits.open(f) as h:
            wave = np.asarray(h["WAVE"].data, float); F = np.asarray(h["FLUX"].data, float); IV = np.asarray(h["IVAR"].data, float)
            L = np.asarray(h["LSF"].data, float); M = np.asarray(h["MASK"].data)
        rows = [r for r in rng.permutation(F.shape[0]) if np.isfinite(F[r]).sum() > 0.8 * F.shape[1]][:2]
        for j, r in enumerate(rows):
            with np.errstate(divide="ignore"):
                err = 1.0 / np.sqrt(IV[r])
            lsf = L[r] / 2.354; excl = M[r] != 0
            tw, tf = temps[(fi * 2 + j) % len(temps)]
            z = [0.0, 0.0009, 0.00027][j % 3]; win = [(3850., 4700.), (4000., 5500.)][(fi + j) % 2]
            base = int(rng.integers(0, 2**40))
            out.append(S.measure_stellar_ccf(wave, F[r], err, lsf, excl, (tw, tf), z, (z - 0.002, z + 0.002), win, 10.0,
                                             seed=np.random.SeedSequence([base, zlib.crc32(f"{fi}.{r}".encode())]), half_range_kms=350.0))
            zt = z + rng.normal(0, 0.00015); sig = rng.choice([0.0, 80.0, 150.0])
            tb = gaussian_filter1d(tf, sig / 299792.458 * 5000 / 0.5) if sig else tf
            model = np.interp(wave / (1 + zt), tw, tb); model *= np.nanmedian(np.abs(F[r])) / np.nanmedian(model) * rng.uniform(1, 5)
            ee = np.where(np.isfinite(err), err, np.nan) * rng.uniform(0.2, 1.0)
            obs = model + rng.normal(0, 1, wave.size) * np.where(np.isfinite(ee), ee, 0)
            out.append(S.measure_stellar_ccf(wave, obs, ee, lsf, excl, (tw, tf), z, (z - 0.002, z + 0.002), win, 10.0,
                                             seed=np.random.SeedSequence([base + 1, 7]), half_range_kms=350.0))
            if fi == 0 and j == 0:
                out.append(S.measure_stellar_ccf(wave, obs, ee, lsf, excl, None, z, (z - 0.002, z + 0.002), win, 10.0, seed=np.random.SeedSequence([5, 6]), half_range_kms=350.0))
                out.append(S.measure_stellar_ccf(wave, np.zeros_like(obs), ee, lsf, excl, (tw, tf), z, (z - 0.002, z + 0.002), win, 10.0,
                                                 seed=np.random.SeedSequence([5, 7]), half_range_kms=350.0))
                out.append(S.measure_stellar_ccf(wave, obs, ee, lsf, excl, (tw, tf), z, (z - 0.002, z + 0.002), win, 10.0,
                                                 seed=np.random.SeedSequence([5, 8]), half_range_kms=2.0))
    return out


def to_case(r):
    c = {k: hx(r[k]) for k in ("ccf_vel", "e_ccf_vel", "ccf_disp", "e_ccf_disp", "ccf_peak")}
    cv = r.get("_curve", "absent")
    if isinstance(cv, str):
        c["curve"] = "absent"
    elif isinstance(cv, float):
        c["curve"] = "nan"
    else:
        c["curve"] = {"velocity": ",".join(bits(cv["velocity"])), "z_centre": hx(cv["z_centre"]),
                      "search_kms": ",".join(bits(cv["search_kms"])), "centre": hx(cv["centre"]), "width": hx(cv["width"]),
                      "ccf": ",".join(bits(cv["ccf"])) if "ccf" in cv else None,
                      "cal": [",".join(bits(cv["calibration_sigma"])), ",".join(bits(cv["calibration_width"]))] if "calibration_sigma" in cv else None}
    return c


def rust_line(c):
    cv = c["curve"]
    if isinstance(cv, str):
        cs = cv
    else:
        cs = "|".join([cv["velocity"], cv["z_centre"], *cv["search_kms"].split(","), cv["ccf"] if cv["ccf"] is not None else "-",
                       cv["centre"], cv["width"], ";".join(cv["cal"]) if cv["cal"] is not None else "-"])
    h = lambda s: "x" + s.encode().hex()
    return " ".join([c["ccf_vel"], c["e_ccf_vel"], c["ccf_disp"], c["e_ccf_disp"], c["ccf_peak"], cs, c["fit3d_z"],
                     h(c["label"]), h(c["output_path"]), h(c["kind"]), "1" if c["show"] else "0"])


def main():
    ref = sys.argv[1]
    results = ccf_results(ref)
    cases = []
    for i, r in enumerate(results):
        c = to_case(r)
        fz = [0.00031, float("nan"), -0.0004][i % 3]
        c.update(fit3d_z=hx(fz), label=["lvm6109", "run.A"][i % 2], output_path=["out/dir", "", "/abs/p/"][i % 3],
                 kind="integrated" if i % 2 == 0 else f"fiber{i}", show=(i % 4 == 3))
        cases.append(c)
    with tempfile.TemporaryDirectory() as tmp:
        cj = Path(tmp) / "cases.json"; cj.write_text(json.dumps(cases))
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
        env["MPLBACKEND"] = "Agg"; env["MPLCONFIGDIR"] = tmp
        py = json.loads(subprocess.check_output([MPL_PY, "-I", str(HERE / "plot_capture_ccf.py"), ref, str(cj)], env=env))
        with native_driver(None, RUST, features="openblas64 plots") as run:
            out = run(("\n".join(rust_line(c) for c in cases) + "\n").encode()).decode().splitlines()
    rs, q = [], 0
    while q < len(out):
        h = out[q].split(" "); q += 1
        if h[0] == "NONE":
            rs.append(None); continue
        fig = {"size": h[1].split(","), "ratios": h[2].split(","), "save": None if h[3] == "N" else unhex(h[3]), "axes": []}
        for _ in range(2):
            a = out[q].split(" "); q += 1
            ax = {"xlabel": unhex(a[1]), "ylabel": unhex(a[2]), "title": None if a[3] == "N" else unhex(a[3]),
                  "title_size": None if a[4] == "N" else a[4], "legend_size": a[5], "lines": []}
            sp = out[q].split(" "); q += 1
            ax["span"] = None if sp[1] == "N" else {"x": sp[1].split(","), "color": unhex(sp[2]), "label": unhex(sp[3])}
            for _ in range(int(a[6])):
                l = out[q].split(" "); q += 1
                ax["lines"].append({"kind": l[1], "x": l[2].split(","), "y": l[3].split(","), "color": unhex(l[4]),
                                    "lw": None if l[5] == "N" else l[5], "ls": unhex(l[6]), "marker": None if l[7] == "N" else unhex(l[7]),
                                    "label": unhex(l[8])})
            fig["axes"].append(ax)
        rs.append(fig)
    colors = sorted({l["color"] for f in rs if f for a in f["axes"] for l in a["lines"]} |
                    {a["span"]["color"] for f in rs if f for a in f["axes"] if a["span"]})
    conv = json.loads(subprocess.check_output([MPL_PY, "-I", "-c",
        "import json,sys,struct,matplotlib.colors as m;print(json.dumps({c:[f\"{struct.unpack('=Q',struct.pack('=d',float(v)))[0]:016x}\" for v in m.to_rgba(c)] for c in json.loads(sys.argv[1])}))",
        json.dumps(colors)], env=env))
    one, zero = hx(1.0), hx(0.0)
    bad = nfig = 0
    for i, (p, r) in enumerate(zip(py, rs)):
        d = []
        if "err" in p:
            d.append(f"python raised {p['err']}")
        elif "none" in p or r is None:
            if not ("none" in p and r is None): d.append("figure presence")
        else:
            nfig += 1
            pf = p["fig"]
            if [hx(v) for v in pf["size"]] != r["size"]: d.append("size")
            if [hx(v) for v in pf["ratios"]] != r["ratios"]: d.append("ratios")
            ps = pf["save"]
            exp = None if r["save"] is None else [r["save"], 100]
            if (ps if ps is None else list(ps)) != exp: d.append(f"save {ps} {exp}")
            lwd = hx(pf["lw_default"])
            for k, (a, b) in enumerate(zip(pf["axes"], r["axes"])):
                for key in ("xlabel", "ylabel"):
                    if a[key] != b[key]: d.append(f"ax{k}.{key}")
                if (b["title"] or "") != a["title"]: d.append(f"ax{k}.title")
                if b["title"] is not None and hx(a["title_size"]) != b["title_size"]: d.append(f"ax{k}.title_size")
                x0x1 = [] if b["span"] is None else [np.uint64(int(v, 16)).view(np.float64) for v in b["span"]["x"]]
                # axvspan stores Rectangle((xmin, 0), xmax - xmin, 1)
                spans = [] if b["span"] is None else [{"x": [hx(x0x1[0]), hx(x0x1[1] - x0x1[0])], "rgba": conv[b["span"]["color"]], "label": b["span"]["label"]}]
                if a["spans"] != spans: d.append(f"ax{k}.span")
                if len(a["lines"]) != len(b["lines"]): d.append(f"ax{k}.nlines {len(a['lines'])}/{len(b['lines'])}"); continue
                for n, (la, lb) in enumerate(zip(a["lines"], b["lines"])):
                    if lb["kind"] == "D": x, y = lb["x"], lb["y"]
                    elif lb["kind"] == "H": x, y = [zero, one], lb["x"] * 2
                    else: x, y = lb["x"] * 2, [zero, one]
                    exp = {"x": x, "y": y, "rgba": conv[lb["color"]], "lw": lb["lw"] or lwd, "ls": lb["ls"],
                           "marker": lb["marker"] or "None", "label": lb["label"]}
                    for key, v in exp.items():
                        if la[key] != v: d.append(f"ax{k}.line{n}.{key}")
                labels = ([b["span"]["label"]] if b["span"] else []) + [l["label"] for l in b["lines"]]
                if a["legend"] is None or a["legend"]["texts"] != labels:
                    d.append(f"ax{k}.legend texts {a['legend'] and a['legend']['texts']} vs {labels}")
                elif labels and hx(a["legend"]["size"]) != b["legend_size"]:
                    d.append(f"ax{k}.legend size")
        if d:
            bad += 1; print(f"case {i}: MISMATCH {d[:6]}")
        else:
            print(f"case {i}: identical ({'figure' if r else 'no figure'})")
    print(f"_plot_stellar_ccf (matplotlib vs kuva input): {len(cases)} cases ({nfig} figures) "
          f"{'identical' if bad == 0 else 'DIFFER'}; {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
