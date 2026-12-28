"""Replay of dap_core.compare_halpha_fixed_refined and SciPy minimize_scalar(method='bounded')
(src/halpha_compare.rs) against the pinned function and the installed SciPy 1.17.

Inputs are real SCFrame 6109 fibres: the gas residual is flux minus a 101-pixel running median. They are combined
with fixed velocities, velocity ranges, observed sigmas (None, positive, non-positive), LSF arrays and bad-pixel
masks. Fallback cases:
- shape mismatch;
- non-finite velocity;
- velocity_range <= 0;
- too few pixels;
- a zero LSF.

The bounded minimiser is also replayed directly on smooth, flat, edge-minimum and NaN-producing functions:
x, fun, success and nfev. Every value is compared bit for bit.
"""
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.ndimage import median_filter
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mpl_stub
from check_wls import native_driver

KEYS = ["chi2_fixed", "chi2_refined", "velocity_refined", "flux_ha_fixed", "flux_ha_refined"]
FUNCS = {"quad": ("(x - 0.3) ** 2", "(x-0.3)*(x-0.3)"), "cos": ("math.cos(3 * x) + 0.1 * x", "(3.0*x).cos() + 0.1*x"),
         "flat": ("1.0", "1.0"), "edge": ("x", "x"), "nan": ("float('nan') if x > 0.5 else x * x", "if x > 0.5 { f64::NAN } else { x*x }")}


def hx(x):
    return "%016x" % np.float64(x).view(np.uint64)


def main():
    ref = sys.argv[1]
    mpl_stub.install()
    sys.path.insert(0, ref)
    import lvmdap.dap_core as dc
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    F = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    E = np.asarray(fits.getdata(data / "e_m_lvmSCFrame-00006109.fits"), float)
    wl = 3600.0 + 0.5 * np.arange(F.shape[1])
    gen = np.random.default_rng(31)
    cases = []
    for fib in range(F.shape[0]):
        for k in range(30):
            cases.append(dict(fib=fib, v=float(gen.uniform(-60, 60)), vr=[30.0, 10.0, 80.0, 5.0][k % 4],
                              sig=[None, 1.1, 0.7, -1.0, None][k % 5], lsf=k % 3, bad=k % 4 == 3, special=None))
    for sp in ("shape", "vnan", "vr0", "few", "lsf0"):
        cases.append(dict(cases[0], special=sp))
    want, code = [], ["use lvmdap_rs::halpha_compare::*;\nfn hx(x:f64)->String{format!(\"{:016x}\",x.to_bits())}\n"
                      "fn rd(p:&str)->Vec<f64>{ std::fs::read(p).unwrap().chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect() }\nfn main(){"]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for ci, c in enumerate(cases):
            flux, ef = F[c["fib"]].copy(), E[c["fib"]].copy()
            gas = flux - median_filter(np.nan_to_num(flux), 101, mode="reflect")
            lsf = [np.full(len(wl), 1.0), 0.9 + 2e-5 * (wl - 3600.0), 1.2 - 1e-5 * (wl - 3600.0)][c["lsf"]]
            bpm = gen.random(len(wl)) < 0.05 if c["bad"] else None
            v, vr, w_, g_ = c["v"], c["vr"], wl, gas
            if c["special"] == "shape":
                g_ = gas[:-1]
            elif c["special"] == "vnan":
                v = float("nan")
            elif c["special"] == "vr0":
                vr = 0.0
            elif c["special"] == "few":
                ef = np.where((wl > 6500) & (wl < 6650), 0.0, ef)
            elif c["special"] == "lsf0":
                lsf = np.zeros(len(wl)); c = dict(c, sig=None)
            with np.errstate(all="ignore"):
                r = dc.compare_halpha_fixed_refined(w_, g_, ef, lsf, v, velocity_range=vr, sigma_observed=c["sig"],
                                                    bad_pixel_mask=bpm)
            want.append(" ".join(hx(r[k]) for k in KEYS))
            np.asarray(w_, float).tofile(tmp / f"w{ci}.bin"); np.asarray(g_, float).tofile(tmp / f"g{ci}.bin")
            np.r_[ef, lsf].tofile(tmp / f"e{ci}.bin")
            bdef = "None" if bpm is None else "Some(&[" + ",".join("true" if b else "false" for b in bpm) + "][..])"
            code.append(f"""{{ let w=rd({json.dumps(str(tmp / f'w{ci}.bin'))}); let g=rd({json.dumps(str(tmp / f'g{ci}.bin'))});
 let el=rd({json.dumps(str(tmp / f'e{ci}.bin'))}); let n=el.len()/2;
 let r=compare_halpha_fixed_refined(&w,&g,&el[..n],&el[n..],{v!r}f64,{vr!r},{'None' if c['sig'] is None else f'Some({c["sig"]!r})'},{bdef}).unwrap();
 println!("{{}} {{}} {{}} {{}} {{}}", hx(r.chi2_fixed), hx(r.chi2_refined), hx(r.velocity_refined), hx(r.flux_ha_fixed), hx(r.flux_ha_refined)); }}
""".replace("nanf64", "f64::NAN"))
        for name, (pyf, rsf) in FUNCS.items():
            for lo, hi in ((-1.0, 1.0), (0.0, 2.0), (0.25, 0.26)):
                f = eval(f"lambda x: {pyf}", {"math": math})
                r = minimize_scalar(f, bounds=(lo, hi), method="bounded")
                want.append(f"{hx(r.x)} {hx(r.fun)} {bool(r.success)} {r.nfev}")
                code.append(f"""{{ let r=minimize_scalar_bounded(|x:f64| {rsf}, {lo!r}, {hi!r}).unwrap();
 println!("{{}} {{}} {{}} {{}}", hx(r.x), hx(r.fun), if r.success {{"True"}} else {{"False"}}, r.nfev); }}
""")
        code.append("}")
        with native_driver(None, "".join(code)) as run:
            got = run(b"").decode().splitlines()
    assert len(got) == len(want), (len(got), len(want))
    bad = [i for i, (g, w) in enumerate(zip(got, want)) if g != w]
    for i in bad[:5]:
        print(f"line {i} differs:\n rs {got[i]}\n py {want[i]}")
    assert not bad, f"{len(bad)} mismatches"
    nfb = sum(w.split()[0] == hx(float("nan")) for w in want[:len(cases)])
    print(f"dap_core.compare_halpha_fixed_refined: {len(cases)} cases ({nfb} fallbacks); minimize_scalar bounded: "
          f"{len(want) - len(cases)} runs; all values bit-identical")


if __name__ == "__main__":
    main()
