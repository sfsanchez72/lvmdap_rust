"""Replay of dap_core.estimate_gas_redshift (src/gas_redshift.rs) against the pinned function on real LVM fibres.

Inputs are gas residuals of SCFrame 6109 fibres: flux minus a 101-pixel running median, with the frame errors.
Variants:
- redshift windows, velocity tolerances, int and float min_matches, peak thresholds and n_cut_peaks;
- bad-pixel masks;
- the strong-line reference catalogue, including the 6560.10 and 6300.30 rows that are dropped, and wavelength
  ranges (one of them empty);
- S/N weighting and verbose output;
- too few measured pixels, and the input errors.

Compared, bit for bit, through return_details=True and return_all_solutions=True: z, n_matches, score, every match
(name, rest, observed and predicted wavelengths, dv, z_line), every solution, the printed text and the exception.
"""
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.ndimage import median_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mpl_stub
from check_wls import native_driver


def hx(x):
    return "%016x" % np.float64(x).view(np.uint64)


def sol_str(z, n, score, matches):
    out = [f"{hx(z)} {n} {hx(score)}"]
    for m in matches:
        out.append(" ".join([m["name"], hx(m["rest_wave"]), hx(m["observed_wave"]), hx(m["predicted_wave"]), hx(m["dv_kms"]),
                             hx(m["z_line"])]))
    return "\n".join(out)


RUST = r"""
use lvmdap_rs::gas_redshift::*;
fn hx(x: f64) -> String { format!("{:016x}", x.to_bits()) }
fn rd(p:&str)->Vec<f64>{ std::fs::read(p).unwrap().chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect() }
fn sol(z: f64, s: Option<&lvmdap_rs::redshift::WeightedSolution>) -> String {
 match s { None => format!("{} 0 {}", hx(z), hx(f64::NAN)),
  Some(s) => { let mut v = vec![format!("{} {} {}", hx(z), s.n_matches, hx(s.score))];
   for m in &s.matches { v.push(format!("{} {} {} {} {} {}", m.0, hx(m.1), hx(m.2), hx(m.3), hx(m.4), hx(m.5))); } v.join("\n") } } }
"""


def main():
    ref = sys.argv[1]
    mpl_stub.install()
    sys.path.insert(0, ref)
    import lvmdap.dap_core as dc
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    F = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    E = np.asarray(fits.getdata(data / "e_m_lvmSCFrame-00006109.fits"), float)
    wl = 3600.0 + 0.5 * np.arange(F.shape[1])
    cat = np.genfromtxt(Path(ref) / "_legacy/emission_lines_strong.LVM", dtype=None, encoding=None)
    cat_wl = [float(r[0]) for r in cat] + [6560.10, 6300.30]
    cat_id = [str(r[1]) for r in cat] + ["HeII_blend", "[OI]x"]
    gen = np.random.default_rng(1223)
    cases = []
    for fib in range(F.shape[0]):
        for v in range(40):
            k = len(cases)
            c = dict(fib=fib, z=0.0, z_min=-0.003, z_max=0.005, pt=1.0, nc=2.0, vt=15.0, mm=3, bad=False, catalog=False,
                     rng=None, sn=False, verbose=False, err=None)
            c["vt"] = [15.0, 100.0, 300.0][k % 3]
            c["mm"] = [3, 2, 1, 3.0, 5][k % 5]
            c["pt"] = [1.0, 0.5, 2.0][(k // 2) % 3]
            c["nc"] = [2.0, 1.0, 3.0][(k // 3) % 3]
            if k % 4 == 1:
                c.update(z_min=-0.0003, z_max=0.0003, z=0.0001)
            c["bad"] = k % 3 == 2
            c["catalog"] = k % 2 == 1
            if k % 7 == 3:
                c["rng"] = (4000.0, 7000.0)
            if k % 11 == 5:
                c["rng"] = (100.0, 200.0)
            c["sn"] = k % 5 == 4
            c["verbose"] = k % 6 == 0
            cases.append(c)
    for err in ("short", "decreasing", "zrange", "mm0", "badshape", "few"):
        cases.append(dict(cases[0], err=err, verbose=True))
    want = []
    code = [RUST, "fn main(){"]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for ci, c in enumerate(cases):
            flux = F[c["fib"]].copy()
            ef = E[c["fib"]].copy()
            gas = flux - median_filter(np.nan_to_num(flux), 101, mode="reflect")
            w = wl.copy()
            bpm = gen.random(len(w)) < 0.02 if c["bad"] else None
            zmin, zmax, mm = c["z_min"], c["z_max"], c["mm"]
            if c["err"] == "short":
                w, gas, ef = w[:4], gas[:4], ef[:4]
            elif c["err"] == "decreasing":
                w = w[::-1].copy()
            elif c["err"] == "zrange":
                zmin, zmax = 0.01, 0.0
            elif c["err"] == "mm0":
                mm = 0
            elif c["err"] == "badshape":
                bpm = np.zeros(len(w) - 1, bool)
            elif c["err"] == "few":
                ef = np.zeros_like(ef)
            tab = Table({"wl": cat_wl, "id": cat_id}) if c["catalog"] else None
            buf = io.StringIO()
            mpl_stub.arm()
            with contextlib.redirect_stdout(buf), np.errstate(all="ignore"):
                try:
                    r = dc.estimate_gas_redshift(w, gas, ef, z=c["z"], z_min=zmin, z_max=zmax, peak_threshold=c["pt"],
                                                 n_cut_peaks=c["nc"], velocity_tolerance=c["vt"], min_matches=mm,
                                                 verbose=c["verbose"], bad_pixel_mask=bpm,
                                                 reference_wavelength_range=c["rng"], return_details=True,
                                                 sn_weighted=c["sn"], return_all_solutions=True, reference_catalog=tab)
                    res = "OK\n" + sol_str(r["z"], r["n_matches"], r["score"], r["matches"]) + "\n" + "\n".join(
                        "S " + sol_str(s["z"], s["n_matches"], s["score"], s["matches"]) for s in r["solutions"])
                except Exception as ex:
                    res = f"ERR {type(ex).__name__}: {ex}"
            assert not mpl_stub.USED, mpl_stub.USED
            want.append(buf.getvalue() + res.rstrip("\n") + "\n")
            np.r_[w, gas, ef].tofile(tmp / f"c{ci}.bin")
            bl = "None" if bpm is None else "Some(&bpm[..])"
            bdef = "" if bpm is None else "let bpm=vec![" + ",".join("true" if b else "false" for b in bpm) + "];"
            catl = ("let ids:Vec<String>=vec![" + ",".join(json.dumps(x) + ".to_string()" for x in cat_id) + "]; let cw=vec!["
                    + ",".join(repr(x) for x in cat_wl) + "];") if c["catalog"] else ""
            code.append(f"""{{println!("@@CASE"); let v=rd({json.dumps(str(tmp / f'c{ci}.bin'))}); let n=v.len()/3; {bdef} {catl}
 let o=GasRedshiftOpts{{z:{float(c['z'])!r}, z_min:{float(zmin)!r}, z_max:{float(zmax)!r}, peak_threshold:{float(c['pt'])!r},
  n_cut_peaks:{float(c['nc'])!r}, velocity_tolerance:{float(c['vt'])!r}, min_matches:{float(mm)!r}, plot:false, verbose:{str(c['verbose']).lower()},
  reference_wavelength_range:{('Some(' + repr(c['rng']) + ')') if c['rng'] else 'None'}, sn_weighted:{str(c['sn']).lower()}}};
 match estimate_gas_redshift(&v[..n],&v[n..2*n],&v[2*n..],&o,{bl},{'Some((&ids[..],&cw[..]))' if c['catalog'] else 'None'}) {{
  Ok(r)=>{{ println!("OK"); println!("{{}}", sol(r.z, r.best.as_ref())); for s in &r.solutions {{ println!("S {{}}", sol(s.z, Some(s))); }} }},
  Err(e)=>println!("ERR {{e}}") }} }}
""")
        code.append("}")
        with native_driver(None, "".join(code)) as run:
            out = run(b"").decode()
    got = out.split("@@CASE\n")[1:]
    assert len(got) == len(cases)
    bad, kinds = 0, {}
    for ci, (g, w_) in enumerate(zip(got, want)):
        key = "ok" if "\nOK\n" in "\n" + w_ else w_.split("ERR ")[-1].split(":")[0]
        kinds[key] = kinds.get(key, 0) + 1
        if g != w_:
            bad += 1
            if bad <= 3:
                import difflib
                print(f"case {ci} ({cases[ci]}) differs")
                print("".join(list(difflib.unified_diff(w_.splitlines(True), g.splitlines(True), "py", "rs"))[:30]))
    assert bad == 0, f"{bad} mismatches"
    nsol = sum(w_.count("\nS ") for w_ in want)
    print(f"dap_core.estimate_gas_redshift: {len(cases)} cases ({kinds}), {nsol} solutions; z, matches, scores, "
          f"stdout and errors identical; matplotlib stub unused")


if __name__ == "__main__":
    main()
