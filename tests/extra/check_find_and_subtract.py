"""Replay of dap_tools.find_and_subtract_elines_spec (src/elines.rs) and the general find_redshift_weights
(src/redshift.rs) against the pinned functions, bit for bit: stellar spectrum, emission model, velocity
quantities, every redshift solution (z, velocity, n, score, rms, matched weight, group bonus, detected groups,
residual penalty and matches), peaks, masks, noise, verbose stdout and errors.

Real inputs: binned SFrame fibres (x1e16), with flux, error 1/sqrt(IVAR), LSF/FWHM, and gas = flux minus a
101-pixel running median.

Line tables:
- the reference _legacy emission_lines_strong.LVM (repeated names such as [OII], so the dict and set semantics
  matter);
- the production-like 18-line table with LINE_WEIGHTS and LINE_GROUPS;
- variants with weight / use_for_z / subtract columns.

Also covered: z ranges, thresholds, smooth sizes, min_matches, both subtract modes, verbose. A separate block
drives find_redshift_weights directly with obs_sn, default names, None weights and the error branches."""
import io, sys, contextlib, warnings
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from astropy.table import Table
from numpy.polynomial import Legendre
from scipy.interpolate import UnivariateSpline
from scipy.ndimage import median_filter
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames

PROD = [("[OII]3726", 3726.03, 1.5), ("[OII]3729", 3728.82, 1.5), ("Hepsilon", 3970.07, 0.8), ("Hdelta", 4101.77, 1.0),
        ("Hgamma", 4340.49, 1.2), ("HeII4686", 4685.68, 1.0), ("Hbeta", 4861.36, 2.5), ("[OIII]4959", 4958.91, 2.0),
        ("[OIII]5007", 5006.84, 3.0), ("[NII]6548", 6548.05, 1.5), ("Halpha", 6562.85, 3.0), ("[NII]6583", 6583.45, 2.5),
        ("HeI6678", 6678.15, 0.8), ("[SII]6716", 6716.44, 1.8), ("[SII]6731", 6730.82, 1.8), ("[ArV]7006", 7005.67, 0.6),
        ("[SIII]9069", 9068.62, 1.8), ("[SIII]9531", 9530.62, 2.3)]
GROUPS = [("OII_doublet", ["[OII]3726", "[OII]3729"], 2.0), ("OIII_doublet", ["[OIII]4959", "[OIII]5007"], 3.0),
          ("Halpha_NII_complex", ["[NII]6548", "Halpha", "[NII]6583"], 4.0), ("SII_doublet", ["[SII]6716", "[SII]6731"], 2.5),
          ("SIII_doublet", ["[SIII]9069", "[SIII]9531"], 2.5), ("strong_dup", ["[OII]", "[NII]"], 1.0), ("Ha", ["Halpha"], 0.5)]


@dataclass
class RedshiftSolution:
    z: float
    velocity_kms: float
    n_matches: int
    score: float
    rms_velocity_kms: float
    matches: list


def hx(x): return "%016x" % np.float64(x).view(np.uint64)
def hxa(a): return ",".join(hx(v) for v in np.asarray(a, float))
def sol_str(s):
    out = [" ".join([hx(s.z), hx(s.velocity_kms), str(s.n_matches), hx(s.score), hx(s.rms_velocity_kms), hx(s.matched_weight),
                     hx(s.group_bonus), "/".join(s.detected_groups), hx(s.residual_penalty)])]
    for m in s.matches:
        out.append(" ".join([m["name"], hx(m["rest_wave"]), hx(m["observed_wave"]), hx(m["predicted_wave"]), hx(m["dv_kms"]), hx(m["z_line"])]))
    return "\n".join(out)


def main():
    ref, root = sys.argv[1], sys.argv[2]
    from copy import deepcopy
    g = {"np": np, "copy": deepcopy, "sys": sys, "__sigma_to_FWHM__": 2 * (2 * np.log(2)) ** 0.5, "warnings": warnings,
         "UnivariateSpline": UnivariateSpline, "Legendre": Legendre, "C_KMS": 299792.458,
         "linear_sum_assignment": linear_sum_assignment, "RedshiftSolution": RedshiftSolution}
    reference(ref, "lvmdap/pyFIT3D/common/io.py", {"print_verbose"}, g)
    reference(ref, "lvmdap/pyFIT3D/common/stats.py", {"round_up_to_odd", "median_filter", "hyperbolic_fit_par"}, g)
    g["st_median_filter"] = g["median_filter"]
    reference(ref, "lvmdap/pyFIT3D/common/tools.py", {"peak_finder"}, g)
    reference(ref, "lvmdap/dap_tools.py", {"redshift_to_velocity", "velocity_residual", "match_lines", "refine_redshift",
                                           "find_redshift_weights", "running_std_spec", "median_fit_spectrum", "eline",
                                           "find_and_subtract_elines_spec"}, g)
    fn, fw = g["find_and_subtract_elines_spec"], g["find_redshift_weights"]
    strong = [l.split() for l in (Path(ref) / "_legacy/emission_lines_strong.LVM").read_text().splitlines() if l.strip()]
    gen = np.random.default_rng(4711)
    blob, want, nsol, nsub = [], [], 0, 0
    for name, wave, flux, err, lsf in frames(root):
        cont = median_filter(np.where(np.isfinite(flux), flux, 0.0), size=(1, 101), mode="nearest")
        for _ in range(12):
            fib = int(gen.integers(flux.shape[0]))
            fl = np.nan_to_num(flux[fib]); ef = np.nan_to_num(err[fib], nan=1e3, posinf=1e3); gas = np.nan_to_num(flux[fib] - cont[fib])
            ls = lsf[fib].copy()
            if gen.random() < 0.2: ls[gen.integers(0, ls.size, 400)] = np.nan
            kind = int(gen.integers(3))
            if kind == 0:
                tab = Table({"wl": [float(a[0]) for a in strong], "id": [a[1] for a in strong]})
            else:
                tab = Table({"wl": [p[1] for p in PROD], "id": [p[0] for p in PROD]})
                if kind == 2:
                    tab["weight"] = [p[2] for p in PROD]
                    tab["use_for_z"] = gen.random(len(PROD)) < 0.85
                    tab["subtract"] = gen.random(len(PROD)) < 0.8
            groups = GROUPS if gen.random() < 0.7 else None
            zmin, zmax = [(-0.001, 0.002), (-0.003, 0.01), (0.0, 0.001)][int(gen.integers(3))]
            thr = float(gen.choice([0.5, 1.0, 2.0])); ncut = float(gen.choice([1.0, 2.0, 3.0])); sm = int(gen.choice([5, 9]))
            vt = float(gen.choice([15.0, 50.0, 150.0])); mm = int(gen.choice([2, 3])); mode = str(gen.choice(["matched", "all"], p=[.8, .2]))
            verbose = int(gen.random() < 0.3)
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf), np.errstate(all="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    r = fn(wave, fl, ef, gas, ls, tab, zmin, zmax, peak_threshold=thr, n_cut_peaks=ncut, smooth_size=sm,
                           velocity_tolerance=vt, min_matches=mm, line_groups=groups, subtract_mode=mode, verbose=verbose)
                s = [hxa(r["stellar_spectrum"]), hxa(r["emission_model"]), hx(r["velocity"]), hx(r["velocity_error"]),
                     hx(r["velocity_score"]), str(r["velocity_valid"]), hx(r["redshift"]), hxa(r["w_peaks"]), hxa(r["f_peaks"]),
                     "".join("1" if v else "0" for v in r["mask_good_peaks"]), "".join("1" if v else "0" for v in r["subtraction_mask"]),
                     hxa(r["noise"]), "\n".join(sol_str(x) for x in r["redshift_solutions"]), buf.getvalue()]
                want.append("|".join(s)); nsol += len(r["redshift_solutions"]); nsub += int(np.sum(r["subtraction_mask"]))
            except Exception as e:
                want.append(f"{type(e).__name__}: {e}")
            cols = lambda c: np.asarray(tab[c], float) if c in tab.colnames else np.zeros(0)
            ids = "\x1f".join(tab["id"]).encode()
            gtxt = ("\x1e".join(f"{a}\x1d{chr(29).join([str(b)] + m)}" for a, m, b in groups) if groups else "").encode()
            head = [0, wave.size, len(tab), zmin, zmax, thr, ncut, sm, vt, mm, mode == "all", verbose,
                    "weight" in tab.colnames, "use_for_z" in tab.colnames, "subtract" in tab.colnames, len(ids), len(gtxt)]
            blob.append(np.r_[head, wave, fl, ef, gas, ls, cols("wl"), cols("weight"), cols("use_for_z"), cols("subtract")].astype("<f8").tobytes() + ids + gtxt)
    # direct find_redshift_weights cases: obs_sn, default names, None weights, error branches
    for _ in range(40):
        rest = np.array([p[1] for p in PROD]); names = [p[0] for p in PROD]
        z = gen.uniform(-0.001, 0.002); obs = rest[gen.random(rest.size) < 0.6] * (1 + z) + gen.normal(0, 0.05, 1)[0]
        obs = np.r_[obs, gen.uniform(3600, 9800, int(gen.integers(0, 6)))]
        sn = np.abs(gen.normal(10, 5, obs.size))
        opt = int(gen.integers(6))
        kw = dict(zmin=-0.002, zmax=0.003, velocity_tolerance=float(gen.choice([30.0, 100.0])), min_matches=int(gen.choice([1, 2, 3])))
        nm = names if opt != 1 else None
        lw = {p[0]: p[2] for p in PROD} if opt in (0, 2, 3) else None
        lg = GROUPS if opt in (0, 3) else None
        osn = sn if opt in (2, 3) else (np.r_[sn[:-1], -1.0] if opt == 4 and obs.size else None)
        if opt == 5: nm = names[:-1]
        rel = bool(gen.random() < 0.8); mv = float(gen.choice([50.0, 5.0])); rw = float(gen.choice([0.5, 1.0]))
        try:
            sols = fw(rest, obs, rest_names=nm, line_weights=lw, line_groups=lg, relativistic_velocity=rel, merge_velocity=mv,
                      residual_weight=rw, obs_sn=osn, **kw)
            want.append("\n".join(sol_str(s) for s in sols)); nsol += len(sols)
        except Exception as e:
            want.append(f"{type(e).__name__}: {e}")
        ntxt = "\x1f".join(nm).encode() if nm is not None else b""
        lwtxt = "\x1f".join(lw).encode() if lw is not None else b""
        gtxt = ("\x1e".join(f"{a}\x1d{chr(29).join([str(b)] + m)}" for a, m, b in lg) if lg else "").encode()
        head = [1, rest.size, obs.size, kw["zmin"], kw["zmax"], kw["velocity_tolerance"], kw["min_matches"], rel, mv, rw,
                nm is not None, len(nm) if nm is not None else 0, lw is not None, osn is not None, len(ntxt), len(lwtxt), len(gtxt)]
        blob.append(np.r_[head, rest, obs, list(lw.values()) if lw else [], osn if osn is not None else []].astype("<f8").tobytes() + ntxt + lwtxt + gtxt)
    with native_driver(None, DRIVER) as run:
        got = run(b"".join(blob)).decode().split("\x00")[:-1]
    if len(got) != len(want): print("MISMATCH count", len(got), len(want)); sys.exit(1)
    for i, (a, b) in enumerate(zip(got, want)):
        if a != b:
            pa, pb = a.split("|"), b.split("|")
            k = [k for k in range(min(len(pa), len(pb))) if pa[k] != pb[k]]; print("MISMATCH", i, k, len(pa), len(pb))
            if k:
                la, lb = pa[k[0]].split("\n"), pb[k[0]].split("\n"); d = [j for j in range(min(len(la), len(lb))) if la[j] != lb[j]]
                print(len(la), len(lb), d[:3]); [print(" rust:", la[j][:300], "\n py:  ", lb[j][:300]) for j in d[:2]]
            else: print(" rust:", a[:400], "\n py:  ", b[:400])
            sys.exit(1)
    nerr = sum(w.split(":")[0].endswith("Error") for w in want)
    print(f"find_and_subtract_elines_spec 48 calls + find_redshift_weights 40 direct calls on real SFrame fibres "
          f"({nsol} solutions, {nsub} subtracted lines, {nerr} errors): all outputs and stdout bitwise identical")


DRIVER = r"""
use std::io::{Read, Write};
use lvmdap_rs::redshift::{WeightedSolution, WeightOpts, find_redshift_weights_general};
fn hx(x: f64) -> String { format!("{:016x}", x.to_bits()) }
fn hxa(a: &[f64]) -> String { a.iter().map(|&x| hx(x)).collect::<Vec<_>>().join(",") }
fn bits(a: &[bool]) -> String { a.iter().map(|&b| if b { '1' } else { '0' }).collect() }
fn sol(s: &WeightedSolution) -> String {
 let mut v = vec![format!("{} {} {} {} {} {} {} {} {}", hx(s.z), hx(s.velocity_kms), s.n_matches, hx(s.score), hx(s.rms_velocity_kms),
   hx(s.matched_weight), hx(s.group_bonus), s.detected_groups.join("/"), hx(s.residual_penalty))];
 for m in &s.matches { v.push(format!("{} {} {} {} {} {}", m.0, hx(m.1), hx(m.2), hx(m.3), hx(m.4), hx(m.5))); }
 v.join("\n") }
fn groups(t: &str) -> Vec<(String, Vec<String>, f64)> {
 if t.is_empty() { return vec![]; }
 t.split('\x1e').map(|g| { let p: Vec<&str> = g.split('\x1d').collect(); (p[0].to_string(), p[2..].iter().map(|s| s.to_string()).collect(), p[1].parse().unwrap()) }).collect() }
fn main(){ let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
 let f = |k: usize| f64::from_le_bytes(b[k..k+8].try_into().unwrap());
 let mut o = String::new(); let mut p = 0usize;
 let rd = |p: &mut usize, n: usize| -> Vec<f64> { let v = (0..n).map(|k| f64::from_le_bytes(b[*p+8*k..*p+8*k+8].try_into().unwrap())).collect(); *p += 8*n; v };
 while p < b.len() {
  if f(p) == 0.0 {
   let h: Vec<f64> = rd(&mut p, 17);
   let (n, nl) = (h[1] as usize, h[2] as usize);
   let wave = rd(&mut p, n); let fl = rd(&mut p, n); let ef = rd(&mut p, n); let gas = rd(&mut p, n); let ls = rd(&mut p, n);
   let wl = rd(&mut p, nl);
   let wt = if h[12] != 0.0 { Some(rd(&mut p, nl)) } else { None };
   let uz = if h[13] != 0.0 { Some(rd(&mut p, nl).iter().map(|&x| x != 0.0).collect()) } else { None };
   let su = if h[14] != 0.0 { Some(rd(&mut p, nl).iter().map(|&x| x != 0.0).collect()) } else { None };
   let (li, lg) = (h[15] as usize, h[16] as usize);
   let ids: Vec<String> = std::str::from_utf8(&b[p..p+li]).unwrap().split('\x1f').map(|s| s.to_string()).collect(); p += li;
   let gs = groups(std::str::from_utf8(&b[p..p+lg]).unwrap()); p += lg;
   let tab = lvmdap_rs::elines::ElTable { wl, id: ids, weight: wt, use_for_z: uz, subtract: su };
   let r = lvmdap_rs::elines::find_and_subtract_elines_spec(&wave, &fl, &ef, &gas, &ls, &tab, h[3], h[4], h[5], h[6], h[7], h[8], h[9] as i64,
       &gs, if h[10] != 0.0 { "all" } else { "matched" }, false, h[11] != 0.0);
   match r {
    Ok(r) => { let mut st = r.stdout.join("\n"); if !st.is_empty() { st.push('\n'); }
      o.push_str(&[hxa(&r.stellar_spectrum), hxa(&r.emission_model), hx(r.velocity), hx(r.velocity_error), hx(r.velocity_score),
        if r.velocity_valid { "True".into() } else { "False".into() }, hx(r.redshift), hxa(&r.w_peaks), hxa(&r.f_peaks), bits(&r.mask_good_peaks),
        bits(&r.subtraction_mask), hxa(&r.noise), r.redshift_solutions.iter().map(sol).collect::<Vec<_>>().join("\n"), st].join("|")); }
    Err(e) => o.push_str(&e),
   }
  } else {
   let h: Vec<f64> = rd(&mut p, 17);
   let (nr, no) = (h[1] as usize, h[2] as usize);
   let rest = rd(&mut p, nr); let obs = rd(&mut p, no);
   let nlw = if h[12] != 0.0 { 18 } else { 0 }; let lwv = rd(&mut p, nlw);
   let osn = if h[13] != 0.0 { Some(rd(&mut p, no)) } else { None };
   let (ln, llw, lg) = (h[14] as usize, h[15] as usize, h[16] as usize);
   let names: Vec<String> = std::str::from_utf8(&b[p..p+ln]).unwrap().split('\x1f').map(|s| s.to_string()).collect(); p += ln;
   let lwn: Vec<String> = std::str::from_utf8(&b[p..p+llw]).unwrap().split('\x1f').map(|s| s.to_string()).collect(); p += llw;
   let gs = groups(std::str::from_utf8(&b[p..p+lg]).unwrap()); p += lg;
   let lw: Vec<(String, f64)> = lwn.into_iter().zip(lwv).collect();
   let opts = WeightOpts { names: if h[10] != 0.0 { Some(&names) } else { None }, line_weights: if h[12] != 0.0 { Some(&lw) } else { None },
     line_groups: &gs, zmin: h[3], zmax: h[4], velocity_tolerance: h[5], min_matches: h[6] as i64, relativistic: h[7] != 0.0,
     merge_velocity: h[8], residual_weight: h[9], obs_sn: osn.as_deref() };
   match find_redshift_weights_general(&rest, &obs, &opts) {
    Ok(s) => o.push_str(&s.iter().map(sol).collect::<Vec<_>>().join("\n")),
    Err(e) => o.push_str(&e),
   }
  }
  o.push('\0');
 }
 std::io::stdout().write_all(o.as_bytes()).unwrap(); }
"""

if __name__ == "__main__":
    main()
