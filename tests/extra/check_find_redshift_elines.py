"""Replay of dap_tools.find_redshift_elines (src/redshift.rs) against the pinned function (with the pinned
match_lines/refine_redshift/redshift_to_velocity and scipy linear_sum_assignment), bit for bit: every solution's
z, velocity, n_matches, score, rms and every match (name, rest, observed, predicted, dv, z_line), and errors.
Real inputs: observed peak wavelengths from peak_finder on real LVM gas spectra (binned SFrame fibres minus a
101-pixel running median) and the reference emission-line lists (_legacy emission_lines_strong.LVM,
emission_lines_long_list_LVM.txt), with names given or defaulted, several z ranges, velocity tolerances,
min_matches, relativistic on/off and merge velocities."""
import io, sys, contextlib
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames


@dataclass
class RedshiftSolution:
    z: float
    velocity_kms: float
    n_matches: int
    score: float
    rms_velocity_kms: float
    matches: list


def hx(x): return "%016x" % np.float64(x).view(np.uint64)


def main():
    ref, root = sys.argv[1], sys.argv[2]
    from copy import deepcopy
    g = {"np": np, "copy": deepcopy, "sys": sys, "__sigma_to_FWHM__": 2 * (2 * np.log(2)) ** 0.5}
    reference(ref, "lvmdap/pyFIT3D/common/io.py", {"print_verbose"}, g)
    reference(ref, "lvmdap/pyFIT3D/common/stats.py", {"round_up_to_odd", "median_filter", "hyperbolic_fit_par"}, g)
    g["st_median_filter"] = g["median_filter"]
    reference(ref, "lvmdap/pyFIT3D/common/tools.py", {"peak_finder"}, g)
    h = {"np": np, "C_KMS": 299792.458, "linear_sum_assignment": linear_sum_assignment, "RedshiftSolution": RedshiftSolution}
    reference(ref, "lvmdap/dap_tools.py", {"redshift_to_velocity", "velocity_residual", "match_lines", "refine_redshift",
                                           "find_redshift_elines"}, h)
    fn = h["find_redshift_elines"]
    L = Path(ref) / "_legacy"
    strong = [l.split() for l in (L / "emission_lines_strong.LVM").read_text().splitlines() if l.strip()]
    strong_w = np.array([float(a[0]) for a in strong]); strong_n = [a[1] for a in strong]
    longw = np.array([float(l.split()[0]) for l in (L / "emission_lines_long_list_LVM.txt").read_text().splitlines() if l.strip()])
    gen = np.random.default_rng(1729)
    blob, want, nsol = [], [], 0
    for name, wave, flux, err, lsf in frames(root):
        cont = median_filter(np.where(np.isfinite(flux), flux, 0.0), size=(1, 101), mode="nearest")
        for _ in range(25):
            fib = int(gen.integers(flux.shape[0]))
            gas = np.nan_to_num(flux[fib] - cont[fib])
            with contextlib.redirect_stdout(io.StringIO()), np.errstate(all="ignore"):
                _, _, wpk, fpk = g["peak_finder"](wave, gas / max(np.nanmax(gas), 1e-30), 2, peak_threshold=float(gen.choice([0.05, 0.1, 0.2])), dmin=2)
            obs = np.asarray(wpk, float)[:int(gen.integers(3, 40))]
            if gen.random() < 0.15: obs = np.r_[obs, 6562.85 * 1.0003, 6583.45 * 1.0003]
            which = int(gen.integers(3))
            rest, names = [(strong_w, strong_n), (strong_w, None), (longw[::4], None)][which]
            zmin, zmax = [(-0.01, 2.0), (-0.002, 0.003), (-0.001, 0.0015), (0.5, 0.6)][int(gen.choice(4, p=[.25, .4, .3, .05]))]
            vt = float(gen.choice([50.0, 100.0, 200.0, 500.0])); mm = int(gen.choice([1, 2, 3])); rel = bool(gen.random() < 0.8)
            mv = float(gen.choice([50.0, 10.0, 300.0]))
            try:
                sols = fn(rest, obs, rest_names=names, zmin=zmin, zmax=zmax, velocity_tolerance=vt, min_matches=mm,
                          relativistic_velocity=rel, merge_velocity=mv)
                lines = []
                for s in sols:
                    lines.append(" ".join([hx(s.z), hx(s.velocity_kms), str(s.n_matches), hx(s.score), hx(s.rms_velocity_kms)]))
                    for m in s.matches:
                        lines.append(" ".join([m["name"], hx(m["rest_wave"]), hx(m["observed_wave"]), hx(m["predicted_wave"]),
                                               hx(m["dv_kms"]), hx(m["z_line"])]))
                want.append("\n".join(lines)); nsol += len(sols)
            except Exception as e:
                want.append(f"{type(e).__name__}: {e}")
            nm = "\x1f".join(names).encode() if names is not None else b""
            blob.append(np.r_[rest.size, obs.size, zmin, zmax, vt, mm, rel, mv, names is not None, len(nm), rest, obs].astype("<f8").tobytes() + nm)
    with native_driver(None, DRIVER) as run:
        got = run(b"".join(blob)).decode().split("\x00")[:-1]
    if len(got) != len(want): print("MISMATCH count", len(got), len(want)); sys.exit(1)
    for i, (a, b) in enumerate(zip(got, want)):
        if a != b: print("MISMATCH", i, "\n rust:", a[:600], "\n py:  ", b[:600]); sys.exit(1)
    print(f"find_redshift_elines: {len(want)} calls on real gas-spectrum peaks of 4 SFrames with the reference line lists "
          f"({nsol} solutions), all solutions and matches bitwise identical")


DRIVER = r"""
use std::io::{Read, Write};
fn hx(x: f64) -> String { format!("{:016x}", x.to_bits()) }
fn main(){ let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
 let f = |k: usize| f64::from_le_bytes(b[k..k+8].try_into().unwrap());
 let mut o = String::new(); let mut p = 0usize;
 while p < b.len() {
  let (nr, no) = (f(p) as usize, f(p+8) as usize); let (zmin, zmax, vt, mm, rel, mv, hasn, nl) = (f(p+16), f(p+24), f(p+32), f(p+40) as i64, f(p+48) != 0.0, f(p+56), f(p+64) != 0.0, f(p+72) as usize); p += 80;
  let rest: Vec<f64> = (0..nr).map(|k| f(p + 8*k)).collect(); p += 8*nr;
  let obs: Vec<f64> = (0..no).map(|k| f(p + 8*k)).collect(); p += 8*no;
  let names: Vec<String> = std::str::from_utf8(&b[p..p+nl]).unwrap().split('\x1f').map(|s| s.to_string()).collect(); p += nl;
  let r = lvmdap_rs::redshift::find_redshift_elines(&rest, &obs, if hasn { Some(&names) } else { None }, zmin, zmax, vt, mm, rel, mv);
  match r {
   Ok(sols) => { let mut lines = Vec::new();
     for s in sols { lines.push(format!("{} {} {} {} {}", hx(s.z), hx(s.velocity_kms), s.n_matches, hx(s.score), hx(s.rms_velocity_kms)));
       for m in s.matches { lines.push(format!("{} {} {} {} {} {}", m.0, hx(m.1), hx(m.2), hx(m.3), hx(m.4), hx(m.5))); } }
     o.push_str(&lines.join("\n")); }
   Err(e) => o.push_str(&e),
  }
  o.push('\0');
 }
 std::io::stdout().write_all(o.as_bytes()).unwrap(); }
"""

if __name__ == "__main__":
    main()
