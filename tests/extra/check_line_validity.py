"""Direct replays of dap_tools.emission_line_data_issue and gas_width.invalid_line_fit on real LVM fibres.

Real binned-SFrame fibre spectra (gas = flux - 101-pixel running median), errors, LSF and bad pixels; catalogue
lines at random velocities, widths from the real LSF (broadened, capped, zero, NaN), fluxes integrated from the
gas (scaled, sign-flipped, NaN), e_fluxes below/above |flux|, scalar or per-line sigma caps, FIT3D-like linear
backgrounds with NaN/inf entries, n_width/n_sigma variants. data_issue covers every message branch (padding,
error scale, local window, NaN redshift); messages are compared as texts and reasons as strings.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames
from check_flux_elines import STRONG
from check_pek_helpers import text

REASONS = ["", "non-finite flux, error or width", "flux error larger than flux", "no valid pixels in the line window",
           "width at the maximum with flux above the aperture flux"]


def main():
    ref, root = sys.argv[1], sys.argv[2]
    src = (Path(ref) / "lvmdap/gas_width.py").read_text()
    assert "FIT_VALIDITY_REL_TOL = 0.2\n" in src
    g = {"np": np, "FIT_VALIDITY_REL_TOL": 0.2}
    reference(ref, "lvmdap/gas_width.py", {"group_window", "aperture_error", "aperture_flux", "invalid_line_fit"}, g)
    reference(ref, "lvmdap/dap_tools.py", {"emission_line_data_issue"}, g)
    gen = np.random.default_rng(2222)
    rest_all = np.array([w for w, _ in STRONG])
    stream, want, texts = [], [], []
    counts = dict(issue=0, messages=0, invalid=0, reasons={r: 0 for r in REASONS})
    for name, wave, flux, err, lsf in frames(root):
        clean = np.where(np.isfinite(flux), flux, 0.0)
        cont = median_filter(clean, size=(1, 101), mode="nearest")
        for _ in range(120):
            fib = int(gen.integers(flux.shape[0]))
            c0 = float(gen.choice(rest_all))
            sel = (wave > c0 - 150) & (wave < c0 + 150)
            if gen.random() < 0.05:
                sel = (wave > c0 - 3) & (wave < c0 + 3)
            w, gas, e = wave[sel], (flux[fib] - cont[fib])[sel], err[fib][sel].copy()
            bad = ~np.isfinite(flux[fib][sel]) | (gen.random(w.size) < 0.03)
            k = int(gen.integers(0, 5))
            v = gen.uniform(-200, 200, k)
            rest = np.where(gen.random(k) < 0.7, c0, gen.uniform(c0 - 120, c0 + 120, k)) if k else np.zeros(0)
            centers = rest * (1 + v / 299792.458)
            widths = np.interp(centers, wave, lsf[fib]) * gen.choice([1.0, 1.0, 1.5, 4.0], k)
            fl = np.array([np.nansum(gas[np.abs(w - c) < 3 * s]) * float(np.median(np.diff(w))) for c, s in zip(centers, widths)])
            fl = fl * gen.choice([1.0, 1.0, 3.0, 10.0, -1.0], k)
            ef = np.abs(fl) * gen.choice([0.05, 0.3, 2.0], k)
            for arr, p in ((widths, 0.05), (fl, 0.04), (ef, 0.04)):
                m = gen.random(k) < p
                arr[m] = gen.choice([np.nan, 0.0, -1.0, np.inf], m.sum()) if arr is widths else np.nan
            caps = widths * gen.choice([1.0, 0.5, 2.0], k) if gen.random() < 0.4 else None
            cap = caps if caps is not None else np.array([float(np.nanmax(np.r_[widths[np.isfinite(widths)], 1.0])) * gen.choice([1.0, 0.8])])
            bg = None
            if gen.random() < 0.4:
                bg = 0.1 * gen.normal() + 0.001 * gen.normal() * (w - w.mean())
                bg[gen.random(w.size) < 0.02] = gen.choice([np.nan, np.inf, -np.inf])
            if gen.random() < 0.1:
                e[gen.random(e.size) < 0.5] = np.nan
            nw, ns = float(gen.choice([3.0, 1.0, 5.0])), float(gen.choice([2.0, 0.5, 5.0]))
            r = g["invalid_line_fit"](w, gas, e, bad, centers, widths, fl, ef, cap if caps is not None else cap[0], nw, ns, bg)
            stream += [1, w.size, *w, *gas, *e, *bad.astype(float), k, *centers, *widths, *fl, *ef, cap.size, *cap, nw, ns,
                       0.0 if bg is None else 1.0, *([] if bg is None else bg)]
            want += [float(REASONS.index(x)) for x in r]
            for x in r: counts["reasons"][x] += 1
            counts["invalid"] += 1
            # data issue
            pad, scale, lw = float(gen.choice([25.0, 30.0, 2.0])), float(gen.choice([0.5, 1.0, 0.0])), float(gen.choice([50.0, 0.3]))
            zz = float(gen.choice([0.0, 1e-4, -2e-3])) if gen.random() < 0.95 else float("nan")
            lines = rest if k else np.array([c0])
            if gen.random() < 0.05:
                lines = np.array([9950.0])
            f2 = gas.copy()
            if gen.random() < 0.1:
                f2[np.abs(w - lines[0]) < 60] = np.nan
            msg = g["emission_line_data_issue"](w, f2, e, lines, zz, fit_padding=pad, error_scale=scale, local_window=lw)
            stream += [2, w.size, *w, *f2, *e, lines.size, *lines, zz, pad, scale, lw]
            want.append(0.0 if msg is None else 1.0)
            if msg is not None:
                texts.append(msg); counts["messages"] += 1
            counts["issue"] += 1
    with native_driver(None, DRIVER) as run:
        raw = run(np.array(stream, float).tobytes())
    nt = int.from_bytes(raw[:8], "little")
    got_texts = raw[8:8 + nt].decode().split("\x00")[:-1] if nt else []
    got = np.frombuffer(raw[8 + nt:], dtype=float)
    want = np.array(want, float)
    if got_texts != texts:
        print("texts", [(a, b) for a, b in zip(got_texts, texts) if a != b][:3]); sys.exit(1)
    if got.size != want.size or np.any(got != want):
        print("mismatch", got.size, want.size, np.flatnonzero(got[:min(got.size, want.size)] != want[:min(got.size, want.size)])[:5]); sys.exit(1)
    print(f"{counts['invalid']} invalid_line_fit calls (reasons {[counts['reasons'][r] for r in REASONS]}) and {counts['issue']} "
          f"emission_line_data_issue calls ({counts['messages']} messages) on real LVM fibres matched exactly")


DRIVER = r"""
use lvmdap_rs::pm_clusters::{emission_line_data_issue, invalid_line_fit};
use std::io::{Read, Write};
const R: [&str; 5] = ["", "non-finite flux, error or width", "flux error larger than flux", "no valid pixels in the line window",
                      "width at the maximum with flux above the aperture flux"];
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0usize;
    let (mut o, mut t) = (Vec::<f64>::new(), String::new());
    let take = |k: usize, i: &mut usize| { let s = v[*i..*i + k].to_vec(); *i += k; s };
    let one = |i: &mut usize| { let s = v[*i]; *i += 1; s };
    while i < v.len() {
        let kind = one(&mut i) as i32; let n = one(&mut i) as usize;
        let w = take(n, &mut i); let f = take(n, &mut i); let e = take(n, &mut i);
        if kind == 1 {
            let bad: Vec<bool> = take(n, &mut i).iter().map(|x| *x != 0.0).collect();
            let k = one(&mut i) as usize;
            let c = take(k, &mut i); let s = take(k, &mut i); let fl = take(k, &mut i); let ef = take(k, &mut i);
            let nc = one(&mut i) as usize; let cap = take(nc, &mut i);
            let nw = one(&mut i); let ns = one(&mut i);
            let bg = if one(&mut i) != 0.0 { Some(take(n, &mut i)) } else { None };
            let r = invalid_line_fit(&w, &f, &e, &bad, &c, &s, &fl, &ef, &cap, nw, ns, bg.as_deref()).unwrap();
            o.extend(r.iter().map(|x| R.iter().position(|y| y == x).unwrap() as f64));
        } else {
            let k = one(&mut i) as usize; let l = take(k, &mut i);
            let (z, pad, sc, lw) = (one(&mut i), one(&mut i), one(&mut i), one(&mut i));
            match emission_line_data_issue(&w, &f, &e, &l, z, pad, sc, lw).unwrap() {
                None => o.push(0.0),
                Some(m) => { o.push(1.0); t.push_str(&m); t.push('\0'); }
            }
        }
    }
    let mut out = std::io::stdout().lock();
    out.write_all(&(t.len() as u64).to_le_bytes()).unwrap(); out.write_all(t.as_bytes()).unwrap();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
