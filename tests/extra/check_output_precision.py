"""Replay of Claude's ports of output_precision.keep_double and resolve_output_precision.

keep_double: real DAP column names (from the pinned line catalogue with the DAP prefixes, the stellar/redshift/
coordinate columns, extension names), mixed case, Unicode case mappings (U+0130, final sigma, U+212A), and
'_z' look-ahead edge cases. resolve_output_precision: ints, floats, strings, bools and other objects."""
import sys
import itertools
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver


def main():
    ref = sys.argv[1]
    sys.path.insert(0, ref)
    import importlib.util
    spec = importlib.util.spec_from_file_location("op", Path(ref) / "lvmdap/output_precision.py")
    op = importlib.util.module_from_spec(spec); spec.loader.exec_module(op)
    lines = []
    for row in (Path(ref) / "_legacy/emission_lines_long_list_LVM.txt").read_text().splitlines()[:30]:
        p = row.split()
        if len(p) >= 2:
            lines.append(f"{p[1]}_{float(p[0]):.2f}")
    names = [a + l for a, l in itertools.product(["flux_", "vel_", "disp_", "EW_", "e_flux_", "z_", "redshift_"], lines)]
    names += ["ra", "dec", "RA", "Dec", "ra_fib", "fib_ra", "wl", "WAVE", "wavelength_start", "Wavelength", "lambda_0", "mjd", "MJD_obs", "jd", "time", "epoch",
              "redshift", "Redshift_st", "z", "Z", "z_st", "e_z_st", "med_z", "vel_zero", "a_zb", "a_z1", "a_zZ", "x_z", "_z", "_za", "_zab", "_zabc", "q_z_a",
              "e_Z_ssp", "z_ssp", "met_ZH", "Av", "\u0130_z", "Σ_z", "ΣΑΣ_zz", "time_\u212a", "wavelengthx", "mjdx", "redshiftx", "", "ra_", "__", "_Z9", "x_zé"]
    stream, want = [], []
    for nm in names:
        b = nm.encode(); stream += [len(b), *b]; want.append(float(op.keep_double(nm)))
    prec = []
    for v in [32, 64, "32", "64", 32.0, 64.0, True, 1, "32 ", 16, None, b"32", np.int64(32), np.float32(64)]:
        try:
            prec.append(float(op.resolve_output_precision(v)))
        except ValueError:
            prec.append(0.0)
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.array(stream, float).tobytes()), dtype=float)
    want = np.array(want + prec)
    if got.size != want.size or (got != want).any():
        bad = np.flatnonzero(got != want) if got.size == want.size else []
        print("mismatch", [(names[i] if i < len(names) else i) for i in bad[:6]]); sys.exit(1)
    print(f"keep_double ({len(names)} names) and resolve_output_precision ({len(prec)} values) matched exactly")


DRIVER = r"""
use lvmdap_rs::recipe_ports::{keep_double, resolve_output_precision, PrecisionArg as P}; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0usize; let mut out = std::io::stdout().lock();
    while i < v.len() {
        let n = v[i] as usize; i += 1; let s = String::from_utf8(v[i..i + n].iter().map(|x| *x as u8).collect()).unwrap(); i += n;
        out.write_all(&(keep_double(&s) as i32 as f64).to_ne_bytes()).unwrap();
    }
    for a in [P::Int(32), P::Int(64), P::Str("32"), P::Str("64"), P::Float(32.0), P::Float(64.0), P::Int(1), P::Int(1), P::Str("32 "), P::Int(16), P::Other, P::Other, P::Int(32), P::Float(64.0)] {
        out.write_all(&(resolve_output_precision(a).unwrap_or(0) as f64).to_ne_bytes()).unwrap();
    }
}
"""

if __name__ == "__main__":
    main()
