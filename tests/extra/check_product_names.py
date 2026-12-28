"""Replay of Claude's ports of production_products.compact_measurement, component_column,
legacy_component_column, compact_extension_name and component_extension (with EMISSION_EXTENSION.fullmatch).

Column names come from the pinned LVM emission-line catalogue (_legacy/emission_lines_long_list_LVM.txt) combined
with every DAP measurement prefix and suffix (flux/e_flux/vel/disp/EW/sigma_kms/best_method/valid/blend/fbound/
rbound/X_sq/RMS, _sec/_seq/_raw/_c01/_c02, vel_w_), the identifiers, mixed case, and the Unicode case folds that
Python's re applies under IGNORECASE (U+017F, U+212A, U+0130, U+0131). Extension names cover NP/PM/PEK/BEST x B/R/I
x _SEC x chunk digits, plus near misses."""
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
    spec = importlib.util.spec_from_file_location("pp", Path(ref) / "lvmdap/production_products.py")
    pp = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(pp)
    except ModuleNotFoundError as e:
        print("import failed", e); sys.exit(1)
    lines = []
    for row in (Path(ref) / "_legacy/emission_lines_long_list_LVM.txt").read_text().splitlines():
        p = row.split()
        if len(p) >= 2 and not row.startswith("#"):
            try:
                lines.append(f"{p[1]}_{float(p[0]):.2f}")
            except ValueError:
                pass
    lines = lines[:40]
    prefixes = ["flux_", "e_flux_", "vel_", "e_vel_", "disp_", "e_disp_", "EW_", "e_EW_", "sigma_kms_", "best_method_", "valid_", "blend_",
                "fbound_", "rbound_", "X_sq_", "RMS_", "vel_w_", "e_vel_w_", "FLUX_", "Vel_", "e_", "ew", "foo_"]
    suffixes = ["", "_sec", "_seq", "_raw", "_c01", "_c02", "_seq_sec", "_raw_sec"]
    names = [p + l + s for p, l, s in itertools.product(prefixes, lines[:6], suffixes)]
    names += [p + l for p in prefixes for l in lines]
    names += ["id", "id_fib", "fiberid", "ID", "Id", "id_sec", "X_sq_NP", "x_sq_np", "RMS_PEK_sec", "X_sq_PM_sec", "RMS_NPX", "X_sq_NP_raw",
              "ſigma_kms_x", "sigma_\u212ams_x", "valId_x", "val\u0130d_x", "val\u0131d_x", "\u0130", "flux", "flux_", "e_e_flux_x", "X_ſq_NP", "Xs_q_", ""]
    exts = ["".join(t) for t in itertools.product(["NP", "PM", "PEK", "BEST"], ["_ELINES_"], ["B", "R", "I"], ["", "_SEC"], ["", "0", "1", "7", "12", "007"])]
    exts += ["NP_ELINES_X", "np_ELINES_B", "NP_ELINES_B_sec", "NP_ELINES_B1a", "NPX_ELINES_B", "NP_ELINES_", "PEK_ELINES_I_SEC_SEC", "BEST_ELINES_R_SEC99"]
    want, stream = [], []
    def enc(s):
        b = s.encode(); return [len(b), *b]
    texts = []
    for nm in names:
        stream += [1, *enc(nm)]
        want.append(float(bool(pp.compact_measurement(nm))))
        texts += [pp.component_column(nm, 1), pp.component_column(nm, 2), pp.component_column(nm, 13), pp.legacy_component_column(nm)]
    for e in exts:
        stream += [2, *enc(e)]
        m = pp.EMISSION_EXTENSION.fullmatch(e)
        if m:
            nm, comp = pp.component_extension(e, m); want += [1.0, float(comp)]; texts.append(nm)
        else:
            want.append(0.0)
    with native_driver(None, DRIVER) as run:
        raw = run(np.array(stream, float).tobytes())
    nt = int.from_bytes(raw[:8], "little")
    got_t = raw[8:8 + nt].decode().split("\x00")[:-1]
    got = np.frombuffer(raw[8 + nt:], dtype=float)
    if got_t != texts or got.size != len(want) or (got != np.array(want)).any():
        print("mismatch", len(got_t), len(texts), [(a, b) for a, b in zip(got_t, texts) if a != b][:3], got.size, len(want),
              [(names[i] if i < len(names) else i) for i in np.flatnonzero(got[:len(names)] != np.array(want)[:len(names)])[:5]] if got.size == len(want) else None)
        sys.exit(1)
    print(f"production_products name helpers: {len(names)} column names and {len(exts)} extension names matched exactly "
          f"({len(texts)} strings, {len(want)} flags)")


DRIVER = r"""
use lvmdap_rs::recipe_ports::{compact_measurement, component_column, legacy_component_column, component_extension};
use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let (mut i, mut o, mut t) = (0usize, Vec::<f64>::new(), String::new());
    while i < v.len() {
        let kind = v[i] as i32; let n = v[i + 1] as usize; i += 2;
        let s = String::from_utf8(v[i..i + n].iter().map(|x| *x as u8).collect()).unwrap(); i += n;
        if kind == 1 {
            o.push(compact_measurement(&s) as i32 as f64);
            for x in [component_column(&s, 1), component_column(&s, 2), component_column(&s, 13), legacy_component_column(&s)] { t.push_str(&x); t.push('\0'); }
        } else {
            match component_extension(&s).unwrap() { Some((nm, c)) => { o.push(1.0); o.push(c as f64); t.push_str(&nm); t.push('\0'); } None => o.push(0.0) }
        }
    }
    let mut out = std::io::stdout().lock();
    out.write_all(&(t.len() as u64).to_le_bytes()).unwrap(); out.write_all(t.as_bytes()).unwrap();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
