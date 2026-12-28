"""Replay of Claude's ports of production_products.compact_average_rows and resolve_output_profile.

compact_average_rows: source/parameter string arrays as the averaged-parameter tables hold them (NP/PM/PEK/BEST
sources, X_sq/RMS/_seq parameters built from the pinned line catalogue), padded with spaces, tabs, U+00A0, U+001F
and similar, as fixed-width unicode arrays. resolve_output_profile: None/full/compact/other strings/non-str values
with debug on and off, including the ValueError."""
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
    pp = importlib.util.module_from_spec(spec); spec.loader.exec_module(pp)
    srcs = ["NP", "PM", "PEK", "BEST", " PM", "PM\t", "\xa0PM\x1f", "pm", "P M", ""]
    pars = ["flux_Halpha_6562.85", "X_sq_NP", "RMS_PM", "vel_Halpha_seq", " X_sq_PEK ", "x_sq", "RMSx", "disp_[NII]_6583.45_seq ", "\u3000RMS", "_seq", ""]
    S, P = zip(*itertools.product(srcs, pars))
    S, P = np.array(S), np.array(P)
    want = list(pp.compact_average_rows(S, P).astype(float))
    stream = []
    for a, b in zip(S, P):
        for s in (a, b):
            e = str(s).encode(); stream += [len(e), *e]
    prof = []
    for v, d in itertools.product([None, "full", "compact", "Full", "compact ", "", 1, True], [False, True]):
        try:
            r = pp.resolve_output_profile(v, d); prof.append(r)
        except ValueError as ex:
            prof.append("ERR:" + str(ex))
    with native_driver(None, DRIVER) as run:
        raw = run(np.array(stream, float).tobytes())
    got = np.frombuffer(raw[:8 * len(want)], dtype=float)
    got_prof = raw[8 * len(want):].decode().split("\x00")[:-1]
    if (got != np.array(want)).any() or got_prof != prof:
        print("mismatch", np.flatnonzero(got != np.array(want))[:5], got_prof, prof); sys.exit(1)
    print(f"compact_average_rows ({len(want)} rows) and resolve_output_profile ({len(prof)} cases) matched exactly")


DRIVER = r"""
use lvmdap_rs::recipe_ports::{compact_average_rows, resolve_output_profile, ProfileArg}; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let (mut i, mut s, mut p) = (0usize, vec![], vec![]);
    while i < v.len() {
        for k in 0..2 { let n = v[i] as usize; i += 1; let t = String::from_utf8(v[i..i + n].iter().map(|x| *x as u8).collect()).unwrap(); i += n; if k == 0 { s.push(t) } else { p.push(t) } }
    }
    let mut out = std::io::stdout().lock();
    for x in compact_average_rows(&s, &p) { out.write_all(&(x as i32 as f64).to_ne_bytes()).unwrap(); }
    let vals: Vec<ProfileArg> = vec![ProfileArg::None, ProfileArg::Str("full"), ProfileArg::Str("compact"), ProfileArg::Str("Full"), ProfileArg::Str("compact "), ProfileArg::Str(""), ProfileArg::Other, ProfileArg::Other];
    for val in vals {
        for d in [false, true] {
            let a = match &val { ProfileArg::None => ProfileArg::None, ProfileArg::Str(x) => ProfileArg::Str(x), ProfileArg::Other => ProfileArg::Other };
            let r = match resolve_output_profile(a, d) { Ok(x) => x, Err(e) => format!("ERR:{}", e.trim_start_matches("ValueError: ")) };
            out.write_all(r.as_bytes()).unwrap(); out.write_all(b"\0").unwrap();
        }
    }
}
"""

if __name__ == "__main__":
    main()
