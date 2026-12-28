"""Replay of LVMview_DAP_model.channel_group / chan_color / spectrum_style (src/view_dap_model.rs) against the pinned
Python for every channel name the model viewer knows (the CHANNELS/DERIVED/COMPACT names and colour tables of the
module itself, plus unknown names), indices -25..60 (Python modulo, i=-1 ZeroDivisionError) and both two_component
settings. Compared: the group, the colour and the ordered style dict (float bits) or the exception text."""
import ast, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text
from check_local_batch12 import consts


def main():
    ref = sys.argv[1]
    from check_wls import native_driver, reference
    g = {"np": np}
    consts(ref, "cmdline_tools/LVMview_DAP_model.py", {"CHANNEL_COLORS", "PEK_COLORS", "PRIMARY_COLOR", "SECONDARY_COLOR", "TWO_COMPONENT_COLORS", "RESIDUAL_CHANNELS"}, g)
    reference(ref, "cmdline_tools/LVMview_DAP_model.py", {"channel_group", "chan_color", "spectrum_style"}, g)
    src = (Path(ref) / "cmdline_tools/LVMview_DAP_model.py").read_text()
    names = sorted({n.value for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.isidentifier() and len(n.value) < 40})
    names += ["", "unknown channel", "PEK_model ", "Org_spec"]
    want, stream, n = [], [], 0
    for name in names:
        for tc in (False, True):
            for i in range(-25, 61):
                want += text(g["channel_group"](name)) + text(g["chan_color"](i, name, tc))
                try:
                    st = g["spectrum_style"](i, name, tc); want += [1, len(st)]
                    for k, v in st.items():
                        want += text(k) + ([0] + text(v) if isinstance(v, str) else [1, float(v)] if isinstance(v, float) else [2, float(v)])
                except ZeroDivisionError as e:
                    want += [2] + text(f"ZeroDivisionError: {e}")
                stream += text(name) + [int(tc), i]; n += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), np.uint64)
    want = np.asarray(want, float).view(np.uint64)
    if got.size != want.size or not np.array_equal(got, want):
        m = min(got.size, want.size); bad = np.flatnonzero(got[:m] != want[:m]); print("MISMATCH", got.size, want.size, bad[:5]); sys.exit(1)
    print(f"LVMview_DAP_model style helpers: {n} calls ({len(names)} names x 2 x 86 indices) identical ({want.size} values)")


DRIVER = r"""
use std::io::{Read, Write};
use lvmdap_rs::view_dap_model::{channel_group, chan_color, spectrum_style, StyleVal};
fn txt(o: &mut Vec<f64>, s: &str) { o.push(s.len() as f64); o.extend(s.bytes().map(|c| c as f64)); }
fn rd(v: &[f64], i: &mut usize) -> String { let n = v[*i] as usize; let s = String::from_utf8(v[*i + 1..*i + 1 + n].iter().map(|&c| c as u8).collect()).unwrap(); *i += 1 + n; s }
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    while i < v.len() {
        let name = rd(&v, &mut i); let tc = v[i] != 0.0; let k = v[i + 1] as i64; i += 2;
        txt(&mut o, channel_group(&name)); txt(&mut o, chan_color(k, &name, tc));
        match spectrum_style(k, &name, tc) {
            Ok(st) => { o.extend([1.0, st.len() as f64]); for (key, val) in st { txt(&mut o, key); match val { StyleVal::Str(s) => { o.push(0.0); txt(&mut o, s) } StyleVal::Float(f) => o.extend([1.0, f]), StyleVal::Int(n) => o.extend([2.0, n as f64]) } } }
            Err(e) => { o.push(2.0); txt(&mut o, &e) }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
