"""dap_tools.interp2d_scattered_linear / interp2d_scattered_array (LVM-DAP 2.1.6, "not called within lvmdap") vs
src/stellar_field.rs, on the real fibre positions (PT ra/dec) and Halpha NP fits of DAP products of binned frames.

Cases per product: anchors every 2nd/3rd fibre, targets all fibres plus points outside the hull and a NaN target;
methods 'linear', 'nearest' and an invalid one; NaN values; for the array variant two- and three-column values
(flux, velocity, dispersion) and a 1-D val; three collinear anchors (Qhull error); shape errors. Results are compared
bit for bit, errors by class and message (QhullError options block
as a token set: SciPy's option order follows the Python hash seed).

Usage: check_interp2d_variants.py REF DAP [DAP ...]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from check_wls import native_driver  # noqa: E402
import mpl_stub  # noqa: E402
import rs_wire as W  # noqa: E402

REF = sys.argv[1]
sys.path.insert(0, REF)
mpl_stub.install()
from astropy.table import Table  # noqa: E402
from lvmdap.dap_tools import interp2d_scattered_linear, interp2d_scattered_array  # noqa: E402

DRIVER = W.RUST + r"""
use std::io::{Read, Write};
use wire::*;
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let mut w = W::new(&b);
    let kind = w.s(); let x = w.farr(); let y = w.farr(); let v = w.farr(); let m = w.farr()[0] as usize;
    let xn = w.farr(); let yn = w.farr(); let method = w.s();
    let r = if kind == "linear" { lvmdap_rs::stellar_field::interp2d_scattered_linear(&x, &y, &v, &xn, &yn, &method) }
            else { lvmdap_rs::stellar_field::interp2d_scattered_array(&x, &y, &v, m, &xn, &yn, &method) };
    let o = match r { Ok(r) => format!("R {}\n", hxs(&r)), Err(e) => format!("ERR {e}\n") };
    std::io::stdout().write_all(o.as_bytes()).unwrap();
}
"""


def canon(msg):
    """QhullError texts: SciPy joins the Qhull options from a Python set, so their order (the `While executing`
    line and the `Options selected` block) follows the per-process string hash seed; compare that part as a token
    multiset and the rest exactly (port/discrepancies.md, Qhull section)."""
    if not msg.startswith("ERR QhullError") or "While executing:" not in msg:
        return msg
    head, tail = msg.split("While executing:", 1)
    return head, sorted(tail.split())


def hx(v):
    return ",".join(f"{np.float64(x).view(np.uint64):016x}" for x in np.ravel(v))


def main():
    n = ok = 0
    L = "Halpha_6562.85"
    with native_driver(None, DRIVER, features="openblas64 qhull") as run:
        for path in sys.argv[2:]:
            name = Path(path).name.split(".")[0]
            pt = Table.read(path, hdu="PT")
            np_t = Table.read(path, hdu="NP_ELINES_R_1_C01")
            ra = np.asarray(pt["ra"], float)
            dec = np.asarray(pt["dec"], float)
            q = {k: np.asarray(np_t[f"{k}_{L}_C01"], float) for k in ("flux", "vel", "disp")}
            out_x = np.r_[ra, ra.min() - 0.05, ra.max() + 0.05, np.nan, ra.mean()]
            out_y = np.r_[dec, dec.mean(), dec.min() - 0.05, dec.mean(), np.nan]
            cases = []
            for step in (2, 3):
                s = slice(0, None, step)
                for qk in ("flux", "vel"):
                    for method in ("linear", "nearest", "cubic"):
                        cases.append((f"lin:{qk}:{step}:{method}", "linear", ra[s], dec[s], q[qk][s], 1, out_x, out_y, method))
                        cases.append((f"arr1:{qk}:{step}:{method}", "array", ra[s], dec[s], q[qk][s], 1, out_x, out_y, method))
                for method in ("linear", "nearest"):
                    v2 = np.column_stack((q["flux"][s], q["vel"][s]))
                    v3 = np.column_stack((q["flux"][s], q["vel"][s], q["disp"][s]))
                    cases.append((f"arr2:{step}:{method}", "array", ra[s], dec[s], v2, 2, out_x, out_y, method))
                    cases.append((f"arr3:{step}:{method}", "array", ra[s], dec[s], v3, 3, out_x, out_y, method))
            # NaN values and coordinates among the anchors
            rnan = ra.copy(); rnan[::7] = np.nan
            vnan = q["vel"].copy(); vnan[::5] = np.nan
            for method in ("linear", "nearest"):
                cases.append((f"lin:nan:{method}", "linear", rnan, dec, vnan, 1, out_x, out_y, method))
                cases.append((f"arr:nan:{method}", "array", rnan, dec, np.column_stack((vnan, q["flux"])), 2, out_x, out_y, method))
            # three collinear anchors
            cx = ra[0] + np.array([0.0, 0.01, 0.02]); cy = dec[0] + np.array([0.0, 0.005, 0.01])
            for kind in ("linear", "array"):
                cases.append((f"{kind}:collinear", kind, cx, cy, q["vel"][:3], 1, out_x[:20], out_y[:20], "linear"))
                cases.append((f"{kind}:collinear_nearest", kind, cx, cy, q["vel"][:3], 1, out_x[:20], out_y[:20], "nearest"))
                cases.append((f"{kind}:shape", kind, ra, dec[:-1], q["vel"], 1, out_x, out_y, "linear"))
                cases.append((f"{kind}:shape_new", kind, ra, dec, q["vel"], 1, out_x, out_y[:-1], "linear"))
            cases.append(("array:val_rows", "array", ra, dec, q["vel"][:-1], 1, out_x, out_y, "linear"))
            for label, kind, x, y, v, m, xn, yn, method in cases:
                try:
                    if kind == "linear":
                        r = interp2d_scattered_linear(x, y, v, xn, yn, method=method)
                    else:
                        r = interp2d_scattered_array(x, y, v, xn, yn, method=method)
                    want = f"R {hx(np.asarray(r, float))}\n"
                except Exception as e:  # noqa: BLE001
                    want = f"ERR {type(e).__name__}: {e}\n"
                got = run(W.pyval(kind) + W.farr(x) + W.farr(y) + W.farr(np.ravel(v)) + W.farr(np.array([float(m)]))
                          + W.farr(xn) + W.farr(yn) + W.pyval(method)).decode()
                n += 1
                if canon(got) == canon(want):
                    ok += 1
                else:
                    print(f"{name}:{label}: MISMATCH {want[:3000]!r} | {got[:3000]!r}")
            print(f"{name}: {ok}/{n}")
    print(f"interp2d_scattered_linear / interp2d_scattered_array: {ok}/{n} cases identical on real fibre positions")
    sys.exit(0 if ok == n else 1)


main()
