"""dap_core.interpolate_rsp_coeffs / interpolate_stellar_field / propagate_stellar_field_errors and
dap_tools.interp2d_scattered (LVM-DAP 2.1.6) vs src/stellar_field.rs, on the real PT, RSP and COEFFS tables of DAP
products of binned frames (6109 pinned reference run; 3489 and 6101 production 2.1.6 products).

Source fibres ("bright" stellar fits) are subsets of the real fits: every 2nd, every 3rd, the brightest half by
med_flux, the first 12, 9 (below min_spline_points), 5, 3 and 1; targets are all fibres. Variants: NaN values, missing
and non-positive errors (propagation NaN rule and the weight cache), two sources moved onto the same position (duplicate
merging), method 'linear' (IDW only), smoothing 0.05, k 6 and power 1.5. interp2d_scattered is replayed with
'nearest', 'linear', 'spline', 'rbf' and an invalid method, with targets inside and outside the hull.
Every output table (column names, order, kinds, int values, strings and float bits) is compared exactly.

Usage: check_stellar_field.py REF DAP [DAP ...]
"""
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from check_wls import native_driver  # noqa: E402
import mpl_stub  # noqa: E402

REF = sys.argv[1]
sys.path.insert(0, REF)
mpl_stub.install()
from astropy.table import Table  # noqa: E402
from lvmdap.dap_core import interpolate_rsp_coeffs  # noqa: E402
from lvmdap.dap_tools import interp2d_scattered  # noqa: E402

DRIVER = r"""
use std::io::{Read, Write};
use lvmdap_rs::dap_models::{Tab, TabCol};
use lvmdap_rs::stellar_field::*;
fn hx(s: &str) -> f64 { f64::from_bits(u64::from_str_radix(s, 16).unwrap()) }
fn h(v: f64) -> String { format!("{:016x}", v.to_bits()) }
fn read_tab(lines: &mut std::str::Lines) -> Tab {
    let head: Vec<&str> = lines.next().unwrap().split(' ').collect();
    let (len, nc): (usize, usize) = (head[1].parse().unwrap(), head[2].parse().unwrap());
    let mut t = Tab { names: vec![], cols: vec![], len };
    for _ in 0..nc {
        let l = lines.next().unwrap();
        let (kind, rest) = l.split_at(2);
        let (name, vals) = rest.split_once('\x1e').unwrap();
        let items: Vec<&str> = if len == 0 { vec![] } else { vals.split('\x1f').collect() };
        let col = match &kind[..1] {
            "N" => TabCol::Num(items.iter().map(|s| hx(s)).collect(), None),
            "I" => TabCol::Int(items.iter().map(|s| s.parse().unwrap()).collect(), None),
            _ => TabCol::Text(items.iter().map(|s| s.to_string()).collect()),
        };
        t.names.push(name.to_string()); t.cols.push(col);
    }
    t
}
fn dump(t: &Tab, o: &mut String) {
    o.push_str(&format!("T {} {}\n", t.len, t.names.len()));
    for (n, c) in t.names.iter().zip(&t.cols) {
        let (k, v): (&str, Vec<String>) = match c {
            TabCol::Num(v, None) => ("N", v.iter().map(|&x| h(x)).collect()),
            TabCol::Int(v, None) => ("I", v.iter().map(|x| x.to_string()).collect()),
            TabCol::Text(v) => ("S", v.clone()),
            _ => ("X", vec![]),
        };
        o.push_str(&format!("{} {}\x1e{}\n", k, n, v.join("\x1f")));
    }
}
fn main() {
    let mut s = String::new(); std::io::stdin().read_to_string(&mut s).unwrap();
    let mut lines = s.lines();
    let mode = lines.next().unwrap().to_string();
    let mut o = String::new();
    if mode.starts_with("RSP") {
        let p: Vec<&str> = mode.split(' ').collect();
        let opts = RspInterpOpts { method: p[1].to_string(), smoothing: hx(p[2]), decimals: p.get(5).map_or(4, |x| x.parse().unwrap()), verbose: false,
                                   min_spline_points: p.get(6).map_or(10, |x| x.parse().unwrap()), k: p[3].parse().unwrap(), power: hx(p[4]) };
        let (a, b, c, d) = (read_tab(&mut lines), read_tab(&mut lines), read_tab(&mut lines), read_tab(&mut lines));
        match interpolate_rsp_coeffs(&a, &b, &c, &d, &opts) {
            Ok((r, co)) => { dump(&r, &mut o); dump(&co, &mut o); }
            Err(e) => o.push_str(&format!("ERR {e}\n")),
        }
    } else {
        let method = mode.split(' ').nth(1).unwrap().to_string();
        let t = read_tab(&mut lines);
        let g = |n: &str| match t.cols[t.names.iter().position(|x| x == n).unwrap()].clone() { TabCol::Num(v, _) => v, _ => unreachable!() };
        let tt = read_tab(&mut lines);
        let gt = |n: &str| match tt.cols[tt.names.iter().position(|x| x == n).unwrap()].clone() { TabCol::Num(v, _) => v, _ => unreachable!() };
        match interp2d_scattered(&g("x"), &g("y"), &g("v"), &gt("x"), &gt("y"), &method, 0.0) {
            Ok(r) => o.push_str(&format!("R {}\n", r.iter().map(|&x| h(x)).collect::<Vec<_>>().join(" "))),
            Err(e) => o.push_str(&format!("ERR {e}\n")),
        }
    }
    std::io::stdout().write_all(o.as_bytes()).unwrap();
}
"""


def hx(v):
    return f"{struct.unpack('<Q', struct.pack('<d', float(v)))[0]:016x}"


def enc(t):
    out = [f"T {len(t)} {len(t.colnames)}"]
    for c in t.colnames:
        col = t[c]
        k = col.dtype.kind
        if k == "f":
            vals = [hx(x) for x in np.ma.asarray(col, float).filled(np.nan)]
            kind = "N"
        elif k in "iub":
            vals = [str(int(x)) for x in np.asarray(col)]
            kind = "I"
        else:
            vals = [x.decode() if isinstance(x, bytes) else str(x) for x in np.asarray(col)]
            kind = "S"
        out.append(f"{kind} {c}\x1e" + "\x1f".join(vals))
    return "\n".join(out) + "\n"


def enc_out(t):
    """The Rust dump format of an output table (no masks expected)."""
    out = [f"T {len(t)} {len(t.colnames)}"]
    for c in t.colnames:
        col = t[c]
        if getattr(col, "mask", None) is not None and np.any(col.mask):
            out.append(f"X {c}\x1e")
            continue
        k = col.dtype.kind
        if k == "f":
            out.append(f"N {c}\x1e" + "\x1f".join(hx(x) for x in np.asarray(col)))
        elif k in "iu":
            out.append(f"I {c}\x1e" + "\x1f".join(str(int(x)) for x in np.asarray(col)))
        else:
            out.append(f"S {c}\x1e" + "\x1f".join(str(x) for x in np.asarray(col)))
    return "\n".join(out) + "\n"


def strs(t):
    for c in t.colnames:
        if t[c].dtype.kind == "S":
            t[c] = np.char.decode(t[c])
    return t


def main():
    n = ok = 0
    with native_driver(None, DRIVER, features="openblas64 qhull") as run:
        for path in sys.argv[2:]:
            name = Path(path).name.split(".")[0]
            if path.endswith(".pkl"):
                # an exact call captured from a reference lvm-dap-conf run (capture_entry.py)
                import pickle
                args, kw, res = pickle.load(open(path, "rb"))
                if name.startswith("interpolate_rsp_coeffs"):
                    want = enc_out(res[1][0]) + enc_out(res[1][1]) if res[0] == "ok" else f"ERR {res[1]}\n"
                    payload = (f"RSP {kw['method']} {hx(float(kw['smoothing']))} {kw['k']} {hx(float(kw['power']))} {kw['decimals']} "
                               f"{kw['min_spline_points']}\n" + enc(strs(kw['tab_PT_st'])) + enc(strs(kw['tab_rsp_st']))
                               + enc(strs(kw['tab_coeffs_st'])) + enc(strs(kw['tab_PT'])))
                else:
                    x, y, v, tx, ty = (np.asarray(c, float) for c in args)
                    want = "R " + " ".join(hx(z) for z in np.ravel(res[1])) + "\n" if res[0] == "ok" else f"ERR {res[1]}\n"
                    payload = (f"I2D {kw['method']}\n" + enc(Table({"x": x, "y": y, "v": v})) + enc(Table({"x": tx, "y": ty})))
                    if float(kw.get("smoothing", 0)) != 0:
                        raise SystemExit("captured interp2d_scattered with smoothing != 0 is not replayable here")
                got = run(payload.encode()).decode()
                n += 1
                if got == want:
                    ok += 1
                    print(f"{name}: identical (captured call)")
                else:
                    wl, gl = want.splitlines(), got.splitlines()
                    bad = next((i for i, (a_, b_) in enumerate(zip(wl, gl)) if a_ != b_), None)
                    print(f"{name}: MISMATCH line {bad}: {wl[bad][:160] if bad is not None else len(wl)} | "
                          f"{gl[bad][:160] if bad is not None else len(gl)}")
                continue
            pt = strs(Table.read(path, hdu="PT"))["id", "ra", "dec"]
            rsp = strs(Table.read(path, hdu="RSP"))
            co = strs(Table.read(path, hdu="COEFFS"))
            nf = len(pt)
            order = np.argsort(-np.nan_to_num(np.asarray(rsp["med_flux"], float), nan=-np.inf), kind="stable")
            subsets = {"every2": np.arange(0, nf, 2), "every3": np.arange(1, nf, 3), "bright_half": np.sort(order[:nf // 2]),
                       "first12": np.arange(12), "first9": np.arange(9), "first5": np.arange(5), "first3": np.arange(3),
                       "one": np.array([7])}
            for sname, sel in subsets.items():
                variants = [("plain", "spline", 0.0, 4, 2.0)]
                if sname in ("every2", "bright_half", "first12"):
                    variants += [("nan", "spline", 0.0, 4, 2.0), ("dup", "spline", 0.0, 4, 2.0), ("linear", "linear", 0.0, 4, 2.0),
                                 ("smooth", "spline", 0.05, 6, 1.5)]
                for vname, method, smoothing, k, power in variants:
                    pt_st = pt[sel].copy()
                    rsp_st = rsp[sel].copy()
                    ids = set(int(x) for x in rsp_st["id_fib"])
                    co_st = co[[int(x) in ids for x in co["id_fib"]]].copy()
                    if vname == "nan":
                        rng = np.random.default_rng(11)
                        for c in ("Teff", "Av", "e_Av", "e_Teff", "e_med_flux"):
                            r = rng.choice(len(rsp_st), max(1, len(rsp_st) // 6), replace=False)
                            rsp_st[c][r] = np.nan
                        rsp_st["e_Log_g"][0] = 0.0
                        rsp_st["e_Fe"][1] = -1.0
                        co_st["COEFF"][::7] = np.nan
                    if vname == "dup":
                        pt_st["ra"][1] = pt_st["ra"][0]
                        pt_st["dec"][1] = pt_st["dec"][0]
                    try:
                        a, b = interpolate_rsp_coeffs(pt_st, rsp_st, co_st, pt, method=method, smoothing=smoothing, k=k, power=power)
                        want = enc_out(a) + enc_out(b)
                    except Exception as e:  # noqa: BLE001
                        want = f"ERR {type(e).__name__}: {e}\n"
                    payload = f"RSP {method} {hx(smoothing)} {k} {hx(power)}\n" + enc(pt_st) + enc(rsp_st) + enc(co_st) + enc(pt)
                    got = run(payload.encode()).decode()
                    n += 1
                    if got == want:
                        ok += 1
                    else:
                        wl, gl = want.splitlines(), got.splitlines()
                        bad = next((i for i, (x, y) in enumerate(zip(wl, gl)) if x != y), None)
                        print(f"{name}:{sname}:{vname}: MISMATCH line {bad}: {wl[bad][:160] if bad is not None else len(wl)} | "
                              f"{gl[bad][:160] if bad is not None else len(gl)}")
            # interp2d_scattered directly: sources every 3rd fibre, targets all fibres plus points outside the hull
            sel = np.arange(0, nf, 3)
            src = Table({"x": np.asarray(pt["ra"], float)[sel], "y": np.asarray(pt["dec"], float)[sel],
                         "v": np.asarray(rsp["Av"], float)[sel]})
            tx = np.concatenate((np.asarray(pt["ra"], float), np.asarray(pt["ra"], float)[:5] + 0.3))
            ty = np.concatenate((np.asarray(pt["dec"], float), np.asarray(pt["dec"], float)[:5] - 0.2))
            tgt = Table({"x": tx, "y": ty})
            for method in ("nearest", "linear", "spline", "rbf", "cubic"):
                try:
                    r = interp2d_scattered(src["x"], src["y"], src["v"], tx, ty, method=method)
                    want = "R " + " ".join(hx(x) for x in np.ravel(r)) + "\n"
                except Exception as e:  # noqa: BLE001
                    want = f"ERR {type(e).__name__}: {e}\n"
                got = run((f"I2D {method}\n" + enc(src) + enc(tgt)).encode()).decode()
                n += 1
                if got == want:
                    ok += 1
                else:
                    print(f"{name}:interp2d:{method}: MISMATCH {want[:200]} | {got[:200]}")
            print(f"{name}: {ok}/{n}")
    print(f"interpolate_rsp_coeffs / interpolate_stellar_field / propagate_stellar_field_errors / interp2d_scattered: "
          f"{ok}/{n} cases identical on real DAP tables")
    sys.exit(0 if ok == n else 1)


main()
