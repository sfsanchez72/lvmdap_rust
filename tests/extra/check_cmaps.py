"""Replay of cmapCLC / cmaps_CLC colour maps (src/cmaps.rs) against matplotlib's LinearSegmentedColormap.

matplotlib is absent from the py312 environment, so the reference side (ref_cmaps.py) runs read-only
(python -I -B, PYTHONDONTWRITEBYTECODE) under an existing interpreter that has it: $MPL_PYTHON, or by default
~/miniconda3/envs/lvmdap-2.1.5/bin/python3 (matplotlib 3.11.2). Cases:
- vel_cmap, vel_map and vel_map_CLC;
- ten get_continuous_cmap cases (custom positions; empty, None and too-long float_list; repeated x; the
  x-range and order errors; short hex; a single colour).
Compared: the full LUT (N + 3 rows, float bits), and cmap(X) for 1,035 floats and 10 integers with bytes False
and True, or the exception text.

usage: python3 check_cmaps.py REF
"""
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver  # noqa: E402
from cmaps_cases import CUSTOM, FLOATS, INTS  # noqa: E402

HERE = Path(__file__).resolve().parent

DRIVER = r'''
use lvmdap_rs::cmaps::*;
fn hx(v: f64) -> String { v.to_bits().to_string() }
fn emit(label: &str, c: Result<LinearSegmentedColormap, String>, floats: &[f64], ints: &[i64]) {
    let c = match c { Ok(c) => c, Err(e) => { println!("{label}\terror\t{e}"); return; } };
    let lut = match c.lut() { Ok(l) => l, Err(e) => { println!("{label}\terror\t{e}"); return; } };
    println!("{label}\tlut\t{}", lut.iter().flat_map(|r| r.iter().map(|&v| hx(v))).collect::<Vec<_>>().join(" "));
    for b in [false, true] {
        for (kind, inp) in [("float", CmapInput::F64(floats.to_vec())), ("int", CmapInput::I64(ints.to_vec()))] {
            let s = match c.call(&inp, b).unwrap() {
                Rgba::F64(v) => v.iter().flat_map(|r| r.iter().map(|&x| hx(x))).collect::<Vec<_>>().join(" "),
                Rgba::U8(v) => v.iter().flat_map(|r| r.iter().map(|x| x.to_string())).collect::<Vec<_>>().join(" "),
            };
            println!("{label}\t{kind}{}\t{s}", b as u8);
        }
    }
}
fn main() {
    let floats: Vec<f64> = FLOATS_HERE;
    let ints: Vec<i64> = INTS_HERE;
    emit("cmapCLC.vel_cmap", vel_cmap(), &floats, &ints);
    emit("cmaps_CLC.vel_map", vel_map(), &floats, &ints);
    emit("cmaps_CLC.vel_map_CLC", vel_map_clc(), &floats, &ints);
    let custom: Vec<(Vec<&str>, Option<Vec<f64>>)> = CUSTOM_HERE;
    for (k, (h, f)) in custom.iter().enumerate() {
        for m in ["cmapCLC", "cmaps_CLC"] {
            emit(&format!("{m}.custom{k}"), get_continuous_cmap(h, f.as_deref()), &floats, &ints);
        }
    }
}
'''


def rlit(x):
    if x != x:
        return "f64::NAN"
    if x in (float("inf"), float("-inf")):
        return "f64::INFINITY" if x > 0 else "f64::NEG_INFINITY"
    return f"f64::from_bits({int.from_bytes(__import__('struct').pack('>d', x), 'big')}u64)"


def main():
    ref = sys.argv[1]
    py = os.environ.get("MPL_PYTHON", str(Path.home() / "miniconda3/envs/lvmdap-2.1.5/bin/python3"))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=str(Path(os.environ.get("TMPDIR", "/tmp")) / "mplcfg"),
               PYTHONPATH=str(HERE))
    # -I ignores PYTHONPATH; run the reference script with -B -E -s plus explicit sys.path for the cases module.
    want = subprocess.run([py, "-B", "-E", "-s", "-c",
                           f"import sys; sys.path.insert(0, {str(HERE)!r}); sys.argv=['ref_cmaps.py', {ref!r}];"
                           f"exec(compile(open({str(HERE / 'ref_cmaps.py')!r}).read(), 'ref_cmaps.py', 'exec'))"],
                          capture_output=True, text=True, env=env, check=True).stdout.splitlines()
    code = DRIVER.replace("FLOATS_HERE", "vec![" + ", ".join(rlit(x) for x in FLOATS) + "]")
    code = code.replace("INTS_HERE", "vec![" + ", ".join(f"{i}i64" for i in INTS) + "]")
    cust = []
    for h, f in CUSTOM:
        hs = "vec![" + ", ".join(f'"{x}"' for x in h) + "]"
        fs = "None" if f is None else "Some(vec![" + ", ".join(rlit(x) for x in f) + "])"
        cust.append(f"({hs}, {fs})")
    code = code.replace("CUSTOM_HERE", "vec![" + ", ".join(cust) + "]")
    with native_driver(None, code) as run:
        got = run(b"").decode().splitlines()
    bad = 0
    labels = []
    for w, g in zip(want, got):
        lab = "\t".join(w.split("\t")[:2])
        if lab not in labels:
            labels.append(lab)
        if w != g:
            bad += 1
            print(f"MISMATCH {lab}\n  py {w[:300]!r}\n  rs {g[:300]!r}")
    bad += len(want) != len(got)
    errs = [w for w in want if "\terror\t" in w]
    nval = sum(len(w.split("\t")[2].split()) for w in want if "\terror\t" not in w)
    for e in errs:
        print("error case identical:" if e in got else "error case:", e)
    print(f"cmaps: {len(want)} lines ({nval} values, {len(errs)} error cases) from matplotlib reference; {bad} mismatches")
    print("PASS" if bad == 0 else "FAIL")
    sys.exit(bad != 0)


if __name__ == "__main__":
    main()
