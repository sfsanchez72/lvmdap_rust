"""`dap_clean_st_mw.measure_mw_foreground` (pinned) vs `mw_foreground::measure_mw_foreground` (src/mw_foreground.rs).

The pinned `dap_clean_st_mw.main` runs on a real first-pass DAP product (binned SFrame) up to the remeasurement:
`measure_mw_foreground` is wrapped to save its exact inputs (arrays in their NumPy dtypes, the PT id/ra/dec and the
info dict) and its returned NP/PM/PEK/BEST tables; the run stops there (no refit). A Rust driver reads the same
inputs and writes its tables in the same dump format. Compared, per table: column names and order, dtypes, masks
and every value (float bits; NaN equal to NaN).

usage: check_mw_foreground.py REF DAP_FILE CONFIG_YAML CATALOG_CACHE WORKDIR [--rust-only]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver  # noqa: E402

REF, DAP, CONFIG, CACHE, WORK = sys.argv[1:6]
RUST_ONLY = "--rust-only" in sys.argv
WORK = Path(WORK)
IN = WORK / "in"


INT8_FLAGS = []


class Stop(Exception):
    pass


def dump_tables(tables, path):
    with open(path, "w") as fh:
        for name, t in tables.items():
            fh.write(f"TABLE\t{name}\t{len(t)}\n")
            for c in t.colnames:
                col = t[c]
                data = np.asarray(col)
                mask = np.asarray(getattr(col, "mask", np.zeros(len(t), bool)), bool)
                if mask.shape != data.shape[:1]:
                    mask = np.zeros(len(t), bool)
                k = data.dtype.kind
                if k == "f":
                    vals = [format(int(v), f"0{2 * data.dtype.itemsize}x")
                            for v in data.view(f"u{data.dtype.itemsize}")]
                    dt = f"f{data.dtype.itemsize}"
                elif k in "iu":
                    vals, dt = [str(int(v)) for v in data], f"{k}{data.dtype.itemsize}"
                elif k == "b":
                    vals, dt = [str(int(v)) for v in data], "b1"
                elif k in "US":
                    vals, dt = [str(v if k == "U" else v.decode()).replace("\t", " ") for v in data], "U"
                else:
                    vals, dt = [repr(v) for v in data], "O"
                fh.write(f"COL\t{c}\t{dt}\t{''.join('1' if m else '0' for m in mask)}\n")
                fh.write("\t".join(vals) + "\n")


def python_side():
    import yaml
    sys.path.insert(0, REF)
    sys.path.append(str(Path(__file__).resolve().parents[2] / "runs" / "py_overlay"))  # astroquery, as the run wrappers
    # the reference imports matplotlib at module level: the same stub as the run wrappers (runs/pyrun_bin_d8)
    import mpl_stub
    mpl_stub.install()
    from lvmdap._cmdline import dap_clean_st_mw as m
    mpl_stub.arm()
    original = m.measure_mw_foreground

    def wrapped(wave, model, variance, bad, lsf, stellar, pt, info):
        IN.mkdir(parents=True, exist_ok=True)
        manifest = {}
        for name, arr in (("wave", wave), ("model", model), ("variance", variance), ("bad", bad), ("lsf", lsf),
                          ("stellar", stellar), ("pt_ra", np.asarray(pt["ra"], float)),
                          ("pt_dec", np.asarray(pt["dec"], float))):
            a = np.ascontiguousarray(np.asarray(arr))
            if a.dtype == bool:
                a = a.astype(np.uint8)
            a.astype(a.dtype.newbyteorder("<")).tofile(IN / f"{name}.bin")
            manifest[name] = [a.dtype.str.lstrip("<>|="), list(a.shape)]
        ids = np.asarray(pt["id"])
        manifest["pt_id"] = ["int" if ids.dtype.kind in "iu" else "str",
                             [int(v) if ids.dtype.kind in "iu" else str(v) for v in ids]]
        (IN / "manifest.json").write_text(json.dumps(manifest))
        (IN / "info.yaml").write_text(yaml.safe_dump(dict(info), sort_keys=False))
        tables = original(wave, model, variance, bad, lsf, stellar, pt, info)
        dump_tables(tables, WORK / "py_tables.tsv")
        raise Stop()

    m.measure_mw_foreground = wrapped
    try:
        m.main([DAP, CONFIG, str(WORK / "refit"), "--catalog-cache", CACHE])
    except Stop:
        return
    raise SystemExit("measure_mw_foreground was not reached")


DRIVER = r"""
use std::io::Read;
use lvmdap_rs::mw_foreground::*;
use lvmdap_rs::strong_priority::MData;
fn rd(dir: &str, name: &str) -> Vec<u8> { std::fs::read(format!("{dir}/{name}.bin")).unwrap() }
fn f64s(b: &[u8]) -> Vec<f64> { b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect() }
fn f32s(b: &[u8]) -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() }
fn rows<T: Clone>(v: Vec<T>, nw: usize) -> Vec<Vec<T>> { v.chunks(nw).map(|c| c.to_vec()).collect() }
fn main() {
    let mut s = String::new();
    std::io::stdin().read_to_string(&mut s).unwrap();
    let mut it = s.lines();
    let dir = it.next().unwrap().to_string();
    let out = it.next().unwrap().to_string();
    let man = std::fs::read_to_string(format!("{dir}/manifest.json")).unwrap();
    let man = lvmdap_rs::pyyaml_load::safe_load_str(&man).unwrap();
    let lvmdap_rs::pyyaml_dump::PyVal::Dict(man) = man else { panic!("manifest") };
    let entry = |k: &str| -> (String, Vec<lvmdap_rs::pyyaml_dump::PyVal>) {
        let v = man.iter().find(|(a, _)| matches!(a, lvmdap_rs::pyyaml_dump::PyVal::Str(x) if x == k)).unwrap().1.clone();
        let lvmdap_rs::pyyaml_dump::PyVal::List(l) = v else { panic!() };
        let lvmdap_rs::pyyaml_dump::PyVal::Str(dt) = &l[0] else { panic!() };
        let lvmdap_rs::pyyaml_dump::PyVal::List(sh) = &l[1] else { panic!() };
        (dt.clone(), sh.clone())
    };
    let as_f64 = |k: &str| -> Vec<f64> {
        let (dt, _) = entry(k);
        let b = rd(&dir, k);
        match dt.as_str() { "f8" => f64s(&b), "f4" => f32s(&b).iter().map(|&x| x as f64).collect(), o => panic!("dtype {o} for {k}") }
    };
    let wave = as_f64("wave");
    let nw = wave.len();
    let model = rows(as_f64("model"), nw);
    let variance = rows(as_f64("variance"), nw);
    let stellar = rows(as_f64("stellar"), nw);
    let bad: Vec<Vec<bool>> = rows(rd(&dir, "bad").iter().map(|&x| x != 0).collect(), nw);
    let lsf = match entry("lsf").0.as_str() { "f4" => Lsf::F32(rows(f32s(&rd(&dir, "lsf")), nw)), _ => Lsf::F64(rows(f64s(&rd(&dir, "lsf")), nw)) };
    let ra = as_f64("pt_ra");
    let dec = as_f64("pt_dec");
    let (kind, ids) = entry("pt_id");
    let pt_id = if kind == "int" {
        PtIds::Int(ids.iter().map(|v| match v { lvmdap_rs::pyyaml_dump::PyVal::Int(i) => *i, _ => panic!() }).collect())
    } else {
        PtIds::Str(ids.iter().map(|v| match v { lvmdap_rs::pyyaml_dump::PyVal::Str(t) => t.clone(), _ => panic!() }).collect())
    };
    let info = lvmdap_rs::pyyaml_load::safe_load_file(&format!("{dir}/info.yaml")).unwrap();
    let lvmdap_rs::pyyaml_dump::PyVal::Dict(d) = info else { panic!("info") };
    let ns = lvmdap_rs::py_ns::Ns(d.into_iter().map(|(k, v)| (match k { lvmdap_rs::pyyaml_dump::PyVal::Str(s) => s, _ => panic!() }, v)).collect());
    let x = MwInputs { wave: &wave, model: &model, variance: &variance, bad: &bad, lsf: &lsf, stellar: &stellar, pt_id: &pt_id,
                       pt_ra: &ra, pt_dec: &dec, info: &ns };
    let t = match measure_mw_foreground(&x) { Ok(t) => t, Err(e) => { std::fs::write(&out, format!("ERROR\t{e}\n")).unwrap(); return; } };
    let mut o = String::new();
    for (name, tab) in [("NP", &t.np), ("PM", &t.pm), ("PEK", &t.pek), ("BEST", &t.best)] {
        o += &format!("TABLE\t{name}\t{}\n", tab.len);
        for c in &tab.cols {
            let mask: String = match &c.mask { Some(m) => m.iter().map(|&b| if b { '1' } else { '0' }).collect(), None => "0".repeat(tab.len) };
            let (dt, vals): (&str, Vec<String>) = match &c.data {
                MData::F64(v) => ("f8", v.iter().map(|x| format!("{:016x}", x.to_bits())).collect()),
                MData::F32(v) => ("f4", v.iter().map(|x| format!("{:08x}", x.to_bits())).collect()),
                MData::I64(v) => ("i8", v.iter().map(|x| x.to_string()).collect()),
                MData::Bool(v) => ("b1", v.iter().map(|&x| (x as i64).to_string()).collect()),
                MData::Str(v) => ("U", v.iter().map(|x| x.replace('\t', " ")).collect()),
            };
            o += &format!("COL\t{}\t{dt}\t{mask}\n{}\n", c.name, vals.join("\t"));
        }
    }
    std::fs::write(&out, o).unwrap();
}
"""


def parse(path):
    lines = Path(path).read_text().split("\n")
    if lines[0].startswith("ERROR"):
        return lines[0]
    out, cur, i = {}, None, 0
    while i < len(lines):
        f = lines[i].split("\t")
        if f[0] == "TABLE":
            cur = out[f[1]] = {"n": int(f[2]), "cols": []}
            i += 1
        elif f[0] == "COL":
            cur["cols"].append((f[1], f[2], f[3], lines[i + 1].split("\t")))
            i += 2
        else:
            i += 1
    return out


def same_float(a, b, width):
    if a == b:
        return True
    x, y = (np.array([int(a, 16), int(b, 16)], dtype=f"u{width}").view(f"f{width}"))
    return bool(np.isnan(x) and np.isnan(y))


def compare(py, rs):
    if isinstance(rs, str):
        return [f"Rust error: {rs}"]
    problems = []
    for name, tp in py.items():
        tr = rs.get(name)
        if tr is None:
            problems.append(f"{name}: missing in Rust")
            continue
        if tp["n"] != tr["n"]:
            problems.append(f"{name}: rows {tp['n']} vs {tr['n']}")
        np_names, nr_names = [c[0] for c in tp["cols"]], [c[0] for c in tr["cols"]]
        if np_names != nr_names:
            only_p = [c for c in np_names if c not in nr_names]
            only_r = [c for c in nr_names if c not in np_names]
            problems.append(f"{name}: column order/names differ; only Python {only_p[:8]} ({len(only_p)}), "
                            f"only Rust {only_r[:8]} ({len(only_r)})")
        rcols = {c[0]: c for c in tr["cols"]}
        ndiff = 0
        for cname, dt, mask, vals in tp["cols"]:
            if cname not in rcols:
                continue
            _, dt2, mask2, vals2 = rcols[cname]
            if dt == "i1" and dt2 == "i8" and cname.startswith("degen_") and cname.endswith("_best"):
                # gas_width: np.int8 flags; the Rust MTable holds integers as int64 and dap_conf.out_cols writes these
                # columns as int8 (as lvm-dap-conf does), so only the in-memory dtype differs: values compared below
                INT8_FLAGS.append(f"{name}.{cname}")
            elif dt != dt2:
                problems.append(f"{name}.{cname}: dtype {dt} vs {dt2}")
            if mask != mask2:
                problems.append(f"{name}.{cname}: mask differs")
            if dt.startswith("f") and dt == dt2:
                bad = [k for k, (a, b) in enumerate(zip(vals, vals2)) if not same_float(a, b, int(dt[1]))]
            else:
                bad = [k for k, (a, b) in enumerate(zip(vals, vals2)) if a != b]
            if bad:
                ndiff += 1
                if ndiff <= 25:
                    k = bad[0]
                    problems.append(f"{name}.{cname}: {len(bad)} value(s) differ, first row {k}: {vals[k]} vs {vals2[k]}")
        if ndiff > 25:
            problems.append(f"{name}: {ndiff} columns with differences in total")
    return problems


def main():
    if not RUST_ONLY:
        python_side()
    with native_driver(None, DRIVER, features="openblas64 qhull tap wcs") as drv:
        drv(f"{IN}\n{WORK / 'rs_tables.tsv'}\n".encode())
    py, rs = parse(WORK / "py_tables.tsv"), parse(WORK / "rs_tables.tsv")
    problems = compare(py, rs)
    ncols = sum(len(t["cols"]) for t in py.values())
    print(f"tables {list(py)}; rows {[t['n'] for t in py.values()]}; {ncols} columns")
    for p in problems:
        print("  " + p)
    print(f"int8 degen_*_best flags held as int64 in memory (written as int8 by out_cols): {len(INT8_FLAGS)} columns, values compared")
    print(f"RESULT: {'identical' if not problems else f'{len(problems)} problem(s)'}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
