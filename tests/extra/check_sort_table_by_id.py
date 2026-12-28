"""Replay of Claude's port of dap_tools.sort_table_by_id.

Tables: SLITMAP rows of the real LVM SFrames keyed by fiberid (integers) and by ifulabel/orig_ifulabel text, with
reference tables that are shuffled subsets plus ids absent from the table (and repeated reference ids: the last
position wins); real emission-line catalogues read with read_tab_EL sorted by each other. Python's resulting row
order is compared exactly; inputs whose kept order values tie (NumPy's unstable argsort) must be refused by Rust."""
import re, sys
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ref, root = sys.argv[1], sys.argv[2]
    from check_wls import native_driver, reference
    from check_batch8_audit import frames
    from check_pek_helpers import text
    g = {"np": np, "re": re, "Table": Table}
    reference(ref, "lvmdap/dap_tools.py", {"sort_table_by_id", "read_tab_EL"}, g)
    st = g["sort_table_by_id"]
    gen = np.random.default_rng(2312)
    pairs = []
    for f in map(str, frames(root)):
        sm = Table(fits.getdata(f, "SLITMAP"))
        for col in ("fiberid", "orig_ifulabel", "ifulabel"):
            if col not in sm.colnames: continue
            ids = np.asarray(sm[col]); ids = ids.astype(str) if ids.dtype.kind in "SU" else ids.astype(np.int64)
            for trial in range(4):
                refids = list(gen.permutation(ids)[: gen.integers(1, len(ids) + 1)])
                if trial >= 2: refids += list(gen.choice(refids, 3))
                if trial == 3: refids += ["absent"] if ids.dtype.kind == "U" else [10 ** 6]
                pairs.append((ids, np.asarray(refids)))
    cats = [g["read_tab_EL"](str(Path(ref) / "_legacy" / n)) for n in ("emission_lines_long_list.LVM", "emission_lines_strong.LVM")]
    pairs += [(np.asarray(cats[0]["id"]), np.asarray(cats[1]["id"])), (np.asarray(cats[1]["id"]), np.asarray(cats[0]["id"]))]
    stream, want, refused = [], [], 0
    for ids, refids in pairs:
        t = Table({"id": ids, "__row__": np.arange(len(ids))}); r = Table({"id": refids})
        order = {v: i for i, v in enumerate(r["id"])}
        kept = [order[v] for v in t["id"] if v in order]
        tie = len(set(kept)) != len(kept)
        out = st(t, r)
        txt = ids.dtype.kind == "U"
        stream += [float(txt), len(ids)] + (sum((text(str(v)) for v in ids), []) if txt else [float(v) for v in ids])
        stream += [len(refids)] + (sum((text(str(v)) for v in refids), []) if txt else [float(v) for v in refids])
        if tie: want += [1.0]; refused += 1
        else: want += [0.0, len(out), *np.asarray(out["__row__"], float)]
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    if got.size != want.size or (got != want).any():
        print("mismatch", got.size, want.size); sys.exit(1)
    print(f"dap_tools: sort_table_by_id {len(pairs)} real table pairs ({refused} tied inputs refused as documented): {want.size} values exact")


DRIVER = r"""
use lvmdap_rs::dap_tools::sort_table_by_id; use std::io::{Read, Write};
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    let s = |v: &[f64], i: &mut usize| -> String { let n = v[*i] as usize; *i += 1; let r = String::from_utf8(v[*i..*i + n].iter().map(|&x| x as u8).collect()).unwrap(); *i += n; r };
    while i < v.len() {
        let txt = v[i] != 0.0; i += 1;
        let res = if txt {
            let n = v[i] as usize; i += 1; let a: Vec<String> = (0..n).map(|_| s(&v, &mut i)).collect();
            let m = v[i] as usize; i += 1; let r: Vec<String> = (0..m).map(|_| s(&v, &mut i)).collect();
            sort_table_by_id(&a, &r)
        } else {
            let n = v[i] as usize; i += 1; let a: Vec<i64> = v[i..i + n].iter().map(|&x| x as i64).collect(); i += n;
            let m = v[i] as usize; i += 1; let r: Vec<i64> = v[i..i + m].iter().map(|&x| x as i64).collect(); i += m;
            sort_table_by_id(&a, &r)
        };
        match res { Ok(p) => { o.extend([0.0, p.len() as f64]); o.extend(p.iter().map(|&x| x as f64)); } Err(_) => o.push(1.0) }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
