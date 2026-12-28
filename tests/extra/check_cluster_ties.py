"""cluster_emission_lines (dap_tools.py:9526) with repeated wavelengths: closes D4 using the replicated NumPy 2.3.5
AVX2 argsort tie order (D8). Catalogues are the shipped long and strong LVM lists read by the pinned read_tab_EL
(float32 wl), plus random subsets in shuffled order with duplicated lines (distinct ids) and float32-equal
wavelengths. Cluster membership/order (ids and float32 wl) and the restored cluster ids must be identical."""
import sys
from pathlib import Path
import numpy as np
from astropy.table import Table
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text


def main():
    ref = sys.argv[1]
    import types
    from check_wls import native_driver, reference
    import re
    g = {"np": np, "Table": Table, "re": re}
    reference(ref, "lvmdap/dap_tools.py", {"read_tab_EL", "cluster_emission_lines"}, g)
    dt = types.SimpleNamespace(**g)
    rng = np.random.default_rng(9526)
    base = []
    for f in ("emission_lines_long_list.LVM", "emission_lines_strong.LVM"):
        t = dt.read_tab_EL(str(Path(ref) / "_legacy" / f))
        base.append((list(t["id"]), np.asarray(t["wl"], np.float32)))
    stream, want, n, nt = [], [], 0, 0
    for ids0, wl0 in base:
        for it in range(150):
            k = int(rng.integers(1, len(ids0) + 1))
            sel = rng.permutation(len(ids0))[:k]
            ids = [ids0[j] for j in sel]; wl = wl0[sel].copy()
            if it % 3:
                d = rng.integers(0, k, int(rng.integers(1, k + 1)))
                ids = ids + [ids[j] + f"_d{m}" for m, j in enumerate(d)]
                extra = wl[d].copy()
                if it % 5 == 0:  # different float64 text, same float32
                    extra = (extra.astype(np.float64) + 1e-5).astype(np.float32)
                wl = np.r_[wl, extra].astype(np.float32)
                p = rng.permutation(len(ids)); ids = [ids[j] for j in p]; wl = wl[p]
            nt += len(np.unique(wl)) != wl.size
            span, gap = float(rng.choice([20.0, 50.0, 100.0, 200.0])), float(rng.choice([5.0, 15.0, 30.0]))
            tab = Table({"id": np.array(ids, dtype="U64"), "wl": wl})
            cl, cid = dt.cluster_emission_lines(tab, span, gap)
            want += [len(cl)]
            for c in cl:
                want += [len(c)] + [float(x) for x in np.asarray(c["wl"], np.float32)]
                for s in c["id"]:
                    want += text(str(s))
            want += [len(cid)] + [float(x) for x in cid]
            stream += [len(ids), span, gap] + [float(x) for x in wl]
            for s in ids:
                stream += text(s)
            n += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    if got.size != want.size or np.any(got != want):
        print("mismatch", got.size, want.size); sys.exit(1)
    print(f"cluster_emission_lines: {n} calls on the shipped long/strong catalogues ({nt} with repeated float32 wavelengths) identical ({want.size} values)")


DRIVER = r"""
use lvmdap_rs::lines::{cluster_emission_lines, ElRow};
use std::io::{Read, Write};
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    let txt = |o: &mut Vec<f64>, s: &str| { o.push(s.len() as f64); o.extend(s.bytes().map(|x| x as f64)); };
    while i < v.len() {
        let n = v[i] as usize; let (span, gap) = (v[i + 1], v[i + 2]); i += 3;
        let wl: Vec<f32> = v[i..i + n].iter().map(|&x| x as f32).collect(); i += n;
        let mut rows = Vec::new();
        for k in 0..n {
            let l = v[i] as usize; let s: String = v[i + 1..i + 1 + l].iter().map(|&c| c as u8 as char).collect(); i += 1 + l;
            rows.push(ElRow { id: s, wl: wl[k], blended: 0, lsf: 0.0 });
        }
        let (cl, cid) = cluster_emission_lines(&rows, span, gap).unwrap();
        o.push(cl.len() as f64);
        for c in &cl {
            o.push(c.len() as f64); o.extend(c.iter().map(|r| r.wl as f64));
            for r in c { txt(&mut o, &r.id); }
        }
        o.push(cid.len() as f64); o.extend(cid.iter().map(|&x| x as f64));
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
