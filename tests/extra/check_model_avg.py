"""Replay dap_core.average_model_channels (float32 and float64 MODEL cubes built from the real fibres, with/without
include) and empirical_eline_errors (real-catalogue lines, real noise; edge values), bit for bit."""
import sys, tempfile
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_dap_stats import lit


def main():
    ref = sys.argv[1]
    g = {"np": np}
    reference(ref, "lvmdap/dap_core.py", {"average_model_channels", "empirical_eline_errors"}, g)
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    F = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    E = np.asarray(fits.getdata(data / "e_m_lvmSCFrame-00006109.fits"), float)
    rng = np.random.default_rng(7)
    tmp = Path(tempfile.mkdtemp()); want = []; rs = []; blobs = []
    nw = 3000
    for dt in (np.float32, np.float64):
        cube = np.stack([np.stack([F[f % 2, :nw] * (1 + 0.1 * p) + E[f % 2, :nw] * rng.standard_normal(nw) for f in range(5)]) for p in range(4)]).astype(dt)
        cube[1, 2, 100:400] = np.nan; cube[:, 4, 7] = np.inf; cube[3, :, 50:60] = np.nan
        for inc in (None, [True, False, True, True, False], [False] * 5):
            want.append(np.asarray(g["average_model_channels"](cube, inc), np.float64).ravel())
            blobs.append(cube.astype(np.float64).ravel())
            irs = "None" if inc is None else "Some(&[" + ",".join("true" if b else "false" for b in inc) + "][..])"
            rs.append(f"{{ let s=&v[offs[{len(blobs)-1}]..offs[{len(blobs)}]]; o.extend(average_model_channels(s,4,5,{nw},{irs}).unwrap().iter().map(|&x| x as f64)); }}")
    cat = [float(l.split()[0]) for l in (Path(ref) / "_legacy/emission_lines_long_list_LVM.txt").read_text().splitlines() if l.strip()]
    wl = 3600.0 + 0.5 * np.arange(F.shape[1])
    ee = []
    for c in cat[:120]:
        i = int(np.clip(np.searchsorted(wl, c), 0, wl.size - 1))
        for f in (0, 1):
            ee.append((F[f, i] - np.nanmedian(F[f, max(i-30,0):i+30]), 1.2 + (i % 7) * 0.3, c, E[f, i], 0.5))
    ee += [(np.nan, 1, 5000, 1, .5), (10, 0, 5000, 1, .5), (10, 1, -1, 1, .5), (10, 1, 5000, 0, .5), (10, 1, 5000, 1, 0),
           (0.0, 1, 5000, 1, .5), (-50, 2, 6563, 0.3, 0.5), (1e300, 1e-300, 5000, 1e-300, 1e300), (10, 1, 5000, np.inf, .5)]
    for a in ee:
        for cs in ((0.67, 1.46, 0.7), (1.0, 2.0, 0.5)):
            want.append(np.asarray(g["empirical_eline_errors"](*map(float, a), *cs), float))
            rs.append(f"{{ let r=empirical_eline_errors({','.join(lit(float(x)) for x in a)},{','.join(lit(x) for x in cs)}); o.extend([r.0,r.1,r.2]); }}")
    offs = np.cumsum([0] + [b.size for b in blobs])
    np.concatenate(blobs).tofile(tmp / "in.bin")
    code = f"""use lvmdap_rs::dap_models::*;
fn rd(p:&str)->Vec<f64>{{std::fs::read(p).unwrap().chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect()}}
fn main(){{ let v=rd("{tmp}/in.bin"); let offs:Vec<usize>=vec![{','.join(str(int(q)) for q in offs)}]; let mut o:Vec<f64>=Vec::new();
{chr(10).join(rs)}
 std::fs::write("{tmp}/o.bin", o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap(); }}
"""
    with native_driver(None, code) as run:
        run(b"")
    got = np.fromfile(tmp / "o.bin"); w = np.concatenate(want)
    if not (w.size == got.size and np.array_equal(w.view(np.int64), got.view(np.int64))):
        k = next((i for i in range(min(w.size, got.size)) if w[i:i+1].view(np.int64)[0] != got[i:i+1].view(np.int64)[0]), None)
        raise SystemExit(f"MISMATCH {w.size}/{got.size} at {k}: py {w[k]!r} rs {got[k]!r}")
    print(f"average_model_channels (6 real-fibre cubes, f32/f64, include masks, NaN/inf) and empirical_eline_errors "
          f"({len(ee)*2} cases incl. guards): {w.size} values identical")


if __name__ == "__main__":
    main()
