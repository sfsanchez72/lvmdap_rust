"""Replay of gaia_live.write_header (src/gaia_live.rs on the pyfits header model) against the pinned Python: the
real primary headers of the four SFrames (long-string CONTINUE cards included), first fresh and then with the GAIA*
cards already present (update in place), receive info dicts with realistic and edge values (str, bool, int, float,
NaN/inf as 'NaN', np.float64/np.int64/np.bool_, None, empty strings, a missing key -> KeyError after partial writes,
a non-ASCII string -> astropy ValueError). Compared: Header.tostring() bytes or the exception text."""
import glob, random, sys
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text
from check_pyyaml_dump import enc
from check_local_batch12 import consts

ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"


def main():
    ref = sys.argv[1]
    from check_wls import native_driver, reference
    g = {"np": np}
    consts(ref, "lvmdap/gaia_live.py", {"HEADER_KEYS"}, g)
    reference(ref, "lvmdap/gaia_live.py", {"write_header"}, g)
    rng = random.Random(836)
    paths = sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits")))
    keys = list(g["HEADER_KEYS"])
    pools = {"gaia_status": ["ok", "offline", "cached", "failed: timeout", ""], "gaia_incomplete": [True, False, np.bool_(True)],
             "gaia_truncated": [False, True, np.bool_(False)], "G_lim_stat": [16.0, np.float64(15.25), float("nan"), 17, np.float64("inf"), -0.0, 1e-7],
             "G_lim_scat": [np.nan, 18.123456789012345, 12, np.int64(19)], "gaia_seeing": [2.0, 1.4142135623730951, float("-inf"), 3],
             "gaia_seeing_source": ["default", "header", "guider"], "gaia_archive": ["https://gea.esac.esa.int/tap-server/tap", "offline", None],
             "gaia_release": ["gaiadr4"], "gaia_query_date": ["2026-12-23T12:00:00+00:00", "", None],
             "gaia_catalog_cache": ["00006109_g16.0_r0.2683333333_n20000_gaiadr4_gaia.ecsv", ""],
             "gaia_catalog_sha256": ["e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", ""]}
    want, n = [], 0
    for i in range(96):
        p = paths[i % len(paths)]
        info = {k: rng.choice(pools[k]) for k in keys}
        if i % 13 == 5: info.pop(rng.choice(keys))
        if i % 17 == 9: info["gaia_status"] = "ok \u00e9"
        twice = i % 3 == 1
        hdr = fits.getheader(p)
        try:
            if twice:
                g["write_header"](hdr, {k: rng.choice(pools[k]) for k in keys})
            g["write_header"](hdr, info)
            want += [1] + text(hdr.tostring())
        except Exception as e:
            want += [2] + text(f"{type(e).__name__}: {e}")
        n += 1
    # Replay the identical rng sequence (info, optional pop, pre-write dict) to build the Rust input stream
    rng = random.Random(836); stream2 = []; it = iter(range(96))
    for i in it:
        p = paths[i % len(paths)]
        info = {k: rng.choice(pools[k]) for k in keys}
        if i % 13 == 5: info.pop(rng.choice(keys))
        if i % 17 == 9: info["gaia_status"] = "ok \u00e9"
        twice = i % 3 == 1
        pre = {k: rng.choice(pools[k]) for k in keys} if twice else None
        stream2 += text(p) + [0 if pre is None else len(pre)]
        if pre is not None:
            for k, v in pre.items(): stream2 += text(k); enc(v, stream2)
        stream2 += [len(info)]
        for k, v in info.items(): stream2 += text(k); enc(v, stream2)
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream2, float).tobytes()), np.uint64)
    want = np.asarray(want, float).view(np.uint64)
    if got.size != want.size or not np.array_equal(got, want):
        m = min(got.size, want.size); bad = np.flatnonzero(got[:m] != want[:m]); print("MISMATCH", got.size, want.size, bad[:5])
        dec = lambda a: "".join(chr(int(x)) if 9 <= x < 0x110000 and float(x).is_integer() else f"[{x}]" for x in a)
        j = int(bad[0]) if bad.size else m; print("PY:", dec(want[max(0, j - 100):j + 100].view(np.float64))); print("RS:", dec(got[max(0, j - 100):j + 100].view(np.float64)))
        sys.exit(1)
    print(f"write_header: {n} header writes on the 4 real SFrame primary headers identical ({want.size} values)")


DRIVER = r"""
use std::io::{Read, Write};
use lvmdap_rs::pyyaml_dump::PyVal;
fn txt(o: &mut Vec<f64>, s: &str) { o.push(s.len() as f64); o.extend(s.bytes().map(|c| c as f64)); }
fn rd(v: &[f64], i: &mut usize) -> String { let n = v[*i] as usize; let b: Vec<u8> = v[*i + 1..*i + 1 + n].iter().map(|&c| c as u8).collect(); *i += 1 + n; String::from_utf8(b).unwrap() }
fn dec(v: &[f64], i: &mut usize) -> PyVal {
    let t = v[*i] as i64; *i += 1;
    match t {
        0 => PyVal::None, 1 => { *i += 1; PyVal::Bool(v[*i - 1] != 0.0) } 2 => { *i += 1; PyVal::Int(v[*i - 1] as i64) }
        3 => { *i += 1; PyVal::Float(v[*i - 1]) } 4 => PyVal::Str(rd(v, i)),
        8 => { *i += 1; PyVal::NpBool(v[*i - 1] != 0.0) } 9 => { *i += 1; PyVal::NpInt64(v[*i - 1] as i64) } 10 => { *i += 1; PyVal::NpFloat64(v[*i - 1]) }
        _ => panic!("tag {t}"),
    }
}
fn info(v: &[f64], i: &mut usize, n: usize) -> Vec<(String, PyVal)> { (0..n).map(|_| { let k = rd(v, i); (k, dec(v, i)) }).collect() }
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    while i < v.len() {
        let p = rd(&v, &mut i);
        let np = v[i] as usize; i += 1; let pre = if np > 0 { Some(info(&v, &mut i, np)) } else { None };
        let n = v[i] as usize; i += 1; let inf = info(&v, &mut i, n);
        let mut h = lvmdap_rs::pyfits::read_hdus_raw(std::path::Path::new(&p)).unwrap().remove(0).0;
        let r = (|| { if let Some(pre) = &pre { lvmdap_rs::gaia_live::write_header(&mut h, pre)?; } lvmdap_rs::gaia_live::write_header(&mut h, &inf)?;
                      h.tostring().map_err(|e| format!("Unsupported: tostring {e:?}")) })();
        match r { Ok(s) => { o.push(1.0); txt(&mut o, &s) } Err(e) => { assert!(!e.starts_with("Unsupported"), "{e}"); o.push(2.0); txt(&mut o, &e) } }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
