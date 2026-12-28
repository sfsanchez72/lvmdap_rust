"""Replay of Claude's port of pyFIT3D tools.ReadDatacubes (non-plotting members) on real pyPipe3D products:
NGC2916 (CALIFA: float32 SSP, float64 ELINES/SFH, flux_elines, indices; flux_elines_long absent -> message) and the
MUSE NGC4030/NGC2906 directories (SSP + flux_elines only, others absent), all opened read-only. Also a missing-SSP
directory (prints + SystemExit). Compared: printed text, file checks, central spaxel (and its array/int type),
pa/ba, HLR_pix, the pixel-distance images (pixels and HLR units) and signal; then get_half_radius (float32 V with a
mask, float64 ELINES plane), get_pixel_distance (x/y lists, pixel_scale, pa/ba override, HLR units),
get_ellipse_pars with a mask (in-place mask update), radial_profile (float64 prop, 3 modes), set_ellipse_pars and
set_central_spaxel (with and without an explicit float64 image). Bit-exact (NaN-agnostic) and exact texts."""
import os
import contextlib, io, sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text

DIRS = [("NGC2916", os.path.expanduser("~") + "/sda2/code/python/py-pipe-4-u.251120/examples/IFS_analysis/out/NGC2916"),
        ("NGC4030", os.path.expanduser("~") + "/sda2/code/python/newHIIExplorer.200923/MUSE"),
        ("NGC2906", os.path.expanduser("~") + "/sda2/code/python/newHIIExplorer.200923/MUSE")]


def main():
    ref = sys.argv[1]
    sys.path.insert(0, ref)
    from lvmdap.pyFIT3D.common import tools
    from check_wls import native_driver
    want = []
    empty = tempfile.mkdtemp()

    def f(v):
        return list(np.asarray(v, float).ravel())

    def build(name, d):
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                r = tools.ReadDatacubes(name, input_dir=d)
        except SystemExit as e:
            want.extend([2] + text(buf.getvalue() + f"SystemExit: {e.code}"))
            return None
        want.extend([1] + text(buf.getvalue()))
        want.extend([float(r.filenames_check[k]) for k in r.filenames])
        arr = isinstance(r.x0, np.ndarray)
        want.extend([float(np.ravel(r.x0)[0]), float(np.ravel(r.y0)[0]), float(arr), float(r.pa), float(r.ba), float(r.HLR_pix)])
        want.extend(f(r.pixel_distance__yx) + f(r.pixel_distance_HLR__yx) + f(r.signal))
        return r

    def guard(fn):
        try:
            with np.errstate(all="ignore"):
                out = fn()
            out = f(out)
            want.extend([1, len(out)] + out)
        except ValueError as e:
            want.extend([2] + text(f"ValueError: {e}"))

    for name, d in DIRS:
        r = build(name, d)
        if r is None or name != "NGC2916":
            continue
        keys = list(r.ELINES)
        kf = keys.index("Halpha")  # Halpha flux map
        el = np.asarray(r.ELINES[keys[kf]])
        assert el.dtype.newbyteorder("=") == np.float64 and r.SSP["V"].dtype.newbyteorder("=") == np.float32
        m = r.signal & (r.pixel_distance__yx < 20)
        guard(lambda: r.get_half_radius(r.SSP["V"], mask=m))
        guard(lambda: r.get_half_radius(el))
        xs, ys = [0.0, 10.5, 39.0, 77.0], [0.0, 3.25, 35.0, 71.0]
        guard(lambda: r.get_pixel_distance(x=xs, y=ys))
        guard(lambda: r.get_pixel_distance(pixel_scale=0.5))
        guard(lambda: r.get_pixel_distance(use_HLR_units=True, pa=0.7, ba=0.4))
        mk = r.signal.copy()
        guard(lambda: np.r_[r.get_ellipse_pars(image=el, mask=mk)])
        want.extend(f(mk))
        for mode in ("mean", "median", "sum"):
            guard(lambda: np.concatenate(r.radial_profile(el, np.arange(0, 40, 2.5), mode=mode, return_npts=True)))
        r.set_ellipse_pars(0.4, 0.6)
        want.extend([float(r.HLR_pix)] + f(r.pixel_distance__yx) + f(r.pixel_distance_HLR__yx))
        r.set_central_spaxel(30, 41)
        want.extend([float(r.pa), float(r.ba), float(r.HLR_pix)] + f(r.pixel_distance__yx))
        r.set_central_spaxel(35, 36, image=el)
        want.extend([float(r.pa), float(r.ba), float(r.HLR_pix)] + f(r.pixel_distance_HLR__yx))
        EL_INDEX[0] = kf
    build("NGC0000", empty)
    driver = DRIVER.replace("@DIRS@", ", ".join(f'("{n}", "{d}")' for n, d in DIRS + [("NGC0000", empty)])).replace("@KF@", str(EL_INDEX[0]))
    with native_driver(None, driver) as run:
        got = np.frombuffer(run(b""), float)
    want = np.asarray(want, float)
    n = min(got.size, want.size)
    bad = np.flatnonzero(~((got[:n].view(np.uint64) == want[:n].view(np.uint64)) | (np.isnan(got[:n]) & np.isnan(want[:n]))))
    if got.size != want.size or bad.size:
        print("mismatch", got.size, want.size, bad[:6], got[bad[:3]], want[bad[:3]]); sys.exit(1)
    print(f"ReadDatacubes: NGC2916 (CALIFA) + NGC4030/NGC2906 (MUSE) real pyPipe3D products + missing-SSP exit; construction, "
          f"distances/HLR and 13 method calls bit-identical ({want.size} values)")


EL_INDEX = [0]
DRIVER = r"""
use lvmdap_rs::fit3d_readdatacubes::{Map, ReadDatacubes};
use lvmdap_rs::pyfits::Pixels;
use std::io::Write;
fn txt(o: &mut Vec<f64>, s: &str) { o.push(s.len() as f64); o.extend(s.bytes().map(|c| c as f64)); }
fn guard(o: &mut Vec<f64>, r: Result<Vec<f64>, String>) {
    match r { Ok(v) => { o.push(1.0); o.push(v.len() as f64); o.extend(v); }, Err(e) => { o.push(2.0); txt(o, &e); } }
}
fn main() {
    let dirs: Vec<(&str, &str)> = vec![@DIRS@];
    let mut o: Vec<f64> = Vec::new();
    for (name, d) in dirs {
        let r = ReadDatacubes::new(name, Some(d), None, None, None, None, None, None);
        let mut r = match r {
            Err(e) => { o.push(2.0); txt(&mut o, &e); continue; }
            Ok(r) => r,
        };
        o.push(1.0); txt(&mut o, &r.stdout.clone());
        o.extend(r.filenames_check.iter().map(|(_, b)| *b as u8 as f64));
        o.extend([r.x0, r.y0, r.x0_is_array as u8 as f64, r.pa, r.ba, r.hlr_pix]);
        o.extend(r.pixel_distance.iter()); o.extend(r.pixel_distance_hlr.iter()); o.extend(r.signal.iter().map(|&b| b as u8 as f64));
        if name != "NGC2916" { continue; }
        let el = match &r.elines.as_ref().unwrap().planes[@KF@].1 { Pixels::F64(v) => v.clone(), _ => panic!("ELINES dtype") };
        let elm = Map::F64(el.clone());
        let m: Vec<bool> = (0..r.signal.len()).map(|p| r.signal[p] && r.pixel_distance[p] < 20.0).collect();
        let v = r.v_map().unwrap();
        guard(&mut o, r.get_half_radius(&v, Some(&m)).map(|x| vec![x]));
        guard(&mut o, r.get_half_radius(&elm, None).map(|x| vec![x]));
        let (xs, ys) = (vec![0.0, 10.5, 39.0, 77.0], vec![0.0, 3.25, 35.0, 71.0]);
        guard(&mut o, Ok(r.get_pixel_distance(false, None, Some((&xs, &ys)), None)));
        guard(&mut o, Ok(r.get_pixel_distance(false, Some(0.5), None, None)));
        guard(&mut o, Ok(r.get_pixel_distance(true, None, None, Some((0.7, 0.4)))));
        let mut mk = r.signal.clone();
        guard(&mut o, r.get_ellipse_pars(Some(&elm), None, Some(&mut mk)).map(|(a, b)| vec![a, b]));
        o.extend(mk.iter().map(|&b| b as u8 as f64));
        let bins: Vec<f64> = (0..16).map(|i| i as f64 * 2.5).collect();
        for mode in ["mean", "median", "sum"] {
            guard(&mut o, r.radial_profile(&el, 1, &bins, 1.0, None, mode).map(|(p, n)| p.into_iter().chain(n).collect()));
        }
        r.set_ellipse_pars(0.4, 0.6, None).unwrap();
        o.push(r.hlr_pix); o.extend(r.pixel_distance.iter()); o.extend(r.pixel_distance_hlr.iter());
        r.set_central_spaxel(30.0, 41.0, None).unwrap();
        o.extend([r.pa, r.ba, r.hlr_pix]); o.extend(r.pixel_distance.iter());
        r.set_central_spaxel(35.0, 36.0, Some(&elm)).unwrap();
        o.extend([r.pa, r.ba, r.hlr_pix]); o.extend(r.pixel_distance_hlr.iter());
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
