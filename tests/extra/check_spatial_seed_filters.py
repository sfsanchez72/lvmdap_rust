"""spatial_gas_seed.filter_spatial_seeds / filter_joint_spatial_seeds (LVM-DAP 2.1.6) vs src/spatial_gas_seed.rs.

Real inputs: the fibre coordinates (ra, dec) and the measured BEST Halpha velocity, flux and S/N of the real DAP
products of the binned frames 3489 and 6101 (production 2.1.6) and 6109 (pinned reference run). Variants: as measured;
15 % of the rows set to NaN (fixed RNG); five rows shifted by +400 km/s with five times the flux (to exercise the
rejection iterations); S/N scaled down so that few anchors remain (including fewer than 3 and degenerate sets).
Parameters: sn_cut {3, 5, 20}, difference_kms {50, 150}; joint: neighbors {6, 12}, iterations {1, 3},
velocity/flux n_sigma {3/4, 1/1}. Everything is compared exactly (float bits, strings, booleans).

Usage: check_spatial_seed_filters.py REF PY_6109_DAP PROD_3489_DAP PROD_6101_DAP
"""
import json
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
from lvmdap.dap_tools import read_DAP_file  # noqa: E402
from lvmdap.spatial_gas_seed import filter_spatial_seeds, filter_joint_spatial_seeds  # noqa: E402

C = 299792.458
DRIVER = r"""
use std::io::{Read, Write};
use lvmdap_rs::spatial_gas_seed::{filter_spatial_seeds, filter_joint_spatial_seeds};
fn rd(b: &[u8], o: &mut usize) -> f64 { let v = f64::from_le_bytes(b[*o..*o+8].try_into().unwrap()); *o += 8; v }
fn h(v: &[f64]) -> String { v.iter().map(|x| format!("{:016x}", x.to_bits())).collect() }
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let mut o = 0;
    let mode = rd(&b, &mut o) as i64; let n = rd(&b, &mut o) as usize;
    let p: Vec<f64> = (0..6).map(|_| rd(&b, &mut o)).collect();
    let raw: Vec<f64> = (0..n).map(|_| rd(&b, &mut o)).collect();
    let flux: Vec<f64> = (0..n).map(|_| rd(&b, &mut o)).collect();
    let sn: Vec<f64> = (0..n).map(|_| rd(&b, &mut o)).collect();
    let coords: Vec<[f64; 2]> = (0..n).map(|_| [rd(&b, &mut o), rd(&b, &mut o)]).collect();
    let out = if mode == 0 {
        match filter_spatial_seeds(&raw, &sn, &coords, p[0], p[1]) {
            Err(e) => format!("{{\"err\":{:?}}}", e),
            Ok((seed, source, a, r, s, l)) => format!("{{\"seed\":\"{}\",\"source\":{:?},\"anchors\":{:?},\"rejected\":{:?},\"supported\":{:?},\"local\":\"{}\"}}", h(&seed), source, a, r, s, h(&l)),
        }
    } else {
        match filter_joint_spatial_seeds(&raw, &flux, &sn, &coords, p[0], p[1] as usize, p[2], p[3], p[4] as usize) {
            Err(e) => format!("{{\"err\":{:?}}}", e),
            Ok(j) => format!("{{\"seed\":\"{}\",\"source\":{:?},\"anchors\":{:?},\"rejected\":{:?},\"supported\":{:?},\"nz\":\"{}\",\"nf\":\"{}\",\"nvs\":\"{}\",\"nfs\":\"{}\",\"it\":{:?}}}",
                h(&j.z_gas_interpolated), j.source, j.spatial_anchor, j.spatial_rejected, j.spatial_supported, h(&j.neighbor_z),
                h(&j.neighbor_peak_flux), h(&j.neighbor_velocity_std), h(&j.neighbor_peak_flux_std), j.spatial_rejected_iteration),
        }
    };
    std::io::stdout().write_all(out.as_bytes()).unwrap();
}
"""


def hexs(a):
    return "".join(f"{struct.unpack('<Q', struct.pack('<d', float(x)))[0]:016x}" for x in np.ravel(a))


def frames():
    for path in sys.argv[2:]:
        t = read_DAP_file(path, verbose=False)
        comp = "C01"
        raw = np.asarray(t[f"vel_Halpha_6562.85_best_{comp}"], float) / C
        flux = np.asarray(t[f"flux_Halpha_6562.85_best_{comp}"], float)
        sn = flux / np.asarray(t[f"e_flux_Halpha_6562.85_best_{comp}"], float)
        coords = np.column_stack((np.asarray(t["ra"], float), np.asarray(t["dec"], float)))
        yield Path(path).name.split(".")[0], raw, flux, sn, coords


def variants(raw, flux, sn):
    rng = np.random.default_rng(7)
    yield "measured", raw, flux, sn
    r, f = raw.copy(), flux.copy()
    r[rng.random(len(r)) < 0.15] = np.nan
    yield "nan15", r, f, sn
    r, f = raw.copy(), flux.copy()
    out = rng.choice(len(r), 5, replace=False)
    r[out] += 400 / C
    f[out] *= 5
    yield "outliers", r, f, sn
    yield "weak_sn", raw, flux, sn / 40
    yield "very_weak_sn", raw, flux, sn / 400


def main():
    n = ok = 0
    with native_driver(None, DRIVER, features="openblas64 qhull") as run:
        for name, raw0, flux0, sn0, coords in frames():
            for vname, raw, flux, sn in variants(raw0, flux0, sn0):
                calls = [(0, (s, d, 0, 0, 0, 0)) for s in (3., 5., 20.) for d in (50., 150.)]
                calls += [(1, (s, k, vn, fn, it, 0)) for s in (3., 5., 20.) for k in (6, 12) for it in (1, 3)
                          for vn, fn in ((3., 4.), (1., 1.))]
                for mode, p in calls:
                    payload = struct.pack("<2d", mode, len(raw)) + struct.pack("<6d", *p) + raw.astype("<f8").tobytes() \
                        + flux.astype("<f8").tobytes() + sn.astype("<f8").tobytes() + coords.astype("<f8").tobytes()
                    rs = json.loads(run(payload))
                    try:
                        if mode == 0:
                            sd, src, a, rj, su, lo = filter_spatial_seeds(raw, sn, coords, sn_cut=p[0], difference_kms=p[1])
                            py = dict(seed=hexs(sd), source=list(map(str, src)), anchors=list(map(bool, a)),
                                      rejected=list(map(bool, rj)), supported=list(map(bool, su)), local=hexs(lo))
                        else:
                            j = filter_joint_spatial_seeds(raw, flux, sn, coords, sn_cut=p[0], neighbors=int(p[1]),
                                                           velocity_n_sigma=p[2], flux_n_sigma=p[3], iterations=int(p[4]))
                            py = dict(seed=hexs(j["z_gas_interpolated"]), source=list(map(str, j["source"])),
                                      anchors=list(map(bool, j["spatial_anchor"])), rejected=list(map(bool, j["spatial_rejected"])),
                                      supported=list(map(bool, j["spatial_supported"])), nz=hexs(j["neighbor_z"]),
                                      nf=hexs(j["neighbor_peak_flux"]), nvs=hexs(j["neighbor_velocity_std"]),
                                      nfs=hexs(j["neighbor_peak_flux_std"]), it=list(map(int, j["spatial_rejected_iteration"])))
                    except Exception as e:  # noqa: BLE001
                        py = {"err": f"{type(e).__name__}: {e}"}
                    n += 1
                    if py == rs:
                        ok += 1
                    else:
                        bad = [k for k in py if py.get(k) != rs.get(k)]
                        print(f"{name}:{vname}:{mode}:{p}: MISMATCH {bad} {str(py)[:200]} | {str(rs)[:200]}")
            print(f"{name}: done ({ok}/{n})")
    print(f"filter_spatial_seeds / filter_joint_spatial_seeds: {ok}/{n} calls identical on real DAP values")
    sys.exit(0 if ok == n else 1)


main()
