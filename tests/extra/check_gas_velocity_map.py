"""dap_core.estimate_rss_gas_velocity_map (LVM-DAP 2.1.6) vs src/gas_velocity_map.rs on the real call captured in an
lvm-dap-conf run on the binned frame 6109 (production YAML and random_seed; runs/dapconf-6109/capture_entry.py).

Cases (all on the captured spectra, LSF, bad pixels, catalogues, PT and BEST table):
- production: the captured arguments and the captured result (Halpha-weighted seeds + joint spatial filter);
- joint_peak: gas_map_halpha_weighted_seed False (peak seeds, guess_halpha_flux, joint filter);
- joint_guard: the same with gas_map_spatial_halpha_identity_guard True;
- plain_spatial: joint settings removed, gas_map_spatial_difference_kms 50 (filter_spatial_seeds);
- classic: gas_map_spatial_peak_seed False (estimate_gas_redshift solutions, line S/N, Halpha-only fallback,
  nearest/linear griddata over ra/dec), with and without spatial_search_lines;
- fallback: an invalid search interval.
Every returned key (set and order-independent), float bits, ints, booleans and strings are compared exactly.

Usage: check_gas_velocity_map.py REF CAPTURE_PKL
"""
import copy
import pickle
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
from lvmdap.dap_core import estimate_rss_gas_velocity_map  # noqa: E402

DRIVER = W.RUST + r"""
use std::io::{Read, Write};
use lvmdap_rs::gas_velocity_map::*;
use wire::*;
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let mut w = W::new(&b);
    let wl = w.farr(); let flux = w.farr(); let eflux = w.farr(); let lsf = w.farr();
    let el = LineCat { id: w.sarr(), wl: w.farr() };
    let ra = w.farr(); let dec = w.farr(); let zst = w.farr();
    let has_bad = w.pyval(); let bad = if matches!(has_bad, lvmdap_rs::pyyaml_dump::PyVal::Bool(true)) { Some(w.barr()) } else { None };
    let igz = match w.pyval() { lvmdap_rs::pyyaml_dump::PyVal::Float(f) => Some(f), _ => None };
    let has_il = w.pyval(); let il = if matches!(has_il, lvmdap_rs::pyyaml_dump::PyVal::Bool(true)) { Some(w.mtable()) } else { None };
    let has_ss = w.pyval(); let ss = if matches!(has_ss, lvmdap_rs::pyyaml_dump::PyVal::Bool(true)) { Some(LineCat { id: w.sarr(), wl: w.farr() }) } else { None };
    let ns = w.ns();
    let inp = GasMapInput { wl: &wl, flux: &flux, eflux: &eflux, lsf: &lsf, nf: zst.len(), tab_el: &el, ra: &ra, dec: &dec, z_st: &zst,
                            bad_pixels: bad.as_deref(), integrated_gas_z: igz, integrated_lines: il.as_ref(), spatial_search_lines: ss.as_ref() };
    let r = estimate_rss_gas_velocity_map(&inp, &ns);
    let mut o = String::from("\n#RESULT\n");
    match r {
        Err(e) => o.push_str(&format!("ERR {e}\n")),
        Ok(g) => {
            let bs = |v: &[bool]| v.iter().map(|&x| if x { "1" } else { "0" }).collect::<Vec<_>>().join(",");
            o.push_str(&format!("z_gas_measured={}\n", hxs(&g.z_gas_measured)));
            o.push_str(&format!("z_gas_interpolated={}\n", hxs(&g.z_gas_interpolated)));
            o.push_str(&format!("sn_gas={}\n", hxs(&g.sn_gas)));
            o.push_str(&format!("n_matches={}\n", g.n_matches.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")));
            o.push_str(&format!("source={}\n", g.source.join(",")));
            for (k, v) in [("peak_wave", &g.peak_wave), ("peak_flux", &g.peak_flux), ("neighbor_z", &g.neighbor_z),
                           ("neighbor_velocity_std", &g.neighbor_velocity_std), ("neighbor_halpha_flux_guess", &g.neighbor_halpha_flux_guess),
                           ("neighbor_halpha_flux_std", &g.neighbor_halpha_flux_std), ("halpha_flux_guess", &g.halpha_flux_guess),
                           ("halpha_peak_sn", &g.halpha_peak_sn), ("z_before_halpha_guard", &g.z_before_halpha_guard)] {
                if let Some(v) = v { o.push_str(&format!("{k}={}\n", hxs(v))); }
            }
            for (k, v) in [("spatial_anchor", &g.spatial_anchor), ("spatial_rejected", &g.spatial_rejected),
                           ("spatial_supported", &g.spatial_supported), ("halpha_identity_replaced", &g.halpha_identity_replaced)] {
                if let Some(v) = v { o.push_str(&format!("{k}={}\n", bs(v))); }
            }
            if let Some(v) = &g.spatial_rejected_iteration { o.push_str(&format!("spatial_rejected_iteration={}\n", v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","))); }
        }
    }
    std::io::stdout().write_all(o.as_bytes()).unwrap();
}
"""


def encode_result(r):
    lines = []
    for k in sorted(r):
        v = np.asarray(r[k])
        if v.dtype.kind == "f":
            s = W.hexs(v)
        elif v.dtype.kind == "b":
            s = ",".join("1" if x else "0" for x in v)
        elif v.dtype.kind in "iu":
            s = ",".join(str(int(x)) for x in v)
        else:
            s = ",".join(str(x) for x in v)
        lines.append(f"{k}={s}")
    return lines


def payload(a, k, ns):
    wl, flux, eflux, lsf, tab_el, tab_pt, z_st = a[:7]
    b = [W.farr(wl), W.farr(flux), W.farr(eflux), W.farr(np.asarray(lsf, float)),
         W.sarr(tab_el["id"]), W.farr(np.asarray(tab_el["wl"], float)),
         W.farr(np.asarray(tab_pt["ra"], float)), W.farr(np.asarray(tab_pt["dec"], float)), W.farr(z_st)]
    bad = k.get("bad_pixels")
    b += [W.pyval(bad is not None)] + ([W.barr(bad)] if bad is not None else [])
    igz = k.get("integrated_gas_z")
    b += [W.pyval(None if igz is None else float(igz))]
    il = k.get("integrated_lines")
    b += [W.pyval(il is not None)] + ([W.mtable(il)] if il is not None else [])
    ss = k.get("spatial_search_lines")
    b += [W.pyval(ss is not None)] + ([W.sarr(ss["id"]), W.farr(np.asarray(ss["wl"], float))] if ss is not None else [])
    b += [W.namespace(ns)]
    return b"".join(b)


def main():
    a, k, out = pickle.load(open(sys.argv[2], "rb"))
    assert out[0] == "ok"
    base = a[7]
    cases = [("production", base, k, out[1])]

    def variant(name, changes, kw=None):
        ns = copy.copy(base)
        for key, val in changes.items():
            setattr(ns, key, val)
        kk = dict(k, **(kw or {}))
        cases.append((name, ns, kk, None))

    variant("joint_peak", {"gas_map_halpha_weighted_seed": False}, {"integrated_lines": None})
    variant("joint_guard", {"gas_map_halpha_weighted_seed": False, "gas_map_spatial_halpha_identity_guard": True}, {"integrated_lines": None})
    variant("plain_spatial", {"gas_map_halpha_weighted_seed": False, "gas_map_spatial_velocity_n_sigma": None,
                              "gas_map_spatial_flux_n_sigma": None, "gas_map_spatial_n_sigma": None, "gas_map_spatial_difference_kms": 50.0},
            {"integrated_lines": None})
    variant("classic", {"gas_map_spatial_peak_seed": False}, {"integrated_lines": None})
    variant("classic_no_search", {"gas_map_spatial_peak_seed": False}, {"integrated_lines": None, "spatial_search_lines": None})
    variant("fallback", {"gas_map_wave_min": 9000.0}, {"integrated_lines": None})
    ok = 0
    with native_driver(None, DRIVER, features="openblas64 qhull") as run:
        for name, ns, kk, want in cases:
            if want is None:
                try:
                    want = estimate_rss_gas_velocity_map(*a[:7], ns, **kk)
                except Exception as e:  # noqa: BLE001
                    want = f"ERR {type(e).__name__}: {e}"
            got_all = run(payload(a, kk, ns)).decode()
            got = got_all.split("\n#RESULT\n", 1)[1].splitlines()
            wl = [want] if isinstance(want, str) else encode_result(want)
            if isinstance(want, dict):
                got = sorted(got)
            if got == wl:
                ok += 1
                src = dict(x.split("=", 1) for x in wl).get("source", "")
                print(f"{name}: identical ({len(wl)} keys; sources {dict(zip(*np.unique(src.split(','), return_counts=True)))})")
            else:
                gk = dict(x.split("=", 1) for x in got if "=" in x)
                wk = dict(x.split("=", 1) for x in wl if "=" in x)
                diff = sorted(set(gk) ^ set(wk)) or [kk_ for kk_ in wk if gk.get(kk_) != wk[kk_]]
                print(f"{name}: MISMATCH {diff[:6]} {got[:1] if not gk else ''}")
                for d in diff[:3]:
                    if d in gk and d in wk:
                        g_, w_ = gk[d].split(","), wk[d].split(",")
                        bad = [i for i in range(min(len(g_), len(w_))) if g_[i] != w_[i]]
                        print(f"   {d}: {len(bad)} rows differ, first {bad[:5]}: py {[w_[i] for i in bad[:3]]} rs {[g_[i] for i in bad[:3]]}")
    print(f"estimate_rss_gas_velocity_map: {ok}/{len(cases)} cases identical on the real 6109 lvm-dap-conf call")
    sys.exit(0 if ok == len(cases) else 1)


main()
