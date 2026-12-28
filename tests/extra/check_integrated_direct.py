"""Direct replay of dap_core.create_integrated_spectra (+ _mean_valid_spectra, dap_tools.nanaverage) on rows built
from the real m_lvmSCFrame-00006109 fibres (both the high-S/N and the all-fibre branch, bad pixels, float32 LSF
with invalid entries, cw fallback, out-of-range error), bit for bit including the printed lines."""
import contextlib, io, sys, tempfile
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_dap_stats import lit


def main():
    ref = sys.argv[1]
    g0 = {"np": np}
    reference(ref, "lvmdap/dap_tools.py", {"nanaverage"}, g0)
    g = {"np": np, "nanaverage": g0["nanaverage"]}
    reference(ref, "lvmdap/dap_core.py", {"_mean_valid_spectra", "create_integrated_spectra"}, g)
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    F = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    E = np.asarray(fits.getdata(data / "e_m_lvmSCFrame-00006109.fits"), float)
    wl = 3600.0 + 0.5 * np.arange(F.shape[1])
    rng = np.random.default_rng(11)
    rows = [F[0], F[1]] + [F[k % 2] * s + E[k % 2] * rng.standard_normal(wl.size) for k, s in enumerate((0.05, 0.3, 1.7, 0.01, 2.5, 0.8))]
    flux = np.array(rows); eflux = np.array([E[k % 2] * (1 + 0.1 * k) for k in range(len(rows))])
    eflux[3, 500:520] = 0.0; flux[4, 6000:6010] = np.nan
    lsf = (0.9 + 0.0001 * np.arange(wl.size)[None, :] * (1 + 0.05 * np.arange(len(rows))[:, None])).astype(np.float32)
    lsf[2, 100:200] = np.nan; lsf[5, 300:310] = 0
    bad = np.zeros(flux.shape, bool); bad[1, 6000:6100] = True; bad[6, ::97] = True
    tmp = Path(tempfile.mkdtemp())
    np.r_[flux.ravel(), eflux.ravel(), bad.ravel().astype(float), lsf.astype(np.float64).ravel()].tofile(tmp / "in.bin")
    cases = [dict(), dict(SN_threshold=3.0), dict(SN_threshold=1e9), dict(bad_pixels=bad), dict(z_guess=0.004, ha_width=60.0),
             dict(cw_range=(3000.0, 3100.0)), dict(auto_z_min=-0.01, auto_z_max=0.02, SN_threshold=0), dict(z_guess=2.0),
             dict(bad_pixels=bad, cw_range=(5000.0, 5600.0), ha_width=140.0), dict(nrows=2), dict(nrows=2, SN_threshold=-1)]
    want, pt, rs = [], [], []
    for c in cases:
        c = dict(c); n = c.pop("nrows", len(rows))
        kw = dict(auto_z_min=-0.003, auto_z_max=0.005, SN_threshold=3, cw_range=(6400, 6500), bad_pixels=None, z_guess=0.0, ha_width=100.0); kw.update(c)
        b = kw["bad_pixels"]
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                r = g["create_integrated_spectra"](wl, flux[:n], eflux[:n], lsf[:n], auto_z_min=kw["auto_z_min"], auto_z_max=kw["auto_z_max"],
                                                   SN_threshold=kw["SN_threshold"], cw_range=kw["cw_range"], bad_pixels=None if b is None else b[:n],
                                                   z_guess=kw["z_guess"], ha_width=kw["ha_width"])
            pt.extend(buf.getvalue().rstrip("\n").split("\n"))
            for k in ("int_flux", "int_eflux", "int_flux_we", "int_eflux_we", "int_flux_cw", "int_eflux_cw", "int_flux_mean", "int_eflux_mean",
                      "int_nvalid", "int_flux_w_ce", "rat_flux_cw", "int_lsf", "SN_map", "high_SN_mask", "we", "cw"):
                want.append(np.asarray(r[k], float).ravel())
            want.append(np.array([float(r["int_cw_fallback"])]))
        except Exception as e:
            pt.extend([x for x in buf.getvalue().rstrip("\n").split("\n") if x]); pt.append(f"{type(e).__name__}: {e}")
        sn = kw["SN_threshold"]; snr = f"PyNum::Int({sn})" if isinstance(sn, int) else f"PyNum::Float({lit(sn)})"
        brs = "&bad[..n*nw]" if b is not None else "&vec![false;n*nw]"
        rs.append(f"{{ let n={n}; let mut log=Vec::new(); match create_integrated_spectra(&wl,&fl[..n*nw],&ef[..n*nw],&ls[..n*nw],{lit(kw['auto_z_min'])},{lit(kw['auto_z_max'])},{snr},"
                  f"({lit(float(kw['cw_range'][0]))},{lit(float(kw['cw_range'][1]))}),{brs},{lit(kw['z_guess'])},{lit(kw['ha_width'])},&mut log) {{"
                  f" Ok(r)=>{{ t.extend(log); for v in [&r.int_flux,&r.int_eflux,&r.int_flux_we,&r.int_eflux_we,&r.int_flux_cw,&r.int_eflux_cw,&r.int_flux_mean,&r.int_eflux_mean] {{ o.extend(v.iter().copied()); }}"
                  f" o.extend(r.int_nvalid.iter().map(|&x| x as f64)); for v in [&r.int_flux_w_ce,&r.rat_flux_cw,&r.int_lsf,&r.sn_map] {{ o.extend(v.iter().copied()); }}"
                  f" o.extend(r.high_sn_mask.iter().map(|&x| x as i64 as f64)); o.extend(r.we.iter().copied()); o.extend(r.cw.iter().copied()); o.push(r.int_cw_fallback as i64 as f64); }},"
                  f" Err(e)=>{{ t.extend(log); t.push(e); }} }} }}")
    nr = len(rows); nw = wl.size
    code = f"""use lvmdap_rs::integrated::*;
fn rd(p:&str)->Vec<f64>{{std::fs::read(p).unwrap().chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect()}}
fn main(){{ let nw={nw}; let nr={nr}; let wl:Vec<f64>=(0..nw).map(|i| 3600.0+0.5*(i as f64)).collect(); let v=rd("{tmp}/in.bin");
 let fl=&v[..nr*nw]; let ef=&v[nr*nw..2*nr*nw]; let bad:Vec<bool>=v[2*nr*nw..3*nr*nw].iter().map(|&x| x!=0.0).collect();
 let ls:Vec<f32>=v[3*nr*nw..4*nr*nw].iter().map(|&x| x as f32).collect(); let mut o:Vec<f64>=Vec::new(); let mut t:Vec<String>=Vec::new();
{chr(10).join(rs)}
 std::fs::write("{tmp}/o.bin", o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap(); std::fs::write("{tmp}/t.txt", t.join("\\n")).unwrap(); }}
"""
    with native_driver(None, code) as run:
        run(b"")
    got = np.fromfile(tmp / "o.bin"); w = np.concatenate(want)
    gt = (tmp / "t.txt").read_text().split("\n")
    if gt != pt:
        k = next((i for i in range(min(len(gt), len(pt))) if gt[i] != pt[i]), min(len(gt), len(pt)))
        raise SystemExit(f"TEXT MISMATCH {len(pt)}/{len(gt)} at {k}: py {pt[k:k+1]} rs {gt[k:k+1]}")
    if not (w.size == got.size and np.array_equal(w.view(np.int64), got.view(np.int64))):
        k = next((i for i in range(min(w.size, got.size)) if w[i:i+1].view(np.int64)[0] != got[i:i+1].view(np.int64)[0]), None)
        raise SystemExit(f"MISMATCH {w.size}/{got.size} at {k}: py {w[k]!r} rs {got[k]!r}")
    print(f"create_integrated_spectra direct replay: {len(cases)} cases on 8/2 real-fibre rows (high-S/N and all-fibre branches, "
          f"bad pixels, float32 LSF, cw fallback, error): {len(pt)} printed/error lines and {w.size} values identical")


if __name__ == "__main__":
    main()
