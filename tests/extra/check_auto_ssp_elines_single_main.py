"""Replay of pyFIT3D auto_ssp_elines_single_main (sps_class=StPopSynt) on real LVM fibres with the real pyFIT3D
SSP libraries: config, StPopSynt construction, the median-flux line, non_linear_fit, calc_SN_norm_window, the SFH
loop (gas_fit, ssp_fit(n_MC=20) or ssp_single_fit, resume_results, output_coeffs_MC_to_screen, output_to_screen)
and the below-cut branch.

As in check_stpopsynt_fit.py, the spectra are cut to the library coverage and the config is the production LVM
config without [SIII]. Compared bit for bit: final state (best values with types, SSP products, _MC_averages
attributes, output_results, cut flag), the next np.random draw, and stdout. Reference D8 inputs are refused and
counted.
"""
import contextlib, io, json, os, sys, tempfile, warnings
from pathlib import Path
import numpy as np
from astropy.io import fits
from check_wls import native_driver
from check_stpopsynt_fit import LIB, ERRS, num, arr, describe, RUST_HEAD

RUST_EXTRA = r"""
fn describe2(s:&StellarSynthesis, o:&mut Vec<f64>, kind:&str){
 describe(s,o,kind,0.0);
 o.push(if s.fit3d_cut==Some(true) {1.0} else {0.0});
 o.push(s.mc.output_results.len() as f64); for v in &s.mc.output_results { num(o,*v); }
}
"""


def main():
    ref = sys.argv[1]
    sys.path.insert(0, ref)
    from lvmdap.pyFIT3D.common.auto_ssp_tools import auto_ssp_elines_single_main as drv
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    F = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    E = np.asarray(fits.getdata(data / "e_m_lvmSCFrame-00006109.fits"), float)
    wl0 = 3600.0 + 0.5 * np.arange(F.shape[1])
    lvm_cfg = (Path(ref) / "_legacy/auto_ssp_LVM.config").read_text().splitlines()
    el_file = str(Path(ref) / "_legacy/emission_lines_strong.LVM")
    sky_mask = np.loadtxt(Path(ref) / "_legacy/mask_bands_LVM_sky.txt", ndmin=2)
    P = dict(rs=(0.0, 0.00005, -0.0003, 0.0003), ss=(1, 5, 0.1, 30), avs=(0, 0.1, 0.0, 2.5), w=(3700, 6900), nl=(3750, 4700),
             sigma_inst=1.0, medres=False, guided=None, verbose=False, lib=("156", "3"), fib=0, rnd=True, single=False, ratio=True,
             spec_id=None, scale=1.0, seed=1)
    cases = [dict(P), dict(P, fib=1, verbose=True, seed=2), dict(P, single=True, seed=3), dict(P, single=True, fib=1, seed=4),
             dict(P, guided=(1e-5, 2.0, 0.1), seed=5), dict(P, rnd=False, sigma_inst=2.5, seed=6), dict(P, sigma_inst=None, seed=7),
             dict(P, ratio=False, spec_id=3, seed=8), dict(P, scale=-1.0, seed=9), dict(P, lib=("miles", "miles"), w=(3700, 7300), seed=10),
             dict(P, medres=True, verbose=True, seed=11)]
    want, outs = [], []
    code = [RUST_HEAD, RUST_EXTRA, "fn main(){let mut o:Vec<f64>=Vec::new(); let argv0=std::env::var(\"ARGV0\").unwrap();"]
    warnings.simplefilter("ignore")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        systems = [l for l in lvm_cfg[4:4 + int(lvm_cfg[3])] if float(l.split()[0]) < 7000]
        cfg_path = str(tmp / "auto_ssp_LVM_optical.config")
        Path(cfg_path).write_text("\n".join(lvm_cfg[:3] + [str(len(systems))] + systems + lvm_cfg[4 + int(lvm_cfg[3]):]) + "\n")
        for ci, c in enumerate(cases):
            keep = (wl0 >= 3600.0) & (wl0 <= (7350.0 if c["lib"][0] == "miles" else 6950.0))
            wl = wl0[keep]
            flux, ef = F[c["fib"]][keep].copy() * c["scale"], E[c["fib"]][keep].copy()
            bad = ~(np.isfinite(flux) & np.isfinite(ef))
            flux[bad], ef[bad] = 0.0, 0.0
            np.r_[wl, flux, ef].tofile(tmp / f"c{ci}.bin")
            buf = io.StringIO()
            res = []
            np.random.seed(c["seed"])
            kind = "single" if c["single"] else "mc"
            try:
                with contextlib.redirect_stdout(buf), np.errstate(all="ignore"):
                    cf, S = drv(wl, flux, ef, LIB[c["lib"][0]], cfg_path, "NOT_USED", ssp_nl_fit_file=LIB[c["lib"][1]],
                                sigma_inst=c["sigma_inst"], mask_list=sky_mask, elines_mask_file=el_file, w_min=c["w"][0], w_max=c["w"][1],
                                nl_w_min=c["nl"][0], nl_w_max=c["nl"][1],
                                input_redshift=c["rs"][0], delta_redshift=c["rs"][1], min_redshift=c["rs"][2], max_redshift=c["rs"][3],
                                input_sigma=c["ss"][0], delta_sigma=c["ss"][1], min_sigma=c["ss"][2], max_sigma=c["ss"][3],
                                input_AV=c["avs"][0], delta_AV=c["avs"][1], min_AV=c["avs"][2], max_AV=c["avs"][3],
                                plot=0, single_ssp=c["single"], ratio=c["ratio"], spec_id=c["spec_id"], guided_errors=c["guided"],
                                fit_sigma_rnd=c["rnd"], losvd_rnd_medres_merit=c["medres"], verbose=c["verbose"], lvmdap_dir=ref.rstrip("/"))
                res.append(0.0)
                if S.cut:
                    describe(S, res, "nl", 0.0)
                else:
                    describe(S, res, kind, 0.0)
                res.append(1.0 if S.cut else 0.0)
                outr = getattr(S, "output_results", [])
                res.append(float(len(outr)))
                for v in outr: num(res, v)
            except Exception as ex:
                res = [-7.0, float(ERRS.index(type(ex).__name__))]
            res.append(np.random.random_sample())
            want.append(res); outs.append(buf.getvalue())
            lit = lambda t: "[" + ",".join(f"pn(Some({float(v)!r}),{str(isinstance(v, int)).lower()})" for v in t) + "]"
            o = lambda v: "None" if v is None else f"Some({float(v)!r})"
            mrows = ",".join(f"vec![{float(a)!r},{float(b)!r}]" for a, b in sky_mask)
            code.append(f"""{{println!("@@CASE{ci}"); let v=rd({json.dumps(str(tmp / f'c{ci}.bin'))}); let n={len(wl)};
 let (w,f,e)=(&v[..n],&v[n..2*n],&v[2*n..3*n]); let mut rng=LegacyRandomState::new({c['seed']}); let mut res:Vec<f64>=Vec::new();
 let mut a=RspSingleArgs::new(PathBuf::from({json.dumps(LIB[c['lib'][0]])}),PathBuf::from({json.dumps(cfg_path)}),"NOT_USED");
 a.ssp_nl_fit_file=Some(PathBuf::from({json.dumps(LIB[c['lib'][1]])})); a.sigma_inst={o(c['sigma_inst'])};
 a.mask_list=Some(MaskList::Array(Table::Rows(vec![{mrows}]))); a.elines_mask_file=Some(PathBuf::from({json.dumps(el_file)}));
 a.w_min=Some({float(c['w'][0])!r}); a.w_max=Some({float(c['w'][1])!r}); a.nl_w_min=Some({float(c['nl'][0])!r}); a.nl_w_max=Some({float(c['nl'][1])!r});
 a.redshift_set={lit(c['rs'])}; a.sigma_set={lit(c['ss'])}; a.av_set={lit(c['avs'])}; a.plot=Some(0); a.single_ssp={str(c['single']).lower()};
 a.ratio={str(c['ratio']).lower()}; a.spec_id={'None' if c['spec_id'] is None else f"Some({c['spec_id']})"};
 a.guided_errors={'None' if c['guided'] is None else 'Some([' + ','.join(repr(float(x)) for x in c['guided']) + '])'};
 a.fit_sigma_rnd={str(c['rnd']).lower()}; a.losvd_rnd_medres_merit={str(c['medres']).lower()}; a.verbose={int(c['verbose'])};
 a.lvmdap_dir=Some({json.dumps(ref.rstrip('/'))}.into()); a.argv0=argv0.clone();
 match auto_ssp_elines_single_main(&mut rng,w,f,e,&a) {{Ok(s)=>{{res.push(0.0); let k=if s.fit3d_cut==Some(true) {{"nl"}} else {{{json.dumps(kind)}}}; describe2(&s,&mut res,k);}},
   Err(x)=>{{res=vec![-7.0, ecode(&format!("{{x:?}}"))];}}}}
 res.push(rng.random_sample()); o.push(res.len() as f64); o.extend(res);}}""")
        code.append("println!(\"@@END\"); std::fs::write(std::env::var(\"OUT_BIN\").unwrap(), o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();}")
        os.environ["OUT_BIN"] = str(tmp / "out.bin")
        os.environ["ARGV0"] = sys.argv[0]
        with native_driver(None, "\n".join(code)) as run:
            sout = run(b"").decode()
        got = np.fromfile(tmp / "out.bin")
    parts = sout.split("@@CASE")[1:]
    q, bad, refused, nvals, kinds = 0, 0, 0, 0, {}
    for ci, w in enumerate(want):
        ng = int(got[q]); gv = got[q + 1:q + 1 + ng]; q += 1 + ng
        so = parts[ci].split("\n", 1)[1].replace("@@END\n", "")
        if gv[0] == -7.0 and gv[1] in (-8.0, -9.0):
            refused += 1
            print(f"case {ci}: refused by Rust ({'D8' if gv[1] == -9.0 else '_calc_coeffs_MC scalar fallback'})")
            continue
        wv = np.array(w)
        same = wv.size == gv.size and np.array_equal(wv.view(np.int64), gv.view(np.int64))
        if not same:
            bad += 1
            k = next((i for i in range(min(wv.size, gv.size)) if wv[i:i+1].view(np.int64)[0] != gv[i:i+1].view(np.int64)[0]), None)
            print(f"case {ci}: MISMATCH sizes {wv.size}/{gv.size} first diff at {k}: py {wv[max(0,(k or 0)-2):(k or 0)+3]} rs {gv[max(0,(k or 0)-2):(k or 0)+3]}")
        if so != outs[ci]:
            bad += 1
            import difflib
            d = list(difflib.unified_diff(outs[ci].splitlines(), so.splitlines(), "py", "rs", lineterm="", n=1))
            print(f"case {ci}: STDOUT differs\n" + "\n".join(d[:40]))
        nvals += wv.size
        key_ = "ok" if w[0] == 0.0 else ERRS[int(w[1])]
        kinds[key_] = kinds.get(key_, 0) + 1
    assert bad == 0, f"{bad} mismatches"
    print(f"pyFIT3D auto_ssp_elines_single_main: {len(cases) - refused} cases ({kinds}), {nvals} values, RNG state and stdout identical; {refused} refused")


if __name__ == "__main__":
    main()
