"""Replay of pyFIT3D auto_ssp_elines_rnd_rss and auto_ssp_elines_rnd_rss_main, and their lvmdap.modelling.auto_rsp_tools
copies (NameError for the first fibre: auto_ssp_elines_single_main is undefined there), (src/synthesis.rs) on RSS frames
built from real LVM fibres (float64, cut to the SSP coverage), with the real pyFIT3D SSP libraries and
time.time() pinned in pyFIT3D io.

The reference cannot complete. For the first fibre, output_coeffs_MC(write_header=True) calls print_verbose(...,
file=), so every run ends with that TypeError after the first fit and its elines output; an empty RSS ends
with the transpose ValueError. Compared: stdout, the exception class, the next np.random draw, and every file in
the per-side working directory (bytes). float32 frames are refused by Rust (the reference keeps float32
arithmetic), and are counted.
"""
import contextlib, io, json, os, sys, tempfile, types, warnings
from pathlib import Path
import numpy as np
from astropy.io import fits
from check_wls import native_driver
from check_stpopsynt_fit import LIB, ERRS
from check_auto_ssp_spec import NOW, files, import_auto_rsp_tools

RUST_HEAD = r"""
use lvmdap_rs::{synthesis::*, pyio::Table, gas_output::PyNum, rng::LegacyRandomState}; use std::path::{Path,PathBuf};
fn ecode(m:&str)->f64{ for (i,k) in ["ValueError","TypeError","IndexError","AttributeError","UnboundLocalError","LinAlgError","KeyError","NameError"].iter().enumerate() { if m.contains(k) {return i as f64;} } if m.contains("float32 RSS") {return -9.0;} if m.contains("out_coeffs replaced") {return -8.0;} if m.starts_with("Value(") {return 0.0;} eprintln!("{m}"); 99.0 }
fn pn(v:Option<f64>, int:bool)->Option<PyNum>{ v.map(|x| if int {PyNum::Int(x as i64)} else {PyNum::Float(x)}) }
fn rd(p:&str)->Vec<f64>{std::fs::read(p).unwrap().chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect()}
"""


def main():
    ref = sys.argv[1]
    sys.path.insert(0, ref)
    import lvmdap.pyFIT3D.common.io as pio
    pio.time = types.SimpleNamespace(time=lambda: NOW)
    from lvmdap.pyFIT3D.common.auto_ssp_tools import auto_ssp_elines_rnd_rss, auto_ssp_elines_rnd_rss_main
    art = import_auto_rsp_tools(ref)
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    F = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    E = np.asarray(fits.getdata(data / "e_m_lvmSCFrame-00006109.fits"), float)
    wl0 = 3600.0 + 0.5 * np.arange(F.shape[1])
    keep = wl0 <= 6950.0
    wl = wl0[keep]
    Fk, Ek = F[:, keep].copy(), E[:, keep].copy()
    bad = ~(np.isfinite(Fk) & np.isfinite(Ek)); Fk[bad] = 0.0; Ek[bad] = 1.0
    lvm_cfg = (Path(ref) / "_legacy/auto_ssp_LVM.config").read_text().splitlines()
    el_file = str(Path(ref) / "_legacy/emission_lines_strong.LVM")
    sky_mask = np.loadtxt(Path(ref) / "_legacy/mask_bands_LVM_sky.txt", ndmin=2)
    rs, ss, avs = (0.0, 0.00005, -0.0003, 0.0003), (1, 5, 0.1, 30), (0, 0.1, 0.0, 2.5)
    P = dict(kind="rss", err=False, guided=False, f32=False, seed=4321, nfib=2, verbose=False, gsig=False)
    cases = [dict(P), dict(P, err=True, seed=None), dict(P, guided=True, seed=11), dict(P, f32=True, seed=12),
             dict(P, kind="main", verbose=True, gsig=True, seed=13), dict(P, kind="main", guided=True, verbose=True, seed=14),
             dict(P, kind="main", nfib=0, seed=15), dict(P, mod="lvmdap", verbose=True, seed=16),
             dict(P, mod="lvmdap", kind="main", guided=True, verbose=True, seed=17), dict(P, mod="lvmdap", kind="main", nfib=0, seed=18)]
    sys.argv[0] = "/usr/local/bin/auto_ssp_elines_rnd_rss.py"
    want, outs, pyfiles = [], [], []
    code = [RUST_HEAD, "fn main(){let mut o:Vec<f64>=Vec::new(); let root=std::env::var(\"RS_ROOT\").unwrap();"]
    warnings.simplefilter("ignore")
    cwd0 = os.getcwd()
    kw_sets = dict(input_redshift=rs[0], delta_redshift=rs[1], min_redshift=rs[2], max_redshift=rs[3], input_sigma=ss[0], delta_sigma=ss[1],
                   min_sigma=ss[2], max_sigma=ss[3], input_AV=avs[0], delta_AV=avs[1], min_AV=avs[2], max_AV=avs[3])
    lit = lambda t: "[" + ",".join(f"pn(Some({float(v)!r}),{str(isinstance(v, int)).lower()})" for v in t) + "]"
    mrows = ",".join(f"vec![{float(a)!r},{float(b)!r}]" for a, b in sky_mask)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        systems = [l for l in lvm_cfg[4:4 + int(lvm_cfg[3])] if float(l.split()[0]) < 7000]
        cfg_path = str(tmp / "auto_ssp_LVM_optical.config")
        Path(cfg_path).write_text("\n".join(lvm_cfg[:3] + [str(len(systems))] + systems + lvm_cfg[4 + int(lvm_cfg[3]):]) + "\n")
        gcsv = tmp / "guided.csv"
        rows = ["#id,a,b,c,d,AV,eAV,z,ez,sigma,esigma"] + [f"{i},0,0,0,0,{0.1 + 0.05 * i},{0.02},{0.0001 * i},{1e-5},{2.0 + i},{0.5}" for i in range(2)]
        gcsv.write_text("\n".join(rows) + "\n")
        for ci, c in enumerate(cases):
            for side in ("py", "rs"): (tmp / f"{side}{ci}").mkdir()
            fl, el = Fk[:c["nfib"]], Ek[:c["nfib"]]
            buf = io.StringIO()
            np.random.seed(999)
            try:
                if c["kind"] == "rss":
                    dt = np.float32 if c["f32"] else np.float64
                    spec = tmp / f"rss{ci}.fits"; errf = tmp / f"err{ci}.fits"
                    h = fits.Header(); h["CRVAL1"] = 3600.0; h["CDELT1"] = 0.5
                    fits.PrimaryHDU(fl.astype(dt), header=h).writeto(spec)
                    if c["guided"]:
                        fits.PrimaryHDU(np.stack([fl[0], fl[0] * 0.9, fl[0] * 0.1]).astype(dt), header=h).writeto(spec, overwrite=True)
                    fits.PrimaryHDU(el.astype(dt), header=h).writeto(errf)
                    os.chdir(tmp / f"py{ci}")
                    with contextlib.redirect_stdout(buf), np.errstate(all="ignore"):
                        (art.auto_ssp_elines_rnd_rss if c.get("mod") else auto_ssp_elines_rnd_rss)(str(spec), LIB["156"], "out.txt", cfg_path, plot=0, error_file=str(errf) if c["err"] else None,
                                                ssp_nl_fit_file=LIB["3"], sigma_inst=1.0, mask_list=sky_mask, w_min=3700, w_max=6900, nl_w_min=3750,
                                                nl_w_max=4700, elines_mask_file=el_file, seed=c["seed"], guided_nl_file=str(gcsv) if c["guided"] else None,
                                                lvmdap_dir=ref.rstrip("/"), **kw_sets, **({"verbose": c["verbose"]} if c.get("mod") else {}))
                else:
                    os.chdir(tmp / f"py{ci}")
                    ig = ige = None
                    if c["guided"]:
                        ig = (np.array([1e-4, 2e-4]), np.array([2.0, 3.0]), np.array([0.1, 0.2])); ige = (np.array([1e-5] * 2), np.array([0.5] * 2), np.array([0.02] * 2))
                    with open("elines_out.txt", "w") as e1, open("coeffs_out.txt", "w") as e2, open("out.txt", "w") as e3, \
                            contextlib.redirect_stdout(buf), np.errstate(all="ignore"):
                        (art.auto_ssp_elines_rnd_rss_main if c.get("mod") else auto_ssp_elines_rnd_rss_main)(wl, fl, el, (e1, e2, e3), LIB["156"], cfg_path, "out.txt", ssp_nl_fit_file=LIB["3"], sigma_inst=1.0,
                                                     mask_list=sky_mask, elines_mask_file=el_file, w_min=3700, w_max=6900, nl_w_min=3750, nl_w_max=4700,
                                                     plot=0, is_guided_sigma=c["gsig"], input_guided=ig, input_guided_errors=ige, verbose=c["verbose"],
                                                     lvmdap_dir=ref.rstrip("/"), **kw_sets)
                res = [0.0]
            except Exception as ex:
                res = [-7.0, float(ERRS.index(type(ex).__name__))]
            finally:
                os.chdir(cwd0)
            res.append(np.random.random_sample())
            want.append(res); outs.append(buf.getvalue()); pyfiles.append(files(tmp / f"py{ci}"))
            common = f"""a.sigma_inst=Some(1.0); a.mask_list=Some(MaskList::Array(Table::Rows(vec![{mrows}]))); a.elines_mask_file=Some(PathBuf::from({json.dumps(el_file)}));
 a.w_min=Some(3700.0); a.w_max=Some(6900.0); a.nl_w_min=Some(3750.0); a.nl_w_max=Some(4700.0); a.redshift_set={lit(rs)}; a.sigma_set={lit(ss)}; a.av_set={lit(avs)};
 a.plot=Some(0); a.lvmdap_dir=Some({json.dumps(ref.rstrip('/'))}.into()); a.argv0="/usr/local/bin/auto_ssp_elines_rnd_rss.py".into();"""
            if c["kind"] == "rss":
                call = f"""let mut a=SspRssArgs{{spec_file:PathBuf::from({json.dumps(str(spec))}), ssp_file:PathBuf::from({json.dumps(LIB['156'])}), out_file:"out.txt".into(),
 config_file:PathBuf::from({json.dumps(cfg_path)}), plot:None, error_file:{f'Some(PathBuf::from({json.dumps(str(errf))}))' if c['err'] else 'None'},
 ssp_nl_fit_file:Some(PathBuf::from({json.dumps(LIB['3'])})), sigma_inst:None, mask_list:None, min:None, max:None, w_min:None, w_max:None, nl_w_min:None, nl_w_max:None,
 elines_mask_file:None, redshift_set:[None;4], sigma_set:[None;4], av_set:[None;4], seed:{'None' if c['seed'] is None else f"Some({c['seed']})"}, is_guided_sigma:false, ratio:None,
 guided_nl_file:{f'Some(PathBuf::from({json.dumps(str(gcsv))}))' if c['guided'] else 'None'}, lvmdap_dir:None, argv0:String::new(), verbose:{int(c['verbose'])}}};
 {common}
 let r={'auto_rsp_tools_' if c.get('mod') else ''}auto_ssp_elines_rnd_rss(&mut rng,&a,{NOW!r});"""
            else:
                np.r_[wl, fl.ravel(), el.ravel()].tofile(tmp / f"m{ci}.bin")
                g = "None"
                if c["guided"]:
                    g = "Some(&([vec![1e-4,2e-4],vec![2.0,3.0],vec![0.1,0.2]],[vec![1e-5,1e-5],vec![0.5,0.5],vec![0.02,0.02]]))"
                call = f"""let v=rd({json.dumps(str(tmp / f'm{ci}.bin'))}); let n={wl.size}; let nf={c['nfib']};
 let rows=|o:usize| -> Vec<Vec<f64>> {{(0..nf).map(|k| v[o+k*n..o+(k+1)*n].to_vec()).collect()}}; let (fr,er)=(rows(n),rows(n+nf*n));
 for f in ["elines_out.txt","coeffs_out.txt","out.txt"] {{std::fs::File::create(f).unwrap();}}
 let mut a=RspSingleArgs::new(PathBuf::from({json.dumps(LIB['156'])}),PathBuf::from({json.dumps(cfg_path)}),"out.txt");
 a.ssp_nl_fit_file=Some(PathBuf::from({json.dumps(LIB['3'])})); a.is_guided_sigma={str(c['gsig']).lower()}; a.verbose={int(c['verbose'])};
 {common}
 let r={'auto_rsp_tools_' if c.get('mod') else ''}auto_ssp_elines_rnd_rss_main(&mut rng,&v[..n],&fr,&er,[Path::new("elines_out.txt"),Path::new("coeffs_out.txt"),Path::new("out.txt")],&a,{g});"""
            code.append(f"""{{println!("@@CASE{ci}"); std::env::set_current_dir(format!("{{root}}/rs{ci}")).unwrap();
 let mut rng=LegacyRandomState::new(999); let mut res:Vec<f64>=Vec::new();
 {call}
 match r {{Ok(_)=>res.push(0.0), Err(x)=>{{res=vec![-7.0, ecode(&format!("{{x:?}}"))];}}}}
 res.push(rng.random_sample()); o.push(res.len() as f64); o.extend(res);}}""")
        code.append("println!(\"@@END\"); std::fs::write(std::env::var(\"OUT_BIN\").unwrap(), o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();}")
        os.environ["OUT_BIN"] = str(tmp / "out.bin")
        os.environ["RS_ROOT"] = str(tmp)
        with native_driver(None, "\n".join(code)) as run:
            sout = run(b"").decode()
        got = np.fromfile(tmp / "out.bin")
        rsfiles = [files(tmp / f"rs{ci}") for ci in range(len(cases))]
    parts = sout.split("@@CASE")[1:]
    q, bad, refused, nfiles, kinds = 0, 0, 0, 0, {}
    for ci, w in enumerate(want):
        ng = int(got[q]); gv = got[q + 1:q + 1 + ng]; q += 1 + ng
        so = parts[ci].split("\n", 1)[1].replace("@@END\n", "")
        if gv[0] == -7.0 and gv[1] in (-8.0, -9.0):
            refused += 1; print(f"case {ci}: refused by Rust ({'float32 RSS' if gv[1] == -9.0 else 'scalar fallback'}; py {ERRS[int(w[1])] if w[0] == -7.0 else 'ok'})"); continue
        wv = np.array(w)
        if not (wv.size == gv.size and np.array_equal(wv.view(np.int64), gv.view(np.int64))):
            bad += 1; print(f"case {ci}: MISMATCH py {wv} rs {gv}")
        if so != outs[ci]:
            bad += 1
            import difflib
            print(f"case {ci}: STDOUT differs\n" + "\n".join(list(difflib.unified_diff(outs[ci].splitlines(), so.splitlines(), "py", "rs", lineterm="", n=1))[:30]))
        if pyfiles[ci].keys() != rsfiles[ci].keys():
            bad += 1; print(f"case {ci}: FILES py {sorted(pyfiles[ci])} rs {sorted(rsfiles[ci])}")
        else:
            for k in pyfiles[ci]:
                if pyfiles[ci][k] != rsfiles[ci][k]:
                    bad += 1; print(f"case {ci}: file {k} differs ({len(pyfiles[ci][k])}/{len(rsfiles[ci][k])} bytes)")
            nfiles += len(pyfiles[ci])
        key_ = "ok" if w[0] == 0.0 else ERRS[int(w[1])]
        kinds[key_] = kinds.get(key_, 0) + 1
    assert bad == 0, f"{bad} mismatches"
    print(f"pyFIT3D + auto_rsp_tools auto_ssp_elines_rnd_rss/_rss_main: {len(cases) - refused} cases ({kinds}), {nfiles} files byte-identical, "
          f"RNG state and stdout identical; {refused} refused")


if __name__ == "__main__":
    main()
