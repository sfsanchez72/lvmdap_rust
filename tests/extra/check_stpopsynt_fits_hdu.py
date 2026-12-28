"""Replay of pyFIT3D StPopSynt.output_fits_hdu (src/stpopsynt.rs) against the pinned method.

Inputs:
- spectra built from real binned SFrame fibres;
- all four gas_model_NP / gas_model_PM flag combinations;
- time.time() pinned in pyFIT3D io.

Python's writeto of the returned (header-updated) HDUList must be byte-identical to the Rust bytes, and the
resulting output_spectra_list must match bit for bit."""
import glob, json, os, sys, tempfile, types
from pathlib import Path
import numpy as np
from astropy.io import fits
from check_wls import native_driver
ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"


def arr(a):
    return "vec![" + ",".join(repr(float(x)) for x in np.ravel(a)) + "]"


def main():
    ref = sys.argv[1]
    sys.path.insert(0, ref)
    import lvmdap.pyFIT3D.common.io as pio
    import lvmdap.pyFIT3D.modelling.stellar as st
    from lvmdap.pyFIT3D.modelling.stellar import StPopSynt
    clock = types.SimpleNamespace(now=0.0)
    pio.time = types.SimpleNamespace(time=lambda: clock.now)
    st.sys = types.SimpleNamespace(argv=["lvm-dap"])
    f = sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits")))[3]
    with fits.open(f) as h:
        F = np.nan_to_num(np.asarray(h["FLUX"].data, float))[:4, 2000:3200] * 1e16; wave = np.asarray(h["WAVE"].data, float)[2000:3200]
    rng = np.random.default_rng(3591)
    tmp = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
    code = ["use lvmdap_rs::stpopsynt::*;", "fn main(){ let mut out=String::new();",
            "let bits=|v:&[f64]| v.iter().map(|x| format!(\"{:x}\", x.to_bits())).collect::<Vec<_>>().join(\",\");"]
    want, k = [], 0
    for j in range(4):
        orig = F[j]; ssp = orig * rng.uniform(0.95, 1.05, orig.size); joint = ssp + np.abs(rng.normal(0, 0.1, orig.size))
        s = {"raw_wave": wave, "orig_flux_ratio": orig, "model_ssp_min": ssp, "model_joint": joint, "res_ssp_no_corr": orig - ssp,
             "gas_model_NP": joint - ssp, "raw_model_elines": (joint - ssp) * 0.9}
        for np_f, pm_f in [(True, True), (False, False), (True, False), (False, True)]:
            k += 1
            clock.now = 1766400000.5 + k
            ns = types.SimpleNamespace(spectra=s, output_spectra_list=None)
            hdu = StPopSynt.output_fits_hdu(ns, gas_model_NP=np_f, gas_model_PM=pm_f)
            p = tmp / f"py_{k}.fits"; hdu.writeto(p)
            want.append(p.read_bytes().hex() + "|" + ";".join(",".join("%x" % v for v in np.asarray(x, float).view(np.uint64)) for x in ns.output_spectra_list))
            base = [orig, ssp, joint, orig - ssp, orig - joint, orig - (joint - ssp)]
            code.append("{let b:[Vec<f64>;6]=[" + ",".join(arr(x) for x in base) + f"]; let gnp={arr(s['gas_model_NP'])}; let rme={arr(s['raw_model_elines'])}; let w={arr(wave)};"
                        f"let (bytes,l)=output_fits_hdu(&b,Some(&gnp),Some(&rme),{str(np_f).lower()},{str(pm_f).lower()},&w,\"lvm-dap\",\"pyPipe3D v1.1.5\",{clock.now!r}).unwrap();"
                        "out += &bytes.iter().map(|x| format!(\"{:02x}\", x)).collect::<String>(); out.push('|');"
                        "out += &l.iter().map(|v| bits(v)).collect::<Vec<_>>().join(\";\"); out.push('\\0');}")
    code.append("print!(\"{out}\"); }")
    with native_driver(None, "\n".join(code)) as run:
        got = run(b"").decode().split("\0")[:-1]
    assert len(got) == len(want)
    for i, (a, b) in enumerate(zip(want, got)):
        if a != b:
            ha, hb = bytes.fromhex(a.split("|")[0]), bytes.fromhex(b.split("|")[0])
            print("MISMATCH", i, ha[:2880 * 2].decode("latin1")[:1600], "\n----\n", hb[:2880 * 2].decode("latin1")[:1600]); sys.exit(1)
    print(f"StPopSynt.output_fits_hdu: {len(want)} calls (4 real fibres x 4 flag combinations), HDUList bytes and spectra list identical")


if __name__ == "__main__":
    main()
