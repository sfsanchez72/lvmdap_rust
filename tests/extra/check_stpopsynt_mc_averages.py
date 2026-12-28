"""Replay of pyFIT3D StPopSynt._MC_averages (src/stpopsynt.rs::mc_averages) on the three real pyFIT3D SSP
libraries (self.models = SSPModels from the reference).

Coefficient sets: Dirichlet draws, sparse, a single non-zero model, all-zero sigma, and all-zero coefficients
(get_tZ_from_coeffs int zeros, NaN norm). Every attribute set is compared bit for bit, including its int/float
type."""
import os
import json, sys, types, warnings
import numpy as np
from check_wls import native_driver
LIBS = [os.path.expanduser("~") + "/sda2/code/python/pyFIT3D.local/ancillary_data/gsd01_156.fits",
        os.path.expanduser("~") + "/sda2/code/python/pyFIT3D.local/ancillary_data/gsd01_3.fits",
        os.path.expanduser("~") + "/sda2/code/python/pyFIT3D.local/ancillary_data/miles_3_solar.fits"]
ATTR = ["mass_to_light", "age_min", "met_min", "AV_min", "age_min_mass", "met_min_mass", "AV_min_mass", "e_age_min", "e_met_min",
        "e_AV_min", "e_age_min_mass", "e_met_min_mass", "e_AV_min_mass"]


def enc(v):
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool): return f"i{int(v)}"
    return "f%x" % np.float64(v).view(np.uint64)


def arr(a):
    return "vec![" + ",".join(repr(float(x)) for x in a) + "]"


def main():
    ref = sys.argv[1]
    sys.path.insert(0, ref)
    from lvmdap.pyFIT3D.modelling.stellar import SSPModels, StPopSynt
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(3043)
    code = ["use lvmdap_rs::{stpopsynt::*, fit3d_ssp::Fit3dSspModels, gas_output::PyNum}; use std::path::Path;",
            "fn e(v:PyNum)->String{match v {PyNum::Int(i)=>format!(\"i{i}\"), PyNum::Float(x)=>format!(\"f{:x}\", x.to_bits())}}",
            "fn f(x:f64)->String{format!(\"f{:x}\", x.to_bits())}",
            "fn main(){ let mut out=String::new();"]
    want = []
    for li, lib in enumerate(LIBS):
        m = SSPModels(lib)
        n = m.n_models
        code.append(f"let m{li}=Fit3dSspModels::new(Path::new({json.dumps(lib)})).unwrap();")
        for case in range(7):
            c = rng.dirichlet(np.full(n, 0.5)) * rng.uniform(0.5, 3)
            if case == 1: c[rng.random(n) < 0.6] = 0.0
            if case == 2: c[:] = 0.0; c[rng.integers(n)] = 1.7
            if case == 3: c[:] = 0.0
            sig = np.abs(rng.normal(0, 0.05, n)) * (case != 4)
            av = [0.37, 0.0, 1.25, 0.5, 2.0, -0.1, 0.8][case]
            ns = types.SimpleNamespace(models=m, coeffs_input_MC=c, coeffs_ssp_MC=c, coeffs_ssp_MC_rms=sig, orig_best_coeffs=c * 0.9, best_AV=av)
            StPopSynt._MC_averages(ns)
            want.append("|".join([",".join("%x" % v for v in np.asarray(ns.final_AV).view(np.uint64))] + [enc(getattr(ns, a)) for a in ATTR]))
            code.append(f"{{let r=mc_averages(&m{li},&{arr(c)},&{arr(sig)},{av!r});"
                        "let mut o=vec![r.final_av.iter().map(|x| format!(\"{:x}\", x.to_bits())).collect::<Vec<_>>().join(\",\"), e(r.mass_to_light), e(r.age_min), e(r.met_min), f(r.av_min),"
                        "f(r.age_min_mass), f(r.met_min_mass), f(r.av_min_mass), f(r.e_age_min), f(r.e_met_min), f(r.e_av_min), f(r.e_age_min_mass), f(r.e_met_min_mass), f(r.e_av_min_mass)];"
                        "out += &o.join(\"|\"); o.clear(); out.push('\\0');}")
    code.append("print!(\"{out}\"); }")
    with native_driver(None, "\n".join(code)) as run:
        got = run(b"").decode().split("\0")[:-1]
    assert len(got) == len(want)
    for i, (a, b) in enumerate(zip(want, got)):
        if a != b:
            for j, (x, y) in enumerate(zip(a.split("|"), b.split("|"))):
                if x != y: print("MISMATCH", i, (["final_AV"] + ATTR)[j], x[:80], y[:80])
            sys.exit(1)
    print(f"StPopSynt._MC_averages: {len(want)} states on 3 real pyFIT3D SSP libraries, all 14 attributes bitwise identical with types")


if __name__ == "__main__":
    main()
