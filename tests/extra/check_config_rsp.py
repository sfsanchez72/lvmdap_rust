"""Replay of config.ConfigRSP (gas_fit True/False) and modelling/auto_rsp_tools.ConfigAutoSSP (textually identical to
pyFIT3D ConfigAutoSSP) together with pyFIT3D ConfigAutoSSP against src/auto_ssp.rs, on the inputs of
check_config_auto_ssp.py plus a complete override set (no None) for the gas_fit=False path.

Configs: the shipped _legacy/auto_ssp_LVM.config (9 systems, '../' paths resolved through
lvmdap_dir), an example auto-detect config rewritten to the reference tree, and synthetic files
(int vs float values, short header lines, the optional wave_norm line, a trailing blank line,
existing/missing mask files, a float system count, a short system line), each with and without
redshift/sigma/AV overrides and verbose. Every attribute (with its int/float type), the emission
system configs, error kinds and stdout must match.
"""
import contextlib
import io
import json
import os
import sys
import tempfile
from copy import deepcopy
from os.path import basename, isfile
from pathlib import Path

import numpy as np

from check_lm_fit import namespace
from check_wls import native_driver, reference

KEYS = ['redshift', 'delta_redshift', 'min_redshift', 'max_redshift', 'DV', 'RV', 'DS', 'RS', 'MIN_W', 'MAX_W',
        'sigma', 'delta_sigma', 'min_sigma', 'max_sigma', 'AV', 'delta_AV', 'min_AV', 'max_AV']


def enc(v):
    if v is None: return "None"
    if isinstance(v, (bool, np.bool_)): raise TypeError(v)
    if isinstance(v, (int, np.integer)): return f"i{int(v)}"
    return f"f{float(v)!r}"


def describe(c):
    out = [enc(getattr(c, k, None)) for k in KEYS]
    out += [enc(c.n_systems), enc(c.start_w), enc(c.end_w), enc(c.MIN_DELTA_CHI_SQ), enc(c.MAX_N_ITER), enc(c.CUT_MEDIAN_FLUX),
            repr(float(c.ABS_MIN)), enc(getattr(c, "start_w_peak", None)), enc(getattr(c, "end_w_peak", None)), enc(getattr(c, "wave_norm", None)),
            enc(getattr(c, "w_wave_norm", None)), str(getattr(c, "new_ssp_file", None))]
    for s, sc in zip(c.systems, c.systems_config):
        out += [enc(s['start_w']), enc(s['end_w']), str(s['mask_file']), s['config_file'], enc(s['npoly']), s['mask_poly'],
                enc(s['nmin']), enc(s['nmax']), str(sc.n_models), ",".join(sc.model_types),
                ",".join(repr(float(x)) for g in sc.guess for x in g)]
    return "|".join(out)


def main():
    ref = sys.argv[1]
    g = namespace(ref)
    g.update({"sys": sys, "isfile": isfile, "basename": basename, "copy": deepcopy, "fits": None})
    reference(ref, "lvmdap/pyFIT3D/common/io.py", {"print_verbose"}, g)
    reference(ref, "lvmdap/pyFIT3D/common/auto_ssp_tools.py", {"ConfigAutoSSP"}, g)
    CA = g["ConfigAutoSSP"]
    h = dict(g)
    reference(ref, "lvmdap/modelling/auto_rsp_tools.py", {"ConfigAutoSSP"}, h)
    CA2 = h["ConfigAutoSSP"]
    reference(ref, "lvmdap/config.py", {"ConfigRSP"}, g)
    RSP = g["ConfigRSP"]
    variants = [("pyfit3d", CA, None), ("rsp_tools", CA2, None), ("rsp_gas", RSP, True), ("rsp_nogas", RSP, False)]
    out = io.StringIO()
    code = ["use lvmdap_rs::{auto_ssp::*, gas_output::PyNum}; use std::path::Path;",
            "fn e(v:Option<PyNum>)->String{match v {None=>\"None\".into(), Some(PyNum::Int(i))=>format!(\"i{i}\"), Some(PyNum::Float(x))=>format!(\"f{}\", lvmdap_rs::npcompat::py_repr_f64(x))}}",
            "trait O { fn o(self) -> Option<PyNum>; } impl O for PyNum { fn o(self) -> Option<PyNum> { Some(self) } } impl O for Option<PyNum> { fn o(self) -> Option<PyNum> { self } }",
            "fn opt<T: O>(v: T) -> Option<PyNum> { v.o() }",
            "fn main(){let mut res:Vec<String>=Vec::new();"]
    want = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cfg = Path(ref) / "_examples/m_lvmSCFrame-00006109_STR_0.autodetect.auto_ssp_several.config"
        ex = tmp / "example.config"
        ex.write_text(cfg.read_text().replace(os.path.expanduser("~") + "/sda2/code/python/lvmdap/", ref.rstrip("/") + "/"))
        (tmp / "mask.txt").write_text("6000 6100\n")
        sysline = f"6510 6620 {tmp/'mask.txt'} {ref}/_legacy/Ha_LVM.config 9 none 20 4000\n"
        files = {
            "legacy": (Path(ref) / "_legacy/auto_ssp_LVM.config", ref.rstrip("/")),
            "example": (ex, None),
            "ints": (tmp / "ints.config", None), "wn": (tmp / "wn.config", None), "short": (tmp / "short.config", None),
            "blank": (tmp / "blank.config", None), "nfloat": (tmp / "nfloat.config", None), "sysshort": (tmp / "sysshort.config", None),
        }
        (tmp / "ints.config").write_text("0 2 0 3 10 100 1 1 3800 5500\n3 0 2 6\n0 1 0 2\n1\n" + sysline + "1 1 0\n6588 6760\n")
        (tmp / "wn.config").write_text("0.01 0.002\n3.2 0.0\n0.4\n1\n" + sysline + "0.0001 1 0.00\n6588 6760\n5500 90 new.fits\n")
        (tmp / "short.config").write_text("0.017 0.002 0.0001\n3.2 0.0 1.9 6.5\n0.4 0.1 0.0 2.5\n0\n0.0001 1 2\n6588 6760\n")
        (tmp / "blank.config").write_text("0.017 0.002 0.0001 0.027\n3.2 0.0 1.9 6.5\n0.4 0.1 0.0 2.5\n1\n" + sysline + "0.0001 1 0.00\n6588 6760\n\n")
        (tmp / "nfloat.config").write_text("0.017\n3.2\n0.4\n1.0\n" + sysline)
        (tmp / "sysshort.config").write_text("0.017\n3.2\n0.4\n1\n6510 6620 x\n")
        sets_cases = [(None, None, None, False), ((0.02, None, None, 0.05), (None, 5, None, None), (1.0, 0.1, 0, None), True),
                      ((0.01, 0.001, 0, 0.03), (60, 10, 30, 400), (0.2, 0.1, 0.0, 2), False)]
        for vname, cls, gas in variants:
          for name, (path, ld) in files.items():
            for rs, ss, avs, verbose in sets_cases:
                try:
                    with contextlib.redirect_stdout(out):
                        kw = {} if gas is None else {"gas_fit": gas}
                        c = cls(str(path), redshift_set=rs, sigma_set=ss, AV_set=avs, verbose=verbose, lvmdap_dir=ld, **kw)
                    want.append(describe(c))
                except (IndexError, TypeError, SyntaxError, NameError, AttributeError) as ex_:
                    want.append(f"ERR {type(ex_).__name__}")
                lit = lambda st: "None" if st is None else "Some([" + ",".join(
                    "None" if v is None else (f"Some(PyNum::Int({v}))" if isinstance(v, int) else f"Some(PyNum::Float({float(v)!r}))") for v in st) + "])"
                ctor = "ConfigAutoSsp::new" if gas is None else "ConfigRsp::new"
                gasarg = "" if gas is None else f"{str(gas).lower()},"
                code.append(f"res.push(match {ctor}(Path::new({json.dumps(str(path))}),[{lit(rs)},{lit(ss)},{lit(avs)}],{str(verbose).lower()},{gasarg}"
                            f"{'None' if ld is None else 'Some(' + json.dumps(ld) + ')'}) {{"
                            "Ok(c)=>{let mut o:Vec<String>=c.keys.iter().map(|k| e(*k)).collect();"
                            "for v in [Some(c.n_systems),Some(c.start_w),Some(c.end_w),Some(c.min_delta_chi_sq),Some(c.max_n_iter),Some(c.cut_median_flux)] {o.push(e(v));}"
                            "o.push(lvmdap_rs::npcompat::py_repr_f64(c.abs_min)); for v in [opt(c.start_w_peak),opt(c.end_w_peak),c.wave_norm,c.w_wave_norm] {o.push(e(v));}"
                            "o.push(c.new_ssp_file.clone().unwrap_or(\"None\".into()));"
                            "for (s,sc) in c.systems.iter().zip(&c.systems_config) {o.push(e(Some(s.start_w))); o.push(e(Some(s.end_w))); o.push(s.mask_file.clone().unwrap_or(\"None\".into()));"
                            "o.push(s.config_file.clone()); o.push(e(Some(s.npoly))); o.push(s.mask_poly.clone()); o.push(e(Some(s.nmin))); o.push(e(Some(s.nmax)));"
                            "o.push(sc.types.len().to_string()); o.push(sc.types.join(\",\")); o.push(sc.guess.iter().flatten().map(|x| lvmdap_rs::npcompat::py_repr_f64(*x)).collect::<Vec<_>>().join(\",\"));}"
                            "o.join(\"|\")}, Err(AutoSspError::Index)=>\"ERR IndexError\".into(), Err(AutoSspError::Attribute(_))=>\"ERR AttributeError\".into(), Err(AutoSspError::Eval(m)) if m.contains(\"TypeError\")=>\"ERR TypeError\".into(), Err(x)=>format!(\"ERR {x:?}\")});")
        code.append("std::fs::write(std::env::var(\"OUT_TXT\").unwrap(), res.join(\"\\n\")).unwrap();}")
        os.environ["OUT_TXT"] = str(tmp / "res")
        with native_driver(None, "\n".join(code)) as run:
            sout = run(b"").decode()
        got = (tmp / "res").read_text().split("\n")
    assert len(got) == len(want)
    for a, b in zip(want, got):
        assert a == b, (a[:400], b[:400])
    assert sout == out.getvalue(), (sout[:300], out.getvalue()[:300])
    kinds = sum(w.startswith("ERR") for w in want)
    print(f"ConfigRSP (gas_fit on/off), auto_rsp_tools.ConfigAutoSSP and pyFIT3D ConfigAutoSSP: {len(want)} loads ({kinds} identical errors) with identical attributes, types, systems and stdout ({len(sout)} chars)")


if __name__ == "__main__":
    main()
