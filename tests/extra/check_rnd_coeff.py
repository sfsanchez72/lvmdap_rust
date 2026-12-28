"""Replay coefficient assignment, link resolution and the fitting history."""
from copy import deepcopy
import json
import sys
from types import MethodType, SimpleNamespace

import numpy as np

from check_rnd_stack import GAS, config, fixtures
from check_wls import native_driver, reference


def main():
    ns = {"np": np, "_MODELS_ELINE_PAR": {"flux": 1}, "copy": deepcopy}
    reference(sys.argv[1], GAS, {"_coeffs_to_models"}, ns, "EmissionLinesRND")
    reference(sys.argv[1], GAS, {"update_fitting"}, ns, "EmissionLines")
    reference(sys.argv[1], "lvmdap/pyFIT3D/common/gas_tools.py",
              {"get_updated_guess", "_set_linkings"}, ns, "ConfigEmissionModel")
    code = ['use lvmdap_rs::{emission_model::EmissionModels, emission_rnd::coeffs_to_models};',
            'use std::io::Write; fn main(){let mut out=std::io::stdout().lock();']
    expected = []
    attempts = 0
    for rows in fixtures():
        if rows[0][2] == 1:
            continue
        for reverse in (False, True):
            text = config(rows)
            if reverse:
                text = text.replace("-2.0 1 -20.0 20.0 -1", "-2.0 1 12.0 -6.0 -1")
            cfg = SimpleNamespace(n_models=len(rows), model_types=[], to_fit=[], links=[],
                                  pars_0=[], pars_1=[], guess=[])
            cfg.get_updated_guess = MethodType(ns["get_updated_guess"], cfg)
            cfg._set_linkings = MethodType(ns["_set_linkings"], cfg)
            lines = text.splitlines()
            for i in range(len(rows)):
                cfg.model_types.append(lines[1+i*10])
                g, mask, lo, hi, links = np.loadtxt(lines[2+i*10:11+i*10]).T
                cfg.guess.append(g)
                cfg.to_fit.append(mask.astype(bool))
                cfg.links.append(links.astype(int))
                cfg.pars_0.append(lo)
                cfg.pars_1.append(hi)
            obj = SimpleNamespace(config=cfg, latest_fit=[g + .25 for g in cfg.guess], fitting_chain=[])
            obj.update_fitting = MethodType(ns["update_fitting"], obj)
            code += [f"let (mut cfg,_,_)=EmissionModels::load_config({json.dumps(text)}).unwrap();",
                     "let mut latest=cfg.guess.clone(); let mut chain=vec![];",
                     "for x in latest.iter_mut().flatten(){*x+=0.25;}"]
            for coeffs in ([], [42.], [-35., 10.], [11., 25., -5., 1., 3.], list(np.arange(6.).tolist())):
                for threshold in (True, False):
                    attempts += 1
                    call = ("coeffs_to_models(&mut cfg,&mut latest,&mut chain,&"
                            f"{coeffs},{str(threshold).lower()})")
                    try:
                        ns["_coeffs_to_models"](obj, np.array(coeffs), threshold)
                    except (IndexError, ValueError):
                        code.append(f"assert!({call}.is_err());")
                    else:
                        expected.append(np.ravel(obj.latest_fit))
                        code += [f"{call}.unwrap(); assert_eq!(chain.last(),Some(&latest));",
                                 "for x in latest.iter().flatten(){out.write_all(&x.to_ne_bytes()).unwrap();}"]
                    code.append(f"assert_eq!(chain.len(),{len(obj.fitting_chain)});")
    with native_driver(None, "\n".join(code)+"}") as run:
        got = np.frombuffer(run(b""), dtype=float)
    np.testing.assert_array_equal(got.view("u8"), np.concatenate(expected).view("u8"))
    print(f"{attempts} coefficient updates matched, {len(expected)} history entries and"
          f" {attempts-len(expected)} rejected shapes")


if __name__ == "__main__":
    main()
