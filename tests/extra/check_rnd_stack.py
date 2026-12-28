"""Compare fitted flux bases with the pinned EmissionLinesRND class."""
import json
import sys
from types import SimpleNamespace

import numpy as np

from check_wls import native_driver, reference

GAS = "lvmdap/pyFIT3D/modelling/gas.py"


def fixtures():
    # kind, fitted columns, flux link, multiplier, centre, sigma
    line = ("eline", [1, 2, 3], -1, -20., 3933.7, 1.2)
    other = ("eline", [1], -1, -20., 3968.5, 1.2)
    fixed = ("eline", [2], -1, -20., 3911., .7)
    zero = ("eline", [1], -1, -20., 3968.5, 0.)
    link = ("eline", [1], 1, .75, 3968.5, 1.2)
    last = ("eline", [1], 0, -.3, 3954.5, 2.)
    poly = ("poly1d", [0, 1, 2, 3, 7], -1, -20., 0., 0.)
    background = ("poly1d", [0], -1, -20., 0., 0.)
    yield from ([line], [line, other, background], [fixed], [zero], [poly], [line, link],
                [fixed, line, link, background], [line, other, last], [poly, line, link],
                [line, fixed, zero, poly], [line, link, last], [link])


def config(rows):
    text = f"0 {len(rows)} .5 .1\n"
    for i, (kind, active, link, ratio, center, sigma) in enumerate(rows):
        text += kind + "\n"
        for j, value in enumerate([center, -2., sigma, 0., 0., 0., 0., 0., 0.]):
            lo, hi = (ratio, 1.) if j == 1 and link != -1 else (-20., 20.)
            text += f"{value} {int(j in active)} {lo} {hi} {link if j == 1 else -1}\n"
    return text


def main():
    ns = reference(sys.argv[1], GAS, {"_eline_model"}, {"np": np, "__c__": 299792.458,
                                                       "_MODELS_ELINE_PAR": {"flux": 1}})
    method = reference(sys.argv[1], GAS, {"_models_flux_stacked"}, ns,
                       "EmissionLinesRND")["_models_flux_stacked"]
    code = ['use lvmdap_rs::{emission_model::EmissionModels, emission_rnd::models_flux_stacked};',
            'use std::io::Write; fn main(){ let mut out=std::io::stdout().lock();']
    expected = []
    for length in (1, 30, 187, 400):
        wave = np.arange(length) * .5 + 3900.
        code.append(f"let w:Vec<f64>=(0..{length}).map(|j| 3900.+j as f64*0.5).collect();")
        for rows in fixtures():
            cfg = SimpleNamespace(n_models=len(rows), model_types=[], to_fit=[], links=[], pars_0=[])
            obj = SimpleNamespace(config=cfg, latest_fit=[], wavelength=wave)
            obj._eline_model = lambda parameters, normed: ns["_eline_model"](parameters, wave, normed)
            for kind, active, link, ratio, center, sigma in rows:
                cfg.model_types.append(kind)
                cfg.to_fit.append(np.isin(np.arange(9), active))
                cfg.links.append([-1, link])
                cfg.pars_0.append([0., ratio])
                obj.latest_fit.append(np.array([center, -2., sigma, 0., 0., 0., 0., 0., 0.]))
            text = json.dumps(config(rows))
            # Use the raw reader: the test supplies latest_fit independently of link resolution.
            code.append(f"let (m,_,_)=EmissionModels::load_config({text}).unwrap();")
            for normed in (False, True):
                call = f"models_flux_stacked(&m,&m.guess,&w,{str(normed).lower()})"
                try:
                    want = method(obj, normed)
                except IndexError:
                    assert rows[0][2] == 1
                    code.append(f"assert!({call}.is_err());")
                    continue
                expected.extend(want)
                code.append(f"let rows={call}.unwrap(); assert_eq!(rows.len(),{len(want)});"
                            "for row in rows { assert_eq!(row.len(),w.len());"
                            "for v in row { out.write_all(&v.to_ne_bytes()).unwrap(); }}")
    with native_driver(None, "\n".join(code)+"}") as run:
        got = np.frombuffer(run(b""), dtype=float)
    want = np.concatenate(expected)
    np.testing.assert_array_equal(got.view("u8"), want.view("u8"))
    print(f"96 model stacks matched including 8 invalid links and {want.size} exact basis samples")


if __name__ == "__main__":
    main()
