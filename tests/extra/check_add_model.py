"""Replay production-width add_model sequences using the hash-checked Python class."""
import ast
from copy import deepcopy as copy
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

root = Path(__file__).resolve().parents[2]
module = "lvmdap/pyFIT3D/common/gas_tools.py"
source = (Path(sys.argv[1]) / module).read_bytes()
assert hashlib.sha256(source).hexdigest() in next(r for r in (root / "port/modules.tsv").read_text().splitlines()
                                                  if r.startswith(module + "\t"))
cls = next(n for n in ast.parse(source).body if getattr(n, "name", "") == "ConfigEmissionModel")
names = {"__init__", "add_model", "_correct_guess", "_set_linkings", "get_tofit", "vectorize_pars", "update_ranges", "get_updated_guess", "randomize_guess", "check_par_fit", "_load"}
cls.body = [n for n in cls.body if getattr(n, "name", "") in names]
__n_models_params__ = 9
_EL_MODELS = {"eline": dict(central_wavelength=0, flux=1, sigma=2, v0=3), "poly1d": {}}
exec(compile(ast.Module(body=[cls], type_ignores=[]), module, "exec"))
model = ConfigEmissionModel()
rng = np.random.default_rng(294)
def vec(a):
    def rust(x):
        if isinstance(x, np.floating):
            return f"f64::from_bits({x.view(np.uint64)}u64)"
        return str(x).lower()
    return "vec![" + ",".join(map(rust, a)) + "]"

lines = ["let mut m = emission_model::EmissionModels::default();",
         f"assert_eq!((m.chi_goal,m.chi_step), ({model.chi_goal}, {model.chi_step}));",
         "assert!(m.filename.is_none() && m.boundaries.is_none() && !m.verbose);"]
blank = ConfigEmissionModel(None, 0.07, 0.006, True)
lines += ["let blank = emission_model::EmissionModels::new(None, 0.07, 0.006, true).unwrap();",
          f"assert_eq!((blank.chi_goal,blank.chi_step), ({blank.chi_goal}, {blank.chi_step}));",
          "assert!(blank.verbose && blank.guess.is_empty() && blank.boundaries.is_none());"]
for i in range(12):
    kind = "poly1d" if i % 3 == 2 else "eline"
    guess, lo, hi = rng.normal(size=(3, 9))
    fit = rng.random(9) < .8
    links = np.full(9, -1)
    if i:
        links[3] = 1
        hi[3] = i % 2
    n = 9 if i % 2 else 6
    lines += [f"let mut g = {vec(guess)};",
              f'm.add_model("{kind}", &mut g, {vec(fit)}, {vec(lo)}, {vec(hi)}, {vec(links)}, {n}).unwrap();']
    model.add_model(kind, guess, fit, lo, hi, links, n)
    for expr, expected in [("&g", guess), ("&m.boundaries.as_ref().unwrap().0", model.boundaries[0]),
                           ("&m.boundaries.as_ref().unwrap().1", model.boundaries[1]),
                           *[(f"&m.guess[{j}]", g) for j, g in enumerate(model.guess)]]:
        lines.append(f"assert_eq!(bits({expr}), bits(&{vec(expected)}));")
    lines.append(f"assert_eq!(m.free,{model.n_free_param}); assert_eq!(m.ea[{i}].len(),{n});")
    fields = list(model._EL_MODELS[kind])
    lines.append('assert_eq!(m.fields.iter().find(|x| x.0=="'+kind+'").unwrap().1, vec!['+
                 ','.join('"'+k+'"' for k in fields)+']);')
for k in range(24):
    lo = rng.normal(size=(k % 13, 9)) if k % 4 in (1, 3) else None
    hi = rng.normal(size=(12 - k % 13, 9)) if k % 4 in (2, 3) else None
    def optional(a):
        return "None" if a is None else "Some(&[" + ",".join(map(vec, a)) + "])"
    model.update_ranges(lo, hi)
    lines.append(f"m.update_ranges({optional(lo)}, {optional(hi)}).unwrap();")
    for field, values in [("lower", model.pars_0), ("upper", model.pars_1)]:
        for j, row in enumerate(values):
            lines.append(f"assert_eq!(bits(&m.{field}[{j}]), bits(&{vec(row)}));")
    for j, boundary in enumerate(model.boundaries):
        lines.append(f"assert_eq!(bits(&m.boundaries.as_ref().unwrap().{j}), bits(&{vec(boundary)}));")
for k in range(8):
    values = [rng.normal(size=(1 if k % 2 else len(row))) for row in model.get_tofit()]
    placeholder = None if k % 4 < 2 else rng.normal(size=(12, 9))
    inplace = bool(k % 2)
    expected = model.get_updated_guess(values, placeholder, inplace)
    lines.append("let updated = m.get_updated_guess(&[" + ",".join(map(vec, values)) +
                 "], " + optional(placeholder) + ", " + str(inplace).lower() + ").unwrap();")
    for expr, rows in [("updated", expected), ("m.guess", model.guess)]:
        for j, row in enumerate(rows):
            lines.append(f"assert_eq!(bits(&{expr}[{j}]), bits(&{vec(row)}));")
np.random.seed(423)
lines.append("let mut random = rng::LegacyRandomState::new(423);")
for k in range(8):
    supplied = [r.copy() for r in model.guess[:k]] if k % 2 else None
    if supplied is None:
        arg = "None"
    else:
        lines.append("let mut supplied = vec![" + ",".join(map(vec, supplied)) + "];")
        arg = "Some(&mut supplied)"
    expected = model.randomize_guess(supplied)
    lines.append(f"let draw = m.randomize_guess({arg}, &mut random).unwrap();")
    for j, row in enumerate(expected):
        lines.append(f"assert_eq!(bits(&draw[{j}]), bits(&{vec(row)}));")
        if supplied is not None:
            lines.append(f"assert_eq!(bits(&supplied[{j}]), bits(&draw[{j}]));")
    lines.append(f"assert_eq!(random.random_sample().to_bits(), {np.float64(np.random.rand()).view(np.uint64)}u64);")
for kind in ("eline", "poly1d", "unknown"):
    for index in range(-10, 10):
        call = f'm.check_par_fit("{kind}", {index})'
        try:
            expected = model.check_par_fit(kind, index)
        except IndexError:
            lines.append(f"assert!({call}.is_err());")
        else:
            lines.append(f"assert_eq!({call}.unwrap(), {str(expected).lower()});")
import json
import warnings
for count in (0, 1, 2, 3):
    text = f"0 {count} .125 1e-3\n"
    for i in range(count):
        text += ("eline" if i % 2 == 0 else "poly1d") + "\n# data\n"
        for j in range(9):
            text += f"{i+j}.25 {j%3} -0.0 {j} {-1 if i == 0 else 1} # parameter\n"
    with tempfile.NamedTemporaryFile(mode="w") as cfg:
        cfg.write(text)
        cfg.flush()
        m = ConfigEmissionModel()
        m._filename = cfg.name
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            m._load()
    lines.append(f"let (loaded, goal, step) = emission_model::EmissionModels::load_config({json.dumps(text)}).unwrap();")
    lines.append(f"assert_eq!(goal, {m.chi_goal}); assert_eq!(step, {m.chi_step}); assert_eq!(loaded.free,{m.n_free_param});")
    for j, kind in enumerate(m.model_types):
        lines.append(f'assert_eq!(loaded.types[{j}],"{kind}");')
        for field, rows in [("guess",m.guess), ("lower",m.pars_0), ("upper",m.pars_1), ("ea",m.ea)]:
            lines.append(f"assert_eq!(bits(&loaded.{field}[{j}]), bits(&{vec(rows[j])}));")
        for field, rows in [("links",m.links),("to_fit",m.to_fit)]:
            lines.append(f"assert_eq!(loaded.{field}[{j}],{vec(rows[j])});")
with tempfile.TemporaryDirectory() as tmp:
    # Constructor must resolve forward links only after clamping their targets.
    for count in (0, 1, 2, 3, 5):
        text = f"0 {count} 0.00075 0.004\n"
        for i in range(count):
            text += ("poly1d" if i == 2 else "eline") + "\n"
            for j in range(9):
                link = -1
                if count > 1 and j in (1, 3) and i != 1:
                    link = 2 if i == 0 else 1
                lo, hi = (-0.75, float(j == 3)) if link != -1 else (-0.25, 2.5)
                text += f"{(-1)**(i+j)*(i+j+1)} {int(j != 0)} {lo} {hi} {link}\n"
        cfg = Path(tmp) / f"model-{count}.cfg"
        cfg.write_text(text)
        lines.append(f"let path = std::path::Path::new({json.dumps(str(cfg))});")
        call = "emission_model::EmissionModels::new(Some(path), 0.65, 0.25, false)"
        try:
            ref = ConfigEmissionModel(str(cfg), 0.65, 0.25)
        except ValueError:
            assert count == 0
            lines.append(f"assert!(matches!({call},Err(emission_model::ModelError::Shape)));")
            continue
        lines += [f"let m = {call}.unwrap();", "assert_eq!(m.filename.as_deref(),Some(path));",
                  f"assert_eq!((m.chi_goal,m.chi_step),({ref.chi_goal},{ref.chi_step}));",
                  f"assert_eq!((m.types.len(),m.free),({ref.n_models},{ref.n_free_param}));"]
        for j, row in enumerate(ref.guess):
            lines.append(f"assert_eq!(bits(&m.guess[{j}]),bits(&{vec(row)}));")
        for j, row in enumerate(ref.boundaries):
            lines.append(f"assert_eq!(bits(&m.boundaries.as_ref().unwrap().{j}),bits(&{vec(row)}));")
    p = Path(tmp) / "main.rs"
    p.write_text("".join(f'#[path="{root}/src/{m}.rs"] mod {m};\n' for m in
                         ("emission_model","emission_links","emission_config","rng","tables"))+
                 "fn bits(a:&[f64])->Vec<u64>{a.iter().map(|x|x.to_bits()).collect()}\nfn main(){\n"+
                 "\n".join(lines)+"}")
    subprocess.run(["rustc","-Adead_code","--edition=2021",p,"-o",p.with_suffix("")],check=True)
    subprocess.run([p.with_suffix("")],check=True)
print("12 model additions, 24 range updates, 8 guess updates, 8 RNG sequences, 60 fit checks,"
      " 4 raw configurations and 7 constructor cases matched Python")
