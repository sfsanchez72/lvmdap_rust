"""Replay of pyFIT3D StPopSynt.output_gas_emission (src/stpopsynt.rs) against the pinned method.

Cases cover the unfitted-system branch:
- output_config_final_fit with chi_sq=nan and zeros_like(guess);
- system lists built from the shipped pyFIT3D/LVM emission-line configuration files (_legacy/*.config);
- append True/False, spec_id None / int / tuple, and fit_gas False.

Fitted systems call EmissionLines*.output, verified separately by check_gas_output.py. Output files must be
byte-identical."""
import glob, json, os, sys, tempfile, types
from pathlib import Path
import numpy as np
from check_wls import native_driver


def main():
    ref = sys.argv[1]
    sys.path.insert(0, ref)
    from lvmdap.pyFIT3D.modelling.stellar import StPopSynt
    from lvmdap.pyFIT3D.common.gas_tools import ConfigEmissionModel
    cfgs = sorted(p for p in glob.glob(f"{ref}/_legacy/*.config") if "auto_ssp" not in os.path.basename(p))
    good = []
    for p in cfgs:
        try:
            ConfigEmissionModel(p); good.append(p)
        except Exception:
            pass
    tmp = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
    (tmp / "py").mkdir(); (tmp / "rs").mkdir()
    code = ["use lvmdap_rs::{stpopsynt::*, emission_model::EmissionModels, gas_output::SpecId}; use std::path::Path;",
            "fn main(){ let rs=Path::new(" + json.dumps(str(tmp / "rs")) + ");"]
    rng = np.random.default_rng(3422)
    k = 0
    for fit_gas, append, spec_id in [(True, True, None), (True, False, 7), (True, True, (3, 4)), (False, True, None), (True, True, 0)]:
        for _ in range(3):
            k += 1
            sel = [good[i] for i in rng.choice(len(good), size=min(len(good), int(rng.integers(1, 4))), replace=False)]
            ecs = [ConfigEmissionModel(p) for p in sel]
            ns = types.SimpleNamespace(fit_gas=fit_gas, config=types.SimpleNamespace(systems=[{"EL": None} for _ in sel], systems_config=ecs))
            out = tmp / "py" / f"el_{k}.txt"
            out.write_text("previous\n")
            StPopSynt.output_gas_emission(ns, str(out), spec_id=spec_id, append=append)
            sid = "None" if spec_id is None else (f"Some(SpecId::Two({spec_id[0]},{spec_id[1]}))" if isinstance(spec_id, tuple) else f"Some(SpecId::One({spec_id}))")
            code.append("{let cfgs: Vec<EmissionModels> = vec![" + ",".join(f"EmissionModels::new(Some(Path::new({json.dumps(p)})),1.0,0.0,false).unwrap()" for p in sel) + "];"
                        "let mut sys: Vec<GasSystem> = cfgs.iter().map(GasSystem::Unfitted).collect();"
                        f"let p=rs.join(\"el_{k}.txt\"); std::fs::write(&p,\"previous\\n\").unwrap();"
                        f"output_gas_emission({str(fit_gas).lower()},&mut sys,&p,{sid},{str(append).lower()}).unwrap();}}")
    code.append("}")
    with native_driver(None, "\n".join(code)) as run:
        run(b"")
    for p in sorted((tmp / "py").iterdir()):
        assert p.read_bytes() == (tmp / "rs" / p.name).read_bytes(), (p.name, p.read_text()[:300], (tmp / "rs" / p.name).read_text()[:300])
    print(f"StPopSynt.output_gas_emission: {k} calls over {len(good)} shipped emission-line configs (unfitted-system branch), "
          f"files byte-identical")


if __name__ == "__main__":
    main()
