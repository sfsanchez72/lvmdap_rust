import ast, csv, io, subprocess, tempfile
from pathlib import Path
import numpy as np
src = Path("tests/reference/lvmdap/flux_elines_tools.py")
tree = ast.parse(src.read_text())
tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef)
             and f.name in ("momana_spec_wave_corrected", "_gaussian_kinematic_error")]
c = 299792.458
scope = dict(np=np, _C_KMS=c, _SIGMA_TO_FWHM=2*np.sqrt(2*np.log(2)))
exec(compile(tree, str(src), "exec"), scope)
measure = scope["momana_spec_wave_corrected"]
data = Path("tests/reference/_examples/data")
x = 3600.0 + 0.5*np.arange(12401)
rest = 6562.8
v = np.array([-22., 31.])
amp = np.array([40., 110.])
flux = np.array([a*np.exp(-0.5*((x-rest*(1+u/c))/0.9)**2)
                 for a,u in zip(amp,v)], dtype=">f4")
err = np.array([np.full_like(x,q) for q in (0.2,0.5)],dtype=">f4")
with tempfile.TemporaryDirectory() as td:
    paths = []
    for prefix, rows in zip(("", "e_"), (flux,err)):
        src = data / (prefix+"m_lvmSCFrame-00006109.fits")
        raw = bytearray(src.read_bytes())
        assert len(raw) >= 2880+rows.nbytes
        raw[2880:2880+rows.nbytes] = rows.tobytes()
        dst = Path(td)/src.name
        dst.write_bytes(raw)
        paths.append(str(dst))
    output = subprocess.check_output(["target/release/lvmdap-rs", "moments",
        *paths, "0", "1.0", "216", "30", str(rest)],text=True)
    records = list(csv.DictReader(io.StringIO(output)))
    assert len(records)==2
    rng = np.random.default_rng(216)
    fields = ("flux","velocity_kms","disp_A","e_flux","e_velocity_kms","e_disp_A")
    for j,row in enumerate(records):
        assert int(row["row"])==j and row["status"]=="moment"
        ref = measure(flux[j].astype(float),rest,0.,1.,3600.,0.5,n_MC=30,
                      egas_flux__w=err[j].astype(float),random_state=rng,f_width=2.)
        target = np.array(ref)[[0,1,2,4,5,6]]
        target[[2,5]] *= rest/c
        actual = np.array([float(row[k]) for k in fields])
        np.testing.assert_allclose(actual,target,rtol=1e-10,atol=1e-10)
        assert np.sign(actual[1])==np.sign(v[j])
        print(j, "velocity_kms", repr(actual[1]), "flux", repr(actual[0]), "max|diff|", np.max(abs(actual-target)))
