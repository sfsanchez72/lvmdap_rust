"""Direct comparison of load_general_wavelength_mask branches. usage: check_general_mask.py REF TRACE_BIN LEGACY OUTDIR"""
import ast, json, os, subprocess, sys
import numpy as np
ref, exe, L, out = sys.argv[1:5]
src = open(os.path.join(ref, "lvmdap", "dap_core.py")).read()
node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "load_general_wavelength_mask")
g = dict(np=np); exec(compile(ast.get_source_segment(src, node), "ref", "exec"), g)
f = g["load_general_wavelength_mask"]
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(7)
wl_lin = 3600 + 0.5 * np.arange(12401.0)
wl_log = np.exp(np.linspace(np.log(3600), np.log(9800), 9000))
wl_bad = wl_lin.copy(); wl_bad[100] = wl_bad[99]
lsf = np.where(rng.random(12401) < 0.01, np.nan, 0.6 + 0.3 * rng.random(12401)); lsf[::997] = 0.0; lsf[5::1001] = -1
cases = [("edges-lin", wl_lin, None, dict(sky_lines_file=f"{L}/emission_lines_sky.LVM")),
         ("edges-log", wl_log, None, dict(sky_lines_file=f"{L}/emission_lines_sky.LVM")),
         ("edges-nonincreasing", wl_bad, None, dict(sky_lines_file=f"{L}/emission_lines_sky.LVM")),
         ("lsf-nan-zero-neg", wl_lin, lsf, dict(sky_lines_file=f"{L}/emission_lines_sky.LVM")),
         ("lsf-factor", wl_lin, lsf, dict(sky_lines_file=f"{L}/emission_lines_sky.LVM", sky_lsf_factor=2.5)),
         ("lsf-factor-bad", wl_lin, lsf, dict(sky_lines_file=f"{L}/emission_lines_sky.LVM", sky_lsf_factor=0.0)),
         ("lsf-shape-bad", wl_lin, lsf[:-1], dict(sky_lines_file=f"{L}/emission_lines_sky.LVM")),
         ("half", wl_lin, None, dict(sky_lines_file=f"{L}/emission_lines_sky.LVM", sky_half_width=0.7)),
         ("half-bad", wl_lin, None, dict(sky_lines_file=f"{L}/emission_lines_sky.LVM", sky_half_width=-1)),
         ("mask-only", wl_log, None, dict(mask_file=f"{L}/mask_bands_LVM_sky.txt")),
         ("none-strings", wl_lin, lsf, dict(mask_file=" None ", sky_lines_file=""))]
res = {}
for name, wl, l, kw in cases:
    d = os.path.join(out, name); os.makedirs(d, exist_ok=True)
    wl.astype("<f8").tofile(f"{d}/wl.bin")
    cmd = [exe, "general-mask", f"{d}/wl.bin", f"{d}/rs"]
    if l is not None:
        l.astype("<f8").tofile(f"{d}/lsf.bin"); cmd += ["--lsf", f"{d}/lsf.bin"]
    for k, opt in (("mask_file", "--mask-file"), ("sky_lines_file", "--sky-file"), ("sky_half_width", "--sky-half"), ("sky_lsf_factor", "--factor")):
        if k in kw: cmd += [opt, str(kw[k])]
    try:
        py = f(wl, sky_lsf=l, **kw); perr = None
    except ValueError as e:
        py, perr = None, f"ValueError: {e}"
    r = subprocess.run(cmd, capture_output=True, text=True)
    if perr or r.returncode:
        rerr = r.stderr.strip().splitlines()[-1] if r.returncode else None
        ok = perr is not None and rerr is not None and perr in rerr.replace('\\"', '"')
        res[name] = "PASS-SAME-ERROR" if ok else f"MISMATCH py={perr} rs={rerr}"
    else:
        rs = np.fromfile(f"{d}/rs/mask.bin", dtype=np.uint8).astype(bool)
        res[name] = "PASS" if np.array_equal(rs, py) else f"FAIL ({int((rs != py).sum())} differ)"
    res[name] += f" [{int(py.sum()) if py is not None else '-'} masked]"
json.dump(res, open(f"{out}/results.json", "w"), indent=1)
for k, v in res.items(): print(k, v)
