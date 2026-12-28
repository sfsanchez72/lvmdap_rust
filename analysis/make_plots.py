"""Recompute the lvmdap-rs 0.1.0 vs Python 2.1.6 comparisons and plot them.

Usage: python make_plots.py RUST_ROOT REFERENCE_ROOT OUTDIR
"""
import ast, csv, io, json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rust, ref_root, out = map(Path, sys.argv[1:4])
out.mkdir(parents=True, exist_ok=True)
binr = rust / "target/release"
C = 299792.458
RUST, PY = "#257de0", "#f47230"          # categorical slots 1 and 2
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.dpi": 110})


def run(cmd, *args):
    return subprocess.check_output([binr / cmd, *map(str, args)], text=True)


def rows(text):
    return list(csv.DictReader(io.StringIO(text)))


def load(path, names, extra):
    tree = ast.parse(path.read_text())
    tree.body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.Assign))
                 and (names is None or getattr(n, "name", None) in names or isinstance(n, ast.Assign))]
    scope = dict(extra)
    exec(compile(tree, str(path), "exec"), scope)
    return scope


lv = ref_root / "lvmdap"
ratios = []   # (check, field, |diff|, tolerance)

# ---------- 1. 6109 moments, three seeds ----------
mom = load(lv / "flux_elines_tools.py", {"momana_spec_wave_corrected", "_gaussian_kinematic_error"},
           dict(np=np, _C_KMS=C, _SIGMA_TO_FWHM=2 * np.sqrt(2 * np.log(2))))["momana_spec_wave_corrected"]
data = ref_root / "_examples/data"
files = [data / (p + "m_lvmSCFrame-00006109.fits") for p in ("", "e_")]
read = lambda f: np.frombuffer(f.read_bytes(), ">f4", 24802, 2880).astype(float).reshape(2, -1)
flux, err = map(read, files)
wave = 3600. + 0.5 * np.arange(flux.shape[1])
lines = [5006.84, 6562.8, 6583.45]
fields = ("flux", "velocity_kms", "disp_A", "e_flux", "e_velocity_kms", "e_disp_A")
m6109 = {}
for seed in (0, 216, 4294967295):
    rng = np.random.default_rng(seed)
    for i, r in enumerate(rows(run("lvmdap-rs", "moments", *files, 0, 1, seed, 30, *lines))):
        j, rest = i // 3, lines[i % 3]
        e = np.array(mom(flux[j], rest, 0., 1., 3600., 0.5, n_MC=30, egas_flux__w=err[j],
                         random_state=rng, f_width=2.))[[0, 1, 2, 4, 5, 6]]
        e[[2, 5]] *= rest / C
        g = np.array([float(r[k]) for k in fields])
        for f, a, b in zip(fields, g, e):
            ratios.append(("6109 line moments\n2 rows × 3 lines × 3 seeds", f, abs(a - b), 1e-10 + 1e-10 * abs(b)))
        if seed == 216:
            m6109[(j, rest)] = dict(rust=g.tolist(), python=e.tolist())

# ---------- 2. distinct rows ----------
x = 3600.0 + 0.5 * np.arange(12401)
v_in, amp = np.array([-22., 31.]), np.array([40., 110.])
fl = np.array([a * np.exp(-0.5 * ((x - 6562.8 * (1 + u / C)) / 0.9) ** 2) for a, u in zip(amp, v_in)], ">f4")
er = np.array([np.full_like(x, q) for q in (0.2, 0.5)], ">f4")
with tempfile.TemporaryDirectory() as td:
    paths = []
    for p, arr in zip(("", "e_"), (fl, er)):
        raw = bytearray((data / (p + "m_lvmSCFrame-00006109.fits")).read_bytes())
        raw[2880:2880 + arr.nbytes] = arr.tobytes()
        (Path(td) / (p + "x.fits")).write_bytes(raw)
        paths.append(Path(td) / (p + "x.fits"))
    rng = np.random.default_rng(216)
    for j, r in enumerate(rows(run("lvmdap-rs", "moments", *paths, 0, 1.0, 216, 30, 6562.8))):
        e = np.array(mom(fl[j].astype(float), 6562.8, 0., 1., 3600., 0.5, n_MC=30,
                         egas_flux__w=er[j].astype(float), random_state=rng, f_width=2.))[[0, 1, 2, 4, 5, 6]]
        e[[2, 5]] *= 6562.8 / C
        for f, a, b in zip(fields, [float(r[k]) for k in fields], e):
            ratios.append(("Distinct rows\nv = −22, +31 km/s", f, abs(a - b), 1e-10 + 1e-10 * abs(b)))

# ---------- 3. stellar grid / NNLS / CCF / two-pass ----------
st = {}
for name in ("pyFIT3D/modelling/dust.py", "stellar_nnls.py", "stellar_grid.py"):
    tree = ast.parse((lv / name).read_text())
    tree.body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.Assign))]
    st.setdefault("np", np)
    for mod in ("scipy.ndimage", "scipy.interpolate", "scipy.linalg", "scipy.optimize"):
        exec(f"from {mod} import *", st)
    exec(compile(tree, name, "exec"), st)
tw = np.arange(3780., 4180., 0.5)
w = np.arange(3900., 4060., 0.5)
tmpl = lambda L: 1. - sum(0.3 * np.exp(-0.5 * ((tw - c) / 0.82) ** 2) for c in L)
templates = np.array([tmpl([3923., 3933., 3955., 3971., 4003., 4024., 4036.]), tmpl([3918., 3963., 3998., 4041.])])
st["load_templates"] = lambda path, a, b: (tw, templates, 0.5)
ew = np.full_like(w, 0.012); lsf = np.full_like(w, 0.85); bad = np.zeros_like(w, bool)
gf = st["gaussian_filter1d"]


def image(path, array, first):
    a = np.atleast_2d(array).astype(">f8")
    ent = dict(SIMPLE="T", BITPIX=-64, NAXIS=2, NAXIS1=a.shape[1], NAXIS2=a.shape[0], CRVAL1=first, CRPIX1=1, CDELT1=0.5)
    h = "".join(f"{k:8}= {v:>20}".ljust(80) for k, v in ent.items()) + "END"
    path.write_bytes(h.encode().ljust(2880, b" ") + a.tobytes() + b"\0" * (-a.nbytes % 2880))


kw = dict(w_range_nl=(3900., 4060.), z0=0., z_range=(-80. / C, 80. / C), sigma_range=(0., 120.), av=0.)
grid_case = None
sfields = (("z", "z", C), ("e_z", "e_z", C), ("sigma", "sigma_kms", 1.), ("e_sigma", "e_sigma_kms", 1.), ("chi2", "chi2", 1.))
with tempfile.TemporaryDirectory() as d:
    p, q, r = [Path(d) / (t + ".fits") for t in ("flux", "err", "basis")]
    image(q, ew, w[0]); image(r, templates, tw[0])
    for method in ("grid", "nnls"):
        for tv, ts in [(17., 54.), (145., 155.)]:
            temp = templates[0] if method == "grid" else templates[0] + 0.3 * templates[1]
            obs = np.interp(w / (1 + tv / C), tw, gf(temp, ts * 3975. / C / 0.5, mode="nearest"))
            obs = obs + np.random.default_rng(216).normal(scale=ew)
            image(p, obs, w[0])
            if method == "grid":
                py = st["fit_stellar_kinematics_grid"](w, obs, ew, lsf, bad, template=(tw, templates[0]), step_kms=10., **kw)
            else:
                py = st["fit_stellar_kinematics_nnls"](w, obs, ew, lsf, bad, rsp_file=None, line_rest=None, tol_kms=60., **kw)
            rr = rows(run("lvmdap-stellar", method, p, q, r, 3900, 4060, -80, 80, 120, 0, 0.85, 10))[0]
            label = f"Stellar {'grid' if method == 'grid' else 'NNLS'}\n{'interior' if tv < 100 else 'edge'} minimum"
            for k, fld, scale in sfields:
                a, b = float(rr[fld]), float(py[k])
                tol = ({"sigma": 1e-4, "z": 1e-4 / C}.get(k, 1e-11) if method == "grid" else 1e-11) + 1e-8 * abs(b)
                ratios.append((label, k, abs(a - b), tol))
            if method == "grid" and tv < 100:
                grid_case = dict(obs=obs, py=py, rust=rr, tv=tv, ts=ts)
    for method in ("ccf", "grid2"):
        width = 1.05 if method == "ccf" else 0.68
        obs = np.interp(w / (1 + 18. / C), tw, gf(templates[0], width / 0.5, mode="nearest")) + np.random.default_rng(216).normal(scale=ew)
        if method == "grid2":
            obs += 0.7 * np.exp(-0.5 * ((w - 3987.5) / 0.88) ** 2)
        image(p, obs, w[0])
        rr = rows(run("lvmdap-stellar", method, p, q, r, 3900, 4060, -80, 80, 120, 0, 0.85, 10))[0]
        if method == "ccf":
            tree = ast.parse((lv / "dap_tools.py").read_text())
            tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "median_fit_spectrum"]
            import types
            ccfs = dict(np=np)
            exec("from scipy.interpolate import UnivariateSpline\nfrom scipy.signal import correlate\n"
                 "from scipy.signal.windows import tukey\nfrom scipy.ndimage import *", ccfs)
            exec(compile(tree, "dap_tools.py", "exec"), ccfs)
            fake = types.ModuleType("lvmdap.dap_tools"); fake.median_fit_spectrum = ccfs["median_fit_spectrum"]
            sys.modules["lvmdap"] = types.ModuleType("lvmdap"); sys.modules["lvmdap.dap_tools"] = fake
            tree = ast.parse((lv / "stellar_ccf.py").read_text())
            exec(compile(tree, "stellar_ccf.py", "exec"), ccfs)
            py = ccfs["measure_stellar_ccf"](w, obs, ew, lsf, bad, (tw, templates[0]), 0., (-80. / C, 80. / C), (3900., 4060.), 5., seed=216)
            for k in ccfs["CCF_COLUMNS"]:
                a, b = float(rr[k]), float(py[k])
                ratios.append(("Stellar CCF\n50 noisy mocks", k, abs(a - b), 1e-8 + 1e-7 * abs(b)))
        else:
            py = st["fit_stellar_kinematics_grid"](w, obs, ew, lsf, bad, template=(tw, templates[0]), step_kms=10., refine_bad=bad, **kw)
            for k, fld, tol in (("sigma", "sigma_kms", 1e-4), ("z", "z", 1e-4 / C)):
                ratios.append(("Two-pass grid\ninjected emission line", k, abs(float(rr[fld]) - py[k]), tol))
            ratios.append(("Two-pass grid\ninjected emission line", "chi2", abs(float(rr["chi2"]) - py["chi2"]), 1e-7 * abs(py["chi2"])))

# chi2 surface of the interior grid case, same construction as stellar_grid.grid_pass
obs = grid_case["obs"]
tf = np.interp(np.arange(tw[0], tw[-1], 0.5), tw, templates[0]); twu = np.arange(tw[0], tw[-1], 0.5)
tf = st["spec_apply_dust"](twu, tf, 0.); tf = tf / np.nanmedian(np.abs(tf))
zg = np.linspace(-80. / C, 80. / C, int(round(160. / 10.)) + 1); sg = np.linspace(0., 120., 13)
basis = st["_spline_basis"](w, 5.)
prods = [basis[:, :basis.shape[1] - dd] * basis[:, dd:] for dd in range(4)]
chi = np.array([st["_shape_chi2"](np.array([np.interp(w / (1 + z), twu, gf(tf, s * 3975. / C / 0.5, mode="nearest") if s > 0 else tf) for z in zg]), obs, ew, basis, prods) for s in sg])
chi_red = chi / max(1, w.size - basis.shape[1] - 2)

# ---------- 4. blend ----------
blend = load(lv / "flux_elines_tools.py", {"_fit_emission_components_mc"}, dict(np=np, _C_KMS=C))["_fit_emission_components_mc"]
xb = np.arange(4900., 5100.25, 0.25); cen = np.array([5000., 5002.])
yb = sum(a * np.exp(-0.5 * ((xb - c) / 0.9) ** 2) / (np.sqrt(2 * np.pi) * 0.9) for c, a in zip(cen, [20., -3.]))
yb = yb + np.random.default_rng(42).normal(size=xb.size) * 0.1
eb = np.full_like(xb, 0.1)
with tempfile.TemporaryDirectory() as d:
    hdr = "".join(f"{k:8}= {v:>20}".ljust(80) for k, v in dict(SIMPLE="T", BITPIX=-64, NAXIS=2, NAXIS1=xb.size, NAXIS2=1, CRVAL1=4900, CDELT1=0.25).items()) + "END"
    pad = lambda a: a.astype(">f8").tobytes() + b"\0" * (-a.astype(">f8").nbytes % 2880)
    pg, pe = Path(d) / "g.fits", Path(d) / "e.fits"
    pg.write_bytes(hdr.encode().ljust(2880, b" ") + pad(yb)); pe.write_bytes(hdr.encode().ljust(2880, b" ") + pad(eb))
    rb = rows(run("lvmdap-rs", "catalogue", pg, pe, 0, 1, 216, 30, "5000b", "5002b"))
gb = np.array([[float(r[k]) for r in rb] for k in fields])
ref2 = blend(xb, yb, eb, np.zeros_like(xb, bool), cen, 0., 1., 30, rng=np.random.default_rng(216))[[0, 1, 2, 4, 5, 6]]
from scipy import optimize
from unittest.mock import patch
orig = optimize.least_squares
with patch.object(optimize, "least_squares", lambda f, x0, **k: orig(f, x0, jac="3-point", **k)):
    ref3 = blend(xb, yb, eb, np.zeros_like(xb, bool), cen, 0., 1., 30, rng=np.random.default_rng(216))[[0, 1, 2, 4, 5, 6]]
d2, d3 = np.abs(gb - ref2), np.abs(gb - ref3)
for i, f in enumerate(fields):
    for k in range(2):
        ratios.append(("Blend 5000 + 5002 Å\nvs SciPy 2-point Jacobian", f, d2[i, k], 1e-4 + 1e-4 * abs(ref2[i, k])))
        ratios.append(("Blend 5000 + 5002 Å\nvs SciPy 3-point Jacobian", f, d3[i, k], 1e-4 + 1e-4 * abs(ref3[i, k])))

# ================= FIGURES =================
# Fig 1: fraction of tolerance used
checks = list(dict.fromkeys(c for c, *_ in ratios))
fig, ax = plt.subplots(figsize=(9, 5.6))
rng = np.random.default_rng(1)
floor = 1e-9
for yi, c in enumerate(checks):
    vals = np.array([max(dv / t, floor) for cc, f, dv, t in ratios if cc == c])
    jit = rng.uniform(-0.18, 0.18, vals.size)
    ax.scatter(vals, yi + jit, s=26, color=RUST, alpha=0.55, edgecolor="white", linewidth=0.6, zorder=3)
    ax.text(3e3, yi, f"max {vals.max():.2g}", va="center", ha="left", color=INK, fontsize=9)
bad_v = [(c, dv / t) for c, f, dv, t in ratios if f == "e_velocity_kms" and "2-point" in c and dv / t > 1]
for c, rv in bad_v:
    ax.annotate("e_velocity\n(known difference)", (rv, checks.index(c)), xytext=(rv * 4, checks.index(c) - 0.55),
                fontsize=8.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.axvline(1, color=INK, lw=1.2, zorder=2)
ax.text(1.15, -0.75, "test tolerance", color=INK, fontsize=9, va="center")
ax.set_xscale("log"); ax.set_xlim(floor / 3, 2e3)
ax.set_yticks(range(len(checks))); ax.set_yticklabels(checks, fontsize=8.8); ax.invert_yaxis()
ax.set_ylim(len(checks) - 0.5, -1.1)
ax.set_xlabel("|Rust − Python| ÷ test tolerance   (left of the line = pass; values < 1e-9 drawn at 1e-9)")
ax.grid(axis="y", visible=False)
ax.set_title("lvmdap-rs 0.1.0 vs LVM-DAP 2.1.6: every compared value", loc="left", color=INK, fontsize=12)
fig.tight_layout(); fig.savefig(out / "1_agreement.png"); plt.close(fig)

# Fig 2: 6109 spectrum with Rust moments
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.6), sharey=False)
for ax, rest in zip(axs, lines):
    s = (wave > rest - 12) & (wave < rest + 12)
    ax.fill_between(wave[s], flux[0, s] - err[0, s], flux[0, s] + err[0, s], color=RUST, alpha=0.18, lw=0, step="mid")
    ax.step(wave[s], flux[0, s], where="mid", color=RUST, lw=1.6, label="Row 0 flux ±1σ")
    g = m6109[(0, rest)]["rust"]; pyv = m6109[(0, rest)]["python"]
    cen_ = rest * (1 + g[1] / C)
    side = s & (np.abs(wave - rest) > 5)
    base = np.median(flux[0, side])
    mdl = base + g[0] / (np.sqrt(2 * np.pi) * g[2]) * np.exp(-0.5 * ((wave[s] - cen_) / g[2]) ** 2)
    ax.plot(wave[s], mdl, color=PY, lw=2, label="Sideband median + Gaussian from the Rust flux, centroid and width")
    ax.axvline(cen_, color=INK2, lw=0.8, ls=":")
    ax.set_title(f"{rest:.2f} Å", loc="left", color=INK)
    ax.text(0.02, 0.97, f"F = {g[0]:.4f}\nv = {g[1]:.4f} km/s\nσ = {g[2]:.4f} Å\nmax|Δ| vs Python\n{max(abs(np.array(g) - np.array(pyv))):.1e}",
            transform=ax.transAxes, va="top", fontsize=8.3, color=INK)
    ax.set_xlabel("Wavelength (Å)")
axs[0].set_ylabel("Flux (example units)")
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=8.5, frameon=False)
fig.suptitle("Bundled 6109 example: Rust line moments (seed 216, 30 MC draws)", x=0.01, ha="left", color=INK, fontsize=12)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(out / "2_6109_moments.png"); plt.close(fig)

# Fig 3: stellar grid chi2 surface + spectrum
py, rr = grid_case["py"], grid_case["rust"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw=dict(width_ratios=[1, 1.35]))
dchi = (chi_red - chi_red.min()) * max(1, w.size - basis.shape[1] - 2) / chi_red.min()
im = a1.pcolormesh(zg * C, sg, np.log10(dchi + 1), cmap="Blues_r", shading="nearest")
a1.contour(zg * C, sg, dchi, levels=[2.30, 11.8], colors=[INK, INK2], linewidths=[1, 0.8])
a1.plot(grid_case["tv"], grid_case["ts"], marker="+", ms=12, color=INK, mew=1.5, ls="none", label="Input (17, 54)")
a1.plot(py["z"] * C, py["sigma"], "o", ms=11, mfc="none", mec=PY, mew=2, label="Python minimum")
a1.plot(float(rr["z"]) * C, float(rr["sigma_kms"]), "o", ms=5, color=RUST, mec="white", mew=1, label="Rust minimum")
a1.set_xlabel("v* (km/s)"); a1.set_ylabel("σ* (km/s)")
a1.set_title("Grid Δχ² (10 km/s steps), contours Δχ² = 2.3, 11.8", loc="left", fontsize=10, color=INK)
cb = fig.colorbar(im, ax=a1, pad=0.02); cb.set_label("log₁₀(1 + Δχ²)")
a1.legend(fontsize=8, loc="upper right", frameon=True, framealpha=0.85)
a1.grid(False)
a2.plot(w, obs, color=RUST, lw=1.2, label="Synthetic observed spectrum")
best = np.interp(w / (1 + float(rr["z"])), twu, gf(tf, float(rr["sigma_kms"]) * 3975. / C / 0.5, mode="nearest"))
a2.plot(w, best * np.median(obs) / np.median(best), color=PY, lw=1.4, label="Template at the Rust v*, σ* (scaled)")
a2.set_xlabel("Wavelength (Å)"); a2.set_ylabel("Normalized flux")
a2.text(0.01, 0.03, f"Rust    v* = {float(rr['z'])*C:.6f} ± {float(rr['e_z'])*C:.4f} km/s, σ* = {float(rr['sigma_kms']):.6f} ± {float(rr['e_sigma_kms']):.4f}\n"
        f"Python v* = {py['z']*C:.6f} ± {py['e_z']*C:.4f} km/s, σ* = {py['sigma']:.6f} ± {py['e_sigma']:.4f}",
        transform=a2.transAxes, fontsize=8.3, family="monospace", color=INK)
a2.legend(fontsize=8, loc="upper right", frameon=False)
a2.set_ylim(0.55, 1.12)
fig.suptitle("Stellar kinematics grid, interior case: Rust and Python land on the same minimum", x=0.01, ha="left", color=INK, fontsize=12)
fig.tight_layout(); fig.savefig(out / "3_stellar_grid.png"); plt.close(fig)

# Fig 4: blend
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1.1, 1]))
s = (xb > 4994) & (xb < 5008)
a1.step(xb[s], yb[s], where="mid", color=INK2, lw=1, label="Synthetic data (σ = 0.1)")
tot = np.zeros(s.sum())
for k, (lbl, col) in enumerate([("5000 Å", RUST), ("5002 Å", PY)]):
    F, v, sd = gb[0, k], gb[1, k], gb[2, k]
    comp = F / (np.sqrt(2 * np.pi) * sd) * np.exp(-0.5 * ((xb[s] - cen[k] * (1 + v / C)) / sd) ** 2)
    tot += comp
    a1.plot(xb[s], comp, color=col, lw=1.8, label=f"Rust {lbl}, F = {F:.3f}")
a1.plot(xb[s], tot, color=INK, lw=1, ls="--", label="Rust sum")
a1.set_xlabel("Wavelength (Å)"); a1.set_ylabel("Flux density")
a1.legend(fontsize=7.8, frameon=False, loc="upper left")
a1.set_title("Signed blend fitted by Rust", loc="left", fontsize=10, color=INK)
lab = ["flux", "velocity", "disp", "e_flux", "e_velocity", "e_disp"]
yy = np.arange(6)
for k in range(2):
    a2.scatter(d2[:, k], yy - 0.12, s=40, color=PY, edgecolor="white", zorder=3, label="vs SciPy 2-point (original)" if k == 0 else None)
    a2.scatter(d3[:, k], yy + 0.12, s=40, color=RUST, edgecolor="white", zorder=3, label="vs SciPy 3-point" if k == 0 else None)
a2.axvline(1e-4, color=INK, lw=1.1); a2.text(1.1e-4, -0.35, "1e-4 target", fontsize=8.5, color=INK)
a2.axvline(1e-3, color=INK2, lw=0.9, ls="--"); a2.text(1.1e-3, 0.25, "0.001 km/s\nbound", fontsize=8.5, color=INK2)
a2.set_xscale("log"); a2.set_xlim(2e-9, 1e-2); a2.set_ylim(5.5, -0.6); a2.set_yticks(yy); a2.set_yticklabels(lab)
a2.set_xlabel("|Rust − Python| (field units: flux, km/s, Å)"); a2.grid(axis="y", visible=False)
a2.legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
a2.set_title("Differences per field, both components", loc="left", fontsize=10, color=INK)
fig.suptitle("Open issue: blended velocity uncertainty depends on the Jacobian, not the solver", x=0.01, ha="left", color=INK, fontsize=12)
fig.tight_layout(); fig.savefig(out / "4_blend.png"); plt.close(fig)

summary = dict(
    max_6109=max(dv for c, f, dv, t in ratios if c.startswith("6109")),
    max_distinct=max(dv for c, f, dv, t in ratios if c.startswith("Distinct")),
    blend_e_velocity_2pt=float(d2[4].max()), blend_e_velocity_3pt=float(d3[4].max()),
    grid_sigma_diff=abs(float(rr["sigma_kms"]) - py["sigma"]),
    n_values=len(ratios), n_over_tolerance=sum(dv > t for c, f, dv, t in ratios),
    over=[(c.replace("\n", " "), f, dv) for c, f, dv, t in ratios if dv > t],
)
(out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
print(json.dumps(summary, indent=1, default=float))
