"""Driver-level capture of the lvm-dap-conf `do_plots: 1` figures (data-parity replays, kuva criterion).

Python side of the driver figure check. `install(path)` wraps, in the `lvmdap._cmdline.dap` namespace, the four
figure routines dap.py calls (map_plot_DAP, map_plot_DAP_rgb, plot_first_last_rss_diagnostics, plot_spec_art_hdu),
and matplotlib's Axes.scatter / Figure.savefig / pyplot.subplots for calls made from dap.py itself (the inline
vel_map_interp figure). Each call appends one JSON line to `path` with its inputs: arrays as digests of their
exact bits (`digest`), scalars as Python values (floats as repr). The wrapped routines then run unchanged on real
matplotlib, so the reference PNGs and printed text are produced as usual.

The Rust driver writes the same lines when LVMDAP_RS_PLOT_TRACE is set (src/dap_conf.rs `plot_digest`).
Together with the per-routine figure parity replays (port/discrepancies.md) this shows each driver figure is
handed the same data. Compare the two files with `compare(py_file, rs_file)`.
"""
import functools
import inspect
import json
import os
import sys

import numpy as np

_K = np.uint64(0x9E3779B97F4A7C15)


def digest(a, as_float=False):
    """dtype, shape and three wrapping-uint64 sums of the bits (NaN canonical) of an array."""
    if as_float:
        a = np.ma.asarray(a, dtype=float).filled(np.nan)
    elif isinstance(a, np.ma.MaskedArray):
        a = a.filled(np.nan) if a.dtype.kind == "f" else a.filled()
    a = np.ascontiguousarray(np.asarray(a))
    flat = a.ravel()
    if a.dtype == np.float64:
        b = flat.view(np.uint64).copy()
        b[np.isnan(flat)] = np.uint64(0x7FF8000000000000)
        dt = "f8"
    elif a.dtype == np.float32:
        b = flat.view(np.uint32).astype(np.uint64)
        b[np.isnan(flat)] = np.uint64(0x7FC00000)
        dt = "f4"
    elif a.dtype == np.bool_:
        b = flat.astype(np.uint64)
        dt = "b1"
    else:
        raise TypeError(f"digest: unsupported dtype {a.dtype}")
    i = np.arange(b.size, dtype=np.uint64)
    with np.errstate(over="ignore"):
        s1 = int(b.sum(dtype=np.uint64)) if b.size else 0
        s2 = int((b * (i * np.uint64(2) + np.uint64(1))).sum(dtype=np.uint64)) if b.size else 0
        s3 = int(np.bitwise_xor.reduce(b ^ (i * _K))) if b.size else 0
    return {"dtype": dt, "shape": list(a.shape), "s1": f"{s1:016x}", "s2": f"{s2:016x}", "s3": f"{s3:016x}"}


def scalar(v):
    if v is None or isinstance(v, (bool, np.bool_)):
        return None if v is None else bool(v)
    if isinstance(v, (int, float, np.integer, np.floating)):
        return {"num": repr(float(v))}
    if isinstance(v, str):
        return v
    if isinstance(v, (tuple, list)):
        return [scalar(x) for x in v]
    raise TypeError(f"scalar: {type(v).__name__}")


_OUT = [None]


def _emit(call, args):
    with open(_OUT[0], "a") as f:
        f.write(json.dumps({"call": call, "args": args}, sort_keys=True) + "\n")


def _from_dap():
    fr = sys._getframe(2)
    return fr.f_code.co_filename.endswith(os.path.join("_cmdline", "dap.py"))


def install(path):
    _OUT[0] = path
    open(path, "w").close()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.axes
    import matplotlib.figure
    import matplotlib.pyplot as plt
    import lvmdap._cmdline.dap as dap

    def wrap(name, rec):
        orig = getattr(dap, name)
        sig = inspect.signature(orig)

        @functools.wraps(orig)
        def w(*a, **k):
            b = sig.bind(*a, **k)
            b.apply_defaults()
            _emit(name, rec(b.arguments))
            return orig(*a, **k)
        setattr(dap, name, w)

    def keep(d, names):
        return {n: scalar(d[n]) for n in names}

    def rec_map(d):
        t = d["tab_DAP"]
        out = keep(d, ["line", "vmin", "vmax", "title", "filename", "cmap", "fsize", "figs_dir", "fig_type", "gamma", "sf",
                       "bin_size", "include_nonpositive"])
        out.update(ra=digest(t["ra"], True), dec=digest(t["dec"], True), c=digest(t[d["line"]], True),
                   tab_pt=d["tab_pt"] is None)
        return out

    def rec_rgb(d):
        t = d["tab_DAP"]
        out = keep(d, ["rgb_key", "rgb_scale", "vmin", "vmax", "titles", "filename", "fsize", "figs_dir", "fig_type", "gamma",
                       "sf", "fs", "equal", "bin_size", "include_nonpositive"])
        out.update(ra=digest(t["ra"], True), dec=digest(t["dec"], True), tab_pt=d["tab_pt"] is None)
        for j, k in enumerate(d["rgb_key"]):
            out[f"ch{j}"] = digest(t[k], True)
        return out

    def rec_diag(d):
        out = keep(d, ["output_path", "label", "fig_type"])
        for k in ("wl", "rss_flux", "rss_eflux", "bad_pixel_mask", "output_model"):
            out[k] = digest(d[k])
        for k in ("pek_model", "best_model"):
            out[k] = None if d[k] is None else digest(d[k])
        return out

    def rec_art(d):
        h = d["hdu"][0]
        out = keep(d, ["dir", "name", "x_min", "x_max", "y_min", "y_max", "text", "no_st", "no_model", "log", "output",
                       "c_map", "do_legend", "insets", "y0_d", "y1_d", "plot_el", "plot_res", "show_scale", "n_ord", "gamma"])
        out.update(data=digest(h.data), crval1=scalar(h.header["CRVAL1"]), cdelt1=scalar(h.header["CDELT1"]),
                   crpix1=scalar(h.header["CRPIX1"]), tab_el_wl=digest(d["tab_el"]["wl"]))
        return out

    wrap("map_plot_DAP", rec_map)
    wrap("map_plot_DAP_rgb", rec_rgb)
    wrap("plot_first_last_rss_diagnostics", rec_diag)
    wrap("plot_spec_art_hdu", rec_art)

    o_sub, o_sc, o_save = plt.subplots, matplotlib.axes.Axes.scatter, matplotlib.figure.Figure.savefig

    def subplots(*a, **k):
        if _from_dap():
            _emit("subplots", {"args": scalar(list(a)), "figsize": scalar(k.get("figsize"))})
        return o_sub(*a, **k)

    def scatter(self, x, y, *a, **k):
        if _from_dap():
            r = {"x": digest(x, True), "y": digest(y, True), "c": None if k.get("c") is None else digest(k["c"], True),
                 "panel": scalar(self.get_subplotspec().colspan.start)}
            r.update({n: scalar(k.get(n)) for n in ("s", "cmap", "vmin", "vmax", "alpha", "edgecolor", "color")})
            _emit("scatter", r)
        return o_sc(self, x, y, *a, **k)

    def savefig(self, fname, *a, **k):
        if _from_dap():
            _emit("savefig", {"fname": scalar(str(fname)), "dpi": scalar(k.get("dpi"))})
        return o_save(self, fname, *a, **k)

    plt.subplots = subplots
    matplotlib.axes.Axes.scatter = scatter
    matplotlib.figure.Figure.savefig = savefig


def compare(py_file, rs_file, subst=None):
    """Print call-by-call differences; returns the number of differing calls. `subst=(a, b)` replaces a by b in the
    Python lines first (the output directories of the two runs)."""
    py = [json.loads(x.replace(subst[0], subst[1]) if subst else x) for x in open(py_file)]
    rs = [json.loads(x) for x in open(rs_file)]
    bad = 0
    for k in range(max(len(py), len(rs))):
        p = py[k] if k < len(py) else None
        r = rs[k] if k < len(rs) else None
        if p == r:
            print(f"IDENTICAL {p['call']} {p['args'].get('filename') or p['args'].get('output') or p['args'].get('fname') or ''}")
            continue
        bad += 1
        if p is None or r is None or p["call"] != r["call"]:
            print(f"DIFF call {k}: {p and p['call']} vs {r and r['call']}")
            continue
        for n in sorted(set(p["args"]) | set(r["args"])):
            if p["args"].get(n) != r["args"].get(n):
                print(f"DIFF {p['call']} #{k} {n}: py {p['args'].get(n)} rs {r['args'].get(n)}")
    print(f"TOTAL {len(py) - bad if len(py) >= len(rs) else len(rs) - bad}/{max(len(py), len(rs))} calls identical")
    return bad


if __name__ == "__main__":
    sys.exit(1 if compare(sys.argv[1], sys.argv[2], tuple(sys.argv[3:5]) if len(sys.argv) > 4 else None) else 0)
