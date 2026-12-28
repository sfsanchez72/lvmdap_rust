"""Replay of dap_masking.detect_lvm_artifacts (src/lvm_artifacts.rs) against the pinned function.

Inputs:
- RSS frames are built from the real SCFrame 6109 fibres, scaled, with injected one- and two-pixel spikes
  (positive, negative, near-threshold, adjacent to lines).
- Some cases add NaN pixels, zero errors and random DRP masks (non-zero values, including NaN).
- The LSF is a single row or one row per fibre. Narrow LSF regions fail min_lsf_pixels.

Variants: the detection parameters, odd median windows, and all input errors. Compared: the boolean masks
element-wise and the exception class and message.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver

HEAD = r"""
use lvmdap_rs::lvm_artifacts::{detect_lvm_artifacts, Lsf};
fn rd(p:&str)->Vec<f64>{ std::fs::read(p).unwrap().chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect() }
fn rows(v:&[f64], o:usize, nf:usize, nw:usize)->Vec<Vec<f64>>{ (0..nf).map(|r| v[o+r*nw..o+(r+1)*nw].to_vec()).collect() }
"""


def rl(x):
    x = float(x)
    return "f64::NAN" if np.isnan(x) else ("f64::INFINITY" if x == np.inf else ("f64::NEG_INFINITY" if x == -np.inf else repr(x)))


def main():
    ref = sys.argv[1]
    sys.path.insert(0, ref)
    from lvmdap.dap_masking import detect_lvm_artifacts as ref_fn
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    F = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    E = np.asarray(fits.getdata(data / "e_m_lvmSCFrame-00006109.fits"), float)
    wl = 3600.0 + 0.5 * np.arange(F.shape[1])
    gen = np.random.default_rng(20261226)
    cases = []

    def frame(nf, nanfrac=0.0, spikes=40):
        f = np.empty((nf, wl.size)); e = np.empty_like(f)
        for r in range(nf):
            k = r % F.shape[0]
            s = 0.5 + gen.random()
            f[r] = F[k] * s
            e[r] = E[k] * s
            for _ in range(spikes):
                c = gen.integers(3, wl.size - 4)
                amp = gen.choice([-1, 1]) * gen.uniform(3, 40) * np.nan_to_num(e[r, c], nan=1.0)
                f[r, c] += amp
                if gen.random() < 0.4:
                    f[r, c + 1] += amp * gen.uniform(0.5, 1.2)
            if nanfrac:
                f[r, gen.random(wl.size) < nanfrac] = np.nan
                e[r, gen.random(wl.size) < nanfrac / 2] = 0.0
        return f, e

    base = dict(spike=8.0, shape=3.0, support=0.35, minlsf=1.1, win=11)
    specs = [dict(), dict(nanfrac=0.01), dict(drp=True), dict(rss_lsf=True), dict(spike=5.0, shape=2.0),
             dict(support=0.8, minlsf=0.5), dict(win=7), dict(win=31), dict(narrow=True), dict(rss_lsf=True, drp=True, nanfrac=0.005),
             dict(spike=3.0, shape=1.0, support=0.1), dict(minlsf=2.5)]
    for s in specs:
        p = dict(base, **{k: v for k, v in s.items() if k in base})
        f, e = frame(8, s.get("nanfrac", 0.0))
        lsf = 1.0 + 1e-5 * (wl - 3600)
        if s.get("narrow"):
            lsf = lsf.copy(); lsf[(wl > 5000) & (wl < 6000)] = 0.3
        if s.get("rss_lsf"):
            lsf = np.vstack([lsf * (0.6 + 0.8 * gen.random()) for _ in range(f.shape[0])])
        drp = None
        if s.get("drp"):
            drp = np.where(gen.random(f.shape) < 0.02, gen.choice([1.0, 2.0, np.nan], size=f.shape), 0.0)
        cases.append(dict(f=f, e=e, w=wl, lsf=lsf, drp=drp, p=p))
    # input errors
    f, e = frame(2, spikes=0)
    lsf = 1.0 + 0 * wl
    cases.append(dict(f=f, e=e[:, :-1], w=wl, lsf=lsf, drp=None, p=dict(base)))
    cases.append(dict(f=f[:, :6], e=e[:, :6], w=wl[:6], lsf=lsf[:6], drp=None, p=dict(base)))
    wbad = wl.copy(); wbad[10] = wbad[9]
    cases.append(dict(f=f, e=e, w=wbad, lsf=lsf, drp=None, p=dict(base)))
    cases.append(dict(f=f, e=e, w=wl, lsf=lsf, drp=None, p=dict(base, win=8)))
    cases.append(dict(f=f, e=e, w=wl, lsf=lsf, drp=None, p=dict(base, shape=np.nan)))
    cases.append(dict(f=f, e=e, w=wl, lsf=lsf, drp=None, p=dict(base, support=1.0)))
    cases.append(dict(f=f, e=e, w=wl, lsf=lsf, drp=np.zeros((2, 5)), p=dict(base)))
    cases.append(dict(f=f, e=e, w=wl, lsf=lsf[:-2], drp=None, p=dict(base)))
    want = []
    for c in cases:
        p = c["p"]
        try:
            m = ref_fn(c["f"], c["e"], c["w"], c["lsf"], c["drp"], spike_sigma=p["spike"], shape_sigma=p["shape"],
                       support_fraction=p["support"], min_lsf_pixels=p["minlsf"], median_window=p["win"])
            want.append("@@M " + "".join("1" if b else "0" for b in np.asarray(m).ravel()))
        except Exception as ex:
            want.append(f"@@ERR {type(ex).__name__}: {ex}")
    code = [HEAD, "fn main(){"]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for ci, c in enumerate(cases):
            nf, nwf = c["f"].shape
            nwe = c["e"].shape[1]
            nw = len(c["w"])
            lsf = np.atleast_2d(c["lsf"])
            parts = [c["f"].ravel(), c["e"].ravel(), np.asarray(c["w"]), lsf.ravel()]
            if c["drp"] is not None:
                parts.append(np.asarray(c["drp"]).ravel())
            np.concatenate(parts).tofile(tmp / f"c{ci}.bin")
            o_e = nf * nwf
            o_w = o_e + nf * nwe
            o_l = o_w + nw
            o_d = o_l + lsf.size
            lsf_lit = (f"Lsf::Row(&v[{o_l}..{o_l + lsf.shape[1]}])" if np.ndim(c["lsf"]) == 1
                       else f"Lsf::Rss(&rows(&v,{o_l},{lsf.shape[0]},{lsf.shape[1]}))")
            drp_lit = "None" if c["drp"] is None else f"Some(&rows(&v,{o_d},{c['drp'].shape[0]},{c['drp'].shape[1]})[..])"
            p = c["p"]
            code.append(f"""{{println!("@@CASE"); let v=rd({json.dumps(str(tmp / f'c{ci}.bin'))});
 let f=rows(&v,0,{nf},{nwf}); let e=rows(&v,{o_e},{nf},{nwe}); let w=v[{o_w}..{o_l}].to_vec();
 match detect_lvm_artifacts(&f,&e,&w,{lsf_lit},{drp_lit},{rl(p['spike'])},{rl(p['shape'])},{rl(p['support'])},{rl(p['minlsf'])},{int(p['win'])}) {{
   Ok(m)=>println!("@@M {{}}", m.iter().flat_map(|r| r.iter().map(|&b| if b {{'1'}} else {{'0'}})).collect::<String>()),
   Err(x)=>println!("@@ERR {{x}}") }} }}
""")
        code.append('println!("@@END");}')
        with native_driver(None, "".join(code)) as run:
            out = run(b"").decode()
    blocks = out.split("@@CASE")[1:]
    assert len(blocks) == len(cases)
    bad = 0
    flagged = 0
    for ci, (blk, w) in enumerate(zip(blocks, want)):
        got = [l for l in blk.split("@@END")[0].splitlines() if l.startswith("@@")][0]
        if got != w:
            bad += 1
            print(f"case {ci}: differs: rs {got[:120]} py {w[:120]}")
            if got.startswith("@@M") and w.startswith("@@M"):
                d = [i for i, (a, b) in enumerate(zip(got[4:], w[4:])) if a != b]
                print(f"  {len(d)} pixels differ, first {d[:5]}")
        else:
            flagged += w.count("1") if w.startswith("@@M") else 0
            print(f"case {ci}: {'mask ' + str(w.count('1')) + ' flagged' if w.startswith('@@M') else w}")
    assert bad == 0, f"{bad} mismatches"
    print(f"dap_masking.detect_lvm_artifacts: {len(cases)} cases ({flagged} artifact pixels), masks and errors identical")


if __name__ == "__main__":
    main()
