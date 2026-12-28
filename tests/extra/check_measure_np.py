"""Direct replay of strong_priority.measure_np on real LVM fibres.

measure_np imports flux_elines_RSS_EW_cl, weighted_np_velocity and create_elines_model_el locally; they are
provided as stub modules holding the hash-checked reference functions (all three verified separately). Inputs:
binned SFrame fibres in DAP units (gas = flux - 101-pixel running median, which is also the stellar model), the
strong-line catalogue as read_tab_EL builds it (with and without a 'blended' column), PEK-style groups, strong and
flag masks, direct and header-derived column names, and single-row tables with float, masked, text and bool
columns. Generators are seeded through the run-seed context; the final run-seed counter is compared too.
"""
import sys
import types
import warnings
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from astropy.io import fits
from astropy.table import Table, MaskedColumn, Column
from scipy.ndimage import median_filter
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames
from check_flux_elines import STRONG, CRVAL, CDELT
from check_pek_helpers import namespace as pek_namespace, enc_table, text

STRONG_SET = {6562.85, 4861.36, 5006.84, 6583.45, 6716.44, 3726.03}
BLENDED = {"[OII]", "[NII]", "Halpha", "[SII]"}
BRANCH = {}


def namespace(ref):
    g = pek_namespace(ref)
    g["HALPHA"], g["C_KMS"] = 6562.85, 299792.458
    reference(ref, "lvmdap/strong_priority.py", {"line_keys", "clear_lines", "np_group_seed", "measure_np"}, g)
    tg0 = {"np": np}
    reference(ref, "lvmdap/dap_tools.py", {"eline"}, tg0)
    tg = {"np": np, "eline": tg0["eline"]}
    reference(ref, "lvmdap/dap_core.py", {"create_elines_model_el"}, tg)
    pkg = types.ModuleType("lvmdap"); pkg.__path__ = []
    sys.modules["lvmdap"] = pkg
    BRANCH.update(weak=0, cleared=0)
    wnv, cem = g["weighted_np_velocity"], tg["create_elines_model_el"]

    def wnv_counted(*a, **k):
        v, e = wnv(*a, **k)
        BRANCH["cleared"] += not np.isfinite(v[0])
        return v, e

    def cem_counted(*a, **k):
        BRANCH["weak"] += 1
        return cem(*a, **k)

    for name, attrs in (("flux_elines_tools", {"flux_elines_RSS_EW_cl": g["flux_elines_RSS_EW_cl"]}),
                        ("pek_tools", {"weighted_np_velocity": wnv_counted}),
                        ("dap_core", {"create_elines_model_el": cem_counted})):
        m = types.ModuleType("lvmdap." + name)
        m.__dict__.update(attrs)
        sys.modules["lvmdap." + name] = m
    return g


def dump_table(t, want, texts):
    want.append(float(len(t.colnames)))
    for name in t.colnames:
        c = t[name]
        texts.append(name)
        kind = c.dtype.kind
        m = np.ma.getmaskarray(c) if isinstance(c, MaskedColumn) else np.zeros(len(t), bool)
        want.extend(m.astype(float))
        if kind in "US":
            want.append(4.0); texts.extend(str(v) for v in np.asarray(c))
        else:
            want.append({"f": 0.0, "i": 2.0, "b": 3.0}[kind]); want.extend(np.asarray(c).astype(float))


def main():
    ref, root = sys.argv[1], sys.argv[2]
    g = namespace(ref)
    gen = np.random.default_rng(2212)
    stream, want, texts = [], [], []
    ncalls = 0
    nmeas = 0
    for fi, (name, wave, flux, err, lsf) in enumerate(frames(root)):
        clean = np.where(np.isfinite(flux), flux, 0.0)
        ssp = median_filter(clean, size=(1, 101), mode="nearest")
        gas_all = flux - ssp
        core = (wave > 6555) & (wave < 6572)
        score = np.nansum(np.where(np.isfinite(gas_all[:, core]), gas_all[:, core], 0), axis=1)
        fibs = list(np.argsort(-score)[:3]) + list(gen.choice(flux.shape[0], 2, replace=False))
        for q, fib in enumerate(fibs):
            for variant in range(3):
                with_blended = (q + variant) % 2 == 0
                cat = Table(names=("id", "wl"), dtype=("U64", "f4"))
                for w, n in STRONG:
                    cat.add_row((n, w))
                if with_blended:
                    cat["blended"] = np.array([n in BLENDED for _, n in STRONG])
                waves = np.asarray(cat["wl"], float)
                strong = np.array([w in STRONG_SET for w, _ in STRONG])
                flags = gen.random(len(cat)) < [0.0, 0.15, 0.3][variant]
                span, gapw = [(75.0, 25.0), (30.0, 10.0), (500.0, 200.0)][variant]
                groups_idx = g["_clusters"](cat, span, gapw)
                groups = [cat[idx] for idx in groups_idx]
                gas = gas_all[fib]; er = err[fib]; st = ssp[fib]
                bad = ~np.isfinite(flux[fib]); bad[::53] = True
                primary = float(gen.uniform(-25, 25))
                halfwidth = [20.0, 80.0, np.nan][(q + variant) % 3]
                nmc = [12, 45, 30][variant]
                direct = variant != 1
                strip = not (q == 4 and variant == 1)
                hdr = fits.Header(); hdr["CRVAL1"] = CRVAL; hdr["CDELT1"] = CDELT
                if variant == 2:
                    hdr["CRPIX1"] = 1
                row = Table()
                row["id"] = Column(np.array([f"{fib}"]))
                row["flux_Halpha_6562.85"] = MaskedColumn([1.0], mask=[True])
                row["note_[OII]_3726.03"] = Column(np.array(["x"]))
                row["ok_HeII_4685.68"] = Column(np.array([True]))
                row["n_[SII]_6730.82"] = Column(np.array([7], dtype=np.int64))
                base = int(gen.integers(0, 2**32))
                stream += [1, len(gas), *gas, *er, *st, *bad.astype(float), *enc_table(cat), float(with_blended),
                           len(groups_idx)]
                for gi in groups_idx:
                    stream += [len(gi), *gi]
                stream += [*strong.astype(float), *flags.astype(float), primary, halfwidth, nmc, float(direct),
                           float(strip), float(variant == 2), *enc_table(row), base]
                token = g["run_random_seed"].set((base, 0))
                try:
                    with warnings.catch_warnings(), np.errstate(all="ignore"), \
                            fits.conf.set_temp("strip_header_whitespace", strip):
                        warnings.simplefilter("ignore")
                        out = g["measure_np"](hdr, gas, er, st, bad, cat, groups, strong, flags, primary, halfwidth,
                                              SimpleNamespace(N_MC=nmc, w_range_FE=60), row, direct_names=direct)
                    count = g["run_random_seed"].get()[1]
                finally:
                    g["run_random_seed"].reset(token)
                assert out is row
                dump_table(row, want, texts)
                want.append(float(count))
                nmeas += count
                ncalls += 1
    payload = np.array(stream, float)
    with native_driver(None, DRIVER) as run:
        raw = run(payload.tobytes())
    nt = int.from_bytes(raw[:8], "little")
    got_texts = raw[8:8 + nt].decode().split("\x00")[:-1] if nt else []
    got = np.frombuffer(raw[8 + nt:], dtype=float)
    want = np.array(want, float)
    if got_texts != texts:
        bad_ = [(i, a, b) for i, (a, b) in enumerate(zip(got_texts, texts)) if a != b][:3]
        print("texts", len(got_texts), len(texts), bad_); sys.exit(1)
    if got.size != want.size or np.any((got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want))):
        k = min(got.size, want.size)
        b = np.flatnonzero((got[:k].view("u8") != want[:k].view("u8")) & ~(np.isnan(got[:k]) & np.isnan(want[:k])))
        print("size", got.size, want.size, "mismatches", b.size, b[:5], want[b[:5]], got[b[:5]]); sys.exit(1)
    print(f"{ncalls} measure_np calls on real LVM fibres ({nmeas} NP measurements; weighted-velocity "
          f"weak remeasurements in {BRANCH['weak']} groups, {BRANCH['cleared']} groups cleared) matched bit-exactly ({want.size} values, "
          f"{np.isfinite(want).sum()} finite, {len(texts)} texts; final run-seed counters compared)")


DRIVER = r"""
use lvmdap_rs::strong_priority::*; use lvmdap_rs::rng::RunSeed; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0usize;
    let (mut o, mut t) = (Vec::<f64>::new(), String::new());
    let take = |k: usize, i: &mut usize| { let s = v[*i..*i + k].to_vec(); *i += k; s };
    let one = |i: &mut usize| { let s = v[*i]; *i += 1; s };
    let text = |i: &mut usize| -> String { let n = v[*i] as usize; *i += 1; let s: Vec<u8> = v[*i..*i + n].iter().map(|x| *x as u8).collect(); *i += n; String::from_utf8(s).unwrap() };
    let table = |i: &mut usize| -> MTable {
        let n = one(i) as usize; let nc = one(i) as usize;
        let mut cols = vec![];
        for _ in 0..nc {
            let name = text(i); let code = one(i) as i32;
            let mask = if one(i) != 0.0 { Some(take(n, i).iter().map(|x| *x != 0.0).collect()) } else { None };
            let data = match code {
                0 => MData::F64(take(n, i)), 1 => MData::F32(take(n, i).iter().map(|x| *x as f32).collect()),
                2 => MData::I64(take(n, i).iter().map(|x| *x as i64).collect()), 3 => MData::Bool(take(n, i).iter().map(|x| *x != 0.0).collect()),
                _ => MData::Str((0..n).map(|_| text(i)).collect()),
            };
            cols.push(MCol { name, data, mask });
        }
        MTable { len: n, cols }
    };
    while i < v.len() {
        let _kind = one(&mut i);
        let nw = one(&mut i) as usize;
        let gas = take(nw, &mut i); let er = take(nw, &mut i); let st = take(nw, &mut i);
        let bad: Vec<bool> = take(nw, &mut i).iter().map(|x| *x != 0.0).collect();
        let cat = table(&mut i);
        let with_bl = one(&mut i) != 0.0;
        let ng = one(&mut i) as usize;
        let groups: Vec<Vec<usize>> = (0..ng).map(|_| { let n = one(&mut i) as usize; take(n, &mut i).iter().map(|x| *x as usize).collect() }).collect();
        let ne = cat.len;
        let strong: Vec<bool> = take(ne, &mut i).iter().map(|x| *x != 0.0).collect();
        let flags: Vec<bool> = take(ne, &mut i).iter().map(|x| *x != 0.0).collect();
        let p = take(6, &mut i);
        let mut row = table(&mut i);
        let base = one(&mut i) as u64;
        let ids: Vec<String> = match &cat.get("id").unwrap().data { MData::Str(s) => s.clone(), _ => unreachable!() };
        let wl = cat.get("wl").unwrap().as_float().unwrap();
        let bl: Option<Vec<bool>> = if with_bl { match &cat.get("blended").unwrap().data { MData::Bool(b) => Some(b.clone()), _ => unreachable!() } } else { None };
        let mut run = RunSeed(Some((base, 0)));
        let crpix = if p[5] != 0.0 { Some(1.0) } else { None };
        measure_np(3600.0, 0.5, crpix, &gas, &er, &st, &bad, &ids, &wl, bl.as_deref(), &groups, &strong, &flags, p[0], p[1],
                   p[2] as i64, &mut row, p[3] != 0.0, p[4] != 0.0, &mut run).unwrap();
        o.push(row.cols.len() as f64);
        for c in &row.cols {
            t.push_str(&c.name); t.push('\0');
            match &c.mask { Some(m) => o.extend(m.iter().map(|x| *x as i32 as f64)), None => o.extend(std::iter::repeat(0.0).take(row.len)) }
            match &c.data {
                MData::Str(s) => { o.push(4.0); for x in s { t.push_str(x); t.push('\0'); } }
                MData::F64(x) => { o.push(0.0); o.extend(x); }
                MData::F32(x) => { o.push(0.0); o.extend(x.iter().map(|y| *y as f64)); }
                MData::I64(x) => { o.push(2.0); o.extend(x.iter().map(|y| *y as f64)); }
                MData::Bool(x) => { o.push(3.0); o.extend(x.iter().map(|y| *y as i32 as f64)); }
            }
        }
        o.push(run.0.unwrap().1 as f64);
    }
    let mut out = std::io::stdout().lock();
    out.write_all(&(t.len() as u64).to_le_bytes()).unwrap(); out.write_all(t.as_bytes()).unwrap();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
