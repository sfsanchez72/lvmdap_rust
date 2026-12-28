"""Direct replay of lvmdap.pek_tools table helpers and the linear PEK solve on real LVM measurements.

The NP measurement tables are produced by the pinned flux_elines_RSS_EW_tab (direct names) on real fibres; some
columns are turned into MaskedColumns or float32, renamed to exercise the 0.004 A regex fallback of
_measurement_column (unique and ambiguous matches), and text/bool columns are added for _table_value. Covers
print_progress_bar, _line_key, _measurement_column, _table_value, _clusters, weighted_np_velocity,
_catalog_blended, add_weighted_np_velocities and _pek_weighted_linear_fit. Bit for bit, texts exactly.
"""
import contextlib
import io
import re
import sys
import warnings
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table, MaskedColumn, Column
from scipy.ndimage import median_filter
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames
from check_flux_elines import namespace as fe_namespace, STRONG, CRVAL, CDELT

BLENDED = {"[OII]", "[NII]", "Halpha", "[SII]"}


def namespace(ref):
    g = fe_namespace(ref)
    src = (Path(ref) / "lvmdap/pek_tools.py").read_text()
    for t in ("_C = 299792.458", "_ROOT2PI = np.sqrt(2 * np.pi)",
              "_FIELDS = ('flux', 'e_flux', 'vel', 'e_vel', 'disp', 'e_disp', 'EW', 'e_EW')"):
        assert t in src, t
    g.update({"re": re, "warnings": warnings, "_C": 299792.458, "_ROOT2PI": np.sqrt(2 * np.pi),
              "_FIELDS": ('flux', 'e_flux', 'vel', 'e_vel', 'disp', 'e_disp', 'EW', 'e_EW')})
    reference(ref, "lvmdap/pek_tools.py", {"print_progress_bar", "_line_key", "_measurement_column", "_table_value",
                                           "_clusters", "weighted_np_velocity", "_catalog_blended",
                                           "add_weighted_np_velocities", "_pek_weighted_linear_fit"}, g)
    return g


def text(s):
    b = s.encode()
    return [len(b), *b]


def enc_table(t):
    s = [len(t), len(t.colnames)]
    for name in t.colnames:
        c = t[name]
        kind = c.dtype.kind
        code = {"f": 0 if c.dtype.itemsize == 8 else 1, "i": 2, "b": 3, "U": 4}[kind]
        s += text(name) + [code]
        m = np.ma.getmaskarray(c) if isinstance(c, MaskedColumn) else None
        s += [0.0] if m is None else [1.0, *m.astype(float)]
        if code == 4:
            for v in np.asarray(c):
                s += text(str(v))
        else:
            s += list(np.asarray(c).astype(float))
    return s


def main():
    ref, root = sys.argv[1], sys.argv[2]
    g = namespace(ref)
    gen = np.random.default_rng(2212)
    stream, want, texts = [], [], []
    counts = dict(keys=0, columns=0, values=0, clusters=0, weighted=0, added=0, linfit=0, bars=0)

    # catalogue tables (read_tab_EL layout: id U64, wl f4), one with a masked 'blended' column
    def catalogue(spaces=False, blended=False):
        t = Table(names=("id", "wl"), dtype=("U64", "f4"))
        for w, n in STRONG:
            t.add_row(((" " + n + " ") if spaces else n, w))
        if blended:
            flags = np.array([n in BLENDED for _, n in STRONG])
            t["blended"] = MaskedColumn(flags, mask=np.arange(len(flags)) % 7 == 3)
        return t

    cats = [catalogue(), catalogue(True, True), catalogue(False, True)]
    for c in cats:
        stream += [1, *enc_table(c)]
        keys = [g["_line_key"](row) for row in c]
        texts.extend(keys); counts["keys"] += len(keys)
        want.extend(g["_catalog_blended"](c).astype(float))

    data_all = []
    for name, wave, flux, err, lsf in frames(root):
        clean = np.where(np.isfinite(flux), flux, 0.0)
        ssp = median_filter(clean, size=(1, 101), mode="nearest")
        data_all.append((name, flux - ssp, err, ssp, lsf))

    for fi, (name, gas, err, ssp, lsf) in enumerate(data_all):
        fibs = np.sort(gen.choice(gas.shape[0], 8, replace=False))
        hdr = fits.Header(); hdr["CRVAL1"] = CRVAL; hdr["CDELT1"] = CDELT
        tabcat = {"id": np.array([n for _, n in STRONG]), "wl": np.array([w for w, _ in STRONG], np.float32)}
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            out, names = g["flux_elines_RSS_EW_tab"](gas[fibs], hdr, 40, tabcat, gen.uniform(-20, 20, 8),
                                                     np.sqrt(lsf[fibs, 0] ** 2 + 0.3), eflux__wyx=err[fibs],
                                                     flux_ssp__wyx=ssp[fibs], random_state=int(gen.integers(2**31)),
                                                     _direct_names=True)
        tab = Table(out.T, names=names)
        # variants exercising the column lookup
        tab["flux_Hbeta_4861.36"] = MaskedColumn(tab["flux_Hbeta_4861.36"], mask=np.arange(len(tab)) % 3 == 1)
        tab["vel_Hbeta_4861.36"] = Column(np.asarray(tab["vel_Hbeta_4861.36"], np.float32))
        tab.rename_column("flux_[SII]_6716.44", "flux_[SII]_6716.443")
        tab["vel_[SII]_6730.819"] = tab["vel_[SII]_6730.82"] + 1.0
        tab.remove_column("e_vel_[OIII]_5006.84")
        tab["e_vel_[OIII]_5006.841"] = tab["e_vel_[OIII]_4958.91"]
        tab["e_vel_[OIII]_5006.838"] = tab["e_vel_[OIII]_4958.91"] * 2
        tab["flux_Halpha_6562.85_pm"] = tab["flux_Halpha_6562.85"] * 1.1
        tab["vel_Halpha_6562.849_pm"] = tab["vel_Halpha_6562.85"]
        tab["flux_TXT_1.00"] = Column(np.array([" 3.5", "nan", "x", "1e3", "-2", "inf", " 7 ", "0.25"])[:len(tab)])
        tab["flux_BOOL_2.00"] = Column(np.arange(len(tab)) % 2 == 0)
        tab["flux_INT_3.00"] = Column(np.arange(len(tab), dtype=np.int64) - 3)
        stream += [2, *enc_table(tab)]
        keys = [g["_line_key"](row) for row in cats[0]] + ["TXT_1.00", "BOOL_2.00", "INT_3.00", "Halpha_6562.85",
                                                           "nounderscore", "Hbeta_xx"]
        for field in ("flux", "e_flux", "vel", "e_vel", "disp", "EW"):
            for key in keys:
                for suffix in ("", "_pm"):
                    stream += [3, *text(field), *text(key), *text(suffix)]
                    try:
                        col = g["_measurement_column"](tab, field, key, suffix)
                    except ValueError as ex:
                        want.append(1.0); texts.append(str(ex)); continue
                    want.append(0.0)
                    texts.append("<None>" if col is None else col.info.name)
                    counts["columns"] += 1
                    for i in (0, 3, -1, len(tab), -len(tab) - 1):
                        stream += [4, i, *text(field), *text(key), *text(suffix)]
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            try:
                                v = g["_table_value"](tab, i, field, key, suffix, default=-999.5)
                            except ValueError as ex:
                                want.append(1.0); texts.append(str(ex)); continue
                        want += [0.0, v]
                        counts["values"] += 1
        # clusters, weighted velocities and the in-place additions
        for ci, cat in enumerate(cats):
            for span, gap in ((75.0, 25.0), (30.0, 10.0), (500.0, 200.0)):
                groups = g["_clusters"](cat, span, gap)
                stream += [5, ci, span, gap]
                want.append(float(len(groups)))
                for grp in groups:
                    want += [float(len(grp)), *map(float, grp)]
                counts["clusters"] += 1
                bl = g["_catalog_blended"](cat)
                lk = [g["_line_key"](row) for row in cat]
                for grp in groups:
                    for use_bl in (False, True):
                        names_ = [lk[k] for k in grp]
                        stream += [6, len(names_)]
                        for n_ in names_:
                            stream += text(n_)
                        stream += [0.0] if not use_bl else [1.0, *bl[grp].astype(float)]
                        m, e = g["weighted_np_velocity"](tab, names_, blended=bl[grp] if use_bl else None)
                        want += [*m, *e]
                        counts["weighted"] += 1
        work = tab.copy()
        cat = cats[1 + fi % 2]
        stream += [7, 1 + fi % 2, 75.0, 25.0]
        g["add_weighted_np_velocities"](work, cat, 75.0, 25.0)
        added = [n for n in work.colnames if n not in tab.colnames or n.startswith(("vel_w_", "e_vel_w_"))]
        want.append(float(len(work.colnames)))
        texts.extend(work.colnames)
        for n in added:
            want.extend(np.asarray(work[n], float))
        counts["added"] += len(added)
        # _pek_weighted_linear_fit on real windows
        wl = CRVAL + CDELT * np.arange(gas.shape[1])
        for fib in fibs[:4]:
            for rest in (np.array([6548.05, 6562.85, 6583.45]), np.array([6716.44, 6730.82]), np.array([4861.36])):
                v = float(gen.uniform(-30, 30))
                sel = (wl > rest.min() - 20) & (wl < rest.max() + 20) & np.isfinite(gas[fib]) & np.isfinite(err[fib]) & (err[fib] > 0)
                x, y, ey = wl[sel], gas[fib][sel], err[fib][sel]
                inst = np.interp(rest * (1 + v / 299792.458), wl, lsf[fib])
                ivr = float(gen.uniform(0.0, 0.5))
                stream += [8, len(x), len(rest), *x, *y, *ey, *rest, *inst, v, ivr, 6562.85]
                coef, rank, design = g["_pek_weighted_linear_fit"](x, y, ey, rest, inst, v, ivr, 6562.85)
                want += [*coef, float(rank), *design.ravel()]
                counts["linfit"] += 1
    # progress bar texts
    for i, total, label, width in [(0, 10, "Fit. progress", 40), (4, 10, "PEK", 20), (9, 10, "x", 40), (12, 10, "y", 7),
                                   (0, 0, "z", 40), (-3, 7, "neg", 10), (2, 3, "Fit", 0), (332, 1000, "a b", 33)]:
        stream += [9, i, total, *text(label), width]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            g["print_progress_bar"](i, total, label, width)
        texts.append(buf.getvalue())
        counts["bars"] += 1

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
    print(f"pek_tools helpers on real LVM measurement tables matched bit-exactly: {counts['keys']} _line_key, "
          f"{counts['columns']} _measurement_column, {counts['values']} _table_value, {counts['clusters']} _clusters, "
          f"{counts['weighted']} weighted_np_velocity, {counts['added']} add_weighted_np_velocities columns, "
          f"{counts['linfit']} _pek_weighted_linear_fit and {counts['bars']} print_progress_bar cases "
          f"({want.size} values, {np.isfinite(want).sum()} finite, {len(texts)} texts)")


DRIVER = r"""
use lvmdap_rs::pek_tools::*; use lvmdap_rs::strong_priority::{MCol, MData, MTable}; use std::io::{Read, Write};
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
    let mut cats: Vec<MTable> = vec![];
    let mut tab = MTable { len: 0, cols: vec![] };
    let col_text = |c: &MCol| -> String { c.name.clone() };
    while i < v.len() {
        let kind = one(&mut i);
        if kind == 1.0 {
            let c = table(&mut i);
            let ids: Vec<String> = match &c.get("id").unwrap().data { MData::Str(s) => s.clone(), _ => unreachable!() };
            let wl: Vec<f64> = c.get("wl").unwrap().as_float().unwrap();
            for (n, w) in ids.iter().zip(&wl) { t.push_str(&line_key(n, *w)); t.push('\0'); }
            o.extend(catalog_blended(&c).unwrap().iter().map(|x| *x as i32 as f64));
            cats.push(c);
        } else if kind == 2.0 {
            tab = table(&mut i);
        } else if kind == 3.0 {
            let f = text(&mut i); let k = text(&mut i); let s = text(&mut i);
            match measurement_column(Some(&tab), &f, &k, &s) {
                Ok(c) => { o.push(0.0); t.push_str(&c.map(col_text).unwrap_or("<None>".into())); t.push('\0'); }
                Err(PekError::Value(m)) => { o.push(1.0); t.push_str(&m); t.push('\0'); }
                Err(e) => panic!("{e:?}"),
            }
        } else if kind == 4.0 {
            let idx = one(&mut i) as i64; let f = text(&mut i); let k = text(&mut i); let s = text(&mut i);
            match table_value(Some(&tab), idx, &f, &k, &s, -999.5) {
                Ok(x) => { o.push(0.0); o.push(x); }
                Err(PekError::Value(m)) => { o.push(1.0); t.push_str(&m); t.push('\0'); }
                Err(e) => panic!("{e:?}"),
            }
        } else if kind == 5.0 {
            let ci = one(&mut i) as usize; let span = one(&mut i); let gap = one(&mut i);
            let wl = cats[ci].get("wl").unwrap().as_float().unwrap();
            let gs = clusters(&wl, span, gap).unwrap();
            o.push(gs.len() as f64);
            for g in gs { o.push(g.len() as f64); o.extend(g.iter().map(|x| *x as f64)); }
        } else if kind == 6.0 {
            let n = one(&mut i) as usize;
            let names: Vec<String> = (0..n).map(|_| text(&mut i)).collect();
            let bl: Option<Vec<bool>> = if one(&mut i) != 0.0 { Some(take(n, &mut i).iter().map(|x| *x != 0.0).collect()) } else { None };
            let (m, e) = weighted_np_velocity(&tab, &names, bl.as_deref()).unwrap();
            o.extend(m); o.extend(e);
        } else if kind == 7.0 {
            let ci = one(&mut i) as usize; let span = one(&mut i); let gap = one(&mut i);
            let cat = &cats[ci];
            let ids: Vec<String> = match &cat.get("id").unwrap().data { MData::Str(s) => s.clone(), _ => unreachable!() };
            let wl = cat.get("wl").unwrap().as_float().unwrap();
            let mut work = tab.clone();
            add_weighted_np_velocities(&mut work, &ids, &wl, cat, span, gap).unwrap();
            o.push(work.cols.len() as f64);
            for c in &work.cols { t.push_str(&c.name); t.push('\0'); }
            for c in &work.cols {
                let added = tab.get(&c.name).is_none() || c.name.starts_with("vel_w_") || c.name.starts_with("e_vel_w_");
                if added { o.extend(c.as_float().unwrap()); }
            }
        } else if kind == 8.0 {
            let m = one(&mut i) as usize; let k = one(&mut i) as usize;
            let x = take(m, &mut i); let y = take(m, &mut i); let ey = take(m, &mut i);
            let rest = take(k, &mut i); let inst = take(k, &mut i); let p = take(3, &mut i);
            let (c, r, d) = pek_weighted_linear_fit(&x, &y, &ey, &rest, &inst, p[0], p[1], p[2]).unwrap();
            o.extend(c); o.push(r as f64); o.extend(d);
        } else {
            let ii = one(&mut i) as i64; let total = one(&mut i) as i64; let label = text(&mut i); let w = one(&mut i) as i64;
            match print_progress_bar(ii, total, &label, w) { Some((s, end)) => { t.push_str(&s); t.push_str(end); } None => {} }
            t.push('\0');
        }
    }
    let mut out = std::io::stdout().lock();
    out.write_all(&(t.len() as u64).to_le_bytes()).unwrap(); out.write_all(t.as_bytes()).unwrap();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
