"""Replay of pyFIT3D StPopSynt.correct_elines_mask (src/stpopsynt.rs) against the pinned method.

Inputs:
- the shipped emission-line lists (e_w = np.loadtxt(usecols=0), as in StPopSynt.__init__);
- the LVM mask bands;
- the wavelengths and fluxes of real binned SFrame fibres;
- cases with and without the elines file, masks and spectra; sigma_inst None or set; window None or set;
  update_nl_range; verbose levels.

Arrays and masks must match bit for bit, the printed text must be identical."""
import contextlib, glob, io, json, sys, types
from pathlib import Path
import numpy as np
from astropy.io import fits
from check_wls import native_driver
ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"


def fa(a): return "vec![" + ",".join(repr(float(x)) for x in np.ravel(a)) + "]"
def ba(a): return "vec![" + ",".join("true" if x else "false" for x in a) + "]"
def ma(m): return "vec![" + ",".join(f"[{float(r[0])!r},{float(r[1])!r}]" for r in m) + "]"
def enc(a): return "None" if a is None else ",".join("%x" % v for v in np.asarray(a, float).ravel().view(np.uint64))
def encb(a): return "None" if a is None else "".join("1" if x else "0" for x in a)


def main():
    ref = sys.argv[1]
    sys.path.insert(0, ref)
    from lvmdap.pyFIT3D.modelling.stellar import StPopSynt
    from lvmdap.pyFIT3D.common.io import sel_waves, trim_waves
    lists = [f"{ref}/_legacy/emission_lines_strong_261119.LVM", f"{ref}/_legacy/emission_lines_long_list_LVM.txt"]
    masks_all = np.loadtxt(f"{ref}/_legacy/mask_bands_LVM.txt")
    f = sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits")))[0]
    with fits.open(f) as h:
        W = np.asarray(h["WAVE"].data, float)[::4]; FL = np.asarray(h["FLUX"].data, float)[:3, ::4] * 1e16
    code = ["use lvmdap_rs::stpopsynt::*;", "fn main(){ let mut out=String::new();",
            "let en=|a:&Option<Vec<[f64;2]>>| match a {None=>\"None\".to_string(), Some(v)=>v.iter().flat_map(|r| r.iter()).map(|x| format!(\"{:x}\", x.to_bits())).collect::<Vec<_>>().join(\",\")};",
            "let eb=|a:&Option<Vec<bool>>| match a {None=>\"None\".to_string(), Some(v)=>v.iter().map(|&b| if b {'1'} else {'0'}).collect::<String>()};"]
    want = []
    k = 0
    for li, lst in enumerate(lists):
        e_w = np.loadtxt(lst, usecols=(0))
        for fi in range(3):
            for has_file, sig, win, upd, use_masks, use_spec, verb in [(True, None, None, False, True, True, (1, 1)), (True, 2.5, None, True, True, True, (0, 2)),
                                                                     (True, 1.2, 6, True, False, True, (1, 0)), (False, None, None, False, True, True, (1, 1)),
                                                                     (True, None, 3.5, False, True, False, (True, True))]:
                k += 1
                z = [0.0, 0.0047, 0.012, 0.03, -0.0005][k % 5]
                masks = masks_all if use_masks else None
                wl_range, nl_range = [3700.0, 9000.0], [6400.0 + 10 * fi, 6900.0]
                spectra = None
                if use_spec:
                    spectra = {"raw_wave": W, "raw_flux": FL[fi], "sel_wl_masks": sel_waves(masks_all, W), "sel_wl_range": trim_waves(W, wl_range),
                               "sel_nl_wl_range": trim_waves(W, nl_range)}
                ns = types.SimpleNamespace(elines_mask_file=lst if has_file else None, e_w=e_w, sigma_inst=sig, masks=masks, spectra=spectra,
                                           nl_wl_range=list(nl_range), verbose=verb[0], full_verbose=verb[1], e_masks=None, comp_masks=None)
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    StPopSynt.correct_elines_mask(ns, z, window_size=win, update_nl_range=upd)
                s = ns.spectra
                want.append("|".join([buf.getvalue(), enc(ns.e_masks), enc(ns.comp_masks), enc(ns.nl_wl_range),
                                      encb(None if s is None else s.get("sel_wl_emasks")), encb(None if s is None else s.get("sel_nl_wl")),
                                      encb(None if s is None else s.get("sel_AV"))]))
                vb = lambda v: "Verbose::True" if v is True else f"Verbose::Int({v})"
                spec_rs = "None" if spectra is None else (
                    f"Some(ElinesMaskSpectra{{raw_wave:{fa(W)},raw_flux:{fa(FL[fi])},sel_wl_masks:{ba(spectra['sel_wl_masks'])},"
                    f"sel_wl_range:{ba(spectra['sel_wl_range'])},sel_nl_wl_range:{ba(spectra['sel_nl_wl_range'])},sel_wl_emasks:None,sel_nl_wl:None,sel_av:None}})")
                code.append(f"{{let mut st=ElinesMaskState{{has_elines_mask_file:{str(has_file).lower()},e_w:{fa(e_w)},sigma_inst:{'None' if sig is None else f'Some({sig!r})'},"
                            f"masks:{'None' if masks is None else 'Some(' + ma(masks) + ')'},nl_wl_range:Some(({nl_range[0]!r},{nl_range[1]!r})),spectra:{spec_rs},"
                            f"e_masks:None,comp_masks:None,verbose:{vb(verb[0])},full_verbose:{vb(verb[1])}}};"
                            f"let t=correct_elines_mask(&mut st,{z!r},{'None' if win is None else f'Some({float(win)!r})'},{str(upd).lower()}).unwrap();"
                            "let nl=st.nl_wl_range.map(|(a,b)| format!(\"{:x},{:x}\", a.to_bits(), b.to_bits())).unwrap();"
                            "let (a,b,c)=match &st.spectra {None=>(\"None\".to_string(),\"None\".to_string(),\"None\".to_string()), Some(s)=>(eb(&s.sel_wl_emasks),eb(&s.sel_nl_wl),eb(&s.sel_av))};"
                            "out += &[t, en(&st.e_masks), en(&st.comp_masks), nl, a, b, c].join(\"|\"); out.push('\\0');}")
    code.append("print!(\"{out}\"); }")
    with native_driver(None, "\n".join(code)) as run:
        got = run(b"").decode().split("\0")[:-1]
    assert len(got) == len(want)
    for i, (a, b) in enumerate(zip(want, got)):
        if a != b:
            for j, (x, y) in enumerate(zip(a.split("|"), b.split("|"))):
                if x != y: print("MISMATCH", i, j, x[:120], "||", y[:120])
            sys.exit(1)
    print(f"StPopSynt.correct_elines_mask: {len(want)} calls (2 shipped line lists, LVM mask bands, 3 real fibres), masks, "
          f"selections and text identical")


if __name__ == "__main__":
    main()
