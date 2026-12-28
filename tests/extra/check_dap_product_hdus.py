"""Replay of Claude's port of production_products.dap_product_hdus (written bytes).

A DAP-like HDUList (primary header from a real LVM SFrame, with and without MWRESULT; PT, NP/PM/PEK/BEST emission
tables with primary, secondary, empty-secondary and chunked names; AVG_PARAM_STATS; RSP, COEFFS, INFO, GAIA_FIBER,
an unkept table and a BADPIX image) is written to a temporary file. Columns carry units, masked integers (TNULL),
bools, text, float32 and fixed vectors (TDIM), with values from real spectra and names from the real catalogue.
Python opens the file, applies dap_product_hdus and writes the result; Rust processes the same file. The written
bytes are compared for both profiles."""
import io, re, sys, tempfile
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table, MaskedColumn
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ref, root = sys.argv[1], sys.argv[2]
    from check_wls import native_driver, reference
    from check_batch8_audit import frames
    g = {}
    src = (Path(ref) / "lvmdap/production_products.py").read_text()
    exec(compile(src.replace("from lvmdap import __version__", "__version__ = '2.1.6'"), "production_products.py", "exec"), g)
    reference(ref, "lvmdap/dap_tools.py", {"read_tab_EL"}, g | {"re": re, "Table": Table})
    rte = {"re": re, "Table": Table}; reference(ref, "lvmdap/dap_tools.py", {"read_tab_EL"}, rte)
    cat = rte["read_tab_EL"](str(Path(ref) / "_legacy/emission_lines_strong.LVM"))
    lines = [f"{l['id']}_{float(l['wl']):.2f}" for l in cat]
    dph = g["dap_product_hdus"]
    gen = np.random.default_rng(2312)
    f = list(map(str, frames(root)))[0]
    with fits.open(f) as hd: base = hd[0].header.copy(); flux = np.asarray(hd["FLUX"].data[:30], float)
    def etable(n, sec=False):
        t = Table({"id": np.array([f"3489.{i}" for i in range(n)]), "id_fib": np.arange(n)})
        for k, l in enumerate(lines[:5]):
            sfx = "_sec" if sec else ""
            t[f"flux_{l}{sfx}"] = flux[:n, 10 + k]; t[f"e_flux_{l}{sfx}"] = np.abs(flux[:n, 20 + k]).astype(np.float32)
            t[f"vel_{l}{sfx}"] = flux[:n, 30 + k]; t[f"vel_w_{l}{sfx}"] = flux[:n, 40 + k]
            t[f"best_method_{l}{sfx}"] = np.array(["NP", "PEK"])[gen.integers(0, 2, n)]
            t[f"valid_{l}{sfx}"] = gen.random(n) < 0.7
            t[f"fbound_{l}{sfx}"] = MaskedColumn(gen.integers(-1, 2, n), mask=gen.random(n) < 0.2)
        t[f"X_sq_NP{'_sec' if sec else ''}"] = flux[:n, 60]; t["chi2_seq"] = flux[:n, 61]; t["n_comp"] = gen.integers(0, 3, n)
        t["vec"] = flux[:n, 70:73]
        for c in t.colnames:
            if c.startswith(("flux_", "e_flux_")): t[c].unit = "1e-17 erg/s/cm2"
            if c.startswith("vel"): t[c].unit = "km/s"
        return t
    def build(mw):
        h = fits.Header([c for c in base.cards if c.keyword not in ("SIMPLE", "BITPIX", "NAXIS", "EXTEND")])
        if mw is not None: h["MWRESULT"] = mw
        hl = [fits.PrimaryHDU(header=h)]
        hl.append(fits.BinTableHDU(Table({"id": np.array(["3489.1", "3489.2"]), "ra": flux[:2, 0]}), name="PT"))
        for name, n, sec in (("NP_ELINES_B", 25, False), ("PM_ELINES_B", 25, False), ("PEK_ELINES_R_SEC", 0, True), ("BEST_ELINES_B", 25, False),
                             ("BEST_ELINES_B_SEC", 25, True), ("BEST_ELINES_I2", 10, False)):
            hdu = fits.BinTableHDU(etable(n, sec), name=name); hdu.header["COMMENT"] = "emission table"; hdu.header["LINESET"] = ("strong", "catalogue")
            hl.append(hdu)
        avg = Table({"source": np.array(["NP", "PM", "PEK ", "BEST", "PM", "NP"]), "parameter": np.array(["flux", "X_sq_x", "RMS", "vel_seq", "flux", "disp"]),
                     "mean": flux[:6, 5]})
        hl.append(fits.BinTableHDU(avg, name="AVG_PARAM_STATS"))
        for name in ("RSP", "COEFFS", "INFO", "GAIA_FIBER", "EXTRA_TAB"):
            hl.append(fits.BinTableHDU(Table({"x": flux[:4, 1], "k": np.arange(4)}), name=name))
        hl.append(fits.ImageHDU((flux[:5, :50] > 0).astype(np.uint8), name="BADPIX"))
        return fits.HDUList(hl)
    stream, want, n = [], [], 0
    with tempfile.TemporaryDirectory() as tmp:
        for mw in (None, 1, 2):
            path = Path(tmp) / f"in{n}.fits"; build(mw).writeto(path)
            for prof in ("full", "compact"):
                with fits.open(path) as hl:
                    out = dph(hl, prof); bio = io.BytesIO(); out.writeto(bio); b = bio.getvalue()
                want += [len(b), *b]
                p = str(path).encode(); stream += [len(p), *p, float(prof == "compact")]
                n += 1
        with native_driver(None, DRIVER) as run:
            got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    import os
    if os.environ.get("DUMP_DAP"):
        def nth(arr, k):
            pos = 0
            for _ in range(k): pos += 1 + int(arr[pos])
            return bytes(arr[pos + 1:pos + 1 + int(arr[pos])].astype(np.uint8))
        k = int(os.environ.get("DUMP_K", "0"))
        Path(os.environ["DUMP_DAP"] + ".py").write_bytes(nth(want, k)); Path(os.environ["DUMP_DAP"] + ".rs").write_bytes(nth(got, k))
    if got.size != want.size or (got != want).any():
        k = np.flatnonzero(got[: min(got.size, want.size)] != want[: min(got.size, want.size)])
        print("mismatch", got.size, want.size, k[:3], bytes(got[k[0] - 80:k[0] + 40].astype(np.uint8)) if k.size else "",
              bytes(want[k[0] - 80:k[0] + 40].astype(np.uint8)) if k.size else ""); sys.exit(1)
    print(f"production_products: dap_product_hdus {n} calls (MWRESULT none/1/2 x full/compact): written bytes identical ({want.size} bytes)")


DRIVER = r"""
use lvmdap_rs::production_products::*; use lvmdap_rs::pyfits::read_hdus_raw; use lvmdap_rs::fits_table::hdu_bytes; use std::io::{Read, Write};
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    while i < v.len() {
        let n = v[i] as usize; i += 1;
        let p = String::from_utf8(v[i..i + n].iter().map(|&x| x as u8).collect()).unwrap(); i += n;
        let prof = if v[i] != 0.0 { "compact" } else { "full" }; i += 1;
        let hdus = read_hdus_raw(std::path::Path::new(&p)).unwrap();
        let out = dap_product_hdus(&hdus, prof).unwrap();
        let mut bytes = Vec::new(); for (h, d) in &out { bytes.extend(hdu_bytes(h, d).unwrap()); }
        o.push(bytes.len() as f64); o.extend(bytes.iter().map(|&x| x as f64));
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
