"""Extract the shared plot inputs from saved cube-analysis FITS products."""
import hashlib
import json
from pathlib import Path
import sys

from astropy.io import fits
import numpy as np


def plane(hdu, name):
    index = next(int(key[5:]) for key in hdu.header if key.startswith("NAME_") and hdu.header[key] == name)
    return hdu.data[index].astype(float)


def limits(values):
    lo, hi = np.percentile(values[np.isfinite(values)], [2, 98])
    return [float(lo), float(hi)]


def serial(array):
    return np.where(np.isfinite(array), array, None).tolist()


def heat(title, unit, data):
    return dict(title=title, unit=unit, xlabel="Cube X (pixel)", ylabel="Cube Y (pixel)",
                xlim=[0, data.shape[1]], ylim=[0, data.shape[0]], clim=limits(data), image=serial(data))


def line(title, wave, *curves):
    return dict(title=title, unit="", xlabel="Wavelength ($\\AA$)", ylabel="Flux density",
                xlim=[float(wave[0]), float(wave[-1])], ylim=limits(np.concatenate(curves)),
                x=wave.tolist(), curves=[serial(y) for y in curves])


def main():
    path, out = map(Path, sys.argv[1:3])
    spectrum = path / "avg_cube-3489.model.fits.gz"
    maps = path / "cube-3489.cube.dap.fits.gz"
    with fits.open(spectrum) as h:
        header = h[0].header
        data = h[0].data.squeeze()
        assert data.ndim == 2
        wave = header["CRVAL1"] + header["CDELT1"] * (np.arange(data.shape[-1]) + 1 - header.get("CRPIX1", 1))
        idx = {header[key]: int(key[4:]) for key in header if key[4:].isdigit() and key.startswith("NAME")}
        observed, model = (data[idx[key]].astype(float) for key in ("org_spec", "model_spec"))
        sel = (wave >= 6400) & (wave <= 6750)
        spec = [line("Observed and stellar model", wave[sel], observed[sel], model[sel]),
                line("Observed minus stellar model", wave[sel], (observed-model)[sel])]
    with fits.open(maps) as h:
        ha = h["BEST_ELINES_R_1_C01"]
        gas = [heat(r"H$\alpha$ flux", "Saved flux units", plane(ha, "flux_Halpha_6562.85_best_C01")),
               heat(r"H$\alpha$ velocity", "km/s", plane(ha, "vel_Halpha_6562.85_best_C01"))]
        rsp = h["RSP"]
        stellar = [heat(r"$T_{\mathrm{eff}}$", "K", plane(rsp, "Teff")),
                   heat("[Fe/H]", "dex", plane(rsp, "Fe"))]
    payload = {"spectrum": spec, "halpha": gas, "stellar": stellar}
    out.write_text(json.dumps(payload, allow_nan=False))
    print("fixture SHA-256", hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
