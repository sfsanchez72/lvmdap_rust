"""Compare simulator synthesis with a diagnostic-only overlay of pinned Python."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from astropy.io import fits
import numpy as np

from check_wls import native_driver
import mpl_stub

SPECTRA = ("model_min", "model_ssp_min", "model_ssp_min_uncorr", "model_joint",
           "raw_model_elines", "raw_flux_no_gas", "res_ssp", "res_joint", "res_ssp_no_corr")
DIAGNOSTIC = "BEGIN non-linear parameters taken"

DRIVER = """
use lvmdap_rs::{gas_output::PyNum::Float, synthesis::*};
use std::{env, fs, path::PathBuf};

fn main() {
    let args: Vec<_> = env::args().collect();
    let verbosity = args[5].parse::<i64>().unwrap();
    let input: Vec<_> = fs::read(&args[1]).unwrap().chunks_exact(8)
        .map(|b| f64::from_ne_bytes(b.try_into().unwrap())).collect();
    let n = (input.len() - 36) / 5;
    let (w, rest) = input.split_at(n);
    let (f1, rest) = rest.split_at(n);
    let (e1, rest) = rest.split_at(n);
    let (f2, rest) = rest.split_at(n);
    let (e2, coeffs) = rest.split_at(n);
    let mut a = RspSingleArgs::new(PathBuf::from(&args[2]), PathBuf::from(&args[3]), "NOT_USED");
    a.ssp_nl_fit_file = Some(a.ssp_file.clone());
    a.lvmdap_dir = Some(args[4].clone());
    a.sigma_inst = Some(1.0);
    a.w_min = Some(3600.0);
    a.w_max = Some(9500.0);
    a.nl_w_min = Some(3750.0);
    a.nl_w_max = Some(4200.0);
    a.r_v = Some(3.1);
    a.extlaw = Some("CCM".into());
    a.redshift_set = [Some(Float(0.0001)), Some(Float(0.00005)), Some(Float(-0.001)), Some(Float(0.001))];
    a.sigma_set = [Some(Float(1.0)), Some(Float(0.1)), Some(Float(0.1)), Some(Float(5.0))];
    a.av_set = [Some(Float(0.1)), Some(Float(0.1)), Some(Float(0.0)), Some(Float(1.0))];
    a.full_verbose = verbosity;
    a.coeffs_input = Some(coeffs.to_vec());
    a.fit_gas = false;
    let mut s = model_rsp_elines_single_main(w, f1, e1, &a).unwrap();
    save(&s, verbosity, &args[6]);
    a.redshift_set[0] = Some(Float(0.0002));
    a.sigma_set[0] = Some(Float(1.2));
    a.av_set[0] = Some(Float(0.15));
    model_rsp_elines_single_main_master(&mut s, w, f2, e2, &a).unwrap();
    save(&s, verbosity, &args[7]);
}

fn save(s: &StellarSynthesis, verbosity: i64, file: &str) {
    assert_eq!(s.full_verbose, verbosity);
    assert_eq!(s.valid_flux, 1);
    let sp = s.spectra.as_ref().unwrap();
    let arrays = [&sp.model_min, &sp.model_ssp_min, &sp.model_ssp_min_uncorr, &sp.model_joint,
                  &sp.raw_model_elines, &sp.raw_flux_no_gas, &sp.res_ssp, &sp.res_joint, &sp.res_ssp_no_corr,
                  &s.mc.coeffs_ssp_mc];
    let bytes: Vec<_> = arrays.into_iter().flat_map(|v| v.iter().flat_map(|x| x.to_ne_bytes())).collect();
    fs::write(file, bytes).unwrap();
}
"""


def compare(label, expected, actual):
    assert expected.shape == actual.shape, (label, expected.shape, actual.shape)
    different = (expected.view(np.uint64) != actual.view(np.uint64)) & ~(np.isnan(expected) & np.isnan(actual))
    if np.any(different):
        i = np.flatnonzero(different)[0]
        absolute = np.abs(expected[different] - actual[different])
        raise AssertionError(f"{label}: {different.sum()} differences; first at {i}: "
                             f"{expected[i]!r}, {actual[i]!r}; max abs {np.nanmax(absolute)!r}")


def main():
    ref, evidence = (Path(item).resolve() for item in sys.argv[1:3])
    root = Path(__file__).resolve().parents[2]
    data = root / "tests/reference/_examples/data"
    tpl = Path("/storage/LVM/lvmdap/desi_templates/desi-d48ts-obs-cl-36.fits")
    evidence.mkdir(exist_ok=True)
    flux = np.array(fits.getdata(data / "m_lvmSCFrame-00006109.fits")[:2], dtype=np.float64)
    error = np.array(fits.getdata(data / "e_m_lvmSCFrame-00006109.fits")[:2], dtype=np.float64)
    bad = ~(np.isfinite(flux) & np.isfinite(error))
    flux[bad] = 0
    error[bad] = 0
    wave = 3600.0 + 0.5 * np.arange(flux.shape[1])
    coeffs = np.zeros(36)
    coeffs[[2, 9]] = [0.25, 0.75]
    legacy = ref / "_legacy"
    (evidence / "fit.config").write_text((legacy / "auto_ssp_LVM.config").read_text().replace("../_legacy/", str(legacy) + "/"))
    np.r_[wave, flux[0], error[0], flux[1], error[1], coeffs].tofile(evidence / "input.bin")

    sys.path.insert(0, str(ref))
    mpl_stub.install()
    from lvmdap.modelling import auto_rsp_tools as rsp
    from lvmdap.modelling.synthesis import StellarSynthesis
    mpl_stub.arm()
    kwargs = dict(ssp_nl_fit_file=str(tpl), config_file=str(evidence / "fit.config"), out_file="NOT_USED",
                  ssp_file=str(tpl), sigma_inst=1.0, w_min=3600.0, w_max=9500.0, nl_w_min=3750.0, nl_w_max=4200.0,
                  input_redshift=0.0001, delta_redshift=0.00005, min_redshift=-0.001, max_redshift=0.001,
                  input_sigma=1.0, delta_sigma=0.1, min_sigma=0.1, max_sigma=5.0,
                  input_AV=0.1, delta_AV=0.1, min_AV=0.0, max_AV=1.0, R_V=3.1, extlaw="CCM",
                  fit_gas=False, sps_class=StellarSynthesis, coeffs_input=coeffs, lvmdap_dir=str(ref))
    np.random.seed(216)
    try:
        rsp.model_rsp_elines_single_main(wave, flux[0], error[0], **kwargs)
    except NameError as error_original:
        if error_original.name != "full_verbose":
            raise
        (evidence / "original-error.txt").write_text(f"{type(error_original).__name__}: {error_original}\n")
    else:
        raise AssertionError("the original pinned driver should raise NameError")

    original = Path(rsp.__file__).read_bytes()
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / "auto_rsp_tools.py"
        source.write_bytes(original)
        patch = root / "port/patches/python-2.1.6-simulator-verbosity.patch"
        subprocess.run(["patch", "--batch", "--forward", str(source), "-i", patch], check=True)
        namespace = dict(vars(rsp))
        exec(compile(source.read_bytes(), str(source), "exec"), namespace)
    assert Path(rsp.__file__).read_bytes() == original
    model = namespace["model_rsp_elines_single_main"]
    for verbosity in (0, 1):
        capture = io.StringIO()
        with contextlib.redirect_stdout(capture), np.errstate(all="ignore"):
            np.random.seed(216)
            _, first = model(wave, flux[0], error[0], full_verbose=verbosity, **kwargs)
            for case, row in enumerate((first, None)):
                if row is None:
                    _, row = model(wave, flux[1], error[1], full_verbose=verbosity, SPS_master=first, **dict(
                        kwargs, input_redshift=0.0002, input_sigma=1.2, input_AV=0.15))
                assert row.full_verbose == verbosity and row.valid_flux == 1
                np.concatenate([*(row.spectra[key] for key in SPECTRA), row.coeffs_ssp_MC]).tofile(
                    evidence / f"python-{verbosity}-{case}.bin")
        (evidence / f"python-{verbosity}.log").write_text(capture.getvalue())
        assert capture.getvalue().count(DIAGNOSTIC) == 2 * verbosity

    # native_driver compiles and links the library in the guarded allocation.
    with native_driver(None, DRIVER) as run:
        for verbosity in (0, 1):
            outputs = [evidence / f"rust-{verbosity}-{case}.bin" for case in range(2)]
            stdout = run(b"", evidence / "input.bin", tpl, evidence / "fit.config", ref, str(verbosity), *outputs).decode()
            assert stdout.count(DIAGNOSTIC) == 2 * verbosity
            (evidence / f"rust-{verbosity}.log").write_text(stdout)
    for case in range(2):
        quiet = np.fromfile(evidence / f"python-0-{case}.bin")
        for engine, verbosity in (("python", 1), ("rust", 0), ("rust", 1)):
            compare(f"{engine} verbosity {verbosity} case {case}", quiet, np.fromfile(evidence / f"{engine}-{verbosity}-{case}.bin"))
    outcome = dict(status="passed", spectra=list(SPECTRA), samples_per_spectrum=wave.size, coefficients=coeffs.size,
                   cases=["initial spectrum", "reused synthesis state"], full_verbose=[0, 1])
    (evidence / "outcome.json").write_text(json.dumps(outcome, indent=2) + "\n")
    print("Simulator stellar model and residuals match Python under both verbosity settings.")


if __name__ == "__main__":
    main()
