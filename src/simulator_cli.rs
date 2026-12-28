//! Native entry point for the LVM-DAP simulator.
use crate::astropy_ecsv_write::ecsv_atable_text;
use crate::fits_table::hdu_bytes;
use crate::gas_output::{PyNum, SpecId};
use crate::py_argparse::{Exit, Parser};
use crate::rng::LegacyRandomState;
use crate::sim_spec_rsp::{load_simulator_inputs, synthesize_simulator_frame, SimulatorSampling};
use crate::simulator_table::assemble_simulator_table;
use crate::synthesis::{MaskList, RspSingleArgs};
use serde_yaml::Value;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

fn parameters(cfg: &Value, key: &str) -> Result<[Option<PyNum>; 4], String> {
    let values = cfg[key].as_sequence().filter(|v| v.len() == 4)
        .ok_or_else(|| format!("Simulator configuration requires four {key} values"))?;
    let mut result = [None; 4];
    for (slot, value) in result.iter_mut().zip(values) {
        *slot = Some(match value.as_i64() {
            Some(i) => PyNum::Int(i),
            None => PyNum::Float(value.as_f64().ok_or_else(|| format!("Invalid {key} value"))?),
        });
    }
    Ok(result)
}

fn run(args: &[String], now: f64) -> Result<(), Exit> {
    let usage = "usage: lvm-dap-sim [-h] [-n_sim N] [-n_st N] [-f_st SCALE] [-f_el SCALE]\n                   [-dap_fwhm FACTOR] [-d] lvm_file label config_yaml\n";
    let p = Parser {
        prog: "lvm-dap-sim", usage, help: usage, positionals: &["lvm_file", "label", "config_yaml"],
        options: &[&["-h", "--help"], &["-n_sim"], &["-n_st"], &["-f_st"], &["-f_el"],
                    &["-dap_fwhm"], &["-d", "--debug"]],
        known: false, nargs: &[0, 1, 1, 1, 1, 1, 0], required: &[], check: None,
    };
    let a = p.parse(args)?;
    let fail = |error: String| (1, String::new(), format!("{error}\n"));
    let n = |i: usize, default: usize| a.values.get(i).and_then(Option::as_ref)
        .map_or(Ok(default), |v| v[0].parse::<usize>().map_err(|e| fail(e.to_string())));
    let f = |i: usize, default: f64| a.values.get(i).and_then(Option::as_ref)
        .map_or(Ok(default), |v| v[0].parse::<f64>().map_err(|e| fail(e.to_string())));
    let spectra = n(1, 10)?;
    let sampling = SimulatorSampling { stars: n(2, 10)?, stellar_scale: f(3, 10.0)?,
                                      emission_scale: f(4, 1.0)?, fwhm_factor: f(5, 2.354)? };
    let label = &a.positionals[1];
    if label.contains(['/', '\\']) {
        return Err(fail("Simulator label must be a single path component".into()));
    }
    let show = crate::npcompat::py_repr_f64;
    let label = format!("sim_{label}_{spectra}_{}_{}_{}", sampling.stars,
                        show(sampling.stellar_scale), show(sampling.emission_scale));
    simulate(Path::new(&a.positionals[0]), Path::new(&a.positionals[2]), &label, spectra, &sampling, now)
        .map_err(fail)
}

fn simulate(source: &Path, yaml: &Path, label: &str, spectra: usize,
            sampling: &SimulatorSampling, now: f64) -> Result<(), String> {
    let io = |e: std::io::Error| e.to_string();
    let cfg: Value = serde_yaml::from_reader(File::open(yaml).map_err(io)?).map_err(|e| e.to_string())?;
    let root = cfg["lvmdap_dir"].as_str().ok_or("Missing lvmdap_dir")?;
    let path = |key: &str| cfg[key].as_str().map(|v| PathBuf::from(v.replace("..", root)))
        .ok_or_else(|| format!("Missing simulator path {key}"));
    let out = path("output_path")?;
    let stellar = out.join(label);
    let gas = out.join(format!("elines_{label}"));
    let coeffs = out.join(format!("coeffs_{label}"));
    let fits = out.join(format!("sim_{label}.fits"));
    let single = out.join(format!("single_{label}"));
    let junk = out.join(format!("sim_junk_{label}.fits"));
    let mut fit = RspSingleArgs::new(path("rsp_file")?, path("config_file")?, &junk.to_string_lossy());
    fit.ssp_nl_fit_file = Some(fit.ssp_file.clone());
    fit.sigma_inst = cfg["sigma_inst"].as_f64();
    fit.mask_list = Some(MaskList::File(path("mask_file")?));
    fit.elines_mask_file = Some(path("emission_lines_file")?);
    fit.min = Some(-1.);
    fit.max = Some(1.);
    fit.w_min = cfg["w_range"][0].as_f64();
    fit.w_max = cfg["w_range"][1].as_f64();
    fit.nl_w_min = cfg["w_range_nl"][0].as_f64();
    fit.nl_w_max = cfg["w_range_nl"][1].as_f64();
    fit.redshift_set = parameters(&cfg, "redshift")?;
    fit.sigma_set = parameters(&cfg, "sigma")?;
    fit.av_set = parameters(&cfg, "AV")?;
    fit.lvmdap_dir = Some(root.into());
    fit.fit_gas = !cfg["ignore_gas"].as_bool().ok_or("Missing ignore_gas")?;
    let mut inputs = load_simulator_inputs(source, &path("DAP_output_in")?, &path("DAP_table_in")?, spectra)?;
    if cfg["clear_outputs"].as_bool().unwrap_or(false) {
        crate::pyio::clean_preview_results_files([&stellar, &gas, &single, &coeffs, &fits])
            .map_err(|e| format!("{e:?}"))?;
    }
    let seed = u32::try_from(crate::pyio::print_time(false, None, true, now))
        .map_err(|_| "Simulator clock seed is outside the NumPy 32-bit range")?;
    let mut rng = LegacyRandomState::new(seed);
    let original_flux_is_f32 = matches!(&inputs.model, crate::pyfits::Pixels::F32(_));
    synthesize_simulator_frame(&mut inputs, &fit, sampling, &mut rng, |row, _, synth| {
        let err = |e| format!("Simulator row {row}: {e:?}");
        synth.fit3d_output_gas_emission(&gas, Some(SpecId::One(row as i64)), true).map_err(err)?;
        synth.output_coeffs_mc(&coeffs, row == 0).map_err(err)?;
        synth.output_rsp_with_flux_dtype(&stellar, original_flux_is_f32).map_err(err)
    })?;
    {
        let mut writer = BufWriter::new(File::create(&fits).map_err(io)?);
        for (header, raw) in &inputs.source {
            writer.write_all(&hdu_bytes(header, raw).map_err(|e| format!("{e:?}"))?).map_err(io)?;
        }
        writer.flush().map_err(io)?;
    }
    let table = assemble_simulator_table(inputs.dap, &inputs.source_ids, &stellar, &coeffs)?;
    fs::write(out.join(format!("{label}.dap.ecsv")), ecsv_atable_text(&table)?).map_err(io)
}

/// Run the command with its starting clock time; fixed times support reproducible replays.
pub fn simulator_main(args: &[String], now: f64) -> Exit {
    run(args, now).err().unwrap_or((0, String::new(), String::new()))
}
