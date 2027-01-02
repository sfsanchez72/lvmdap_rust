# Note for the Python session: stellar velocity window of the LV refit (Rust, 2027-01-01)

Owner decision of 2027-01-01 ("This should be modified" also for the Python version), implemented in the Rust 3.2.5
candidate. To keep both pipelines equal, the same change is needed in Python 2.1.6 (checked against 17a833d).

## Problem

The second pass of the Local Volume galaxies (`lvmdap/_cmdline/dap_clean_st_mw.py`, lines 1149-1156) widens the
redshift range, `auto_z_min/max` and `gas_map_velocity_half_range_kms` to the galaxy redshift +-500 km/s and `sigma` to
300 km/s, but it keeps `velocity_tolerance` (150 km/s in the survey YAML). The refit then narrows the stellar velocity
again with that value in three places:

1. `lvmdap/_cmdline/dap.py` line 752 (LV tracer): the integrated stellar window is `z_bright +- velocity_tolerance`.
2. `lvmdap/_cmdline/dap.py` lines 835-839: the combined stellar/gas window
   `[min(z_stars, z_gas) - velocity_tolerance, max(z_stars, z_gas) + velocity_tolerance]` replaces the +-500 km/s.
3. `lvmdap/dap_core.py` line 7958 (`stellar_kinematics_method == 'grid'`, used by the LV refit): the stellar grid covers
   `z_start +- velocity_tolerance`, clipped to the absolute window of item 2, which is not re-centred per fibre.

Result: in the LV refit every directly fitted stellar velocity must lie within the integrated stellar/gas velocities
+-150 km/s. Example, NGC 1365 (exposure 6101, binned): second-pass log
`# Combined stellar/gas redshift range: 0.00446815 .. 0.00591185 (tolerance=150 km/s)`, i.e. 1340-1772 km/s for every
fibre; fibres on the side of a galaxy that rotates by more than about 150 km/s from the systemic velocity are clipped.
The first pass, the gas fits and the emission-line matching are not concerned.

## Change (as in Rust)

- New optional YAML/namespace key `stellar_velocity_tolerance` (km/s; default None = `velocity_tolerance`). It replaces
  `velocity_tolerance` in the three places above, and only there (not in the gas fits, the peak matching, PEK, or the
  grid_self default half width).
- In `dap_clean_st_mw.py`, next to `gas_map_velocity_half_range_kms=500.0`: if `yaml_config.get('stellar_velocity_tolerance')`
  is None, set `yaml_config['stellar_velocity_tolerance'] = 500.0` (a value already in the YAML is kept).
- The print of item 2 reports `tolerance=500.0 (stellar_velocity_tolerance) km/s` when the key is set.

Cost: the LV `grid` search covers +-500 km/s instead of +-150 km/s at 5 km/s steps (about 3.3 times more velocity nodes)
for the directly fitted (bright) spectra of the refit only.

Rust files: `src/dap_conf.rs` (LV tracer window and combined window), `src/rss_adopt_fit.rs` (`grid` half width),
`src/clean_st_mw_main.rs` (the refit YAML). Recorded in `port/discrepancies.md` until Python has the same change.

## Test in Rust (1 Jan 2027)

Binned 6101 (NGC 1365), production YAML with `stellar_kinematics_method: fourier_grid`, build of the 3.2.5 candidate:
the first pass is unchanged (`-0.00048271 .. 0.00060722 (tolerance=150 km/s)`), and the refit after cleaning reports
`0.00330084 .. 0.00705111 (tolerance=500.0 (stellar_velocity_tolerance) km/s)`, i.e. 990-2114 km/s instead of
1340-1772 km/s. The other second-pass settings (redshift and auto-z limits of 500 km/s, gas-map half range 500 km/s,
sigma maximum 300 km/s, SN_CUT_ST 2.5) are as before. The stellar velocities of the fibres were not compared before
and after the change. Python: pending.
