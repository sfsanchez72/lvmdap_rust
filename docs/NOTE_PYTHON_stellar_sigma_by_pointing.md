# Note for the Python session: stellar sigma* limit of the Magellanic Cloud pointings (Rust, 2026-12-30)

Owner decision of 2026-12-30, implemented in the Rust `lvm-dap-run` (Rust commit after 384a31a, unreleased with the
grid_self change). To keep both pipelines equal, the same rule is needed in `lvmdap/_cmdline/local_runner.py`.

In `run_prepared`, after `if pointing_note: config['pointing_note'] = pointing_note` and before the YAML is written:

- Only when `config.get('gas_prior_source') in CLOUDS` (kind `cloud`). Milky Way pointings: no change. Local Volume
  galaxies: no change, because `dap_clean_st_mw` already widens `sigma` to `[sigma[0], 10, sigma[2], 300]` in the
  refit, and a first-pass `stellar_sigma` would cap the stars there.
- If `config.get('stellar_sigma')` is None and `config.get(f'stellar_sigma_{kind}')` is not None:
  - validate it as `_stellar_sigma_settings` does (four finite numbers, step >= 0, 0 <= min <= start <= max),
    with the error prefixed by the key name;
  - `config['stellar_sigma'] = config[f'stellar_sigma_{kind}']`;
  - if `config.get('stellar_grid_self_sigma_range')` is None: set it to `float(upper limit)`;
  - print `# Stellar sigma* by pointing ({kind}): stellar_sigma = {value}, grid sigma* half width {range}`;
  - write the YAML.
- Packaged general YAML, after `stellar_sigma: null`:

      stellar_sigma_cloud: [30, 10, 0.1, 90]

The cloud value (about 3 x the SMC literature dispersion of 27.5 km/s) is a proposal; the owner may change it.
Evidence: Rust simulations in `analysis/sim_gridself_results/` (stars-only wide run).
