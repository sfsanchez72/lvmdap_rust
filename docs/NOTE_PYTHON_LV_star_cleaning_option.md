# Note for the Python session: choice of the LV star cleaning and fallback to the template fit

Date: 2026-12-30. From: LVM-DAP Rust session (Rust 3.2.1, local commit dd63e76, not yet released).
Owner decisions of 2026-12-30: keep fac00ed as the default, make both methods selectable in the YAML, and use the
previous method where the first-pass fits of the neighbours are bad (judged by their chi2).
Python base: `lvmdap/_cmdline/dap_clean_st_mw.py` at fac00ed (sdss/lvmdap main bf5792b).

## 1. New YAML keys (general YAML, after `lv_star_min_gaia_frac: 0.1`)

```yaml
# LV cleaning of the Gaia stars: guess (first-pass stellar models, default) or
# template (RSP template fit with the Gaia Teff, log g and A0, star error added; before fac00ed).
lv_star_cleaning_method: guess
# guess only: a fiber whose star-free neighbours have a bad first-pass fit (median MIN_CHISQ above this
# factor times the frame median) takes the template fit instead (PT gaia_clean_method = 2). null = never.
lv_star_guess_chi2_factor: null
```

- Key absent or null: `guess`. Any value other than `guess` or `template`:
  `ValueError: lv_star_cleaning_method must be guess or template, not <value>`.
- `lv_star_guess_chi2_factor` absent or null: no fallback (exactly fac00ed; default since the IC 1613 test, owner 2026-12-30).

## 2. `template`: the code before fac00ed

Restore, for this method only, the block that fac00ed removed from `main` (`rest`, `mw_redshift`, `mw_prior`,
`star_emission_mask` and `clean_gaia_star_fibers(original, stars, pt, flux, error, bad, seeing, method='subtract', ...)`),
and the previous products: no `gaia_frac` from the guess, no star in MODEL,
`MWERR = ('OBS+FGVAR+STAR', 'Observed, MW and Gaia-star variance')` and the history
`Observed, MW-model and Gaia-star errors added in quadrature.`

## 3. `guess` with the chi2 fallback

### 3a. `subtract_star_guess(..., chi2=None)`

New argument `chi2`: None, or `(values, threshold)`, where `values` is the first-pass `MIN_CHISQ` per PT row.

- After the existing check `if neighbors.size < min_neighbors or not finite[i].any(): continue`, add:
  ```python
  if chi2 is not None:
      values, threshold = chi2
      if not np.median(values[neighbors]) <= threshold:   # NaN also falls back
          fallback[i] = True
          continue
  ```
  `fallback = np.zeros(len(pt), bool)` is created next to `cleaned`.
- `warning = contains & ~cleaned & ~faint & ~fallback`.
- After the existing log line, when `chi2` is given:
  `# Gaia star guess: {fallback.sum()} fibers left to the template fit (median first-pass chi2 of the neighbors > {threshold:g})`
- Return `guess, fallback`; leave the PT columns to the caller (section 3c), or set them there in the same way.

### 3b. Threshold, in `main`

```python
factor = yaml_config.get('lv_star_guess_chi2_factor')
chi2 = None
if factor is not None:
    rsp = Table(hdus['RSP'].data)                      # first-pass DAP, the same file as PT
    by_id = dict(zip(np.asarray(rsp['id']).astype(str), np.asarray(rsp['MIN_CHISQ'], float)))
    values = np.array([by_id.get(str(k), np.nan) for k in pt['id']])
    threshold = float(factor) * np.median(values[np.isfinite(values)])
    chi2 = (values, threshold)
```

The median is over the finite `MIN_CHISQ` of all the frame's apertures. In IC 1613 (3489, Rust-binned frame, first pass
of the Python control run), the median is 4.4, the 90th percentile 9.2 and the maximum 14.5, so the threshold is
about 8.7. Star apertures and the rest have similar values (4.4 and 4.3).

### 3c. Template fit of the fallback fibres

`clean_gaia_star_fibers` needs an optional argument `only=None` (a bool array). Loop only over
`contains_mw & only`, and set `warning = contains_mw & only & ~replaced`. With `only=None` nothing changes, so the
Magellanic Cloud cleaning is unaffected. Then, in `main`:

```python
star_model, fallback = subtract_star_guess(..., chi2=chi2)
method = pt['cleaned'].astype(np.int16)                # 1 = guess
if fallback.any():
    before = flux.copy()
    template_flags = clean_gaia_star_fibers(original, stars, pt_copy, flux, error, bad, seeing, method='subtract',
                                            wave=wave, rsp_file=info['rsp_file'], emission_mask=star_emission_mask,
                                            verbose=..., only=fallback)
    for i in np.flatnonzero(fallback):
        cleaned[i] = template cleaned[i]; warning[i] = template warning[i]
        if cleaned[i]:
            method[i] = 2
            star_model[i] = before[i] - flux[i]
            total = np.nansum(np.where(np.isfinite(stellar[i]), stellar[i], 0.0))
            pt['gaia_frac'][i] = np.nansum(star_model[i]) / total if total > 0 else np.nan
pt['gaia_clean_method'] = method                       # 0 not cleaned, 1 guess, 2 template
```

- In the template fibres, the star error is added to `error`, as in the template method.
- In Rust the template call writes into a copy of the PT flags, and only the rows in `fallback` are merged back.
  `gaia_mw_star` is the same in both calls.

### 3d. `archive_mw_component`

- Add `('gaia_clean_method', 'I')` to the list of PT flags copied to the refit PT.
- If any fibre has `gaia_clean_method == 2`, write `MWERR = 'OBS+FGVAR+STAR'` with the Gaia-star history line;
  otherwise keep `OBS+FGVAR`.
- `star_model` (guess and template stars) is added to `model_spec` and `mod_joint_spec` as in fac00ed.

## 4. Test (port of the Rust `bad_neighbor_fits_go_to_the_template`)

Use the ring of `tests/test_lv_star_guess.py` with 6 neighbours, `gaia_frac = 0.8` and threshold 5.0:

- neighbour chi2 `[1, 1, 1, 9, 9, 9]`: median 5 <= 5, so the fibre is subtracted with the guess; no fallback.
- neighbour chi2 `[9, 9, 9, 9, 1, 1]`: median 9 > 5, so the fibre falls back, is not cleaned by the guess, and gets
  no warning from the guess.

## 5. Rust evidence and status

- Rust 3.2.1 (dd63e76) implements sections 1-4 (`gaia_star_clean::star_guess_rings`, `clean_gaia_star_fibers_only`,
  `clean_st_mw_main`, `mw_archive`). The difference from Python fac00ed is recorded in `port/discrepancies.md`.
- An IC 1613 reanalysis (3489 binned, the YAML and seed of the Python `control` run, `guess` and `template`) is running.
  Its counts and figure will be in `analysis/lvstar_3489_results/`.
- The owner will choose the release and deployment of both versions.
