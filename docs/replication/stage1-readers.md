# Stage 1 · Real inputs: `load_LVM_rss` and `sky_hack_f`

Reference A: `sdss/lvmdap@8d5549427a5dfd86f21f1d017831c024d18ea1d9`. `lvmdap/dap_tools.py` has
sha256 `4f363f15107939202ad5100438ebb268fbd8141b703c0b987d8d68e197febeaf`.

| Symbol | Python span | Span sha256 (16) | Rust |
|---|---|---|---|
| `load_LVM_rss` | `dap_tools.py:1714-1853` | `87a6b33eb1836749` | `src/readers.rs::load_lvm_rss` |
| `sky_hack_f` | `dap_tools.py:1624-1712` | `e5b5c1f0b0ed7d67` | `src/readers.rs::sky_hack_f` |

Production call (`dap_core.py:2099`): `load_LVM_rss(lvm_file, ny_range, nx_range, sky_hack, m2a=1,
get_lsf=True, get_mask=True, flux_scale)`.

## Method record (gate 1)

The steps below follow the Python execution order. Every item is translated as written.

1. `fits.open(memmap=False)`. Extensions are looked up by EXTNAME, case-insensitively, and the first
   match wins.
2. `MASK`: a copy in the file dtype (uint8 in SFrames). If MASK is absent, an all-zero uint8 array is used.
3. `LSF` when `get_lsf`: `np.float32(LSF/2.354)`. With a float32 LSF, NumPy 2 weak-scalar rules divide in
   float32 by `float32(2.354)`. With a float64 LSF the division is in float64 and the result is cast to float32. A
   missing LSF raises `KeyError`, which is not caught.
4. Header: if FLUX has no `CRVAL1`, the primary header replaces the FLUX header for every later access.
5. Errors:
   - `IVAR` gives `1/np.sqrt(IVAR)` in the IVAR dtype. It is wrapped in a new HDU named `ERROR` and appended to the list.
   - `ERR` is read and wrapped, but **never appended**. Its absence prints `# No ERR extension`.
   - `hdu['ERROR']` returns the **first** ERROR HDU. A file ERROR extension therefore wins over the
     IVAR-derived one. A file with only ERR falls through to the fallback estimate:
     `0.1*nanstd(flux - median_filter(flux, size=(1,51)), axis=1)` per row. This path is not yet translated
     (Rust returns an explicit error), and no real file exercises it in the pilot.
6. Wavelengths: `CRVAL1 + i*CDELT1` for `i < NAXIS1` in float64, then `*m2a`. **CRPIX1 is ignored.**
7. `mean_flux = np.nanmedian(flux[:, 5000:6000])` on the flattened selection in the flux dtype. For an even
   count it is the mean of the two central values in float32. If `mean_flux > 1e-3` (a float32 comparison),
   `flux_scale = 1` and the value is printed with NumPy `str`.
8. Flux and errors are multiplied by `flux_scale` in their own dtype, as float32 times `float32(scale)`.
9. Header `CRVAL1`, `CDELT1` are multiplied by `m2a`. `NAXIS1` and `NAXIS2` are set from the FLUX shape.
10. If `sky_hack == True`, Python prints `# sky re-evaluated`. `sky_hack_f` first reads the **undefined global
    `hdu`**, so it always raises `NameError`. The bare `except` prints `# sky-hack did not work`. **The sky
    correction never changes the data in 2.1.6.** A missing SKY extension gives the same messages.
11. `nx_range` uses Python slicing on flux, errors, mask, LSF and wavelengths. Then `NAXIS1 = hi - lo + 1`,
    **one more than the sliced length**, and `CRVAL1 += lo*CDELT1`, using the raw `lo` even when it is negative.
12. `ny_range` uses Python slicing on rows, then `NAXIS2 = hi - lo + 1`.
13. `eflux = np.abs(eflux)`.

The printed lines are part of the compared output, in order.

## Known imperfections preserved as regression cases

| ID | Behaviour |
|---|---|
| R1-1 | CRPIX1 is ignored in the wavelength grid |
| R1-2 | ERR extension is ignored (never appended) |
| R1-3 | File ERROR wins over IVAR when both exist |
| R1-4 | `sky_hack_f` always fails with `NameError` |
| R1-5 | `NAXIS1/NAXIS2 = hi - lo + 1` after trimming |
| R1-6 | `CRVAL1` shift uses the raw, possibly negative `nx_range[0]` |

These are deferred-correction candidates only. They will not be changed in this phase.

## Not yet replicated

These cases raise an explicit Rust error and stay open:

- BSCALE/BZERO-scaled images;
- integer FLUX;
- printing of a float64 `mean_flux` in scientific notation.

The fallback error estimate (no IVAR and no ERROR) is now replicated by `readers::fallback_error`, which is
shared with `load_in_rss`. An `ERR` extension is read but never appended, so when IVAR and ERROR are both
absent the fallback overwrites ERR (R1-9). The derived-file run below covers this.

## Validation

`tests/extra/pilot_load_lvm_rss.sh` runs every case in Python and in Rust, then compares bit patterns,
dtypes, shapes, header values and log lines.

- **Data:** exposures 6109, 3489, 6101 and 9379, binned SFrames at the SHA-256 values in the handoff manifest.
- **Cases:**
  - production options, with sky-hack on and off;
  - signature defaults;
  - row subsets: a subset, negative bounds, and bounds past the end (wavelength bounds also extend below zero);
  - a wavelength subset, and wavelength and row subsets combined;
  - `flux_scale=1`;
  - `m2a=10`.
- **Negative controls**, applied to the Rust output on 6109; each must be detected:
  - a row swap;
  - an off-by-one row roll;
  - a 1-ULP change in one flux value;
  - one mask bit flipped;
  - errors scaled by 1e-7;
  - a half-pixel wavelength shift (CRPIX1 handling);
  - a missing log line.

Evidence is stored under `runs/A-8d55494/stage1/load_LVM_rss/` (untracked).

# Stage 1 · `read_PT`

Python `dap_tools.py:2695-2764`, Rust `src/readers.rs::read_pt`. The production call is
`read_PT(lvm_file, 'none', ny_range)`.

## Method record

- `agcam_coadd` is tested with `os.path.isfile` **relative to the working directory**. The literal `'none'`
  selects the guider branch if a file of that name exists. That branch uses astropy WCS and is not yet translated.
- `POSCIRA` and `POSCIDE` are read unconditionally, so `KeyError` is raised when they are absent, even though
  only `make_radec` uses them.
- `mask` is always `(targettype=='science') & (fibstatus==0)`. `nobad` affects only the row selection.
- When SLITMAP has `ra`/`dec`, those columns are **not** filtered by `sci`. `nobad=True` with flagged fibres
  therefore fails on column lengths (R1-7).
- `id` is `f"{EXPOSURE}.{fiberid}"`. Its NumPy dtype `<U{n}` is fixed by the full table before
  `ny_range` slicing (R1-8: Rust attempt 1 recomputed it after slicing; repaired).
- `exposure` is int64 (`hdr['exposure']*np.ones(n, dtype=int)`).

## Validation

Frames 6109, 3489, 6101 and 9379 were run as production, a row subset, negative bounds, bounds past the end, and
`nobad`: 20 of 20 exact for values, dtypes, column order and ids. The four pilot frames have no flagged fibres,
so R1-7 needs a synthetic case. Still open: the guider WCS, `fib_ra` and `make_radec` branches.

# Stage 1 · `load_in_rss`

Python `dap_tools.py:2057-2153`, Rust `src/readers.rs::load_in_rss`. It is reached through `load_input_data` for
`--in_rss` inputs.

## Method record

- Flux comes from HDU `nHDU` (default 0), and the header from the same HDU. When that HDU has no data
  (`None`), Python fails at the first statement that needs `.shape`. Rust reproduces the same exception text,
  following Python's statement order (missing error extension; LSF/MASK shape check; missing keyword;
  `None * float`).
- Errors come from `ERR` if present, otherwise `ERROR`, otherwise the fallback. Unlike `load_LVM_rss`, there is
  **no IVAR branch**, **no `mean_flux` test** (flux is always multiplied by `flux_scale`), **no sky step** and
  **no `abs()`** on the errors.
- Fallback: `e = np.ones(shape)` (float64), then
  `std = 0.1*np.nanstd(flux - median_filter(flux, size=(1,51)), axis=1)`, computed in the flux dtype (NEP 50
  keeps a float32 `std`), then `e[I,:] = std_now*e[I,:]`, where the NumPy scalar promotes to float64. The kernels
  are `npcompat::{median_filter_rows, nanstd_rows, np_sum}`: SciPy's `NI_Select` order with reflect boundaries,
  NumPy's `_nanvar` sequence, and pairwise summation with 8 accumulators and 128-element blocks.
- The wavelength count is the header `NAXIS1`. `wl = (CRVAL1 + i*CDELT1)*m2a`, computed in float64.
- Scaling: `x*flux_scale` is computed in the array dtype (float32 stays float32). The ERR/ERROR dtype is kept.
- LSF: `lsf[rows, cols]/2.354` in its own dtype; there is no float32 cast here, unlike `load_LVM_rss`. Without an
  LSF extension the result is `None`. The default MASK is uint8 zeros of the trimmed flux shape. A LSF or MASK
  whose shape differs from FLUX raises `ValueError` with Python's tuple repr.
- Trims print `# X-axis trimmed: [lo, hi]` and `# Y-axis trimmed: [lo, hi]`, use Python slice semantics, and
  set `NAXIS = hi-lo+1` and `CRVAL1 += lo*CDELT1` (after the m2a scaling).
- A missing file raises `FileNotFoundError` with Python's text.

## Validation

Archived as `runs/A-8d55494/63e61fa-wip/stage1-load_in_rss/pilot-real-derived/attempt-1` (manifest `5e4899028fa56602…`).

- Real IC342 RSS (float64, no error extension, so the fallback runs) and eIC342: 6 cases covering production,
  defaults, trims, negative bounds and `m2a`/`flux_scale`.
- Real LVM shared RSS (`nHDU=1`, ERROR, LSF, MASK) and its masked-LSF variant: 3 cases.
- Real shared RSS with `nHDU=0` (empty primary): Python's error, matched.
- Derived from IC342 (`tests/extra/make_in_rss_derived.py`, reproducible byte for byte): float32 flux with ERR,
  LSF and MASK; float32 without errors and with NaN runs (float32 fallback); ERR together with ERROR (ERR
  wins); mismatched LSF shape (error).
- Result: 17 of 17. 14 cases match bit for bit (values, dtypes, shapes, header subset, log) and 3 raise
  identical exceptions. 5 of 5 negative controls (one-ULP flips in fallback errors, float32 flux, LSF and
  wavelength; a truncated mask) were detected.
- NumPy/SciPy kernels alone: 74 cases (float32/float64, NaN fractions 0 to 0.5, ties, ±inf, real IC342) are
  bit-exact, except D3 (sign of a NaN created by `inf + -inf`).
- `load_LVM_rss` fallback (R1-9), on files derived from real SFrame 6109 (`tests/extra/make_lvm_rss_derived.py`):
  IVAR removed; IVAR replaced by ERR; NaN runs and an all-NaN fibre. 5 of 5 bit-exact. The 44 production-frame
  cases were re-run after the edit: 44 of 44.

Open paths: `nHDU` beyond the last HDU (Python `IndexError` text); non-float dtypes; BSCALE-scaled ERR.

# Stage 1 · `load_input_data` and `repair_masked_rss_spectra`

Python `dap_core.py:2014-2275` and `dap_tools.py:909-989`; Rust `src/input.rs`. The production call is
`_cmdline/dap.py:411`, with `mask_to_val` and `flux_scaling` taken from the configuration.

## Method record (LVM-frame branch)

- Order of operations, as in Python:
  1. Print `# Reading data in the LVMCFrame format...`.
  2. Call `load_LVM_rss(m2a=1, get_lsf=True, get_mask=True)`.
  3. If `np.median(wl) < 1`, set `wl *= 10e9`.
  4. Call `read_PT(file, 'none', ny_range)`.
  5. Print `# Mean wavelength {np.median(wl)}` using Python's float repr (`npcompat::py_repr_f64`).
- Mean LSF: `np.nanmedian(fits.open(file)['LSF'].data, axis=0) / 2.354`, computed on the **untrimmed** LSF
  extension and kept in its dtype (float32 for SFrames). Its length is therefore the full wavelength count even
  when `nx_range` is set, an imperfection that is preserved. NumPy reduces the column median to `(low+high)/2`
  in the dtype on both of its routes (the masked route below 600 rows, the 1-D route otherwise); an all-NaN
  column gives NaN. The `sigma_gas*np.ones` fallback cannot be reached on this branch, because `load_LVM_rss`
  already raises `KeyError` for a missing LSF.
- `bad_pixels = (mask != 0) | ~isfinite(flux) | ~isfinite(eflux) | (eflux <= 0)`, evaluated in the reader
  dtypes. The log line formats `100*mean` with `.3f`; ties round half to even, as in Python.
- `mask_to_val=True` calls `repair_masked_rss_spectra(error_inflation=1e6)`:
  - Flux and errors become float64 copies. `good = ~bad & finite & eflux > 0`.
  - `base_error = np.nanmedian(eflux[good])`, or 1.0 if that is empty, non-finite or ≤ 0.
  - For each fibre with bad pixels, the bad pixels are filled by `np.interp` over the pixel index, anchored
    on the good pixels only. `npcompat::np_interp` follows NumPy's slope form, exact-hit rule and NaN retry.
  - A fibre with no good pixels takes the fallback: the column nanmedian of the good pixels, interpolated
    over its finite columns, or zeros. The fallback is computed once, at the first such fibre.
  - The errors at bad pixels become `max(median(local good errors) or base_error, base_error) * 1e6`, using
    Python's `max` tie rule.
- `mask_to_val=False` returns float64 copies with NaN at the bad pixels.

## Validation

Archived as `runs/A-8d55494/b7e6cc7-wip/stage1-load_input_data/pilot-4frames-derived/attempt-1`
(manifest `9d58bb4c2917fca9…`).

- Real frames 6109, 3489, 6101 and 9379, each run 6 ways: production; `mask_to_val=False`; `sky_hack`;
  trims; negative trims; `flux_scale=1` with another `sigma_gas`. Frame 6109 in production has 24,682 of
  1,351,709 pixels flagged, so the repair path runs.
- Derived from 6109 (`tests/extra/make_input_data_derived.py`):
  - LSF removed: the error is identical.
  - Wavelengths in metres: the `10e9` branch.
  - Fibres with nothing usable (NaN flux, MASK, IVAR 0), partial and edge runs, a negative IVAR pixel, and a
    column that is bad in every fibre, run under production, `mask_to_val=False` and trims.
  - Every pixel masked: `base_error` 1.0 and a zero fallback.
- Result: 30 of 30. 29 cases match bit for bit in all arrays, the header subset, the PT table (values, dtypes,
  ids) and the log; 1 raises an identical error. 6 of 6 negative controls (repaired flux, inflated error, mean
  LSF, one bad-pixel flag, PT ra, the log percentage) were detected.

Still open: `--in_cube`, `--lvmsim`, `--in_rss` (`read_MaStar_PT`, `read_RSS_PT`, the Table fallback) and
`--remask` (`detect_lvm_artifacts`). Rust raises an explicit error for each.

# Stage 2 entry · `dap.py:423-509` (fibre selection, general mask, line lists, clusters)

Rust: `src/lines.rs` and `input::prepare_fit_inputs`. Python: `dap.py:423-509`, executed verbatim (dedented) by
`tests/extra/trace_prepare_fit_inputs.py`, together with `read_tab_EL`, `find_closest_indices`,
`find_closest_indices_different`, `cluster_emission_lines`, `select_pm_strong_clusters` and
`load_general_wavelength_mask`.

## Production configuration (resolved with the reference `parse_dap_arguments`)

The 2.1.6 production YAML (`lvm-dap_SN5_00009379.yaml`) sets both `mask-file: ../_legacy/mask_bands_LVM_sky.txt`
and `mask_file: none`. `parse_dap_arguments` adds one argparse option per key. Both keys share the destination
`mask_file`, and argparse keeps the default of the **first** option, so production masks with
`mask_bands_LVM_sky.txt`; `mask_file: none` has no effect. `..` is replaced by `lvmdap_dir`. The sky list is
`emission_lines_sky.LVM`. `sky_mask_half_width` is absent, so the LSF-width branch runs with factor 1.0.
`sigma_gas` = 0.8 and the cluster limits are 300/100 Å.

## Method record

- The fibre selection (`tab_PT['mask']`) applies to flux, errors, LSF, input mask, bad pixels and the PT table.
  The `id` dtype width is kept.
- General mask: `(w >= low) & (w <= high)` per band. Sky lines use
  `isfinite(lsf) & (lsf > 0) & (|w - c| <= factor*lsf)`, with `LSF_mean` float32 promoted to float64; the
  bin-edge branch uses `searchsorted(edges, c, 'right') - 1`; a fixed half-width uses `|w - c| <= half`. Lines are
  read as text (universal newlines), `#` starts a comment, and Python's error messages are kept.
- When the general mask is non-empty, the bad-pixel map is OR-ed with it, and the repair runs again on the
  already repaired arrays (or NaN is written with `mask_to_val=False`).
- `read_tab_EL`: lines split on runs of spaces; `id = a[1]`, `wl = a[0]`. The string is parsed as float64 and
  then rounded to float32, which matches the astropy/NumPy path: 400 strings just above a float32 tie were all
  rounded through float64. astropy **widens** the `U64` column for longer ids (the source comment assumes
  truncation). A wrapped `ValueError` is replicated for non-numeric wavelengths.
- `blended`: `|wl - nearest other line| < 4*sigma_gas`, compared in float32 (NEP 50). `lsf` is
  `LSF_mean[first closest pixel]`.
- `cluster_emission_lines`: float64 wavelengths, a new cluster when the span or the step exceeds the limit,
  clusters in wavelength order. Tie order is D4. `select_pm_strong_clusters`: first `argmin` with a 0.05 Å match
  tolerance, otherwise `ValueError` listing `.3f` wavelengths.

## Validation

`runs/A-8d55494/<commit>-wip/stage2-prepare-fit-inputs/pilot-4frames-derived/attempt-2`.

- 28 of 28 pilot cases: 17 bit-exact in every output, 11 with identical errors. They cover 4 real frames ×
  (production, `mask_to_val=False`); no masks; fixed sky half-width; tight and loose clusters; deselected
  fibres (102 of 109); edited mask and sky files; CRLF; one-token, bad-float, leading-space, long-id and empty
  line lists; empty and mismatched strong lists; reversed and infinite bounds; an infinite sky line.
- 11 of 11 direct branch cases of `load_general_wavelength_mask` (edges on linear and log grids, non-increasing
  grid, NaN/zero/negative LSF, factor, bad factor, shape mismatch, half-width, mask only, `' None '` strings).
- 6 of 6 negative controls detected (attempt 1): general mask, re-repaired flux, cluster id, blended flag, line
  LSF, PM line id.

# Numerical kernels for stage 2 · OpenBLAS `dgemv_t`/`ddot`, and glibc `exp`/`hypot`/`sqrt`

The reference platform (the reference host, AVX2 without AVX512) runs NumPy 2.3.5 with scipy-openblas **0.3.30**,
built with `DYNAMIC_ARCH`; the active core is **Haswell**. Production forces one BLAS thread
(`dap_core._configure_lvmdap_threads` defaults `OPENBLAS_NUM_THREADS` and the others to 1), so the
single-thread kernels are the reference.

- `A @ v` (float64, C-contiguous A of shape (k, m)) calls `cblas_dgemv` RowMajor/NoTrans, which is
  `dgemv_t` with dot length m. `npcompat::dgemv_t_haswell` reproduces `kernel/x86_64/dgemv_t_4.c` v0.3.30:
  - blocks of up to 2048 rows, each a multiple of 4;
  - the 4×4 AVX2 microkernel: 4 FMA lanes per output, reduced as `(l0+l2)+(l1+l3)`;
  - the 4×2 and 4×1 SSE kernels, with separate multiply and add;
  - `add_y`;
  - the C tail for `m % 4` elements, compiled as `y + fma(a2,x2, fma(a0,x0, a1*x1))`, with `fma(a,x,y)` for a
    single element. This contraction was established empirically.
- A 1×1 output uses `cblas_ddot`. `ddot_haswell` reproduces 16 FMA lanes reduced per register as
  `(l0+l2, l1+l3)`, then `(r4+r5)+(r6+r7)`, then a horizontal add. Its `n % 16` tail is **not** contracted.
- Check (`tests/extra/check_gemv.py`): 285 shapes (k up to 2053, m up to 9999, every remainder and block
  boundary) × 3 random seeds, all bit-exact with one BLAS thread. With 2 BLAS threads, 3 of 285 shapes differ
  (threaded split), which confirms that the thread count matters. Every Python harness for these stages
  exports `OPENBLAS_NUM_THREADS=1`, as production does.
- `np.exp`, `np.hypot`, `np.sqrt` (float64) on this CPU are bit-identical to Rust's glibc calls: 7.5 million
  values with no mismatch (`tests/extra/check_ufuncs.py`). On an AVX512 host NumPy uses its own SIMD `exp`,
  so this equivalence holds for the reference platform only.

## Legacy NumPy RNG and run seeds (FIT3D Monte Carlo)

FIT3D draws from the global legacy `np.random` stream. `src/rng.rs` `LegacyRandomState` ports:
- `mt19937_seed` for an integer seed, with Gaussian-cache reset;
- `mt19937_gen` and tempering;
- the 53-bit `random_sample`, `(a>>5)*2**26 + (b>>6)` over 2**53;
- `legacy_gauss`: the polar method, the second deviate cached, libm `log`/`sqrt`.

`RunSeed` ports `lvmdap.random_seed`:
- the `(base, count)` context variable;
- `resolve_random_seed`: an explicit seed wins, otherwise `(base+count) % 2**32` and the count is incremented;
- `fiber_random_state`: SeedSequence `[base, stage, fiber]` word 0; then `np.random.seed(resolve(None))` inside the
  context; on exit the legacy state and the run state are restored.

**Check** (`tests/extra/check_legacy_rng.py`, with `REF` set):
- **150/150 bit-exact** streams: 25 seeds including 0 and 2**32-1; interleaved `rand`/`randn`, odd counts that leave a
  cached deviate, and reseeds in mid-stream.
- **20/20** run-seed programs against the unchanged `random_seed.py`: nested fibre contexts, stage/fibre up to
  2**32-1, and resolves inside and outside a context.
