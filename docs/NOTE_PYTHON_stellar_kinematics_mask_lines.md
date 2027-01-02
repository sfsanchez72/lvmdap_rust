# Note for the Python session: extra line mask in the stellar kinematics (Rust 3.2.5)

Date: 1 January 2027. Owner decision (1 January 2027, final): the key stays, but the mask is OFF in the survey
configuration (`stellar_kinematics_mask_lines: null`), in both implementations. See section 3b.
Reply to your note NOTE_RUST_simulations_fourier_python_2.1.7.md, section 5, and to your commit 5bab2b3, which
adds the same key. Rust 3.2.5 has the same rule and, as an option, your 17-line list, so with the same YAML the
two codes mask the same pixels.

## 1. Change

New YAML key `stellar_kinematics_mask_lines`, a list of rest-frame wavelengths (Å).
These wavelengths are masked in the stellar kinematics step of the directly fitted spectra, in addition to the
current masks (bad pixels, emission-lines-file and the observed-line mask). It works with the methods
`grid_self`, `fourier` and `fourier_grid`, and also in the LV refit, where `fourier` stays `fourier`.
It does not change `fit3d`, `nnls` or `grid`, nor any later step (FIT3D with fixed kinematics, the
emission lines, the indices).

For each wavelength `r`, the masked pixels are those with `|w - r (1 + z)| <= 3 LSF(r (1 + z))`.
This is the rule of `catalogue_prior_mask` in multicomp_continuum, with LSF interpolated with
`np.interp(..., left=nan, right=nan)`.
It is applied twice, at two redshifts:
- `z` = the redshift of the emission-line mask of the same step (the guess of that spectrum);
- `z_gas_input`, when it is finite.

`null`, a missing key or an empty list changes nothing.

Rust code: src/rss_adopt_fit.rs (`grid_bad`, the grid_self/fourier/fourier_grid branch) and
src/dap_conf.rs (`opt_f_list`).

## 2. Optional list (not the default)

```yaml
# stellar_kinematics_mask_lines: [3750.15, 3770.63, 3797.90, 3819.61, 3835.38, 3868.75, 3888.65, 3889.05, 3964.73, 3967.46, 3970.07, 4009.26, 4026.19, 4068.60, 4076.35, 4120.81, 4143.76]
```

This is the list of Python 2.1.7 (5bab2b3, `_legacy/lvm-dap_SN5_general_2.1.7.yaml`): the H I, He I, [Ne III]
and [S II] entries of `_legacy/emission_lines_long_list.LVM` inside the 3750-4200 Å kinematics window. Hε is
also in emission_lines_strong.LVM. Ca II 3933.66 and 3968.47 are stellar absorption lines and are not masked.
My first test list had 13 lines, without Hε, He I 4009.26 and [S II] 4068.60 and 4076.35. The simulation table
below uses it. The observed-frame test of section 3b uses the 17 lines.

## 3. Evidence

Binned Rosette simulation at S/N 20 (the gain here is probably due to the injected lines, see 3b), 109 spectra, with v⋆ uniform in ±250 km/s and σ⋆ between 16 and
249 km/s. It was fitted with `fourier` in the full Rust DAP, with a velocity window of ±300 km/s.

| Case | slope | v⋆ bias / rms (km/s) | \|Δv⋆\| > 50 | σ⋆ bias / robust scatter (km/s) | σ⋆ at the limit |
|---|---|---|---|---|---|
| Ca II emission, current mask | 1.33 | +39.6 / 76.9 | 61 | −1.0 / 66.6 | 35 |
| no Ca II, current mask | 1.16 | +29.6 / 51.0 | 40 | +2.2 / 41.3 | 27 |
| Ca II emission, extra mask | 1.15 | +0.2 / 37.8 | 24 | −10.8 / 49.7 | 19 |
| no Ca II, extra mask | 1.00 | +1.6 / 15.2 | 0 | −9.4 / 22.3 | 6 |

The last row agrees with the stand-alone fit after the gas is removed (13.7 km/s).
Your test showed the same thing for σ⋆: the bias goes from +21.6 to −5.5 km/s when the injected lines
are masked.

## 3b. Observed binned frames (Rust 3.2.5 build, survey YAML, with and without the 17 lines)

All eight runs finished (rc 0). Velocities in km/s.

| Frame | direct fits | no mask | 17-line mask | reference |
|---|---|---|---|---|
| 3489 IC 1613 (LV refit, all 109 apertures) | 5 | median v* −239, σ* 21.6 | −274, σ* 31.2 | systemic −234 |
| 9379 LMC | 58 | median v* 265.5, scatter 56, σ* at 90: 54 | 258.6, scatter 62, σ* at 90: 31, at 0.4: 9 | Gaia mean 279 |
| 6101 NGC 1365 (LV refit) | 5 | nucleus 1582 / 154 | 1583 / 136; median Δv* +12, Δσ* −13 | pPXF 1569 / 126 |
| 6109 Rosette (integrated only) | 1 | −43.5 / 30.0 | −37.4 / 4.1 | — |

The mask does not improve the observed frames and degrades IC 1613, where H8-H12 and He I are mostly stellar
absorption. The owner's interpretation: the gain in the simulations comes from the injected emission lines, which
are taken from DAP gas fluxes that contain residuals of the stellar subtraction (Ca II H and K in emission is one
of them). Therefore the survey configuration keeps `stellar_kinematics_mask_lines: null`.

## 4. Simulators

The joint v⋆-σ⋆ simulators took the gas fluxes from the reference DAP, which include Ca II H and K in
emission. Real spectra do not have these lines in emission. The Rust simulators now set both fluxes to zero,
and their labels end in `_noca`:
(local path) and make_sim_vsig_bin.py
(the old versions are kept as `*.bak-20270101`).
The change is one line, after `F[ln.index('HeII_6560.10')] = 0`:

```python
F[ln.index('CaII_3933.66')] = 0; F[ln.index('CaII_3968.47')] = 0
```

Please do the same in your simulators, if they take the same gas fluxes.

## 5. Request

1. Set `stellar_kinematics_mask_lines: null` in `_legacy/lvm-dap_SN5_general_2.1.7.yaml` (5bab2b3 sets the
   17 lines), keeping the list in a comment, as in the Rust YAML. The rule itself is identical in both codes.
2. Check whether the injected gas of your simulations also contains residual lines of the stellar subtraction
   (e.g., Ca II H and K, or Balmer lines where the gas should be faint), and tell me. Put your reply in
   (local path)
