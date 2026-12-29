# Native Rust analysis for the SDSS-V Local Volume Mapper

*Scientific manuscript draft. Authorship and affiliation metadata are pending author review.*

## Abstract

We describe a native Rust implementation of the Local Volume Mapper Data Analysis Pipeline (LVM-DAP) for SDSS-V. The implementation carries forward the scientific methodology of Python LVM-DAP 2.1.6, including stellar population synthesis, emission-line measurements and reconstruction of spectral cubes. We use archived comparisons to assess numerical agreement and computational performance. Four independently reconstructed binned pointings agree bit for bit in 396,578,295 of 396,583,980 values across five cube extensions. For compact-profile fits on two shared Python reconstructions, previously audited numerical planes and decoded labels agree exactly. A fixed-seed simulation matched all five products on the saved fixture. In two archived binned-frame benchmarks, Rust elapsed times were about 5.5 to 9.6 times shorter, with greater peak process resident memory. We also describe a diagnostic for wavelength-dependent aperture normalization and its coverage mask. The comparisons characterize the tested cases and leave full-profile fits of independently reconstructed cubes and a real single-fibre aperture check unresolved.

## 1. Scientific workflow

LVM-DAP estimates stellar population and kinematic properties and measures ionized-gas emission in optical spectra from the Local Volume Mapper. The inputs include spatial metadata, flux, inverse variance, a wavelength solution, the instrumental line-spread function (LSF), and masks. The pipeline fits stellar templates, subtracts the model continuum and measures the resulting emission-line spectrum. Gas-velocity estimates help initialize or constrain subsequent line fits. Parametric and nonparametric estimators provide complementary measurements, alongside the LSF-aware peak methodology. The pipeline records the measurements, uncertainties, masks, method selections and run configuration in DAP FITS products. MODEL FITS products retain observed and fitted spectral components for inspection.

The Rust implementation owns the command-line workflow, cube reconstruction, fitting operations and FITS output. File formats and scientific behavior are anchored to Python LVM-DAP 2.1.6 at revision `8d5549427a5dfd86f21f1d017831c024d18ea1d9`. The implementation can process independent fibres concurrently within a fixed worker budget. Kuva or Rizzma figures (Section 7) use the DAP and MODEL products to depict spectral fits, population diagnostics and spatial maps. Display scaling is downstream of the science measurements. [Pinned Python reference](https://github.com/sdss/lvmdap/tree/8d5549427a5dfd86f21f1d017831c024d18ea1d9)

## 2. Comparison design

We use previously saved Python and Rust outputs, with input versions, settings, revision identifiers and random seeds drawn from their replay records. Discrete science outputs are compared by exact values after alignment. Cube fitting comparisons align planes by their identified quantity and map position, then compare units and decode label values. We report header, encoding and ordering differences separately because they can affect downstream readers. For continuous data we use bitwise agreement where applicable and record physical, relative and uncertainty-scaled residuals where available. Changes in metadata such as version and elapsed time are documented with their scope. [Validation evidence](MANUSCRIPT_APPENDIX_RUST.md) · [Known numerical and format differences](../port/discrepancies.md)

The reconstruction comparison gives Python and Rust the same binned SFrame for each of four pointings, producing a separate spatial grid for each pointing. The common-input fit comparison instead passes the same Python reconstruction to both fitting engines to isolate the fitting stage from reconstruction residuals. The simulator comparison uses two spectra in a saved seed-216 fixture. The pinned Python simulator was run with a recorded diagnostic-only overlay. The later Rust comparison preserves the float32 reduction used for the reported stellar flux in the reference. [Python reference overlay](PYTHON_2_1_6_KNOWN_ISSUES.md)

## 3. Scientific agreement

| Comparison | Available result |
| --- | --- |
| Independent binned cube reconstruction, frames 3489, 6101, 6109 and 9379 | FLUX, IVAR, SKY, LSF and MASK together are 99.9985665% bit-identical. Wavelength coordinates and mask values agree exactly. Maximum spatial WCS separation at the sampled grid points is \(9.17 \times 10^{-10}\) arcsec. The maximum absolute FLUX residual in units of the corresponding Python observational uncertainty is \(8.49 \times 10^{-6}\). |
| Shared Python cube, frame 3489, compact profile | Zero value differences across 18,193 aligned numeric planes and 526 decoded label planes. Five additional planes with missing unit metadata in the compared Rust file were excluded from that audit. |
| Shared Python cube, frame 6101, compact profile | The semantic audit aligned 1,107 spaxels. All 11,328 comparable numeric planes, 261 decoded label planes and five sampled MODEL profiles agreed. The audit records 16 differing metadata fields, 11 categorical encoding-kind differences and eight differing plane locations. |
| Fixed-seed simulator | The synthetic FITS product, stellar text, gas text, coefficient text and DAP ECSV all agree in the saved seed-216 comparison. |

The reconstruction result applies to the four tested binned pointings. Shared-cube results isolate the fitting stage for the compact profile. The existing records lack a complete paired full-profile and independently reconstructed cube-to-DAP comparison across all four fields. The simulation measures software agreement at fixed inputs and one seed. It does not measure estimator accuracy against an astrophysical truth set. The controlled blended-line fixture retains a velocity-uncertainty difference of \(2.20 \times 10^{-4}\) km s\(^{-1}\) for the reference two-point Jacobian. [Scientific comparison scope](SCIENTIFIC_VALIDATION_PLAN.md) · [Blend evidence](../port/discrepancies.md#d1--blended-velocity-uncertainty-depends-on-the-jacobian)

## 4. Aperture normalization

Let \(n_i\) be the number of original fibres contributing to binned aperture \(i\). If the stored aperture spectrum is a sum over those fibres, a normalized average of the aperture totals depends on how the reconstruction weights sample different \(n_i\). For a wavelength sample \(\lambda\) and spatial position \(x\), let \(w_i(x)\) be the reconstruction kernel and \(m_i(\lambda)\) the binary eligibility of the interpolated sample. The effective aperture in original-fibre units is

\[
N_{\mathrm{eff}}(x,\lambda) =
  \frac{\sum_i w_i(x)m_i(\lambda)n_i}
       {\sum_i w_i(x)m_i(\lambda)}.
\]

For the tested legacy summed-aperture inputs, the diagnostic scales the reconstructed spectral flux by \(1/N_{\mathrm{eff}}\) wherever the denominator is supported. The corresponding geometric area is \(N_{\mathrm{eff}}\) times the nominal single-fibre area. The development implementation uses the declared aperture flux convention and applies the corresponding scaling consistently to flux, sky and inverse variance. With a multiplicative flux factor \(c\) and a fixed eligible sample set, variance scales by \(c^2\), and inverse variance scales by \(c^{-2}\).

A separate coverage test estimates the fraction of each spaxel covered by the union of the projected original fibre apertures. For the saved Hα diagnostics, eligible apertures must support each sample used for the line and continuum windows. The refined maps used 32 subdivisions per pixel axis and masked results below 5% common coverage. The numbers of flagged spaxels are 768, 737, 720 and 726 out of 1,599 per grid for frames 3489, 6101, 6109 and 9379 respectively. The footprint test and area scaling address different geometric factors, and the coverage threshold applies to the diagnostic shown here. The analytic single-fibre control passed. A representative real single-fibre corrected-cube comparison remains unverified.

The current binner, shared by Python LVM-DAP and the Rust `lvm-dap-bin-frame` command, keeps an aperture only when at least half of its fibres are in service (header keyword `BINMINCV = 0.5`). It scales the retained, partly covered apertures to full-aperture flux and records the number of good fibres per aperture (`ngood`) and the number of apertures dropped (`NBINDROP`). Binned frames made before this rule keep sparsely sampled edge apertures. For frame 3489 the earlier binning has 109 apertures, including 12 edge apertures with 3 or 7 of 19 fibres. The current binning drops those 12 and keeps 97, whose membership is unchanged. Production analysis uses the Rust-binned frames.

## 5. Execution and memory

The available timings cover two binned workflows. They compare the archived Rust 3.0.0 build against Python 2.1.6 with two fibre workers and one OpenBLAS thread. Peak resident set size (RSS) is the recorded process measurement. Production-wide process-tree memory and current-release timing are outside these observations.

| Workflow | Python elapsed | Rust elapsed | Approximate elapsed speedup | Peak RSS, Python / Rust |
| --- | ---: | ---: | ---: | ---: |
| Survey run, frame 6109 | 28:13–28:26 | 2:57–3:20 | 8.5–9.6× | 0.95 / 1.41 GB |
| Configured fit, frame 9379 | 1:47:07 | 19:20 | 5.5× | 1.01 / 1.49 GB |

The 6109 range is the envelope formed by the observed timing extrema on a loaded node. The two measurements establish elapsed-time improvements for those inputs and configurations, alongside higher peak RSS. For cross-node or scheduler claims, paired measurements with fixed build, worker settings, input and output profiles should include process CPU time and cgroup peak memory. [Archived measurements and settings](../README.md#speed-and-memory)

## 6. Figures from existing products

1. **Binned-frame spectral fitting.** Observed and model spectra for faint and bright fibres show fit behavior in representative spectra. The saved frame 9379 plot is available as a starting point. [Faint-fibre panel](sphinx/_static/scientific-comparisons/spectrum-9379.png)
2. **Emission-line maps.** Display the three channel map as red [N II] 6583, green Hα and blue [O III] 5007. The display scales each valid, finite, unmasked channel by its own 99th percentile before clipping. In frame 6109 the saved replay drew all 109 input positions. Archive the colour stretch and mask convention with the figure. The scaled intensities are for display and the FITS measurements retain their units. The local saved SVG is in `runs/final-rgb-p99/evidence.ic3qgReT/rgb-6109.svg`.
3. **Cube agreement.** Include a residual distribution for shared-cube compact fitting and one distribution for independent reconstruction. Report the units and the reconstruction uncertainty ratio in the captions. The 3489 fit summary and frame-by-frame reconstruction distributions are separate products. [Saved shared-cube fit summary](sphinx/_static/scientific-comparisons/shared-cube-residuals-3489.png) · [Independent reconstruction residuals](sphinx/_static/scientific-comparisons/flux-residuals-3489.png)
4. **Aperture and coverage.** Show Hα before and after normalization together with the effective area and common coverage. Compare panels with the same stretch and include the corrected map's mask. The saved refined diagnostic for frame 6109 is in `runs/cube-aperture/products.p1zEDAp7/coverage-refined/6109.png`.

## 7. Releases and figure rendering

Release 3.0.3 completes the Local Volume refit of `lvm-dap-clean-st-mw` with plotting enabled, drawing the two Milky Way foreground maps as Python 2.1.6 does. Release 3.1.0 adds a second figure renderer, Rizzma 1.14.1, alongside Kuva. The configuration key `plot_backend` selects the renderer at run time, and the production configuration selects Rizzma. Rizzma follows the matplotlib conventions of the Python figures more closely. Right ascension increases to the left, spectra break at masked pixels instead of joining across them, and masked wavelength ranges are shaded. On binned frames each fibre-map marker covers its aperture, with a diameter equal to the median distance to the nearest aperture. A comparison of 17 figures from the same binned frame shows both renderers side by side. [Kuva and Rizzma figures](sphinx/kuva_rizzma.rst)

The renderer does not change the measurements. With the same input and random seed, the binned frame 3489 products of 3.1.0 with either renderer match those of 3.0.3 in all 46,685 compared columns and images, and the Kuva figures are byte-identical to 3.0.3. A production pilot with 3.1.0 on the Rust-binned frame 3489 completed the full workflow, including the Local Volume refit and all figures.

## 8. Conclusions and limitations

The archived comparisons show that native Rust reproduces the tested Python reconstruction, compact fitting and simulator products within the recorded comparison scope. The observed elapsed-time improvements make the implementation attractive for survey processing, with a peak RSS trade-off that scheduler sizing must account for. Aperture normalization addresses a geometric dependence of reconstructed flux on aperture membership. The available checks support its interpretation on the saved binned grids and leave the real single-fibre case open.

The paper can report these results without another broad validation campaign. If the science question requires a recovery test, use a small set with controlled surface brightness or line strengths, mixed aperture membership and a documented noise model. Separate that study from release verification and state the truth model before comparing estimators.

## Source provenance

The local LaTeX presentation manuscript is titled “The SDSS-V Local Volume Mapper (LVM): Data Analysis Pipeline” (`LVMDAP_main.tex`). The separate existing Python methods manuscript, “The SDSS-V Local Volume Mapper Data Analysis Pipeline: changes since v1.2.0,” declares revision `e0f99e6` and FITS writer version 2.0.1 as its endpoint. Neither file independently identifies itself as the Python 2.1.6 manuscript. The pinned Python 2.1.6 source tree contains no manuscript. The Python documents were consulted read-only and the exact version attribution remains open. This draft's scientific comparison baseline is the pinned 2.1.6 code and its archived replays.
