# A native Rust implementation of the SDSS-V Local Volume Mapper Data Analysis Pipeline

## Abstract

We present a native Rust implementation of the Data Analysis Pipeline of the SDSS-V Local Volume Mapper (LVM-DAP). It replicates the algorithms of Python LVM-DAP 2.1.6 at a pinned revision, including the order of floating-point operations, the random-number draws, the masks and the error conditions, and links the same OpenBLAS library as the reference. It needs no Python interpreter and writes products in the unchanged 2.1.6 format. Archived comparisons on binned frames of four pointings give the numerical agreement. Independently reconstructed cubes agree bit for bit in 396,578,295 of 396,583,980 values, with a largest flux residual of $8.49 \times 10^{-6}$ of the observational uncertainty. Compact-profile fits of two shared reference cubes show no value differences in 18,193 and 11,328 aligned numeric planes. In two archived benchmarks the Rust elapsed times are 5.5 to 9.6 times shorter, with about 1.5 times the peak resident memory. We also describe a minimum-coverage rule for binned apertures, an aperture-normalization diagnostic for reconstructed cubes, and two figure renderers that leave the measurements unchanged. An inject-and-recover experiment on one faint pointing gives a median Hα bias consistent with zero, but with large aperture-to-aperture scatter: single apertures are not recovered at the noise level of the data, and the reported Hα uncertainties appear underestimated. Stellar parameters, fitted only above a continuum threshold and interpolated elsewhere, are not recovered aperture by aperture. The experiment exposed an unported branch of release 3.1.0, corrected for release 3.1.1. Full-profile fits of independently reconstructed cubes, a real single-fibre aperture check and paired unbinned runs remain untested.

## 1. Introduction

The Local Volume Mapper (LVM; Drory et al. 2024) is the integral-field spectroscopic survey of the Sloan Digital Sky Survey V (SDSS-V; Kollmeier et al. 2025). Its core goal is to quantify stellar feedback at the energy-injection scale, below about 10 pc, by connecting ionizing stars with ionized-gas diagnostics of the interstellar medium.

The LVM Data Analysis Pipeline (LVM-DAP; Sánchez et al. 2025) derives the physical content of each reduced spectrum. It fits the stellar continuum with stellar templates, subtracts the model, and measures the emission lines of the ionized gas with parametric and nonparametric estimators. It reports fluxes, kinematics and uncertainties for every fibre. The public Helix Nebula data products illustrate its output (Sánchez et al. 2026). The pipeline descends from the pyFIT3D and pyPipe3D algorithms (Lacerda et al. 2022).

The reference implementation is written in Python. Its current version, 2.1.6, is the subject of a separate manuscript. This paper describes a second, native implementation in Rust.

Three considerations motivate a native implementation. The first is throughput: the survey delivers many exposures, each with many spectra, and the analysis time per exposure limits reprocessing. The second is deployment: a set of self-contained executables with pinned native libraries is installed and rolled back independently of any Python environment. The third is reproducibility: a strict port forces every implicit numerical behaviour of the reference to be identified, and several such behaviours were found in the process (Sections 2.3 and 2.4). One of them, the order of tied keys in sorting, depends on the host.

The design goal is exact replication, not reinterpretation. The Rust code carries no new science algorithms. Where the two implementations differ, the difference is documented with its evidence (Section 2.4).

The paper is organized as follows. Section 2 describes the pipeline and its Rust implementation. Section 3 describes the binned frames and the minimum-coverage rule. Section 4 gives the comparison design, and Section 5 the numerical agreement. Section 6 treats aperture normalization and coverage in reconstructed cubes. Section 7 reports execution time and memory. Section 8 describes the figures and their renderers. Section 9 presents the inject-and-recover simulations. Section 10 summarizes deployment, and Section 11 gives the conclusions and limitations.

## 2. Pipeline overview and the Rust implementation

### 2.1 Scientific workflow

The inputs are sky-subtracted LVM frames (lvmSFrame files) holding flux, inverse variance, a wavelength solution, the instrumental line-spread function (LSF), masks and the fibre metadata (SLITMAP). The pipeline can also analyse row-stacked spectra and cubes.

For each spectrum the pipeline fits stellar templates, subtracts the model continuum and measures the resulting emission-line spectrum. Gas-velocity estimates initialize or constrain later line fits. Parametric and nonparametric estimators give complementary measurements, alongside the LSF-aware peak method. The stellar templates are the DESI RSP libraries used by Python 2.1.6.

The survey runner adds three steps around the fit. It sets the redshift prior from a Gaia radial-velocity map, with a Gaia DR4 cache and live queries on a cache miss. It classifies the pointing as Magellanic Clouds, Local Volume galaxy or other. For Local Volume pointings it remeasures the Milky Way foreground and refits, keeping the first pass as a preliminary product.

For spatial analysis the pipeline reconstructs a regularly sampled cube from one or more frames and writes WCS-registered measurement maps. Reconstruction of cubes from fibre-fed integral-field data has a long practice in earlier surveys (e.g. Sánchez 2006; Law et al. 2016; Sánchez et al. 2016; Ibarra-Medel et al. 2019).

Two FITS products carry the results. The DAP product holds the pointing table, stellar results, emission-line tables by method, diagnostics, masks and the run configuration. The MODEL product holds the observed spectra and the fitted components for inspection. Integrated and fibre-averaged spectra have their own products, and cube analyses write parameter cubes.

### 2.2 Commands and products

The implementation is a set of executables with the names, arguments, help texts, messages and exit codes of the Python commands. Table 1 lists the main ones.

**Table 1.** Main commands of the Rust implementation.

| Command | Purpose |
| --- | --- |
| `lvm-dap-run` | Survey runner: copies the survey configuration, sets the Gaia redshift prior, classifies the pointing and runs the analysis |
| `lvm-dap-conf` | Analysis of a frame, row-stacked spectra or a cube with an explicit YAML configuration |
| `lvm-dap-bin-frame` | Bin a frame into hexagonal or square apertures |
| `lvm-dap-3dcube-gen` | Reconstruct a cube from one or more frames |
| `lvm-dap-clean-st-mw` | Local Volume foreground remeasurement and refit |
| `lvm-dap-sim` | Simulate LVM spectra from fitted stellar and emission-line products |
| `lvm-dap-gaia-stars`, `lvm-dap-yaml-set-z`, `lvm-dap-pointing-type` | Gaia cache, redshift prior and pointing classification |
| `lvm-dap-yaml-edit`, `lvm-dap-info-yaml`, `lvm-dap-gen-out-mod` | Configuration and product utilities |

The product format is unchanged. The format version keyword `PRODVER` stays at 2.1.6, and all extensions, columns and header cards are those of the reference. The program version and release date keywords (`DAP_VER`, `DAP_DATE`) carry the Rust release. Timestamps, run times and run paths also differ by construction.

The implementation processes independent fibres concurrently within a fixed worker budget. Four interactive viewers of 2.1.6 are not ported and remain in Python. Several historical entry points (MaNGA and MWM drivers, a version 1.2.0 driver, the gas cube extractor and a MUSE map tool) are outside the required release inventory.

**Table 2.** Release history.

| Version | Date | Content |
| --- | --- | --- |
| 3.0.0 | 2026-12-25 | First standalone implementation of the 2.1.6 algorithms |
| 3.0.1 | 2026-12-26 | Local Volume foreground remeasurement and refit; binned products of frames 3489, 6109 and 9379 verified against Python |
| 3.0.2 | 2026-12-28 | Native simulator; Kuva diagnostics; functional inventory complete |
| 3.0.3 | 2026-12-28 | Milky Way foreground maps drawn in the Local Volume refit when plotting is enabled |
| 3.1.0 | 2026-12-28 | Second figure renderer (Rizzma) selected by `plot_backend`; measurements unchanged |

### 2.3 Exact-replication design

The numerical reference is Python LVM-DAP 2.1.6 at revision `8d5549427a5dfd86f21f1d017831c024d18ea1d9`, run with Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and astropy 7.2. The Rust code was built with Rust 1.100.1.

Each Python module or routine group maps to one Rust module. Each routine was run in both languages with identical inputs and every output compared: arrays bit for bit, including NaN positions and signed zeros; tables cell by cell; FITS headers card by card; messages and exit codes. Tolerances exist only where a project decision set them.

Bitwise agreement requires more than the same formulae. The design reproduces the following properties of the reference.

- **Operation order.** Floating-point expressions are evaluated in the order of the Python source. Reductions follow NumPy, including its pairwise summation. Sums over arrays read directly from FITS, which are big-endian, follow NumPy's buffered path of 8,192-element blocks instead of a single pairwise sum (D9 in the list of documented differences).
- **Linear algebra.** The executables link the ILP64 OpenBLAS distributed with the NumPy 2.3.5 wheel, the same binary library the reference uses. Least-squares, determinant, solve and inverse operations call the same LAPACK routines as NumPy. Runs use one OpenBLAS thread to match Python exactly.
- **Random numbers.** With a fixed `random_seed` the Monte Carlo draws are those of the reference. Without the key the seed is the current time, as in Python.
- **Masks and errors.** Masked samples, nonfinite values and error conditions follow the reference, including its messages.
- **Library semantics.** NumPy scalar rounding, the compensated float summation of CPython 3.12, the tie order of NumPy's default unstable sort, and the YAML, CSV and table writers of the Python stack are replicated where the pipeline depends on them. Delaunay triangulation and linear gridding use Qhull 8.0.2, the version bundled with the pinned SciPy.

The sort order deserves a note. On the reference hosts NumPy 2.3.5 sorts float64 arrays with an AVX2 vectorized kernel whose order for equal keys differs from a stable sort. The Rust code emulates that kernel, and 401 test arrays gave identical permutations. On hosts with AVX-512, or without AVX2, NumPy itself uses different code, so the Python reference is host-dependent for tied keys. The shipped emission-line lists have no duplicate wavelengths, so production runs are unaffected.

### 2.4 Documented differences

All differences from the reference are recorded with their evidence. The deliberate ones are few.

- **Continuum ratio at non-positive models (D8).** Where the stellar model is not positive, Python 2.1.6 divides without an initialized output array. The Rust code sets the continuum ratio to exactly 1 there. Comparisons use a copy of the reference with only this change. Related inputs that would read uninitialized memory in Python are refused with an explicit error; none occurred on the real fibres tested.
- **World coordinates.** A native Rust WCS library replaces astropy and WCSLIB. Coordinates agree within the adopted tolerance of $10^{-8}$ arcsec; the largest difference found was $4.7 \times 10^{-9}$ arcsec. The WCS header keywords are identical.
- **Figures.** Native renderers replace matplotlib (Section 8). The data, axis limits, labels and units are the same; the images are not pixel-identical.
- **Version option.** Every command accepts `--version`.

Two numerical differences remain open. In a controlled blended-line fixture the velocity uncertainty differs from the reference by $2.20 \times 10^{-4}$ km s$^{-1}$ (D1). The reference uses a two-point finite-difference Jacobian and the Rust solver an analytic one. Against a three-point Jacobian the difference falls to $1.03 \times 10^{-6}$ km s$^{-1}$, which points to derivative sensitivity in the reference. The second concerns sums that create a NaN from infinities of opposite sign: the value class agrees, and only the sign bit of the NaN differs, in 2 of 74 kernel test cases (D3).

An earlier difference in the stellar velocity dispersion from the grid refinement, of up to $8.10 \times 10^{-6}$ km s$^{-1}$, was a defect of the first port. It was removed by a line-by-line port and now agrees bit for bit over 7,766,292 compared values (D2).

The port also exposed two defects in the simulator of the reference revision: an undefined verbosity variable, and a parsing failure for compact emission-line column names. They are reported for upstream correction. Comparisons of the simulator use a diagnostic-only overlay that corrects the first.

One branch of the reference is missing from release 3.1.0. When no aperture has a strong stellar continuum, Python 2.1.6 assigns the integrated stellar fit to every aperture, and release 3.1.0 stops instead. The experiment of Section 9 found this gap. The branch has been ported after the `v3.1.0` tag and will be part of release 3.1.1.

## 3. Binned SFrames and the minimum-coverage aperture rule

The validation and the first production tests use binned frames. The binner groups the fibres of a frame into hexagonal apertures on the axial fibre lattice, or into square blocks for a regular grid. The number of rings around each centre sets the aperture size: one ring gives 7 fibres, and the frames used here have 19-fibre apertures.

An aperture at the edge of the field, or one containing fibres out of service, is only partly sampled. The current binner, shared by Python LVM-DAP and the Rust `lvm-dap-bin-frame` command, applies a minimum-coverage rule. Let $n_{\mathrm{bin}}$ be the number of fibres in a full aperture and $n_{\mathrm{good},i}$ the number of in-service fibres in aperture $i$. The aperture is kept only if

\[
\frac{n_{\mathrm{good},i}}{n_{\mathrm{bin}}} \ge 0.5 .
\]

The flux of a retained, partly covered aperture is scaled to the full aperture,

\[
F_i = \frac{n_{\mathrm{bin}}}{n_{\mathrm{good},i}} \sum_{j \in i} f_j ,
\]

where the sum runs over the in-service fibres. The header records the threshold (`BINMINCV = 0.5`), the scaling convention (`BINAREA`) and the number of apertures dropped (`NBINDROP`). The fibre table records $n_{\mathrm{good}}$ for each aperture (`ngood`).

Frames binned before this rule keep sparsely sampled edge apertures. The current binning drops them and leaves the membership of the retained apertures unchanged. Production analysis uses the Rust-binned frames.

The comparisons of Sections 5 and 7 were made on the earlier binned frames. The comparison across releases in Section 8 and the production pilot in Section 10 concern frame 3489.

## 4. Comparison design

We use previously saved Python and Rust outputs. Input versions, settings, revision identifiers and random seeds come from the replay records. No new pipeline runs were made for this paper, apart from the experiment of Section 9.

The real data are binned frames of four pointings: 3489 (IC 1613), 6101 (NGC 1365), 6109 and 9379 (Large Magellanic Cloud, with many fibres on bright stars). Each pointing has its own spatial grid.

Discrete science outputs are compared by exact value after alignment. Cube-fit comparisons align planes by their identified quantity and map position, then compare units and decoded label values. Header, encoding and ordering differences are reported separately because they can affect downstream readers. For continuous data we use bitwise agreement where it applies and record physical, relative and uncertainty-scaled residuals elsewhere. Expected metadata differences, such as version and elapsed time, are documented with their scope.

Three experiments isolate different stages.

1. **Independent reconstruction.** Python and Rust each reconstruct a cube from the same binned frame, for each of the four pointings.
2. **Common-cube fitting.** The same Python-reconstructed cube is passed to both fitting engines. This isolates the fitting stage from reconstruction residuals. The compact output profile was used.
3. **Simulator.** Both simulators run on a saved two-spectrum fixture with seed 216. The pinned Python simulator ran with the diagnostic-only overlay of Section 2.4. The Rust simulator preserves the float32 reduction that the reference applies to the reported stellar flux.

## 5. Numerical agreement

**Table 3.** Summary of the archived comparisons.

| Comparison | Result |
| --- | --- |
| Independent binned cube reconstruction, frames 3489, 6101, 6109 and 9379 | FLUX, IVAR, SKY, LSF and MASK together are 99.9985665% bit-identical. Wavelength coordinates and mask values agree exactly. The maximum spatial WCS separation at the sampled grid points is $9.17 \times 10^{-10}$ arcsec. The maximum absolute FLUX residual in units of the Python observational uncertainty is $8.49 \times 10^{-6}$. |
| Shared Python cube, frame 3489, compact profile | 1,100 spaxels. Zero value differences across 18,193 aligned numeric planes and 526 decoded label planes. Five planes with missing unit metadata in the compared Rust file were excluded. |
| Shared Python cube, frame 6101, compact profile | 1,107 aligned spaxels. All 11,328 comparable numeric planes, 261 decoded label planes and five sampled MODEL profiles agree. The audit records 16 differing metadata fields, 11 categorical encoding-kind differences and eight differing plane locations. |
| Fixed-seed simulator | The synthetic FITS product, stellar text, gas text, coefficient text and DAP ECSV all agree in the saved seed-216 comparison. |

### 5.1 Cube reconstruction

The reconstruction comparison covers 396,583,980 values in five extensions of four cubes. Of these, 396,578,295 are bit-identical, leaving 5,685 that differ. The masks and wavelength arrays are exact for all four fields. The differing values are small: the largest flux residual is $8.49 \times 10^{-6}$ of the corresponding observational uncertainty. The reconstructed cubes were accepted as scientifically equivalent on this basis. The acceptance applies to these four reconstructions only.

### 5.2 Common-cube fitting

For the frame 3489 cube, the selected 1,100 spectra, the 12,401 wavelength samples, the masks and the input uncertainty arrays matched exactly before fitting. The five planes excluded from the numeric audit are a second-velocity detection plane, three velocity-component scan planes and a residual smoothing scale; the Rust file lacked their unit metadata. The sampled MODEL arrays (observed, uncertainty, mask, stellar and gas) matched.

For frame 6101 no finite or nonfinite value differed. The recorded metadata, encoding and plane-location differences do not change values, but they matter for readers that address planes by position.

Each reconstructed grid holds 1,599 spaxels. The audits cover the spaxels that the fitting stage selected and that could be aligned between the two products, 1,100 for frame 3489 and 1,107 for frame 6101. The two audits also differ in the number of planes they could align and compare, 18,193 against 11,328; the archived records give the totals but do not itemize the selection or the difference.

These results isolate the fitting stage for the compact profile. The existing records lack a complete paired full-profile comparison, common-cube comparisons for frames 6109 and 9379, and independently reconstructed cube-to-DAP comparisons across the four fields.

### 5.3 Frame-level products and controlled fixtures

Release 3.0.1 verified the binned frame products of 3489, 6109 and 9379 against Python, and frame 6109 was repeated with the same binaries on two hosts. Routine-level replays on real fibres are recorded with the port; for example, the stellar grid replay of Section 2.4.

The controlled blended-line fixture retains the velocity-uncertainty difference of $2.20 \times 10^{-4}$ km s$^{-1}$ described in Section 2.4. The fixture bound is $10^{-3}$ km s$^{-1}$.

### 5.4 Simulator

The native `lvm-dap-sim` matched all five products of the saved seed-216 replay for two simulated spectra of 12,401 samples each. Two caveats apply. Both FITS outputs of this fixture have no finite FLUX or ERROR samples, so the test is weak for those arrays. The comparison measures software agreement at fixed inputs and one seed; it does not measure estimator accuracy against an astrophysical truth. Section 9 addresses the latter.

## 6. Aperture normalization and coverage

This section concerns cubes reconstructed from binned frames whose apertures hold different numbers of fibres.

Let $n_i$ be the number of original fibres contributing to binned aperture $i$. If the stored aperture spectrum is a sum over those fibres, a normalized average of the aperture totals depends on how the reconstruction weights sample different $n_i$. For a wavelength sample $\lambda$ and spatial position $x$, let $w_i(x)$ be the reconstruction kernel and $m_i(\lambda)$ the binary eligibility of the interpolated sample. The effective aperture in original-fibre units is

\[
N_{\mathrm{eff}}(x,\lambda) =
  \frac{\sum_i w_i(x)m_i(\lambda)n_i}
       {\sum_i w_i(x)m_i(\lambda)}.
\]

The tested inputs are frames whose aperture spectra are sums over the contributing fibres. For these, the diagnostic multiplies the reconstructed flux and sky by $c = 1/N_{\mathrm{eff}}$ and the inverse variance by $c^{-2} = N_{\mathrm{eff}}^2$, wherever the denominator of $N_{\mathrm{eff}}$ is nonzero. The result is a spectrum per single-fibre area; the area sampled by a spaxel before the correction is $N_{\mathrm{eff}}$ times the nominal single-fibre area. The implementation reads the flux convention declared in the frame header to decide whether the factor applies.

A separate coverage test estimates the fraction of each spaxel covered by the union of the projected original fibre apertures. For the saved Hα diagnostics, eligible apertures must support each sample used for the line and continuum windows. The refined maps subdivide each pixel and mask results below a minimum common coverage. A substantial fraction of the spaxels of each of the four grids is flagged.

The footprint test and the area scaling address different geometric factors, and the coverage threshold applies to the diagnostic shown here. The analytic single-fibre control passed. A representative real single-fibre corrected-cube comparison remains unverified.

The minimum-coverage rule of Section 3 acts earlier, at binning. Because retained apertures are scaled to full-aperture flux and sparse ones are dropped, frames binned under the rule present a uniform aperture convention to the reconstruction. The diagnostics above were computed on the earlier summed-aperture frames and have not been repeated on the newly binned frames.

## 7. Performance and memory

The available timings cover two binned workflows. They compare the Rust 3.0.0 build with Python 2.1.6 on the same inputs, with two fibre workers and one OpenBLAS thread. Peak resident set size (RSS) is the recorded process measurement.

**Table 4.** Archived elapsed time and peak memory.

| Workflow | Python elapsed | Rust elapsed | Elapsed speedup | Peak RSS, Python / Rust |
| --- | ---: | ---: | ---: | ---: |
| Survey run, binned frame 6109 | 28:13–28:26 | 2:57–3:20 | 8.5–9.6× | 0.95 / 1.41 GB |
| Configured fit, binned frame 9379 | 1:47:07 | 19:20 | 5.5× | 1.01 / 1.49 GB |

The 6109 range is the envelope of the observed timing extrema on a loaded node. In both cases the Rust peak RSS is about 1.5 times that of Python.

These two measurements establish elapsed-time improvements for those inputs and configurations. They are not a benchmark of the current release. The code has not been optimized: compiler options and profiling were deferred until the port was complete. Production-wide process-tree memory, CPU time and current-release timings are outside these observations.

A stronger protocol is defined for future measurements. It pairs matching builds and inputs on the same host with two bound physical cores, runs sequentially, alternates the engine order, and records wall time, user and system CPU time, process peak RSS and the allocation-level peak memory including child processes. No result of that protocol is reported here.

## 8. Figures and rendering

### 8.1 Two renderers

The Python pipeline draws its figures with matplotlib. The Rust implementation draws them natively as SVG from the same DAP and MODEL products. Display scaling is downstream of the science measurements.

Releases up to 3.0.3 use the Kuva library. Release 3.1.0 adds a second renderer, Rizzma 1.14.1, and builds both into the executables. The configuration key `plot_backend` selects one at run time: `rizzma`, the default also when the key is absent, or `kuva`. The release carries a production configuration that is the 2.1.6 general template with `plot_backend: rizzma`.

Spectral, coordinate, masking and interpolation logic lives in renderer-independent figure builders. Both renderers consume the same samples and limits.

Rizzma follows the matplotlib conventions of the Python figures more closely.

- Right ascension increases to the left. Kuva cannot invert an axis.
- Spectra break at masked pixels. Kuva joins the remaining points with straight segments, which can draw false features across masked sky lines.
- Masked wavelength ranges are shaded.
- On binned frames each fibre-map marker covers its aperture, with a diameter equal to the median distance to the nearest aperture. Kuva keeps a fixed small point.

Rizzma SVG files are larger because text is written as glyph outlines: 26.8 MB against 1.1 MB for the fibre-averaged spectrum figure. Rizzma 1.14.1 also has limits, among them no text boxes, legends only in a corner and single-colour contour fills.

One limit is shared by both renderers: the right panel of the integrated stellar cross-correlation figure is empty, because its single line falls outside fixed axis limits that matplotlib would autoscale.

A comparison page in the documentation shows 17 figures of binned frame 3489 drawn by both renderers from identical products: emission-line and stellar flux maps, RGB composites, the interpolated velocity map, the stellar cross-correlation function, fibre spectra with their fits and zooms, and the integrated and mean spectra.

### 8.2 Measurements are independent of the renderer

The renderer does not change the measurements. Both runs of the comparison page used the same input and random seed, on two CPUs with 8 GB of memory, and their DAP products are identical in all 28,875 columns. With the same input and seed, the binned frame 3489 products of 3.1.0 with either renderer match those of 3.0.3 in all 46,685 compared columns and images. With `plot_backend: kuva` the figures of 3.1.0 are byte-identical to those of 3.0.3.

### 8.3 Display conventions

The final emission-line composite shows [N II] 6583 in red, Hα in green and [O III] 5007 in blue. Each channel is scaled by its own 99th percentile over finite, unmasked measurements and clipped to [0, 1]. Unavailable or non-positive channels are drawn black. The scaled intensities are for display only; the FITS measurements keep their units. This convention differs from the Python 2.1.6 figure and is proposed for adoption upstream.

### 8.4 Rendering cost

A three-figure prototype compared the renderers on one shared specification, with three fresh processes per renderer. The median wall time was 0.70 s for matplotlib and about 0.01 s or less for each Rust renderer, with process peak RSS of 82.4, 5.5 and 5.3 MiB for matplotlib, Kuva and Rizzma. The two Rust times are near the timer resolution and are not ranked. The prototype is narrower than the full figure set.

### 8.5 Figures proposed for this paper

1. **Binned-frame spectral fitting.** Observed and model spectra for a faint and a bright fibre.
2. **Emission-line maps.** The three-channel composite of Section 8.3 for a binned frame, with the colour stretch and mask convention in the caption.
3. **Cube agreement.** A residual distribution for shared-cube compact fitting and one for independent reconstruction, with units and the uncertainty ratio in the captions.
4. **Aperture and coverage.** Hα before and after normalization with the effective area and common coverage, at the same stretch and with the mask of the corrected map.
5. **Renderers.** One fibre map and one fibre spectrum drawn by both renderers.

## 9. Inject-and-recover simulations

The comparisons above measure agreement between two implementations. They do not measure how well the estimators recover known parameters. This section describes a small recovery experiment and its results.

### 9.1 Method

The truth is the release 3.1.0 fit of the Rust-binned frame 3489. For each aperture the noiseless spectrum is the sum of the fitted stellar model and the fitted emission-line models of the two kinematic components, C01 (Local Volume) and C02 (Milky Way foreground):

\[
T(\lambda) = S_{\mathrm{model}}(\lambda) + G_{\mathrm{C01}}(\lambda) + G_{\mathrm{C02}}(\lambda).
\]

A simulated frame replaces the observed flux with the truth plus Gaussian noise drawn at $K$ times the uncertainty of the frame, $\sigma(\lambda) = \mathrm{IVAR}^{-1/2}$:

\[
F_K(\lambda) = T(\lambda) + K\,\sigma(\lambda)\,\epsilon(\lambda),
\qquad \epsilon \sim \mathcal{N}(0,1),
\qquad \mathrm{IVAR}_K = \mathrm{IVAR}/K^2 .
\]

Samples with nonfinite flux or non-positive inverse variance keep their original values. The mask, wavelength solution, LSF, sky and fibre table are unchanged. The noise generator is seeded. Three noise levels are used: $K = 0.5$, 1 and 2.

Each simulated frame is refitted with the same configuration as the truth fit, and with the random seed of the truth fit, so the Monte Carlo draws of the pipeline are the same in all runs. The seed of the injected noise is separate. The refit is compared with the truth aperture by aperture. For each quantity we report the median difference (bias), the robust scatter ($1.4826$ times the median absolute deviation) and the median absolute difference in units of the reported uncertainty. Flux differences are relative to the truth. Emission-line statistics use apertures with positive truth flux. This is not a detection cut: the selection includes apertures whose line is not significantly detected.

The design has known limits. The truth is a model, so template mismatch and sky-subtraction residuals are absent. One pointing and one noise realization per level are used. The noise is uncorrelated between pixels. The level $K = 1$ corresponds to the noise of the real frame, so $K = 0.5$ is less noisy than the data. The experiment therefore tests internal consistency and the calibration of the reported uncertainties under ideal noise, not accuracy on real spectra.

### 9.2 Results

**Table 5.** Recovery on the Rust-binned frame 3489 (97 apertures). Each cell gives the median bias, the robust scatter and the median $\lvert\Delta\rvert/\sigma$. Here $\sigma$ is the uncertainty reported by the refit. Stellar rows use all 97 apertures; Hα rows use the 76 apertures with positive truth Hα flux in component C01. Component C02 is not assessed. Hα flux differences are relative. All values are from the final products, after the Local Volume refit. The $K = 2$ refit is pending (see text).

| Quantity | $K = 0.5$ | $K = 1$ | $K = 2$ |
| --- | --- | --- | --- |
| $A_V$ (mag) | 0.00 / 0.044 / 51.5 | +0.094 / 0.113 / 10.5 | pending |
| $T_{\mathrm{eff}}$ (K) | −1845 / 3540 / 5.1 | −1640 / 1472 / 3.8 | pending |
| $\log g$ | −0.42 / 1.08 / 2.7 | −0.46 / 0.30 / 1.9 | pending |
| [Fe/H] | −0.25 / 0.18 / 2.6 | +0.16 / 0.22 / 3.3 | pending |
| Stellar velocity dispersion (km s$^{-1}$) | +74.7 / 24.5 / 2.0 | +50.6 / 34.5 / 0.67 | pending |
| Redshift | −1.98×10$^{-4}$ / 1.99×10$^{-4}$ / 1.8 | −3.31×10$^{-4}$ / 0.98×10$^{-4}$ / 1.6 | pending |
| Hα flux (relative) | −0.019 / 0.52 / 1.7 | −0.10 / 0.89 / 1.5 | pending |
| Hα velocity (km s$^{-1}$) | −3.4 / 14.6 / 1.5 | −0.6 / 24.5 / 1.9 | pending |
| Hα dispersion (Å) | −0.003 / 0.11 / 0.82 | −0.008 / 0.20 / 0.79 | pending |

Frame 3489 is faint: the median per-pixel signal-to-noise ratio of the truth spectra is 1.2 at $K = 0.5$, 0.62 at $K = 1$ and 0.31 at $K = 2$. This sets the interpretation of Table 5.

For Hα the median bias is consistent with zero, but single apertures are not recovered. The median flux bias is −2% at $K = 0.5$ and −10% at $K = 1$, against a robust scatter of 52% and 89% of the truth flux. The median velocity bias is −3.4 and −0.6 km s$^{-1}$, with a scatter of 14.6 and 24.5 km s$^{-1}$. The dispersion bias is below 0.01 Å, with a scatter of 0.11 and 0.20 Å. At the noise of the real frame ($K = 1$) the Hα flux of an individual aperture is therefore uncertain by a factor comparable to its value. Part of the scatter comes from the selection, which keeps apertures without a significant detection.

The median $\lvert\Delta\rvert/\sigma$ for Hα is between 0.8 and 1.9. For Gaussian errors the expected value is 0.67. Under that assumption the reported Hα uncertainties are too small by a factor of about 1.2 to 2.7, the lower end for the dispersion. This estimate rests on one noise realization per level. It may also include a contribution that is not an error of the line fit: the refit and the truth can subtract different stellar continua, and so different Hα absorption, under the line.

The stellar parameters are not recovered aperture by aperture at this signal-to-noise ratio, and the reason is structural. The pipeline fits the stellar population only in apertures whose stellar continuum exceeds the configured threshold (strong-stellar apertures) and interpolates the parameters spatially for the rest. The selection is made twice, in the first pass and again in the Local Volume refit. Of the 97 apertures, the truth fit has 5 strong-stellar apertures in the first pass and 6 in the refit. At $K = 0.5$ the counts are 6 and 11, and at $K = 1$ they are 1 and 6. At $K = 2$ the first pass has none. The compared products are the final ones, so the refit counts apply to Table 5.

The stellar rows of Table 5 therefore compare two interpolations built from different, small sets of apertures. The large $T_{\mathrm{eff}}$ and dispersion offsets reflect this, together with the known degeneracies between temperature, gravity, metallicity and extinction at low signal-to-noise. The values of $\lvert\Delta\rvert/\sigma$ in the stellar rows, including the 51.5 for $A_V$, are not meaningful: the reported uncertainty of an interpolated aperture does not describe the error of the interpolation.

The stellar redshift is biased. The median offset is $-1.98 \times 10^{-4}$ at $K = 0.5$ and $-3.31 \times 10^{-4}$ at $K = 1$, about −59 and −99 km s$^{-1}$, with a scatter smaller than or comparable to the offset. The Hα velocity shows no such offset, so the gas kinematics do not inherit it. We have not established the cause. The offset is coherent across apertures, as expected when most values are interpolated from a few fits, and a systematic shift in those few low signal-to-noise fits is the likely origin. Stellar velocities of this pointing should not be used at the level of single apertures.

At $K = 2$ no aperture met the stellar threshold. In this case Python 2.1.6 assigns the integrated stellar fit to every aperture. Release 3.1.0 did not implement this branch and stopped after the first pass. The experiment thus found a real gap in the port. The branch has since been ported exactly; the correction is not in `v3.1.0` and will be released in 3.1.1 (Section 2.4). The $K = 2$ refit with the corrected build is running.

## 10. Deployment and production use

Release bundles are built from a verified source revision. A bundle holds the command binaries, their pinned native libraries, the version, the source revision and a checksum manifest. Installation verifies the manifest, the architecture, the loader and the `--version` output of every command, then moves the package atomically into a versioned prefix. Hosts with an older system C library use a separately installed private runtime. The Python installation is untouched, and rollback selects the previous prefix.

A passing installation establishes software integrity only. Scientific parity on a node requires a paired replay of the same input through both implementations.

The 3.1.0 bundle is installed on seven hosts, including the analysis nodes and a Slurm cluster, alongside earlier releases. Job planners for the cluster generate binned and unbinned jobs that pass the production configuration. Binned jobs read only the Rust-binned frames. A production pilot with 3.1.0 on the Rust-binned frame 3489 completed the full workflow, including the Local Volume refit and all figures. The first binned pilot, with an earlier release, exposed the plotting failure corrected in 3.0.3.

Paired unbinned scientific runs and production-scale resource measurements have not been made.

## 11. Conclusions and limitations

We have described a native Rust implementation of LVM-DAP that replicates the algorithms of Python 2.1.6 and writes products in the same format. Our conclusions are the following.

1. Exact replication is achievable in practice. It requires the same linear-algebra library, the same order of operations and attention to implicit behaviours of the numerical stack: summation strategy, buffered reductions, sort tie order and uninitialized outputs.
2. On four binned pointings, independently reconstructed cubes are bit-identical in 99.9985665% of values, and the remaining flux residuals are below $10^{-5}$ of the observational uncertainty.
3. On two shared reference cubes, compact-profile fits show no value differences in the aligned numeric and label planes.
4. In two archived benchmarks the elapsed time is 5.5 to 9.6 times shorter than with Python, at about 1.5 times the peak resident memory. Scheduler sizing must account for the memory.
5. The binner drops apertures with fewer than half their fibres in service and scales the rest to full-aperture flux.
6. The figure renderer is selectable and does not change any measurement.

The evidence has limits, which we state plainly.

- All comparisons use binned frames of four pointings. Paired unbinned comparisons have not been run.
- Fitting agreement on cubes is shown for the compact profile on two shared reference cubes. Full-profile fits, the two other common cubes and independently reconstructed cube-to-DAP comparisons are untested.
- The aperture normalization passed an analytic single-fibre control. A real single-fibre check is missing, and the diagnostics have not been repeated on frames binned with the minimum-coverage rule.
- The simulator comparison uses one seed and a fixture without finite flux samples in its FITS outputs.
- The timings are for release 3.0.0 on a loaded node, with process RSS only.
- Tie order in sorting matches the reference on AVX2 hosts without AVX-512. The reference itself is host-dependent in that case.
- The blended-line velocity uncertainty differs from the reference at the $10^{-4}$ km s$^{-1}$ level through the choice of Jacobian.
- The recovery experiment uses one faint pointing and one noise realization per level. It shows no median Hα bias but does not recover single apertures at the noise of the data, and it does not measure stellar-parameter recovery, because most stellar values are interpolated. The $K = 2$ level is not yet measured. A test on brighter pointings, where most apertures receive their own stellar fit, is needed; one is in progress on frames 6101 (NGC 1365) and 9379 (Large Magellanic Cloud). Several noise realizations per level are recommended.
- Release 3.1.0 stops when no aperture has a strong stellar continuum. The correction is in release 3.1.1.

## Data and software availability

The Rust implementation is public at `https://github.com/sfsanchez72/lvmdap_rust`. This paper describes the release tagged `v3.1.0`. Published tags are not moved.

The numerical reference is Python LVM-DAP 2.1.6, repository `sdss/lvmdap`, revision `8d5549427a5dfd86f21f1d017831c024d18ea1d9`. [Pinned Python reference](https://github.com/sdss/lvmdap/tree/8d5549427a5dfd86f21f1d017831c024d18ea1d9)

The stellar templates are the DESI RSP libraries. [DESI RSP library on Zenodo](https://doi.org/10.5281/zenodo.24582771). LVM frames are available from the SDSS data releases. The comparison scripts and the list of documented differences are part of the repository.

The software carries the original MIT notice of LVM-DAP. Code adapted from NumPy and the bundled Qhull keep their own notices.

## References

Bibliographic codes marked "(to verify)" are candidates that have not been checked against ADS.

- Drory, N., et al. 2024, *The SDSS-V Local Volume Mapper (LVM): Scientific Motivation and Project Overview*, AJ, 168, 198. doi:10.3847/1538-3881/ad6de9. ADS 2024AJ....168..198D (to verify)
- Ibarra-Medel, H. J., et al. 2019, MNRAS, 483, 4525. ADS 2019MNRAS.483.4525I (to verify)
- Kollmeier, J. A., et al. 2025, SDSS-V overview, arXiv:2507.06989. ADS 2025arXiv250706989K (to verify)
- Lacerda, E. A. D., et al. 2022, pyFIT3D and pyPipe3D, New Astronomy, arXiv:2202.08027 (to verify)
- Law, D. R., et al. 2016, AJ, 152, 83. ADS 2016AJ....152...83L (to verify)
- Sánchez, S. F. 2006, AN, 327, 850. ADS 2006AN....327..850S (to verify)
- Sánchez, S. F., et al. 2016, A&A, 594, A36. ADS 2016A&A...594A..36S (to verify)
- Sánchez, S. F., et al. 2025, *The SDSS-V Local Volume Mapper: Data Analysis Pipeline*, AJ, 169, 52. doi:10.3847/1538-3881/ad93bb. ADS 2025AJ....169...52S (to verify)
- Sánchez, S. F., et al. 2026, *SDSS-V Local Volume Mapper (LVM): Helix Nebula public data, Data Analysis Pipeline data products*, RMxAA, 62, 87. arXiv:2602.10072

## Internal provenance (remove before submission)

The quantitative statements of Sections 2 to 8 come from files in the repository, and no pipeline run was made for them. The only new runs are those of the recovery experiment of Section 9.

| Statement | Source |
| --- | --- |
| Reconstruction counts, bit-identity fraction, WCS separation, flux residual ratio; 1,100 spectra and 12,401 samples of the 3489 common input | `docs/MANUSCRIPT_APPENDIX_RUST.md` |
| Common-cube audits for 3489 and 6101, excluded planes, metadata differences; simulator gate | `docs/SCIENTIFIC_VALIDATION_PLAN.md` |
| Timings and peak RSS; software versions; pointing identifications; 46,685 compared columns and images; simulator fixture without finite FLUX or ERROR samples | `README.md` |
| Release contents and dates; WCS tolerance and largest difference; 28,875 product columns | `CHANGELOG.md` |
| D1, D2, D3, D8, D9 and sort tie-order figures | `port/discrepancies.md` |
| Simulator defects of the reference and the comparison overlay; two spectra of 12,401 samples | `docs/PYTHON_2_1_6_KNOWN_ISSUES.md` |
| Renderer differences, 17 figures, SVG sizes, run resources | `docs/sphinx/kuva_rizzma.rst` |
| Renderer prototype timings and memory | `analysis/plot-backends/README.md` |
| Installation procedure and performance protocol | `docs/sphinx/operations.rst`, `docs/PRODUCTION_RUNBOOK.md` |
| Binning rule keywords and scaling convention | `src/bin_frame.rs` |
| Table 5, aperture counts of Section 9 (97 and 76) and signal-to-noise ratios | Output of the recovery analysis (`recovery.csv`) |
| Strong-stellar aperture counts per pass; status of the 3.1.1 correction, the $K = 2$ refit and the brighter-pointing test | Project records of the recovery runs |
| Inject-and-recover method and statistics | `analysis/sim_recovery_inject.py`, `analysis/sim_recovery_compare.py` |
| Historical entry points outside the release inventory | `docs/ANCILLARY_WORKFLOWS.md` |

Derived values: the 5,685 differing reconstruction values are the difference of the two archived counts. The 1,599 spaxels per grid follow from the archived total (4 cubes × 5 extensions × 1,599 spaxels × 12,401 samples). The speedups are ratios of the archived elapsed times. The redshift offsets in km s$^{-1}$ are the tabulated offsets times the speed of light. The memory ratio of about 1.5 is the ratio of the archived peak RSS values.

The Python manuscript of LVM-DAP was consulted read-only for the description of the survey and for citations. Its exact version attribution is open: the consulted LaTeX file does not identify itself as the 2.1.6 manuscript. The comparison baseline of this draft is the pinned 2.1.6 code and its archived replays.
