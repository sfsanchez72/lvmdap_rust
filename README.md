# Local Volume Mapper Data Analysis Pipeline in Rust

The SDSS-V Local Volume Mapper Data Analysis Pipeline (LVM-DAP) measures
stellar populations and ionized gas from optical spectra. It uses
stellar templates to fit the continuum, separates gas emission, and
reports emission-line fluxes, kinematics and uncertainties. For spatial
analysis it reconstructs datacubes from LVM exposures and writes
WCS-registered measurement maps.

Use `lvm-dap-run` for the survey workflow on a binned LVM SFrame,
`lvm-dap-conf` for a fit with an explicit YAML configuration, and
`lvm-dap-3dcube-gen` for cube reconstruction. The DAP FITS product holds
the measurements and run configuration. The MODEL FITS product holds
the observed and fitted spectra for inspection. The pinned LVM-DAP
Python 2.1.6 implementation defines the numerical reference for this
native Rust port.

Reference: [sdss/lvmdap 2.1.6 at commit 8d55494](https://github.com/sdss/lvmdap/tree/8d5549427a5dfd86f21f1d017831c024d18ea1d9).

## Project status

The port is complete. It implements the full functional inventory of Python LVM-DAP 2.1.6, including the later
Python 2.1.6 revisions listed below. Version 3.2.4 (31 December 2026) was the final release of the port. Version 3.2.5
(January 2027) adds a new estimate of the stellar kinematics, which is the production default, as in Python 2.1.7. The evidence and its limits are given in the validation table below and in the Rust manuscript.

## Current release

Version 3.2.5 is the current release and the recommended Rust version.
It derives the stellar velocity and velocity dispersion of the directly fitted spectra by fitting the templates
convolved with a Gaussian line-of-sight velocity distribution in Fourier space (`stellar_kinematics_method: fourier`,
the default of the survey configuration; see below). The Local Volume refit uses a stellar velocity window of
500 km/s (`stellar_velocity_tolerance`), and `nx_range`/`ny_range` select a part of the frame as in Python.
Its figures are written as PNG by Rizzma. The sky maps use the axis ratio 1/cos(Dec), as matplotlib does in Python,
and the markers of binned frames have the size of their apertures. The colour scale of the maps spans the 1st to
99th percentiles of the values (Python: 2nd to 98th; YAML key `map_percentiles`, `[2, 98]` restores Python). Map titles, axis labels and tick
labels are 20 pt (YAML key `map_fontsize`).
Releases 3.2.3 and 3.2.4 fill the masked pixels of the brightest line when a degenerate BEST blend is replaced by its
aperture flux (Python 2.1.6 e6ffeb2 and cdb6bfa). With less than `best_degenerate_min_visible` (0.1) of the profile
unmasked the group has no measurement (NaN, flag 4); `degen_` flags are written as int16 and kept in the compact
products. A cached Gaia catalogue whose centre is within 5 arcsec is reused (Python 2c1ccd2).
Release 3.2.2 sets the rest wavelength of [S III] 9069 to 9069.00 A (Python 2.1.6: 9068.60), which removes a velocity
offset of +11 to +15 km/s against Halpha; the columns become `*_[SIII]_9069.00_*`. It needs the legacy tree
`legacy-8d55494-siii9069` (made by `deploy/make-legacy-tree.sh`) as `LVMDAP_SOURCE_ROOT`.
Release 3.2.1 cleans the Gaia stars of the Local Volume refit with the first-pass stellar models (Python 2.1.6,
sdss/lvmdap fac00ed): the stellar model of the fibre minus that of at least 3 star-free neighbours, only where the
star is above 10% of the flux, and the subtracted stars are kept in the MODEL.
Release 3.2.0 adds the `grid_self` narrow (v*, sigma*) grid for the directly fitted spectra, the optional
`stellar_sigma` of the stars and a 90 km/s stellar sigma* limit for the Magellanic Cloud pointings (Python 2.1.6,
sdss/lvmdap c5c79ca). The Local Volume star cleaning of sdss/lvmdap fac00ed was added in 3.2.1.
Release 3.1.4 keeps only the smooth trend of the adopted stellar model when the median continuum of a fibre is
negative, so its absorption is no longer inverted into false emission (as Python 2.1.6, sdss/lvmdap ab624ab).
Releases 3.1.2 and 3.1.3 correct the level of the adopted stellar model, which Python 2.1.6 and
Rust 3.1.1 left too low by the dust attenuation (a deliberate deviation from
Python 2.1.6 as pinned at 8d55494; the corrected Python 2.1.6, sdss/lvmdap fdc7660,
applies the same correction. `adopted_model_renorm: false` restores the old
behaviour for parity replays). Release 3.1.1 made frames in which no fibre passes the
strong-stellar cut adopt the integrated stellar fit, as in Python 2.1.6. Since 3.1.0 the release draws the figures with Rizzma or Kuva. The config YAML key
`plot_backend` chooses the renderer (`rizzma` by default, or `kuva`), and
the release bundle carries the production configuration
`share/lvm-dap_SN5_general_3.1.0.yaml` (`deploy/lvm-dap_SN5_general_3.1.0.yaml` in this repository). On binned frames the fibre maps
size each marker to its aperture. The measurements do not depend on the
renderer. Version 3.0.2 remains the final Kuva-only release. See the
[manual source](docs/sphinx/index.rst) and the
[release history](CHANGELOG.md).

The [scientific comparison dashboard](docs/sphinx/_static/scientific-comparisons/index.html)
collects saved spectral fits, RGB maps, aperture diagnostics, numerical
comparisons and performance measurements. The
[Rust manuscript draft](docs/MANUSCRIPT_RUST.md) describes the methods
and the scope of the evidence.

### Version 3.2.5

- `stellar_kinematics_method: fourier` (survey default): for the directly fitted spectra, v* and sigma* from a direct
  fit of the rsp-nl-file templates convolved with a Gaussian LOSVD in Fourier space (the method of Cappellari &
  Emsellem 2004 and Cappellari 2017; an independent implementation that contains no pPXF code), with NNLS weights and
  a multiplicative Legendre polynomial (`stellar_fourier_mdegree`, 4), followed by FIT3D with both fixed. A missing
  or null entry also selects `fourier`, as in Python 2.1.7. In the simulations of the paper (S/N 20) the velocity rms drops
  from 71 to 15 km/s (sigma* 12-199 km/s) and from 21 to 9 km/s (sigma* 3-28 km/s). sigma* has a positive bias of
  about +10 to +30 km/s, mostly from gas emission lines left unmasked in the fit window, and values below about 40 km/s (one pixel of the fit) are not
  resolved.
- `stellar_kinematics_mask_lines` (optional, off in the survey configuration; the YAML comment lists the 17 H I,
  He I, [Ne III] and [S II] lines of `emission_lines_long_list.LVM` between 3750 and 4200 Å of Python 2.1.7): rest wavelengths masked (+-3 LSF, at the line-mask and
  gas redshifts) in the stellar kinematics step of `grid_self`, `fourier` and `fourier_grid`. In the binned Rosette
  simulation (S/N 20) the velocity rms drops from 51 to 15 km/s, the slope from 1.16 to 1.00 and the sigma* scatter
  from 41 to 22 km/s. On observed frames it did not help (IC 1613: median v* 40 km/s further from the systemic
  velocity), so it is off by default.
- `stellar_kinematics_method: fourier_grid`: v* from `fourier`, sigma* from the `grid_self` grid centred on it
  (`stellar_hybrid_vel_range`, 5 km/s). It gave no gain in sigma* in the simulations.
- `stellar_velocity_tolerance` (km/s, null = `velocity_tolerance`): stellar velocity window and LV grid half width.
  `lvm-dap-clean-st-mw` sets 500 in the Local Volume refit, where the window was 150 km/s around the integrated
  velocity (NGC 1365: 1340-1772 km/s, now 990-2114 km/s).
- `nx_range` and `ny_range` update the header as Python 2.1.6 does, instead of stopping with `Unsupported`.

### Version 3.2.4

- BEST degenerate blends: below 10% of the profile visible the group is NaN (flag 4) instead of keeping the
  extrapolated fitted values; error of the filled flux `max(0.2, 0.1/visible)`. Bit-identical to the revised Python
  reference (1020 groups).

### Version 3.2.3

- BEST degenerate blends: masked pixels of the carrier line filled with its Gaussian profile; groups with less than
  30% of the profile unmasked keep the fitted values (flag 4). Replay of the Python reference: 3095 columns
  bit-identical.
- Gaia cache: centre tolerance of 5 arcsec (`same_query`).

### Version 3.2.2

- [S III] 9069 at 9069.00 A in the full and strong line lists and in the redshift reference lines ([S III] 9531 at
  9530.98 there). Binned Rosette 6109: v([S III] 9069) - v(Halpha) goes from +11.2 to -1.8 km/s (NP), with the
  same flux (median ratio 0.9997). PEK ties H I 9015 to [S III] 9069, so its PEK velocity moves with it.

### Version 3.2.1

- Local Volume refit: Gaia star guess from the first-pass stellar models (`lv_star_min_gaia_frac: 0.1`), errors
  unchanged, `gaia_frac` of the guess in PT and `GAIA_FIBER`, stars added to the refit MODEL, `MWERR = OBS+FGVAR`.
  `lv_star_cleaning_method: template` keeps the 3.2.0 template fit.
  Optional (`lv_star_guess_chi2_factor`, off by default): fibres whose neighbours are badly fitted use the template fit.

### Version 3.2.0

- `grid_self` (packaged default): after the FIT3D search, a narrow (v*, sigma*) grid with each bright spectrum's own
  RSP mixture, then FIT3D with v* and sigma* fixed. Any failure keeps the first loop.
- `stellar_sigma: [start, step, min, max]` limits sigma* of the stars only; null keeps `sigma`.
- `lvm-dap-run` sets `stellar_sigma_cloud: [30, 10, 0.1, 90]` for the LMC, SMC and Bridge.

### Version 3.1.4

- When `med_flux` is negative (faint fibres after the sky subtraction), the adopted stellar model, in the fibre fit
  and in `lvm-dap-gen-out-mod`, is replaced by the cubic spline through its medians in bins of `nsp_width` (51 Å),
  constant beyond the outer nodes, as in Python ab624ab. Zero, positive and NaN fluxes are unchanged.
- `negative_continuum_trend: false` (YAML) or `LVMDAP_NEGATIVE_CONTINUUM_TREND=0` gives the 3.1.3 behaviour.

### Version 3.1.3

- `lvm-dap-gen-out-mod` follows the Python correction (sdss/lvmdap fdc7660) exactly: dust first, then scaling to
  `med_flux_st` with no condition on its sign, and WAVENORM = 5500 Å when the card is missing. The fibre fit is that
  of 3.1.2, which already agrees with fdc7660.

### Version 3.1.2

- When a fibre adopts an earlier stellar fit, the attenuated model is renormalized to the observed median flux over
  the pixels that define it. Before, the stellar absorption was diluted by about 10^(-0.4 A_V) and the Balmer
  emission fluxes were biased low (by up to a third for Hδ in the DESI-RSP simulations). `lvm-dap-gen-out-mod`
  applies the same correction. See [CHANGELOG.md](CHANGELOG.md) and [port/discrepancies.md](port/discrepancies.md).
- `adopted_model_renorm: false` (YAML) or `LVMDAP_ADOPTED_MODEL_RENORM=0` (environment) gives the 2.1.6 behaviour.

### Version 3.1.1

- Frames with no strong-stellar fibre follow Python 2.1.6 (dap.py 1392-1408) instead of stopping; see
  [CHANGELOG.md](CHANGELOG.md) and [port/discrepancies.md](port/discrepancies.md). Verified with the
  inject-and-recover simulation of binned frame 3489 at twice the frame noise, which 3.1.0 could not complete.
- Builds without the `plots` feature compile again.
- The inject-and-recover simulation (`analysis/sim_recovery_inject.py`, `analysis/sim_recovery_compare.py`) and its
  results for frames 3489, 6101 and 9379 (`analysis/sim_recovery_results/`) are included.

### Version 3.1.0

- Both renderers are built into the release (`--features "openblas64 qhull tap wcs plots rizzma"`). Without the
  `rizzma` feature the figures are drawn with Kuva.
- With the same input and random seed, the binned frame 3489 products of 3.1.0 match those of 3.0.3 in all 46,685
  compared columns and images, with either renderer. With `plot_backend: kuva` the figures are byte-identical to 3.0.3.
- The `stellar_resume` annotation now prints A_V, ⟨log t⟩ and ⟨log Z⟩ as symbols.
- DAP and MODEL products record the program version (`DAP_VER`) and release date (`DAP_DATE`); the product format
  version stays 2.1.6 (`PRODVER`). Every command answers `--version`. Published tags are immutable.

## Install from source

Requirements, on Linux x86-64:

- Rust stable (tested with 1.100.1) and Cargo, a C compiler, make, pkg-config and the zlib headers. CFITSIO is built
  from source by the `fitsio-src` dependency, and the vendored Qhull 8.0.2 by `build.rs`. If Rust is not installed,
  use `rustup` or `conda install -c conda-forge rust=1.100.1`.
- The two OpenBLAS builds of the Python wheels, with the `scipy_` symbol prefix: NumPy 2.3.5's ILP64
  `libscipy_openblas64_` (`numpy.libs/`) and SciPy's LP64 `libscipy_openblas` (`scipy.libs/`). Rust never runs
  Python; it calls the library that the Python code calls at each step (NumPy's for NumPy linear algebra, SciPy's for
  `nnls`, `least_squares`, `make_smoothing_spline` and `RBFInterpolator`), which is what makes the results the same
  bits as Python. The release packages bundle both libraries; only a build from source needs the wheels.
- Install NumPy and SciPy with pip (`pip install numpy==2.3.5 scipy==1.17.0`). The conda-forge packages link
  against a system BLAS and have no `numpy.libs/` or `scipy.libs/` directories, so the links below cannot be made
  with them.
- For `verify.sh`, Python 3.12 with those wheels and PyYAML (`pip install pyyaml`).

```sh
git clone https://github.com/sfsanchez72/lvmdap_rust.git
cd lvmdap_rust
SP=/path/to/site-packages   # of a Python environment with the pip wheels numpy 2.3.5 and scipy 1.17.0
mkdir -p target/blaslink
ln -s $SP/numpy.libs/libscipy_openblas64_-*.so target/blaslink/libscipy_openblas64_.so
ln -s $SP/scipy.libs/libscipy_openblas-*.so target/blaslink/libscipy_openblas.so
LIBRARY_PATH=$PWD/target/blaslink cargo build --release --locked --features "openblas64 qhull tap wcs plots rizzma"
export LD_LIBRARY_PATH=$SP/numpy.libs:$SP/scipy.libs:$PWD/vendor/qhull-8.0.2/lib
target/release/lvm-dap-conf --version
```

`LD_LIBRARY_PATH` must be set in every new shell before any command is run (otherwise they stop with "error while
loading shared libraries"). Put the `export` line, with absolute paths, in the shell profile or in the activation
script of the conda environment (`$CONDA_PREFIX/etc/conda/activate.d/`). The release packages do not need it.

Cargo features:

| Feature | Purpose |
| --- | --- |
| `openblas64` | Linear algebra through the NumPy OpenBLAS (needed by the fitting commands) |
| `qhull` | `scipy.spatial.Delaunay`, `find_simplex` and linear `griddata` through the vendored Qhull 8.0.2 |
| `tap` | Live Gaia DR4 TAP queries (ureq with rustls) on a Gaia cache miss |
| `wcs` | World coordinates through the `fits-well` crate 0.5.0 (cube reconstruction and cube products) |
| `plots` | Figures with the `kuva` crate (SVG) |
| `rizzma` | Figures with the `rizzma` crate 1.14.1 as well (implies `plots`); `plot_backend` in the YAML chooses one |

The executables go into `target/release/`. They do not install or replace the Python commands. Keep them out of a
production `PATH`.

## Directory structure

| Path | Contents |
| --- | --- |
| `src/` | Rust library: one module per Python module or routine group |
| `src/bin/` | Command entry points, one per Python console command |
| `port/` | Inventory (`commands.tsv`, `modules.tsv`, `functions.tsv`), [`discrepancies.md`](port/discrepancies.md) and validation notes |
| `tests/` | `verify.sh` checks, reference excerpts, and `tests/extra/` Python-against-Rust comparison scripts |
| `python_tools/` | The four interactive tools that stay in Python (see below) |
| `vendor/qhull-8.0.2/` | Qhull 8.0.2, the version bundled with the pinned SciPy |
| `docs/` | Owner decisions (`OPEN_DECISIONS.md`), progress notes and handoff documents |

## Required files

The commands use the same data files as Python:

- The `_legacy/` directory of LVM-DAP 2.1.6 (YAML configurations, emission-line catalogues, masks,
  `gaia_rv_map.fits`, `gas_regions.yaml`, `lvm_LV_galaxies.csv`). `lvm-dap-run` reads it from the directory named
  by `LVMDAP_SOURCE_ROOT`, and otherwise from this repository's root. Only these data files are read; no Python
  code runs. Since 3.2.2 this is the legacy tree described below, not a 2.1.6 checkout.
- The DESI RSP templates, version 57 since 31 December 2026: `desi-d57ts-obs-cl-342.fits` and `desi-d57ts-obs-cl-36.fits`
  (about 255 MB together; Zenodo 10.5281/zenodo.25768488). Version 48 (10.5281/zenodo.24582771) gives a different
  scale of the stellar parameters, so products of the two versions must not be mixed.
  [DESI RSP library version 57 on Zenodo](https://doi.org/10.5281/zenodo.25768488)
- LVM SFrames from the DRP archive, for example [DR20](https://dr20.sdss.org/sas/dr20/spectro/lvm/redux/1.2.0/).
- A Gaia cache directory (written on the first query; `gaia_offline: true` uses only the cache).

Since 3.2.2, `LVMDAP_SOURCE_ROOT` must be the legacy tree `legacy-8d55494-siii9069`, the 2.1.6 `_legacy/` and
`lvmdap/etc/` with the [S III] 9069 correction. Build it from a checkout of the pinned Python commit (all three
paths given to the script must be absolute). Run it from a data directory outside the Rust repository, with
`RUST` the path of the Rust clone:

```sh
RUST=/path/to/lvmdap_rust
mkdir -p lvmdap_data && cd lvmdap_data
git clone https://github.com/sdss/lvmdap.git lvmdap-2.1.6
git -C lvmdap-2.1.6 checkout 8d5549427a5dfd86f21f1d017831c024d18ea1d9
mkdir legacy-8d55494                       # the pinned tree the script starts from
cp -a lvmdap-2.1.6/_legacy legacy-8d55494/
echo 8d55494 > legacy-8d55494/SOURCE_COMMIT
$RUST/deploy/make-legacy-tree.sh $PWD/legacy-8d55494 $PWD/legacy-8d55494-siii9069 $PWD/lvmdap-2.1.6/lvmdap/etc
export LVMDAP_SOURCE_ROOT=$PWD/legacy-8d55494-siii9069
```

Download the two templates into `desi_rsp/` of the same data directory and check them against the `MD5SUMS` of
the record. Zenodo limits the request rate (HTTP 429); `--retry` waits and tries again, and the commands can be
repeated if a download still fails:

```sh
mkdir -p desi_rsp && cd desi_rsp
Z=https://zenodo.org/api/records/25768488/files
for f in MD5SUMS desi-d57ts-obs-cl-342.fits desi-d57ts-obs-cl-36.fits; do
    curl -fL --retry 8 --retry-delay 30 -o $f $Z/$f/content
done
grep -E ' desi-d57ts-obs-cl-(342|36)\.fits$' MD5SUMS | md5sum -c
cd ..
```

## Commands

Run `COMMAND --help` for the installed version’s options. The [ancillary workflows](docs/ANCILLARY_WORKFLOWS.md) cover MUSE, MaNGA and historical entry points.

| Command | Purpose |
| --- | --- |
| `lvm-dap-conf` | Main analysis of an SFrame, RSS (`--in_rss`) or cube (`--in_cube`) with a YAML configuration |
| `lvm-dap-run` | Automatic survey runner: copies the 2.1.6 survey YAML, sets the Gaia redshift prior, classifies the pointing and runs `lvm-dap-conf` |
| `lvm-dap-bin-frame` | Bin an SFrame into hexagonal (or square) apertures |
| `lvm-dap-3dcube-gen` | Reconstruct a cube from one or more SFrames |
| `lvm-dap-gaia-stars` | Prefetch the Gaia DR4 cache for exposures |
| `lvm-dap-gen-out-mod` | Write `LABEL.output.fits.gz` from a DAP table |
| `lvm-dap-info-yaml` | Write the configuration recorded in a DAP file's `INFO` |
| `lvm-dap-pointing-type` | Classify a pointing (Magellanic Clouds, Local Volume galaxy, other) |
| `lvm-dap-sim` | Simulate LVM spectra from fitted stellar and emission-line products (`openblas64`) |
| `lvm-dap-yaml-edit` | Edit YAML keys from the command line: `IN OUT --key=value` or `--key value`, `--list[i] value` for list items, `--create-missing` to add absent keys |
| `lvm-dap-yaml-set-z` | Set the redshift prior from the Gaia velocity map |
| `lvmdap-stellar`, `lvmdap-trace` | Development drivers for the stellar kinematics routines and the input readers |
| `lvmdap-plot-*`, `lvmdap-compare-plot` | Figures with kuva (`plots` feature) |

### Examples

The commands below were run with this release, from the data directory above (`desi_rsp/` and the outputs are
relative to it). `FRAME` is a binned SFrame (here `lvmSFrame-bin-00003489.fits`;
`lvm-dap-bin-frame` makes one from an unbinned SFrame) and `LEGACY` the `_legacy/` directory of
`LVMDAP_SOURCE_ROOT`.

The 2.1.6 survey YAML holds the paths of the production machines and the version 48 templates (`output_path`,
`lvmdap_dir`, `rsp-file`, `rsp-nl-file`), and its line lists, mask and configuration are relative paths
(`../_legacy/...`). `lvm-dap-run` rewrites them; to run `lvm-dap-conf` directly, set them first:

```sh
lvm-dap-yaml-edit --create-missing $LEGACY/lvm-dap_SN5_general_2.1.6.yaml fit.yaml --gzip=true \
    --output_path=$PWD/results_conf/ --lvmdap_dir=$LVMDAP_SOURCE_ROOT \
    --rsp-file=$PWD/desi_rsp/desi-d57ts-obs-cl-342.fits --rsp-nl-file=$PWD/desi_rsp/desi-d57ts-obs-cl-36.fits \
    --emission-lines-file=$LEGACY/emission_lines_strong.LVM \
    --emission-lines-file-long=$LEGACY/emission_lines_long_list.LVM \
    --emission-lines-file-sky=$LEGACY/emission_lines_sky.LVM \
    --mask-file=$LEGACY/mask_bands_LVM_sky.txt --config-file=$LEGACY/auto_ssp_LVM.config
```

Preview the Gaia redshift prior (`--dry-run` prints it and writes nothing), then write `fit-prior.yaml`:

```sh
lvm-dap-yaml-set-z --dry-run $FRAME $LEGACY/gaia_rv_map.fits fit.yaml fit-prior.yaml
lvm-dap-yaml-set-z $FRAME $LEGACY/gaia_rv_map.fits fit.yaml fit-prior.yaml
```

Run the survey analysis of a binned frame with the survey configuration (the 2.1.6 survey YAML of the legacy tree):

```sh
export LVMDAP_SOURCE_ROOT=/path/to/legacy-8d55494-siii9069   # the legacy tree of "Required files"
lvm-dap-run $FRAME dap-00003489 \
    --rsp-file desi_rsp/desi-d57ts-obs-cl-342.fits \
    --rsp-nl-file desi_rsp/desi-d57ts-obs-cl-36.fits \
    --gaia-cache-dir gaia_cache --output-path results/00003489 \
    --fiber-workers 2 --output-profile compact
```

Run `lvm-dap-conf` directly with the YAML prepared above, and extract the configuration of a product:

```sh
lvm-dap-conf $FRAME dap-00003489 fit-prior.yaml
lvm-dap-info-yaml results/00003489/dap-00003489.dap.fits.gz info.yaml
```

### Configuration

The YAML keys and their meaning are those of LVM-DAP 2.1.6; see the
[2.1.6 README](https://github.com/sdss/lvmdap/tree/8d5549427a5dfd86f21f1d017831c024d18ea1d9#common-yaml-settings).
For comparisons, set `random_seed`: without it the seed is the current time, as in Python. The key
`plot_backend` (`rizzma` or `kuva`, default `rizzma`) chooses the figure renderer. Environment variables:

| Variable | Effect |
| --- | --- |
| `LVMDAP_SOURCE_ROOT` | The legacy tree `legacy-8d55494-siii9069` (`_legacy/` and `lvmdap/etc/`: survey YAML, line lists, masks, Gaia velocity map, LV catalogue, Gaia passbands) |
| `LVMDAP_NUM_THREADS` | One thread limit for the numerical libraries, checked as in 2.1.6 (a positive integer) |
| `OPENBLAS_NUM_THREADS` | OpenBLAS threads; use 1 to match Python runs exactly and to respect CPU limits |

## Output files

The port targets the Python 2.1.6 product conventions below. See the validation status for open FITS layout and unit-metadata differences.

- `LABEL.dap.fits(.gz)`: PT, stellar results, emission-line tables by method, diagnostics, masks and `INFO`.
- `LABEL.model.fits(.gz)`: observed spectra and model components.
- `m_LABEL.*` (integrated) and `avg_LABEL.*` (averaged fibres), `LABEL.cube.dap.fits` for cubes.
- For Local Volume pointings `lvm-dap-run` keeps the first pass as `preliminar_*`.

The values that differ from Python by design are the program version and date cards (below), timestamps, run times
and the paths of the run.

## Deployment and validation status

The verified 3.2.5 bundle (commit 0494669, 1 January 2027) and the legacy tree `legacy-8d55494-siii9069` are installed on node E, node A, node B,
node C, node D, node F, the report host and the Slurm controller, alongside the earlier releases for
rollback (3.2.4 and 3.1.0 included). The the Slurm controller schedulers of this release are
`release-3.2.5/run_lvm_dap_rust_v325{,_bin}.pl` (job names `LVMRUST325_140_<id>` and
`LVMRUST325_BIN_<id>`, directories `.../1.4.0-alpha{,-bin}/3.2.5/`). They were checked with `--dry-run` only: no
3.2.5 production has been started. Older hosts use the private release runtime described in
[deployment](deploy/README.md). The the Slurm controller planners generate
binned and unbinned Slurm jobs that pass the production configuration.
Binned jobs read only the Rust-binned SFrames
(`lvmSFrame-bin-<id>-rust.fits`, made by `lvm-dap-bin-frame`). A production
pilot on the Rust-binned frame 3489 completed the full workflow. The
[production runbook](docs/PRODUCTION_RUNBOOK.md) documents the pilot gates,
shared storage and node admission limits.

| Area | Evidence and its limits |
| --- | --- |
| Local Volume refit | Released in v3.0.1 with validated binned comparisons on 3489, 6109 and 9379. |
| Cube reconstruction | The owner accepted scientific equivalence for independently reconstructed binned cubes 3489, 6101, 6109 and 9379. Across FLUX, IVAR, SKY, LSF and MASK, 99.9985665% of values were bit-identical. This acceptance is specific to reconstruction. |
| Common-cube analysis | On the same Python-generated 3489 cube, 18,193 aligned numeric planes matched exactly and 526 decoded label planes matched. Five planes were excluded from numeric comparison because Rust lacked the Python unit metadata. The 6101 compact audit found zero value differences in 11,328 aligned numerical planes and five sampled MODEL profiles. All 261 decoded label planes matched. Full-profile, other common-cube and independent cube-to-DAP comparisons were not made. |
| Simulation | The native CLI matched all five products from the saved seed-216 reference replay. Both FITS outputs had no finite FLUX or ERROR samples in this fixture. The paired comparison used the documented diagnostic overlay for Python 2.1.6. |
| Production | Binned production with 3.2.4 runs on the Slurm controller through `release-3.2.4/large_run_v324_bin_cron.pl` (since 31 December 2026). 3.2.5 is installed; its production has not been started. |
| Unbinned inputs | The only paired unbinned runs are simulated frames of 215 fibres. They give similar recovery statistics, but the stellar velocities of a few fibres differ by up to 36 km/s, for a reason not traced. Real unbinned frames were not compared. |

See the [scientific release plan](docs/SCIENTIFIC_VALIDATION_PLAN.md) and
[manuscript appendix](docs/MANUSCRIPT_APPENDIX_RUST.md) for evidence and
acceptance criteria.

## Plotting

Figures are drawn with Rizzma 1.14.1 (default) or Kuva, chosen by the YAML
key `plot_backend`. Rizzma follows the matplotlib conventions of the Python
figures more closely: right ascension increases to the left, spectra break at
masked pixels, masked wavelength ranges are shaded, and binned fibre maps size
each marker to its aperture. Since the 3.2.4 rebuild Rizzma writes PNG figures, and the sky maps keep the
axis ratio 1/cos(Dec) of the Python figures. Rizzma SVG files (`out_plot_format: svg`) are larger because text is
written as outlines. The manual page
[Kuva and Rizzma figures](docs/sphinx/kuva_rizzma.rst) compares 17 figures of
binned frame 3489 drawn by both renderers from identical products.

## Scope and known limitations

The port implements the full functional inventory,
including the simulator and the Kuva and Rizzma figures. The validation table above
records the scope of the evidence. The Python
`io.probe_method_time_consumption` helper uses `cProfile`. The temporary
simulator reference overlay is documented with the pinned reference
issues. [Python 2.1.6 known issues](docs/PYTHON_2_1_6_KNOWN_ISSUES.md)

Release 3.1.0 stops after the first pass on frames in which no fibre passes the
strong-stellar cut. Release 3.1.1 ports the Python behaviour exactly (see
[CHANGELOG.md](CHANGELOG.md)).

Release 3.2.0 (Python c5c79ca): the `grid_self` narrow (v*, sigma*) grid for the directly fitted spectra and the
optional `stellar_sigma` (see [CHANGELOG.md](CHANGELOG.md)).
Limitations of sigma*:
- With the packaged YAML, sigma* is limited to 30 km/s, below the LVM instrumental sigma
  (about 54 km/s at 4000 Å). Do not use it for individual fibres.
- With a wider `stellar_sigma`, the full DAP still gives sigma* with a scatter of 30-50 km/s per fibre at S/N ~9
  per pixel at 4000 Å (Python simulations with sigma* of 10-200 km/s). Single-fibre values are not reliable.
- The simulated stars and the fit use the same RSPs, so these errors are lower limits for real stars.
- The LMC and SMC (sigma* about 20 and 27.5 km/s) are inside the 30 km/s limit but unresolved, so sigma*
  cannot be measured per fibre.
- Values above 30 km/s come from the passes with a wider limit, not from the 30 km/s search: in exposure 3489
  (IC 1613) all first-pass values are below 30 km/s, and 90 of 97 final values exceed it under the 300 km/s limit
  of the Local Volume refit. (An earlier README quoted 84.6 km/s in one fibre; no saved product contains it.)
- Limits by pointing type: Milky Way pointings keep 30 km/s, which gives the best Balmer fluxes. The Local Volume
  refit widens `sigma` to 300 km/s (stars and gas), as in Python. The Magellanic Clouds take
  `stellar_sigma_cloud: [30, 10, 0.1, 90]`, set by `lvm-dap-run` (owner decision of 2026-12-30; Rust only for now; the packaged `stellar_sigma`
  stays null). In the simulations a wider stellar limit lowers the Balmer fluxes (H-delta -5.0% at 30 km/s, -9.8% at
  250 km/s), also when the gas limit is kept at 30 km/s.

## How the port is compared with Python

- Each routine is run in Python (the pinned 2.1.6 code, Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, astropy 7.2) and
  in Rust with identical inputs, and every output is compared: arrays bit for bit (NaN positions and signed zeros
  included), tables cell by cell, FITS headers card by card (keyword, value, comment, order and printed form),
  messages and exit codes. The scripts are in `tests/extra/`; `tests/extra/cmp_dap_products.py` compares complete
  DAP and MODEL products.
- Real observational data: the binned SFrames 3489 (IC 1613), 6101 (NGC 1365), 6109 and 9379 (LMC, many fibres
  with bright stars). Inputs without real data use synthetic files in the same format, marked as such.
- Tolerances exist only where the owner set them, for example 1e-8 arcsec for world coordinates through `fits-well`.
- `verify.sh` runs the regression checks; every commit must pass it.
- The bit-for-bit checks hold on the CPUs where the references were made (Intel i7-14700, AVX2, no AVX-512).
  OpenBLAS and NumPy choose their kernels at run time from the CPU, and their summation order differs between
  kernels. On an AVX-512 machine an independent install found `tests/check_stellar.py` failing by one chi2 value
  (1.8931777660978477 against 1.8931777660994933, a relative difference of 9e-13); with
  `OPENBLAS_CORETYPE=Haswell` that check passed and `tests/check_reference.py` differed by 0.0018 km/s in one
  velocity error (tolerance 0.001). The tolerances are not changed for this: the differences come from the CPU
  kernel, not from the algorithm. To reproduce the references exactly, run `verify.sh` on an AVX2 machine.
  When a check fails on an AVX-512 CPU, `verify.sh` prints this explanation and still exits with the error.

## Documented differences from 2.1.6

All differences are listed with their evidence in [port/discrepancies.md](port/discrepancies.md). The deliberate ones:

- **Program version and date.** `DAP_VER`/`dap_ver` carry the Rust release (3.1.1) and `DAP_DATE`/`dap_date` its
  release date, 2026-12-29 (Python: `2.1.6`, `2026-12-16`). The Gaia cache `CODEVER` and the `code_version` text carry
  the Rust version. `PRODVER` stays 2.1.6.
  The comparison scripts report these values as expected differences.
- **D8, `get_ratio`.** Where the stellar model is <= 0, the continuum ratio is exactly 1 (Python divides by zero
  there). Compared against a copy of the reference with only this change.
- **World coordinates** through `fits-well` 0.5.0 instead of astropy/WCSLIB: coordinates within 1e-8 arcsec (largest
  difference found 4.7e-9 arcsec); FITS WCS keywords identical to astropy's.
- **`--version`** is accepted by every command (in Python only by `lvm-dap`).
- **Figures** are drawn with kuva instead of matplotlib: same data, axis limits, labels and units, no pixel
  comparison.

## Speed and memory

Measured with the same inputs, one OpenBLAS thread and two fibre workers:

| Run | Python 2.1.6 | Rust 3.0.0 |
| --- | --- | --- |
| `lvm-dap-run`, binned 6109 (node 2, loaded) | 28:13-28:26 wall, 0.95 GB max RSS | 2:57-3:20 wall, 1.41 GB max RSS |
| `lvm-dap-conf`, binned 9379 (LMC) | 1:47:07 wall, 1.01 GB | 19:20 wall, 1.49 GB |

No optimisation beyond the replication of Python was made. Profiling and compiler tuning are left to maintenance releases.

## Tools that stay in Python

By owner decision (24 Dec 2026) the four interactive tkinter tools of 2.1.6 are not ported. They are in
`python_tools/` as verbatim copies of the pinned scripts (hashes in `python_tools/PINNED_SHA256.txt`).

| Tool | Purpose |
| --- | --- |
| `LVMview_SFrame.py` | Browse an LVM SFrame: fibre map, spectra, slices |
| `LVMview_DAP_cube.py` | Browse a DAP parameter or model cube |
| `LVMview_DAP_model.py` | Browse a DAP product with its model spectra |
| `LVMcompare_two_DAP_files.py` | Compare two DAP products column by column |

They need Python 3.11 or newer with tkinter and `pip install -r python_tools/requirements.txt`:

```sh
python3 python_tools/launch.py LVMview_DAP_model.py dap-00003489.dap.fits.gz
python3 python_tools/check_tools.py
```

The DAP viewers import `lvmdap.production_products`. Without an LVM-DAP 2.1.6 installation, `launch.py` uses the
minimal copy in `python_tools/_lvmdap_min/` (the pinned `__init__.py` and `production_products.py`).

## References and credits

LVM-DAP was written by S. F. Sánchez and the LVM team; this port reproduces their algorithms. Cite the pipeline paper
when using LVM-DAP results:

- Sánchez et al. (2025), *The SDSS-V Local Volume Mapper: Data Analysis Pipeline*, AJ **169**, 52.
  [Journal article](https://doi.org/10.3847/1538-3881/ad93bb)
- Drory et al. (2024), *The SDSS-V Local Volume Mapper (LVM): Scientific Motivation and Project Overview*, AJ
  **168**, 198. [Journal article](https://doi.org/10.3847/1538-3881/ad6de9)
- Sánchez et al. (2026), *SDSS-V Local Volume Mapper (LVM): Helix Nebula public data, Data Analysis Pipeline data
  products*, RMxAA **62**, 87. [arXiv](https://arxiv.org/abs/2602.10072)

The original MIT notice is in `LICENSE`. Code adapted from NumPy 2.3.5 carries the notices in `notices/`; Qhull 8.0.2
keeps its own licence in `vendor/qhull-8.0.2/COPYING.txt`. Keep these notices when distributing builds.
