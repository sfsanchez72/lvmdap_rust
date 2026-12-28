# Figure scripts (dashboard and Python/Rust comparisons)

Python scripts that use matplotlib run with a plotting environment that has matplotlib 3.11.2 (the poetry.lock
version); the pinned reference environment has none. Rust tools need the `plots` feature (kuva, SVG output).
All runs: two CPUs (`taskset -c 0,1`), low priority, binned frames.

| Script | Command | Inputs | Outputs |
|---|---|---|---|
| `dapconf_compare_frame.sh` | `tests/extra/dapconf_compare_frame.sh runs/dapconf-NNNN LABEL` | finished Python and Rust lvm-dap-conf products in `runs/dapconf-NNNN/{py,rs}/`, `rs.yaml` (template file for the Helix PDFs) | `cmp_py_vs_rs.{txt,json}`, `cmp_summary.{txt,json}` in the run directory; runs the two scripts below into `port/figures/dapconf-NNNN/` |
| `dap_compare_figures.py` | `PLOTPY -s tests/extra/dap_compare_figures.py DIR_PY DIR_RS LABEL OUTDIR` | the products of the two runs of one frame | the 62 comparison figures per frame (maps, spectra, line-by-line scatter and difference plots), `figures.json` (file, group, caption) and `line_table.html` in OUTDIR |
| `lvmdap_helix_figures.py` | `PLOTPY -s tests/extra/lvmdap_helix_figures.py PY.dap.fits.gz RS.dap.fits.gz --out OUTDIR/helix [--rsp TEMPLATES.fits]` | the two main `.dap.fits.gz` products (and the RSP templates for the stellar PDFs) | the 21 DR20 Helix notebook figures for each side, `compare/` side-by-side PNGs, `summary.csv`, `index.html`, `lines_{python,rust}.ecsv` |
| `twocomp_gaia_report.py` | `PLOTPY -s tests/extra/twocomp_gaia_report.py DIR_PY DIR_RS LABEL SFRAME PY.log OUTDIR` | the two products (compact profile), the input SFrame (spectra before the Gaia star subtraction), the Python run log (not-cleaned reasons) | `summary.json` (MWCOMP / second counts, H-alpha C01/C02 statistics, Gaia cleaning groups with fibre ids, largest Python - Rust difference), `maps.png`, `spec_<fiberid>.png` (5 fibres, 3 panels) |
| `plot_capture_driver.py` | Python side: `plot_capture_driver.install(FILE)` before `_dap_yaml(...)` (see `runs/plots-*/py_entry.py`); Rust side: `LVMDAP_RS_PLOT_TRACE=FILE lvm-dap-conf ...`; compare: `python3 tests/extra/plot_capture_driver.py PY.jsonl RS.jsonl /py/ /rs/` | lvm-dap-conf runs with `do_plots: 1` | one JSON line per figure call (inputs as bit digests) on each side; the comparison report. The Python run also writes the matplotlib PNGs, the Rust run the kuva SVGs |
| `plot_capture_*.py` + `check_plot_*.py`, `check_cube_maps.py`, `check_plotty.py` | `python3 tests/extra/check_plot_<name>.py ...` (each script's docstring) | real binned SFrame spectra / cubes, pyPipe3D outputs | kuva figure data parity per routine (plotted data, limits, labels, colours), and the SVGs rendered |
| `lvm-dap-conf` (feature `plots`) | `cargo build --release --bin lvm-dap-conf --features "openblas64 qhull tap plots"`, YAML with `do_plots: 1` | an SFrame and a YAML | `output_m.*.svg`, `vel_map_interp_*.svg`, `{label}_flux_Halpha_6562.85_best_Cnn.svg`, `{label}_med_flux_st.svg`, `{label}_Cnn.svg` (RGB), `output_{first,last}*.svg`, `output_avg.*.svg` |
| `lvmdap-compare-plot` | `lvmdap-compare-plot VALUES.tsv OUT_PREFIX ROUTINE DATA DATE` | `python<TAB>rust` value pairs | `OUT_PREFIX_scatter.svg`, `OUT_PREFIX_residual.svg`, statistics on stdout |
| `lvmdap-plot-spectra` | `lvmdap-plot-spectra IN.tsv OUT.svg TITLE [YMIN YMAX]` | wavelength + spectra TSV | `plot_spectra_ax` figure (SVG) |
| `lvmdap-plot-cube-maps` | `lvmdap-plot-cube-maps KIND NAME INPUT_DIR OUT_DIR [KEY ...]` | pyPipe3D products | one SVG per map (ssp, elines, indices, flux_elines) |
| `lvmdap-plot-ssp-maps` | `lvmdap-plot-ssp-maps NAME INPUT_DIR OUT_DIR [KEY ...]` | pyPipe3D products | `{name}_SSP_{k}.svg` |
| `controller/lvmctl/report.py` (dashboard) | `controller/publish_dashboard.sh` | ledger, `port/lvm_dap_conf_status.json`, `port/figures/*/{figures.json,helix,twocomp}` | the HTML dashboard with its SVG progress charts and the copied figure PNGs (`fig-<frame>-...`) |

`PLOTPY` is the plotting interpreter (for example a conda environment with matplotlib 3.11.2).
Generated figures live in `port/figures/<run>/` (not tracked in git: large binary outputs; archived with the backups).
