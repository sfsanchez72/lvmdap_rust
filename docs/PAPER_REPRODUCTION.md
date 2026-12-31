# Reproduction of the figures and tables of the Rust LVM-DAP manuscript

Directory: `/storage/sanchez/LVM/lvmdap_rust_paper_repro` (1.7 GB, built 31 Dec 2026).

- `README.md`: every manuscript figure and table, with its wrapper, script, input data, output and the check
  against the manuscript.
- `run_all.ipynb`: master notebook, one cell per wrapper (run from the directory; executed copy
  `run_all.executed.ipynb`, 10 cells, no errors).
- `scripts/`: shell wrappers (`common.sh` selects the Python, default the conda env `lvmdap`) and the table
  scripts; `scripts/lib/`: the analysis scripts copied from `analysis/`, `tests/extra/` and the Python paper
  figure sources (read only).
- `data/`: the saved DAP products needed (recovery simulations 3.1.x/3.1.4/3.2.1, IC 1613 star cleaning,
  grid_self simulations, stellar level 5584, lvm-dap-conf 6109/9379, example products); `saved_figures/` and
  `records/` for items that are not recomputed; `MANIFEST.sha256`; `tools/build_package.sh` rebuilds the package.

Checks (31 Dec 2026): Tables 3, 6, 7, 9 and 12 and the fibre-by-fibre counts identical; the recovery CSVs
(Tables 8, 10, 11) byte-identical; Figures 2, 4, 5 and 6 pixel-identical to the saved figures. Figures 1 and 3
are saved figures (full cubes and the 3.1.0 renderers); Tables 1, 2, 4 and 5 are compiled from the records.
The products use the DESI RSP templates version 48, as in the article's tests.
