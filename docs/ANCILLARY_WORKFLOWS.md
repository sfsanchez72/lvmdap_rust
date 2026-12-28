# Ancillary and historical workflows

## MUSE

`lvm-dap-preprocess-muse` preprocesses a MUSE cube into RSS for analysis.
The retained `lvm-dap-cube2map` command computes mean flux, error and S/N
maps over a wavelength window in a MUSE-format cube. It is deprecated
for the LVM Rust release.

Create the output directory before running the map command. Spaxels with
only NaN values produce the Python-compatible `Mean of empty slice`
warning.

```sh
mkdir -p maps
lvm-dap-cube2map muse-cube.fits -w 5400 5500 -o maps/
```

## MaNGA and legacy LVM tools

The MaNGA preprocessor, both MWM drivers, `lvm-dap-conf-v120`,
`lvm-dap-gas-cube-extractor` and `lvm-dap-cube2map` are outside the
required Rust release inventory. Source and historical evidence remain
in the repository. The retained `lvm-dap-outdate` entry point serves the
legacy workflow.

The [command inventory](../port/commands.tsv) lists the corresponding
Python entry points and available Rust sources.
