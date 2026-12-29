LVM-DAP Rust
============

The SDSS-V Local Volume Mapper Data Analysis Pipeline measures stellar
populations and ionized gas in optical spectra. The Rust implementation
fits stellar continua and gas emission, reconstructs datacubes, and
writes spatially registered measurements and model spectra.

For survey frames, use ``lvm-dap-run`` with the reference stellar
templates and Gaia cache. Use ``lvm-dap-conf`` to apply a specific YAML
configuration to a frame or cube. The DAP FITS file records measurements,
uncertainties and configuration. The MODEL FITS file records the observed
spectra, uncertainties and fitted components.

The `scientific comparison dashboard <_static/scientific-comparisons/index.html>`_
collects saved validation figures, numerical tables and performance
measurements.

.. toctree::
   :maxdepth: 2

   operations
   kuva_rizzma
