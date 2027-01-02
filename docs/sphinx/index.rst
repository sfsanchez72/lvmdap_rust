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

The port is complete. Release 3.2.4 (31 December 2026) is the final release of the port
and the version of the current binned LVM production. Release 3.2.5 (January 2027) makes
the Fourier-space fit (``stellar_kinematics_method: fourier``) the default estimate of the
stellar velocity and velocity dispersion, as in Python 2.1.7. Results that do not depend on
the stellar kinematics do not change.

The `scientific comparison dashboard <_static/scientific-comparisons/index.html>`_
collects saved validation figures, numerical tables and performance
measurements.

.. toctree::
   :maxdepth: 2

   operations
   kuva_rizzma
