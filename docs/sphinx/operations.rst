Validation and deployment
=========================

Release binaries are installed separately from the Python
environment. The port is complete, and 3.2.4 was its final release. Release 3.2.5 (1 January 2027) is installed on
all cluster hosts under ``~/.local/opt/lvmdap-rust/3.2.5`` with 3.2.4, 3.2.3, 3.2.2, 3.2.1, 3.1.4, 3.1.3, 3.1.2, 3.1.1
and 3.1.0 kept for rollback. The
bundle includes ``lvm-dap-run``, ``lvm-dap-conf``, ``lvm-dap-clean-st-mw``,
``lvm-dap-yaml-set-z``, ``lvm-dap-pointing-type``, ``lvm-dap-sim``,
``lvm-dap-3dcube-gen`` and ``lvm-dap-bin-frame``.

The production configuration uses the DESI RSP templates version 57 (``desi-rsp-hotstars/desi-d57ts-obs-cl-342.fits``
and ``-36.fits``) since 31 December 2026; products made with version 48 must not be mixed with them.

Release 3.2.5 measures the stellar velocity and dispersion of the directly fitted spectra with a fit in Fourier
space (``stellar_kinematics_method: fourier``). The optional mask of 17 further nebular lines in that fit
(``stellar_kinematics_mask_lines``, same rule and lines as Python 2.1.7) is off in the survey configuration,
since it did not improve the observed frames. Its the Slurm controller schedulers are
``release-3.2.5/run_lvm_dap_rust_v325{,_bin}.pl`` (``LVMRUST325_BIN_<id>``), checked with ``--dry-run`` only.

The binned production with 3.2.4 runs on the Slurm controller through ``release-3.2.4/large_run_v324_bin_cron.pl``,
which submits ``run_lvm_dap_rust_v324_bin.pl`` jobs (``LVMRUST324_BIN_<id>``). The 3.2.4 build writes its
Rizzma figures as PNG, with sky maps at the axis ratio 1/cos(Dec) and aperture-sized markers on binned frames.
The colour scale of the maps spans the 1st to 99th percentiles (Python 2.1.6: 2nd to 98th); the YAML key
``map_percentiles: [2, 98]`` restores the Python figures. Map titles, axis labels and tick labels are 20 pt
(``map_fontsize``).

Release 3.2.4 follows the revised rule (sdss/lvmdap cdb6bfa): with less than 0.1 of the profile unmasked the
group has no measurement (NaN, flag 4), and the error of the filled flux is ``max(0.2, 0.1/visible)`` of it.

Release 3.2.3 follows Python 2.1.6 (sdss/lvmdap e6ffeb2) in the degenerate BEST blends: when a group is replaced
by its aperture flux, the masked pixels of the brightest line are filled with its Gaussian profile, and a group with
less than ``best_degenerate_min_visible`` (0.3) of that profile unmasked keeps the fitted values. ``degen_<line>_best``
is written as int16 (3: filled; 4: not replaced because of the mask) and is kept in the compact products. It also
reuses a cached Gaia catalogue whose centre is within 5 arcsec of the requested one (sdss/lvmdap 2c1ccd2).

Release 3.2.2 sets the rest wavelength of [S III] 9069 to 9069.00 A in the line lists (Python 2.1.6: 9068.60
and 9068.62), which removes a velocity offset of +11 to +15 km/s against Halpha. The lists are in the legacy tree
``~/.local/opt/lvmdap-rust/legacy-8d55494-siii9069`` (``deploy/make-legacy-tree.sh``), used as
``LVMDAP_SOURCE_ROOT`` by the 3.2.2 schedulers. The pinned tree ``legacy-8d55494`` reproduces 9068.60.

Release 3.2.1 follows Python 2.1.6 (sdss/lvmdap fac00ed, 7bb40c3) in the Local Volume refit: the Gaia
stars are subtracted with the first-pass stellar models (``lv_star_cleaning_method: guess``). The fibre's
stellar model minus the distance-weighted models of at least three star-free neighbours is subtracted where
the star exceeds 10% of the flux (``lv_star_min_gaia_frac``). The errors are unchanged and the stars are kept
in the refit MODEL. ``lv_star_cleaning_method: template`` restores the template fit of 3.2.0. The optional
``lv_star_guess_chi2_factor`` sends fibres whose neighbours have a bad first-pass fit to the template fit. It
is off by default: in IC 1613 the template was not better.

Release 3.2.0 adds the ``grid_self`` narrow (v*, sigma*) grid for the directly fitted spectra, the optional
``stellar_sigma`` of the stars (sdss/lvmdap c5c79ca), and a stellar sigma* limit of 90 km/s that
``lvm-dap-run`` sets for the Magellanic Cloud pointings (``stellar_sigma_cloud``). The Milky Way pointings
keep 30 km/s and the Local Volume refit widens sigma to 300 km/s.

Release 3.1.4 follows the corrected Python 2.1.6 (sdss/lvmdap ab624ab) when the
median continuum of a fibre is negative: only the smooth trend of the adopted
stellar model is kept, so its absorption is not inverted into false emission. Set
``negative_continuum_trend: false``, or ``LVMDAP_NEGATIVE_CONTINUUM_TREND=0``, to
reproduce 3.1.3.

Release 3.1.3 aligns ``lvm-dap-gen-out-mod`` with the corrected Python 2.1.6
(sdss/lvmdap fdc7660). Release 3.1.2 corrects the level of the adopted stellar model, a deliberate
deviation from Python 2.1.6. When a fibre adopts an earlier stellar fit, the
attenuated model is renormalized to the observed median flux, so the stellar
absorption is no longer diluted by the dust factor and the Balmer emission is
no longer biased low. Set ``adopted_model_renorm: false`` in the config YAML,
or ``LVMDAP_ADOPTED_MODEL_RENORM=0``, to reproduce Python 2.1.6 in parity
replays.

Release 3.1.1 follows Python 2.1.6 on frames in which no fibre passes the
strong-stellar cut: every fibre adopts the integrated stellar fit
(``dap.py`` lines 1392-1408). Release 3.1.0 stopped after the first pass on
such frames. The inject-and-recover simulation of binned frame 3489 at
twice the frame noise verified the correction. Products of other frames
are those of 3.1.0. See ``deploy/README.md`` in the repository for
packaging, scheduler planning and unbinned validation.

The owner accepted the four binned cube reconstructions as scientifically
equivalent. Fitting and science-output comparisons have independent
release gates. On the shared Python reference cubes for 3489 and 6101,
the compact-profile audits found zero differences in comparable
numerical values and decoded labels. Full-profile and independently
reconstructed cube-to-DAP comparisons remain open.

Version 3.0.2 includes the native ``lvm-dap-sim`` command
behind the ``openblas64`` Cargo feature. The saved seed-216 comparison
matched all five products against the pinned Python reference.

Installing a release
--------------------

``deploy/pack-release.sh`` builds a release stage from the verified source
revision. The stage holds the command binaries, their pinned native
libraries, the version, the source revision and a SHA-256 manifest.
``deploy/install-release.sh STAGE COMMIT`` verifies the manifest, the
architecture, the ELF loader and the ``--version`` output of every
command. It then moves the package atomically into its versioned prefix,
``~/.local/opt/lvmdap-rust/<version>``. Hosts with an older system glibc
use a separately installed private glibc 2.39 runtime, passed to the
packer as its runtime prefix. Python entry points, ``PATH``, launchers,
output trees and job priorities are untouched. Rollback selects the
previous verified prefix in the Rust job configuration. Python needs no
rollback.

A passing installation establishes software integrity only: checksums,
loader resolution and command versions. It is not scientific evidence.
Scientific parity on a node requires a paired replay of the same input
through Python and Rust under the comparison criteria. Such a replay
runs only on a node that passes the production-aware admission check.

Figure renderer
---------------

From 3.1.0 the release carries both figure renderers. The config YAML key
``plot_backend`` chooses one: ``rizzma`` (the default, also when the key
is absent) or ``kuva``. The release bundle includes the production
configuration ``share/lvm-dap_SN5_general_3.1.0.yaml``, which is the 2.1.6
general template with ``plot_backend: rizzma``. Pass it with ``--yaml``,
or a copy with ``plot_backend: kuva`` to draw with Kuva. The fitted
products do not depend on the renderer.

Production Slurm jobs have priority. Rust validation uses at most two
CPUs and measured memory limits. The the Slurm controller planners generate separate
binned and unbinned pilot commands and preserve the Python launchers.

Current ``lvm-dap-conf`` and ``lvm-dap-run`` validation uses the four
binned SFrames. The shared DAP comparison scripts produce matched-scale
figures and scientific tables from the saved products. See the
repository's ``docs/PRODUCTION_RUNBOOK.md`` for conditions and commands.

The preliminary appendix in ``docs/MANUSCRIPT_APPENDIX_RUST.md`` reports
the verified reconstruction and common-input results. Pending science
output comparisons and performance measurements are identified separately.
