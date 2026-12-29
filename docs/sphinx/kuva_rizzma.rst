Kuva and Rizzma figures
=======================

The same LVM-DAP products drawn by the Kuva renderer (3.0.3) and by the Rizzma 1.14.1 renderer (3.1.0). From 3.1.0
the config YAML key ``plot_backend`` chooses the renderer: ``rizzma`` (the default) or ``kuva``. Input: binned SFrame 3489, run on the Slurm cluster with 2 CPUs and 8 GB. Both runs used
``random_seed: 2612281608``; their DAP products are identical (28 875 columns), so every difference below comes from
the renderer. Left or top: Kuva. Right or bottom: Rizzma.

Known Rizzma 1.14.1 limits, recorded in the code as ``NOTE(rizzma)``: no title font size or text boxes, no named
colours, legends only in a corner, axes text cannot be centred, contour fills have a single colour and opacity.
Rizzma SVG files are larger because text is written as glyph outlines (``output_avg``: 26.8 MB against 1.1 MB).

Emission-line maps
------------------

Fibre maps of the H-alpha flux of the Local Volume fit (C01) and of the subtracted Milky Way foreground (C02), and the median stellar flux. Rizzma draws right ascension increasing to the left, as the Python figure does; Kuva cannot invert an axis. On this binned frame the Rizzma markers cover the bin aperture (the median distance to the nearest bin), as in Python; Kuva draws a fixed small point.

``flux_Halpha_6562.85_best_C01``

.. list-table::
   :widths: 50 50
   :header-rows: 1

   * - Kuva
     - Rizzma
   * - .. image:: _static/kuva-rizzma/flux_Halpha_6562.85_best_C01__kuva.png
          :width: 100%
     - .. image:: _static/kuva-rizzma/flux_Halpha_6562.85_best_C01__rizzma.png
          :width: 100%

``flux_Halpha_6562.85_best_C02``

.. list-table::
   :widths: 50 50
   :header-rows: 1

   * - Kuva
     - Rizzma
   * - .. image:: _static/kuva-rizzma/flux_Halpha_6562.85_best_C02__kuva.png
          :width: 100%
     - .. image:: _static/kuva-rizzma/flux_Halpha_6562.85_best_C02__rizzma.png
          :width: 100%

``med_flux_st``

.. list-table::
   :widths: 50 50
   :header-rows: 1

   * - Kuva
     - Rizzma
   * - .. image:: _static/kuva-rizzma/med_flux_st__kuva.png
          :width: 100%
     - .. image:: _static/kuva-rizzma/med_flux_st__rizzma.png
          :width: 100%

RGB maps
--------

[NII], H-alpha and [OIII] composites. Same colours and fibre positions; Rizzma inverts right ascension.

``C01``

.. list-table::
   :widths: 50 50
   :header-rows: 1

   * - Kuva
     - Rizzma
   * - .. image:: _static/kuva-rizzma/C01__kuva.png
          :width: 100%
     - .. image:: _static/kuva-rizzma/C01__rizzma.png
          :width: 100%

``C02``

.. list-table::
   :widths: 50 50
   :header-rows: 1

   * - Kuva
     - Rizzma
   * - .. image:: _static/kuva-rizzma/C02__kuva.png
          :width: 100%
     - .. image:: _static/kuva-rizzma/C02__rizzma.png
          :width: 100%

Velocity map
------------

Bright stellar fibres and the interpolated velocity field. Equivalent in both renderers.

``vel_map_interp``

.. list-table::
   :widths: 50 50
   :header-rows: 1

   * - Kuva
     - Rizzma
   * - .. image:: _static/kuva-rizzma/vel_map_interp__kuva.png
          :width: 100%
     - .. image:: _static/kuva-rizzma/vel_map_interp__rizzma.png
          :width: 100%

Integrated stellar CCF
----------------------

Rizzma shades the fitted velocity window. In both renderers the right panel is empty: when it holds only the measured moment-width line, its limits stay at 0 to 1 and the line falls outside. matplotlib would autoscale to include it; this is older behaviour, not a Rizzma change.

``ccf_integrated``

.. list-table::
   :widths: 50 50
   :header-rows: 1

   * - Kuva
     - Rizzma
   * - .. image:: _static/kuva-rizzma/ccf_integrated__kuva.png
          :width: 100%
     - .. image:: _static/kuva-rizzma/ccf_integrated__rizzma.png
          :width: 100%

Fibre spectra and fits
----------------------

Observed spectrum, stellar model and emission-line fits for the first and last fibres, full range and three zooms. Rizzma breaks the lines at masked pixels, as matplotlib does with the masked arrays of the Python original; Kuva joins the remaining points with straight segments, which can draw false features across masked sky lines.

``output_first``

.. list-table::
   :widths: 50 50
   :header-rows: 1

   * - Kuva
     - Rizzma
   * - .. image:: _static/kuva-rizzma/output_first__kuva.png
          :width: 100%
     - .. image:: _static/kuva-rizzma/output_first__rizzma.png
          :width: 100%

``output_last``

.. list-table::
   :widths: 50 50
   :header-rows: 1

   * - Kuva
     - Rizzma
   * - .. image:: _static/kuva-rizzma/output_last__kuva.png
          :width: 100%
     - .. image:: _static/kuva-rizzma/output_last__rizzma.png
          :width: 100%

``output_first_5000``

.. list-table::
   :widths: 50 50
   :header-rows: 1

   * - Kuva
     - Rizzma
   * - .. image:: _static/kuva-rizzma/output_first_5000__kuva.png
          :width: 100%
     - .. image:: _static/kuva-rizzma/output_first_5000__rizzma.png
          :width: 100%

``output_first_6500``

.. list-table::
   :widths: 50 50
   :header-rows: 1

   * - Kuva
     - Rizzma
   * - .. image:: _static/kuva-rizzma/output_first_6500__kuva.png
          :width: 100%
     - .. image:: _static/kuva-rizzma/output_first_6500__rizzma.png
          :width: 100%

``output_first_6700``

.. list-table::
   :widths: 50 50
   :header-rows: 1

   * - Kuva
     - Rizzma
   * - .. image:: _static/kuva-rizzma/output_first_6700__kuva.png
          :width: 100%
     - .. image:: _static/kuva-rizzma/output_first_6700__rizzma.png
          :width: 100%

``output_last_5000``

.. list-table::
   :widths: 50 50
   :header-rows: 1

   * - Kuva
     - Rizzma
   * - .. image:: _static/kuva-rizzma/output_last_5000__kuva.png
          :width: 100%
     - .. image:: _static/kuva-rizzma/output_last_5000__rizzma.png
          :width: 100%

``output_last_6500``

.. list-table::
   :widths: 50 50
   :header-rows: 1

   * - Kuva
     - Rizzma
   * - .. image:: _static/kuva-rizzma/output_last_6500__kuva.png
          :width: 100%
     - .. image:: _static/kuva-rizzma/output_last_6500__rizzma.png
          :width: 100%

``output_last_6700``

.. list-table::
   :widths: 50 50
   :header-rows: 1

   * - Kuva
     - Rizzma
   * - .. image:: _static/kuva-rizzma/output_last_6700__kuva.png
          :width: 100%
     - .. image:: _static/kuva-rizzma/output_last_6700__rizzma.png
          :width: 100%

Integrated and mean spectra
---------------------------

Rizzma draws the grey masked-wavelength bands of the Python figure, which Kuva omits, and uses the Python figure size.

``output_avg``

.. list-table::
   :widths: 50 50
   :header-rows: 1

   * - Kuva
     - Rizzma
   * - .. image:: _static/kuva-rizzma/output_avg__kuva.png
          :width: 100%
     - .. image:: _static/kuva-rizzma/output_avg__rizzma.png
          :width: 100%

``output_m``

.. list-table::
   :widths: 50 50
   :header-rows: 1

   * - Kuva
     - Rizzma
   * - .. image:: _static/kuva-rizzma/output_m__kuva.png
          :width: 100%
     - .. image:: _static/kuva-rizzma/output_m__rizzma.png
          :width: 100%
