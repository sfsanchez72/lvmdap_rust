import json, collections
d = json.load(open('classed.json')); reach = set(json.load(open('reachable.json')))
M = {  # reviewed manual classes for live non-GUI items: substring -> (class, reason)
 'cube_io.py::load_3dcubegen_cube': ('A','3-D cube input reader (load_input_data)'),
 'cube_io.py::write_dap_parameter_cubes': ('A','writes DAP parameter cubes'),
 'common/io.py::plot_spectra_ax': ('C','matplotlib spectrum panel'),
 'readFileArgumentParser.__init__': ('E','argparse subclass'),
 'ReadArguments.__init__': ('E','argument container'),
 'dap.py::_dap_yaml': ('A','lvm-dap-conf main pipeline command'),
 'dap.py::_run_dap_yaml': ('A','main pipeline driver'),
 'local_runner.py::main': ('A','lvm-dap-run command'),
 'local_runner.py::run_prepared': ('A','lvm-dap-run exposure orchestration'),
 'local_runner.py::write_exposure_catalog': ('A','writes the exposure catalogue'),
 'local_runner.py::run_command': ('E','subprocess launcher'),
 'pointing_type.py::main': ('A','lvm-dap-pointing-type command'),
 'pointing_type.py::classify': ('A','pointing classification (cloud footprints, catalogue)'),
 'pointing_type.py::in_services': ('D','SIMBAD/NED cone search'),
 '_configure_lvmdap_threads': ('E','thread environment'),
 '_limit_lvmdap_loaded_threadpools': ('E','threadpoolctl limits'),
 '_plot_stellar_ccf': ('C','matplotlib CCF diagnostic'),
 'estimate_rss_gas_velocity_map': ('A','RSS gas velocity seed map'),
 'interpolate_rsp_coeffs': ('A','RSP coefficient interpolation'),
 'interpolate_stellar_field': ('A','stellar field interpolation'),
 'propagate_stellar_field_errors': ('A','stellar field error propagation'),
 'parse_dap_arguments': ('A','pipeline configuration parsing (options affect products)'),
 'plot_first_last_rss_diagnostics': ('C','matplotlib diagnostics'),
 'fiber_parallel.py::fiber_results': ('E','process-pool fan-out; serial order must be kept'),
 'fiber_parallel.py::_fit_worker': ('E','worker entry'),
 'fiber_parallel.py::_limit_native_pools': ('E','thread limits'),
 'fiber_parallel.py::_start_worker': ('E','worker initialiser'),
 'fiber_parallel.py::copy_stellar_fit': ('E','deepcopy of fit state'),
 'memory_diagnostics.py': ('E','memory reporting'),
 'StPopSynt.plot_': ('C','matplotlib fit plots'),
 'gas_cube_extractor.py::_main': ('A','lvm-dap-gas-cube-extractor command'),
 'gas_cube_extractor.py::get_cs_map': ('A','gas cube extraction helper'),
 'fit_pek_rss': ('A','RSS emission-line fit'),
 'interpolate_ha_kinematics': ('A','Ha kinematics interpolation'),
 'detect_create_ConfigEmissionModel': ('A','emission-line model configuration (dap_v120/sim)'),
 'filter_joint_spatial_seeds': ('A','spatial gas seeds'),
 'filter_spatial_seeds': ('A','spatial gas seeds'),
 'cube_gen.py::': ('A','lvm-dap-3dcube-gen cube products'),
 'dap_clean_st_mw.py::galaxy_redshift': ('D','NED query'),
 'dap_clean_st_mw.py::': ('A','lvm-dap-clean-st-mw products'),
 'dap_v120.py::': ('A','lvm-dap-outdate / lvm-dap-conf-v120 command'),
 'sim_spec_rsp.py::': ('A','lvm-dap-sim command'),
 'gen_output_model.py::': ('A','lvm-dap-gen-out-mod command'),
 'mwm_dap.py::': ('A','lvm-dap-mwm-dap command'),
 'preprocess_muse.py::': ('A','lvm-dap-preprocess-muse command'),
 'preprocess_manga.py::': ('A','lvm-dap-preprocess-manga command (circle_packing uses matplotlib path geometry numerically)'),
 'cube2map.py::': ('A','lvm-dap-cube2map command'),
 'gaia_stars.py::': ('D','Gaia prefetch command'),
 'gaia_live.py::': ('D','Gaia TAP'),
 'simbad_lookup.py::': ('D','SIMBAD query'),
 'cmapCLC.py::': ('C','colormap'), 'cmaps_CLC.py::': ('C','colormap'),
 'dap_tools.py::get_DAP_tab': ('A','DAP table builder (dap_v120)'),
 'dap_tools.py::read_rsp': ('A','RSP reader (dap_v120, sim)'),
 'dap_tools.py::interp2d_scattered@': ('A','scattered interpolation (interpolate_rsp_coeffs)'),
 'dap_tools.py::_map_marker_diameter': ('B','marker size for map_plot_DAP'),
 'dap_tools.py::map_plot': ('C','matplotlib maps'), 'dap_tools.py::plot_': ('C','matplotlib spectra'),
 'dap_tools.py::scatter.': ('C','matplotlib scatter widget'),
}
CMD = {'LVMcompare_two_DAP_files.py':'C','LVMview_DAP_cube.py':'C','LVMview_DAP_model.py':'C','LVMview_SFrame.py':'C','lvm-dap-gaia-stars':'D'}
for o in d:
    if o['kind'] == 'cmd':
        n = o['id'][4:]; o['cls'] = CMD.get(n, 'A'); o['why'] = 'command entry point'; continue
    if o['id'] not in reach:
        o['cls'] = 'F'; o['why'] = 'unreachable from every 2.1.6 entry point' + (' (plot code)' if o['plot'] else ''); continue
    hit = next(((c, w) for k, (c, w) in M.items() if k in o['id']), None)
    if hit: o['cls'], o['why'] = hit
    elif o['gui']: o['cls'], o['why'] = ('C', 'Tk/matplotlib GUI code') if o['plot'] else ('B', 'numerical/state helper of a GUI')
    else: raise SystemExit('unclassified ' + o['id'])
assert len(d) == 376
json.dump(d, open('final.json', 'w'), indent=0)
t = collections.Counter((o['cls'], o['stage']) for o in d)
for c in 'ABCDEF': print(c, sum(v for (k, s), v in t.items() if k == c), {s: v for (k, s), v in sorted(t.items()) if k == c})
