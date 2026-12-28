import json, re, sys
d = json.load(open('scan.json'))
GUIF = ('cmdline_tools/LVMview_', 'cmdline_tools/LVMcompare_')
ENTRY = {('lvmdap/_cmdline/gaia_stars.py','main'),('lvmdap/_cmdline/dap_v120.py','_main'),('lvmdap/_cmdline/cube2map.py','_main'),
 ('lvmdap/_cmdline/preprocess_muse.py','_main'),('lvmdap/_cmdline/preprocess_manga.py','_main'),('lvmdap/_cmdline/gas_cube_extractor.py','_main'),
 ('lvmdap/_cmdline/mwm_dap.py','_main'),('lvmdap/_cmdline/dap_v120.py','_dap_yaml'),('lvmdap/_cmdline/dap.py','_dap_yaml'),
 ('lvmdap/_cmdline/sim_spec_rsp.py','_main'),('lvmdap/_cmdline/gen_output_model.py','_main'),('lvmdap/_cmdline/dap_clean_st_mw.py','main'),
 ('lvmdap/_cmdline/local_runner.py','main'),('lvmdap/_cmdline/pointing_type.py','main'),('lvmdap/_cmdline/cube_gen.py','main')}
for o in d:
    if o['kind'] != 'sym': continue
    o['gui'] = o['path'].startswith(GUIF)
    o['entry'] = (o['path'], o['q']) in ENTRY or o['q'] == 'main' and o['gui']
    o['live'] = o['entry'] or bool(o['callers'])
for o in d:
    if o['kind'] != 'sym': continue
    c = 'D' if o['online'] else 'C' if o['plot'] else 'E' if o['plumb'] and not o['gui'] else 'B' if o['gui'] else None
    if c is None:
        c = 'F' if not o['live'] else 'A?'
    o['auto'] = c
json.dump(d, open('classed.json','w'), indent=0)
for o in d:
    if o['kind']=='sym' and not o['gui']:
        print(o['auto'], o['stage'], o['id'].split(':',1)[1], o['lines'], ';'.join(c.split('/')[-1] for c in o['callers'][:4]), sep='\t')
