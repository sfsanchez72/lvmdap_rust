import json, collections, sys
d = json.load(open('final.json'))
A = [o for o in d if o['cls'] == 'A']
key = lambda o: o['id'].split(':', 1)[1].rsplit('@', 1)[0]           # path::qualname
byk = {key(o): o for o in A if o['kind'] == 'sym'}
CMDROOT = {'lvm-dap-3dcube-gen':'lvmdap/_cmdline/cube_gen.py::main','lvm-dap-clean-st-mw':'lvmdap/_cmdline/dap_clean_st_mw.py::main',
 'lvm-dap-conf':'lvmdap/_cmdline/dap.py::_dap_yaml','lvm-dap-conf-v120':'lvmdap/_cmdline/dap_v120.py::_dap_yaml','lvm-dap-cube2map':'lvmdap/_cmdline/cube2map.py::_main',
 'lvm-dap-gas-cube-extractor':'lvmdap/_cmdline/gas_cube_extractor.py::_main','lvm-dap-gen-out-mod':'lvmdap/_cmdline/gen_output_model.py::_main',
 'lvm-dap-mwm-dap':'lvmdap/_cmdline/mwm_dap.py::_main','lvm-dap-outdate':'lvmdap/_cmdline/dap_v120.py::_main','lvm-dap-pointing-type':'lvmdap/_cmdline/pointing_type.py::main',
 'lvm-dap-preprocess-manga':'lvmdap/_cmdline/preprocess_manga.py::_main','lvm-dap-preprocess-muse':'lvmdap/_cmdline/preprocess_muse.py::_main',
 'lvm-dap-run':'lvmdap/_cmdline/local_runner.py::main','lvm-dap-sim':'lvmdap/_cmdline/sim_spec_rsp.py::_main'}
deps = collections.defaultdict(set)         # node -> pending-A nodes it needs first
for o in A:
    if o['kind'] == 'cmd':
        r = CMDROOT.get(o['id'][4:])
        if r in byk: deps[o['id']].add(byk[r]['id'])
        continue
    for c in o['callers']:
        if c in byk and byk[c]['id'] != o['id']: deps[byk[c]['id']].add(o['id'])
order, done = [], set()
pending = sorted(A, key=lambda o: (o['kind'] == 'cmd', int(o['stage']), o['id']))
while len(order) < len(A):
    ready = [o for o in pending if o['id'] not in done and deps[o['id']] <= done]
    if not ready:   # a cycle: take the next item in stage order and record it
        o = next(o for o in pending if o['id'] not in done); o['cycle'] = True; ready = [o]
    o = ready[0]; order.append(o); done.add(o['id'])
t = collections.Counter((o['cls'], o['stage']) for o in d)
stages = sorted({o['stage'] for o in d}, key=int)
L = ["# Pending scope classification (376 items)", "",
 "Generated 2026-12-24 from the controller ledger (state PENDING) and the pinned LVM-DAP 2.1.6 tree (8d55494). This is a",
 "classification only. No item is excluded, re-labelled or removed. The 1130-item total and every ledger state are",
 "unchanged, and the scope remains an owner decision.", "",
 "## Classes", "",
 "- **A** affects science products or the main pipeline commands.",
 "- **B** numerical or state helper used only by plots or GUIs.",
 "- **C** plotting (matplotlib) or GUI (tkinter).",
 "- **D** online queries (astroquery SIMBAD/NED, Gaia TAP).",
 "- **E** Python runtime plumbing (threads, process pools, memory reports, argparse, subprocess) with no Rust equivalent needed.",
 "  Where it fixes an observable order, the Rust driver must still keep that order, as with `fiber_results`.",
 "- **F** dead code: unreachable from every 2.1.6 entry point.", "",
 "## Method", "",
 "1. **Reachability.** Computed by name-based call-graph search from every `[tool.poetry.scripts]` entry in pyproject.toml",
 "   and from the module-level code of live modules, which covers the `cmdline_tools` scripts' `main()`. 1,041 of 1,234",
 "   functions are reachable. The snapshot scripts `dap.231118`, `dap.231124`, `dap.251218`, `dap.back`, `dap_joshua` and",
 "   `mwm_dap.231025` are neither entry points nor importable, so they do not count as callers. Name-based resolution can",
 "   only over-count reachability, so every F item is truly unreachable under this rule.",
 "2. **Precedence.** F, then the reviewed class. Unreachable plot code is therefore F (the reason column says so).",
 "3. **Live items outside the GUI files** were classified by reading them; the reason is given per item.",
 "4. **Methods in the four GUI scripts** were split by a source test: Tk/matplotlib/widget/event usage gives C, otherwise B.",
 "   This split is heuristic, and B there includes GUI-local state helpers such as `toggle_play` and `_close_app`.",
 "", "## Counts per class and stage", "",
 "| Class | " + " | ".join(f"stage {s}" for s in stages) + " | total |", "|---|" + "---|" * (len(stages) + 1)]
for c in 'ABCDEF':
    L.append(f"| {c} | " + " | ".join(str(t.get((c, s), 0)) for s in stages) + f" | {sum(t.get((c, s), 0) for s in stages)} |")
L.append("| total | " + " | ".join(str(sum(t.get((c, s), 0) for c in 'ABCDEF')) for s in stages) + f" | {len(d)} |")
L += ["", "## Class A in dependency order (callees first)", "",
      "Each item appears after every pending class-A item it calls. Command items come after their root function.", "",
      "| # | stage | item | reason |", "|---|---|---|---|"]
for i, o in enumerate(order, 1):
    L.append(f"| {i} | {o['stage']} | `{o['id']}` | {o['why']}{' (call cycle)' if o.get('cycle') else ''} |")
for c in 'BCDEF':
    L += ["", f"## Class {c}", ""]
    for o in sorted((o for o in d if o['cls'] == c), key=lambda o: o['id']):
        L.append(f"- {o['stage']} `{o['id']}` — {o['why']}")
open(sys.argv[1], 'w').write("\n".join(L) + "\n")
json.dump({c: {s: t.get((c, s), 0) for s in stages} for c in 'ABCDEF'}, open(sys.argv[2], 'w'))
for i, o in enumerate(order, 1): print(i, o['stage'], o['id'], 'CYCLE' if o.get('cycle') else '')
