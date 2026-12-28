import ast, json, re, sys, collections
from pathlib import Path
ref = Path(sys.argv[1]); d = json.load(open('final.json'))
G = re.compile(r"\bplt\.|matplotlib|\bax\b|\bax_|\.ax\b|\baxs?\[|\bfig\b|\.fig|canvas|imshow|savefig|colorbar|\btk\.|tkinter|\bttk\.|Tk\(|messagebox|filedialog|"
               r"StringVar|IntVar|BooleanVar|DoubleVar|_var\b|\bvar\.|\.after\(|\.bind\(|\.config\(|\.configure\(|\.pack\(|\.grid\(|Listbox|widget|self\.root|"
               r"draw_idle|selector|Selector|patch|Rectangle|\.lines\b|cmap|colormap|xlim|ylim|redraw|status|\.title\(|mainloop|marker|scatter|toolbar|"
               r"set_data|set_array|event\.|\bevent\b|_draw|draw_|_show|_plot|plot_|Figure|SpanSelector|legend|annotate")
src = {}
for o in d:
    if o['kind'] != 'sym' or not o['gui'] or o['cls'] not in 'BC': continue
    p = ref / o['path']
    if p not in src: src[p] = (p.read_text(errors='replace'), ast.parse(p.read_text(errors='replace')))
    text, tree = src[p]
    line = int(o['id'].rsplit('@', 1)[1])
    n = next(n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.lineno == line)
    body = ast.get_source_segment(text, n)
    body = re.sub(r'"""[\s\S]*?"""', '', body)
    if G.search(body): o['cls'], o['why'] = 'C', 'Tk/matplotlib GUI code'
    else: o['cls'], o['why'] = 'B', 'numerical/state helper of a GUI'
json.dump(d, open('final.json', 'w'), indent=0)
t = collections.Counter((o['cls'], o['stage']) for o in d)
for c in 'ABCDEF': print(c, sum(v for (k, s), v in t.items() if k == c), {s: v for (k, s), v in sorted(t.items()) if k == c})
for o in d:
    if o['cls'] == 'B': print('  B', o['id'].split('::')[1], o['lines'])
