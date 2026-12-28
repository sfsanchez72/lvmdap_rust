import ast, sys, re, json, os
from pathlib import Path
ref = Path(sys.argv[1]); pending = [l.rstrip('\n').split('\t') for l in open(sys.argv[2])]
skip = ('build/', 'dist/', '_legacy/', 'notebooks/', 'docs/', 'tests/', '.egg-info')
funcs = {}   # (path, qualname, line) -> info
for p in sorted(ref.rglob('*.py')):
    rel = str(p.relative_to(ref))
    if any(s in rel for s in skip): continue
    try: tree = ast.parse(p.read_text(errors='replace'))
    except SyntaxError: continue
    def walk(node, prefix):
        for n in ast.iter_child_nodes(node):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                q = prefix + n.name
                calls = set()
                for c in ast.walk(n):
                    if isinstance(c, ast.Call):
                        f = c.func
                        calls.add(f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None)
                    elif isinstance(c, ast.Attribute): calls.add(c.attr)       # bound methods passed as callbacks
                    elif isinstance(c, ast.Name): calls.add(c.id)
                src = ast.get_source_segment(p.read_text(errors='replace'), n) or ''
                funcs[(rel, q, n.lineno)] = dict(calls=calls - {None, n.name}, src=src)
                walk(n, q + '.')
            elif isinstance(n, ast.ClassDef):
                walk(n, prefix + n.name + '.')
    walk(tree, '')
PLOT = re.compile(r"\bplt\.|matplotlib|\bax\.|\baxs?\[|\bfig\b|\.imshow|savefig|colorbar|\btk\.|tkinter|\bttk\.|Tk\(|\.canvas|FigureCanvas|\bpatches\.|mpl\.|\.set_xlabel|\.plot\(|LinearSegmentedColormap|ListedColormap")
ONLINE = re.compile(r"astroquery|Ned\b|Simbad|\bGaia\b|TAP|\btap\b|requests\.|urllib|pyvo|launch_job|query_object|http")
PLUMB = re.compile(r"threadpoolctl|threadpool_limits|os\.environ|multiprocessing|ProcessPool|concurrent\.futures|resource\.|tracemalloc|gc\.|\.nbytes|subprocess|getattr\(self|argparse|ArgumentParser|time\.perf_counter|signal\.")
out = []
for stage, tid in pending:
    m = re.match(r"sym:(.+?)::(.+)@(\d+)$", tid)
    if not m: out.append(dict(stage=stage, id=tid, kind='cmd')); continue
    path, q, line = m[1], m[2], int(m[3])
    info = funcs.get((path, q, line))
    if info is None: out.append(dict(stage=stage, id=tid, kind='missing')); continue
    name = q.split('.')[-1]
    callers = sorted(f"{k[0]}::{k[1]}" for k, v in funcs.items() if name in v['calls'] and k != (path, q, line))
    s = info['src']
    out.append(dict(stage=stage, id=tid, kind='sym', path=path, q=q, name=name, lines=s.count('\n') + 1,
                    plot=bool(PLOT.search(s)), online=bool(ONLINE.search(s)), plumb=bool(PLUMB.search(s)), callers=callers))
json.dump(out, open(sys.argv[3], 'w'), indent=0)
print(len(out), sum(o['kind'] == 'missing' for o in out))
