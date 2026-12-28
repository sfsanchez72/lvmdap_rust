import ast, sys, json, re
from pathlib import Path
ref = Path(sys.argv[1])
skip = ('build/', 'dist/', '_legacy/', 'notebooks/', 'docs/', 'tests/', '.egg-info')
DEADMOD = ('dap.231118.py', 'dap.231124.py', 'dap.251218.py', 'dap.back.py', 'dap_joshua.py', 'mwm_dap.231025.py')
funcs, byname = {}, {}
modcalls = {}
for p in sorted(ref.rglob('*.py')):
    rel = str(p.relative_to(ref))
    if any(s in rel for s in skip): continue
    try: tree = ast.parse(p.read_text(errors='replace'))
    except SyntaxError: continue
    top = set()
    for n in tree.body:
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for c in ast.walk(n):
                if isinstance(c, ast.Name): top.add(c.id)
                elif isinstance(c, ast.Attribute): top.add(c.attr)
    modcalls[rel] = top
    def walk(node, prefix, cls=None):
        for n in ast.iter_child_nodes(node):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                names = set()
                for c in ast.walk(n):
                    if isinstance(c, ast.Name): names.add(c.id)
                    elif isinstance(c, ast.Attribute): names.add(c.attr)
                k = (rel, prefix + n.name, n.lineno)
                funcs[k] = names
                if not rel.endswith(DEADMOD): byname.setdefault(n.name, []).append(k)
                walk(n, prefix + n.name + '.')
            elif isinstance(n, ast.ClassDef):
                # instantiating the class reaches __init__; methods resolve by attribute name
                byname.setdefault(n.name, [])
                walk(n, prefix + n.name + '.', n.name)
                if not rel.endswith(DEADMOD):
                    byname[n.name] += [k for k in funcs if k[0] == rel and k[1] == prefix + n.name + '.__init__']
    walk(tree, '')
roots = []
toml = (ref / 'pyproject.toml').read_text()
for mod, fn in re.findall(r'"lvmdap\.(_cmdline\.[\w.]+):(\w+)"', toml):
    path = 'lvmdap/' + mod.split('.', 1)[0] + '/' + mod.split('.', 1)[1] + '.py'
    roots += [k for k in funcs if k[0] == path and k[1] == fn]
# file scripts and any module-level code of live modules (cmdline_tools scripts call main())
for rel, top in modcalls.items():
    if rel.endswith(DEADMOD): continue
    for nm in top: roots += [k for k in byname.get(nm, []) if k[0] == rel]
seen, stack = set(roots), list(roots)
while stack:
    k = stack.pop()
    for nm in funcs[k]:
        for t in byname.get(nm, []):
            if t not in seen: seen.add(t); stack.append(t)
json.dump(sorted(f"sym:{k[0]}::{k[1]}@{k[2]}" for k in seen), open('reachable.json', 'w'))
print(len(funcs), len(seen))
