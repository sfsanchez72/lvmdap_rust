"""Generate source and command inventories. Requires Python >=3.11 and a trusted source tree."""
import ast,csv,hashlib,sys,tomllib
from pathlib import Path
root=Path(sys.argv[1])
dest=Path(__file__).parent
manifest=tomllib.loads((root/'pyproject.toml').read_text())['tool']['poetry']
assert manifest['version']=='2.1.6',manifest['version']
def table(name,head,rows):
    with open(dest/(name+'.tsv'),'w',newline='') as f:
        writer=csv.writer(f,delimiter='\t',lineterminator='\n')
        writer.writerow(head)
        writer.writerows(rows)
    print(name,len(rows))
commands=[]
for key,val in manifest['scripts'].items():
    file=Path('src/bin')/(key+'.rs')
    entry=val if isinstance(val,str) else val['reference']
    commands.append([key,entry,'Rust candidate' if file.is_file() else 'pending',str(file) if file.is_file() else ''])
table('commands',['command','python_entry','status','rust_source'],commands)
modules=[]
functions=[]
for folder in ['lvmdap','cmdline_tools']:
    for path in sorted((root/folder).rglob('*.py')):
        rel=path.relative_to(root).as_posix()
        data=path.read_bytes()
        count=0
        try:
            tree=ast.parse(data)
            for item in tree.body:
                if isinstance(item,ast.ClassDef):
                    items=[(item.name+'.'+f.name,f) for f in item.body if isinstance(f,(ast.FunctionDef,ast.AsyncFunctionDef))]
                elif isinstance(item,(ast.FunctionDef,ast.AsyncFunctionDef)):
                    items=[(item.name,item)]
                else:
                    continue
                for name,func in items:
                    functions.append([rel,name,func.lineno,func.end_lineno])
                    count+=1
        except SyntaxError:
            count='parse error'
        modules.append([rel,len(data.splitlines()),count,hashlib.sha256(data).hexdigest()])
table('modules',['path','lines','functions_and_methods','sha256'],modules)
table('functions',['path','name','start','end'],functions)
