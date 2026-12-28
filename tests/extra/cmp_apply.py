"""Apply an untrusted list of cmp_record.record() insertions to a copy of a replay test, and run it.

usage: python3 cmp_apply.py TEST.py INSERTIONS.json OUT_DIR ROUTINE -- TEST_ARGS...

INSERTIONS.json is a JSON list of {"after": "<one line of TEST.py>", "code": "cmp_record.record(...)"}.
Each insertion is accepted only when:
- `after` matches exactly one line of the test (whitespace-stripped comparison);
- `code` parses to exactly one expression statement calling `cmp_record.record` with 3 positional arguments and an
  optional `data=` keyword. The first argument and `data` are string literals. The values are built only from
  names, attributes, subscripts, slices, tuples, constants, calls to np.asarray / np.array / np.concatenate /
  list / float / int and the methods astype / ravel / flatten / tolist (no assignment, lambda, comprehension,
  walrus or other call).
Rejected insertions are listed and dropped; the others are applied (refusal, exit 3, only when none is valid).
The copy (`import cmp_record` added after the first import block, each insertion indented like the line that
the anchor, one level deeper after a line ending in ':'; a patched test that does not parse is refused) is written next to the original as
`_cmp_<name>.py` so that its imports resolve the same way, run with LVMDAP_CMP_DIR=OUT_DIR, and removed. The
original test is never modified. Exit status: the copy's, or 3 when an insertion is refused. A refusal lists
every rejected insertion. The caller applies the memory and CPU caps.
"""
import ast
import json
import os
import subprocess
import sys
from pathlib import Path

ALLOWED_METHODS = {"astype", "ravel", "flatten", "tolist"}
ALLOWED_CALLS = {("np", "asarray"), ("np", "array"), ("np", "concatenate"), ("list",), ("float",), ("int",)}


def _call_name(f):
    if isinstance(f, ast.Name):
        return (f.id,)
    if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
        return (f.value.id, f.attr)
    return None


def _value_ok(n):
    if isinstance(n, ast.Constant):
        return True
    if isinstance(n, ast.Name):
        return not n.id.startswith("__")
    if isinstance(n, ast.Attribute):
        return not n.attr.startswith("_") and _value_ok(n.value)
    if isinstance(n, ast.Subscript):
        return _value_ok(n.value) and _value_ok(n.slice)
    if isinstance(n, ast.Slice):
        return all(x is None or _value_ok(x) for x in (n.lower, n.upper, n.step))
    if isinstance(n, (ast.Tuple, ast.List)):
        return all(_value_ok(x) for x in n.elts)
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
        return _value_ok(n.operand)
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ALLOWED_METHODS:
        return (_value_ok(n.func.value) and all(_value_ok(a) for a in n.args)
                and all(k.arg in ("dtype", "order") and _value_ok(k.value) for k in n.keywords))
    if isinstance(n, ast.Call):
        return (_call_name(n.func) in ALLOWED_CALLS and all(_value_ok(a) for a in n.args)
                and all(k.arg == "dtype" and _value_ok(k.value) for k in n.keywords))
    return False


def check_code(code):
    try:
        t = ast.parse(code)
    except SyntaxError as e:
        return f"syntax error: {e.msg}"
    if len(t.body) != 1 or not isinstance(t.body[0], ast.Expr) or not isinstance(t.body[0].value, ast.Call):
        return "not a single call statement"
    c = t.body[0].value
    if _call_name(c.func) != ("cmp_record", "record"):
        return "not a cmp_record.record call"
    if len(c.args) != 3 or not (isinstance(c.args[0], ast.Constant) and isinstance(c.args[0].value, str)):
        return "needs (\"quantity\", python_values, rust_values)"
    for k in c.keywords:
        if k.arg != "data" or not (isinstance(k.value, ast.Constant) and isinstance(k.value.value, str)):
            return "only a data=\"...\" string keyword is allowed"
    if not all(_value_ok(a) for a in c.args[1:]):
        return "values use a construct outside the allowed set"
    return None


def apply(text, insertions):
    lines = text.splitlines(keepends=True)
    errors, placed = [], []
    for k, ins in enumerate(insertions):
        if not isinstance(ins, dict) or not isinstance(ins.get("after"), str) or not isinstance(ins.get("code"), str):
            errors.append(f"#{k}: not an {{after, code}} object")
            continue
        code = ins["code"].strip()
        why = check_code(code)
        hits = [i for i, l in enumerate(lines) if l.strip() == ins["after"].strip() and l.strip()]
        if why:
            errors.append(f"#{k}: {why}")
        elif len(hits) != 1:
            errors.append(f"#{k}: anchor matches {len(hits)} lines")
        else:
            placed.append((hits[0], code))
    if not placed:
        return None, errors
    for i, code in sorted(placed, key=lambda x: -x[0]):
        anchor = lines[i]
        ind = anchor[:len(anchor) - len(anchor.lstrip())]
        if anchor.rstrip().endswith(":"):
            ind += "    "
        lines.insert(i + 1, ind + code + "\n")
    try:
        tree = ast.parse("".join(lines))
    except SyntaxError as e:
        return None, errors + [f"the patched test does not parse (line {e.lineno}): an anchor inside a multi-line statement?"]
    first = next((n for n in tree.body if not isinstance(n, (ast.Import, ast.ImportFrom, ast.Expr))), None)
    at = (first.lineno - 1) if first else len(lines)
    lines.insert(at, "import cmp_record  # added by cmp_apply.py\n")
    return "".join(lines), errors


def main():
    a = sys.argv[1:]
    if "--" not in a or len(a[:a.index("--")]) != 4:
        sys.exit(__doc__)
    test, ins_path, out_dir, routine = a[:4]
    test_args = a[a.index("--") + 1:]
    test = Path(test).resolve()
    insertions = json.loads(Path(ins_path).read_text())
    text, errors = apply(test.read_text(), insertions if isinstance(insertions, list) else [None])
    if text is None:
        print("refused:\n  " + "\n  ".join(errors))
        sys.exit(3)
    if errors:
        print("dropped (the others are applied):\n  " + "\n  ".join(errors))
    insertions = [i for k, i in enumerate(insertions) if not any(e.startswith(f"#{k}:") for e in errors)]
    copy = test.with_name(f"_cmp_{test.name}")
    copy.write_text(text)
    try:
        env = dict(os.environ, LVMDAP_CMP_DIR=str(Path(out_dir).resolve()), LVMDAP_CMP_ROUTINE=routine)
        rc = subprocess.run([sys.executable, "-W", "ignore", str(copy), *test_args], cwd=test.parent, env=env).returncode
    finally:
        copy.unlink(missing_ok=True)
    got = {json.loads(p.read_text())["quantity"] for p in Path(out_dir).glob("cmp_*_stats.json")} if Path(out_dir).is_dir() else set()
    want = {ast.parse(i["code"].strip()).body[0].value.args[0].value for i in insertions}
    print(f"cmp_apply: {test.name} rc={rc}, {len(insertions)} insertions, quantities recorded {len(got & want)}/{len(want)}"
          + (f", never reached: {sorted(want - got)}" if want - got else ""))
    sys.exit(rc)


if __name__ == "__main__":
    main()
