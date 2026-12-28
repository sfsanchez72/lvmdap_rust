"""Compare the stage checkpoints of the Rust lvm-dap-conf (LVMDAP_CONF_CHECKPOINTS, L<line>.txt) with the locals of
the Python _run_dap_yaml captured at the same line by trace_entry.py (L<line>.pkl, only the variables whose pickled
bytes changed since the previous checkpoint, so the state at line n is the merge of every checkpoint <= n).

Each Rust line is `name<TAB>kind<TAB>payload`. `name` is a Python local, or an expression evaluated on the locals
(e.g. `hdu_m_sps[0].data[1]`). Kinds: f (float64 bits, comma separated; float32 values widened), b (0/1 string),
i (ints), s (strings separated by 0x1f), t (text, compared with str()), n (namespace: `key=repr(value)` items
separated by 0x1f, compared with vars(args)). Every comparison is exact.

Usage: cmp_dapconf_checkpoints.py REF PY_CHECKPOINT_DIR RS_CHECKPOINT_DIR

CMP_PATH_MAP="old=>new;old2=>new2" rewrites the Python side's text values (s, t, n kinds; for `replay_header` the
decoded base64 YAML) before the exact comparison, for runs that differ only in their YAML and output paths. Values
that match only after the rewrite are counted as "identical up to paths".
"""
import base64
import os
import pickle
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import mpl_stub  # noqa: E402

REF = sys.argv[1]
sys.path.insert(0, REF)
mpl_stub.install()
import lvmdap._cmdline.dap  # noqa: E402,F401  (classes needed to unpickle)

PY, RS = Path(sys.argv[2]), Path(sys.argv[3])


def line_no(p):
    return int(re.match(r"L(\d+)", p.name).group(1))


def state_at(n, cache={}):
    state = {}
    for p in sorted(PY.glob("L*.pkl"), key=line_no):
        if line_no(p) > n:
            break
        if p not in cache:
            cache[p] = pickle.load(open(p, "rb"))
        for k, b in cache[p].items():
            state[k] = b
    return state


def value(state, name):
    if name in state:
        return pickle.loads(state[name])
    env = {k: pickle.loads(b) for k, b in state.items() if re.search(r"\b" + re.escape(k) + r"\b", name)}
    return eval(name, {"np": np}, env)


def bits(a):
    a = np.ma.filled(np.ma.asarray(a), np.nan) if np.ma.isMaskedArray(a) else np.asarray(a)
    return [f"{x:016x}" for x in np.asarray(a, dtype=np.float64).ravel().view(np.uint64)]


PATH_MAP = [tuple(x.split("=>", 1)) for x in os.environ.get("CMP_PATH_MAP", "").split(";") if "=>" in x]


def remap(text):
    for a, b in PATH_MAP:
        text = text.replace(a, b)
    return text


def main():
    total = bad = mapped = 0
    for rp in sorted(RS.glob("L*.txt"), key=line_no):
        n = line_no(rp)
        state = state_at(n)
        for raw in rp.read_text().splitlines():
            name, kind, payload = (raw.split("\t", 2) + [""])[:3]
            total += 1
            try:
                v = value(state, name)
            except Exception as e:  # noqa: BLE001
                print(f"L{n} {name}: Python value unavailable ({type(e).__name__}: {e})")
                bad += 1
                continue
            if kind == "f":
                got = payload.split(",") if payload else []
                want = bits(v)
                ok = got == want
                if not ok:
                    k = next((i for i, (x, y) in enumerate(zip(want, got)) if x != y), min(len(want), len(got)))
                    detail = (f"len py {len(want)} rs {len(got)}; first difference at {k}: "
                              f"py {want[k] if k < len(want) else '-'} rs {got[k] if k < len(got) else '-'}")
            elif kind == "b":
                want = "".join("1" if x else "0" for x in np.asarray(v, bool).ravel())
                ok, detail = payload == want, f"py {want[:80]} rs {payload[:80]}"
            elif kind == "i":
                want = ",".join(str(int(x)) for x in np.asarray(v).ravel())
                ok, detail = payload == want, f"py {want[:120]} rs {payload[:120]}"
            elif kind == "s":
                want = "\x1f".join(str(x) for x in np.asarray(v).ravel())
                ok, detail = payload == want, f"py {want[:120]!r} rs {payload[:120]!r}"
            elif kind == "t":
                want = str(v).replace("\n", "\\n")
                ok, detail = payload == want, f"py {want[:160]!r} rs {payload[:160]!r}"
            elif kind == "n":
                want = {k: repr(x) for k, x in vars(v).items()}
                got = dict(item.split("=", 1) for item in payload.split("\x1f") if item)
                diffs = [k for k in sorted(set(want) | set(got)) if want.get(k) != got.get(k)]
                order_ok = list(want) == list(got)
                ok = not diffs and order_ok
                detail = "; ".join(f"{k}: py {want.get(k, '<absent>')[:60]} rs {got.get(k, '<absent>')[:60]}" for k in diffs[:12])
                if not order_ok and not diffs:
                    detail = "attribute order differs"
            else:
                ok, detail = False, f"unknown kind {kind}"
            if not ok and PATH_MAP and kind in "stn":
                if name == "replay_header":
                    try:
                        ok = remap(base64.b64decode(str(v)).decode()) == base64.b64decode(payload).decode()
                    except Exception:  # noqa: BLE001
                        ok = False
                elif kind == "n":
                    want = {k: remap(x) for k, x in want.items()}
                    diffs = [k for k in sorted(set(want) | set(got)) if want.get(k) != got.get(k)]
                    ok = not diffs and list(want) == list(got)
                    detail = "; ".join(f"{k}: py {want.get(k, '<absent>')[:60]} rs {got.get(k, '<absent>')[:60]}" for k in diffs[:12])
                else:
                    ok = remap(want) == payload
                if ok:
                    mapped += 1
            if not ok:
                bad += 1
                print(f"L{n} {name}: MISMATCH {detail}")
    print(f"checkpoints: {total - bad}/{total} values identical ({mapped} of them up to the CMP_PATH_MAP paths)")
    sys.exit(0 if bad == 0 else 1)


main()
