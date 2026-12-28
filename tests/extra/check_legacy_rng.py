"""Bitwise check of the legacy NumPy RandomState stream (np.random.seed/rand/randn) against lvmdap-trace legacy-rng.
usage: check_legacy_rng.py TRACE_BIN OUTDIR"""
import json, os, subprocess, sys
import numpy as np
exe, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
rs = np.random.RandomState(0)
seeds = [0, 1, 42, 2**32 - 1, 1734567890] + [int(x) for x in rs.randint(0, 2**32 - 1, size=20, dtype=np.int64)]
progs = ["g1001", "r7,g3,r1,g5", "g1,r1,g1,s17,g2", "r700,g700", "g3,s5,r2,g2", "g30,r31,g31"]
res = {"cases": 0, "exact": 0, "fail": []}
for s in seeds:
    for p in progs:
        np.random.seed(s); ref = []
        for op in p.split(","):
            k, n = op[0], int(op[1:])
            if k == "r": ref.append(np.random.rand(n))
            elif k == "g": ref.append(np.random.randn(n))
            else: np.random.seed(n)
        ref = np.concatenate(ref)
        subprocess.run([exe, "legacy-rng", str(s), p, f"{out}/o.bin"], check=True)
        ok = ref.astype("<f8").tobytes() == open(f"{out}/o.bin", "rb").read()
        res["cases"] += 1; res["exact"] += ok
        if not ok: res["fail"].append(f"{s}:{p}")
print(json.dumps(res)); json.dump(res, open(f"{out}/results.json", "w"))

# lvmdap.random_seed (unchanged module, loaded from REF): run seed, resolve_random_seed, fiber_random_state
import importlib.util
ref = os.environ.get("REF")
if ref:
    spec = importlib.util.spec_from_file_location("ref_random_seed", os.path.join(ref, "lvmdap", "random_seed.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    progs2 = ["R,R,g3", "g2,F4:7,g5,R,r2,X,g4,R", "F4:0,F3:2,g3,X,g3,X,r3", "r1,F2:4294967295,R,g2,X,R,g2", "g1,F4:12,X,g2"]
    res2 = {"cases": 0, "exact": 0, "fail": []}
    for base in [0, 7, 1734567890, 2**32 - 1]:
        for p in progs2:
            ctx = []; ref_out = []
            tok = m.run_random_seed.set((base, 0)); np.random.seed(m.resolve_random_seed(None))
            for op in p.split(","):
                k, n = op[0], op[1:]
                if k == "R": ref_out.append(np.array([float(m.resolve_random_seed(None))]))
                elif k == "F":
                    st, fi = map(int, n.split(":")); c = m.fiber_random_state(st, fi); c.__enter__(); ctx.append(c)
                elif k == "X": ctx.pop().__exit__(None, None, None)
                elif k == "r": ref_out.append(np.random.rand(int(n)))
                else: ref_out.append(np.random.randn(int(n)))
            m.run_random_seed.reset(tok)
            subprocess.run([exe, "run-seed", str(base), p, f"{out}/o.bin"], check=True)
            ok = np.concatenate(ref_out).astype("<f8").tobytes() == open(f"{out}/o.bin", "rb").read()
            res2["cases"] += 1; res2["exact"] += ok
            if not ok: res2["fail"].append(f"{base}:{p}")
    print(json.dumps(res2)); json.dump(res2, open(f"{out}/results_run_seed.json", "w"))
