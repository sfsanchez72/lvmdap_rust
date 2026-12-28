"""Reference side of check_preprocess_muse.py, run with the read-only lvmdap-2.1.5 env (specutils 1.20.3).

usage: python3 ref_preprocess_muse.py REF CASES.json OUT.json
Each case: [workdir, cwd, argv]. Runs lvmdap._cmdline.preprocess_muse._main(argv) in workdir with CWD = cwd,
recording SystemExit codes, stdout, stderr and the exception as 'Type: message'.
"""
import contextlib
import io
import json
import os
import sys
import warnings

sys.path.insert(0, sys.argv[1])
import lvmdap._cmdline.preprocess_muse as m  # noqa: E402

cases = json.load(open(sys.argv[2]))
sys.argv[0] = "preprocess_muse.py"  # argparse prog
res = []
for wd, cwd, argv in cases:
    os.chdir(wd)
    m.CWD = cwd
    out, err = io.StringIO(), io.StringIO()
    outcome = "Done"
    hook = sys.excepthook
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m._main(argv)
    except SystemExit as e:
        outcome = f"Exit({e.code})"
    except Exception as e:  # noqa: BLE001
        outcome = f"Exception({type(e).__name__}: {e})"
    hooked = sys.excepthook is m._no_traceback
    sys.excepthook = hook
    res.append(dict(outcome=outcome, stdout=out.getvalue(), stderr=err.getvalue() if outcome.startswith("Exit") else "",
                    hooked=hooked))
json.dump(res, open(sys.argv[3], "w"))
