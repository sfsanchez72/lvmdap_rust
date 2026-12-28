"""Replay pyFIT3D.common.io.print_verbose over verbose/level combinations (stdout and TypeError)."""
import contextlib
import io
import sys

from check_wls import native_driver, reference


def main():
    g = reference(sys.argv[1], "lvmdap/pyFIT3D/common/io.py", {"print_verbose"}, {})
    vals = [("None", None), ("Bool(true)", True), ("Bool(false)", False)] + \
           [(f"Int({i})", i) for i in (-1, 0, 1, 2, 3)] + [(f"Float({x!r})", x) for x in (0.5, 1.0, 2.5, float("nan"))]
    want, code = io.StringIO(), ["use lvmdap_rs::dap_misc::*; fn main(){"]
    for rv, pv in vals:
        for level in (-1, 0, 1, 2):
            for end in ("\n", " "):
                txt = f"t[{rv},{level}]"
                try:
                    with contextlib.redirect_stdout(want):
                        g["print_verbose"](txt, verbose=pv, level=level, end=end)
                except TypeError:
                    want.write("E;")
                rv2 = rv.replace("nan", "f64::NAN")
                code.append(f"if print_verbose({txt!r:}.replace(\"'\",\"\").as_str(), Verbose::{rv2}, {level}, {end!r}).is_err() {{print!(\"E;\");}}"
                            .replace(f"{txt!r:}.replace(\"'\",\"\").as_str()", '"' + txt + '"').replace(repr(end), '"\\n"' if end == "\n" else '" "'))
    with native_driver(None, "\n".join(code) + "}") as run:
        got = run(b"").decode()
    assert got == want.getvalue(), (got[:300], want.getvalue()[:300])
    print(f"print_verbose: {len(vals) * 8} calls identical (stdout and TypeError for verbose=None)")


if __name__ == "__main__":
    main()
