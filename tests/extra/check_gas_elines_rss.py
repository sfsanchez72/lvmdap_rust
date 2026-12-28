"""Replay gas_cube_extractor.read_fit_elines_rss against the pinned Python reference.

Python and Rust read the identical files: handcrafted cases covering the reader's quirks plus seeded fuzzed files.
- Quirks: list/dict aliasing, ns = last_seg + 1, [:-1] at EOF, CR/CRLF, the int64 wave dtype and every error path.
- Results are compared bitwise (wave dtype included); errors by exception class.
- Rust "Unsupported" is accepted only for listed cases (resolved names, expressions, unclaimed literals);
  there the reference outcome is not required to be an error.

Usage: python3 check_gas_elines_rss.py <pinned reference checkout>
"""
import random
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference  # noqa: E402

DRIVER = r'''
use std::io::BufRead;
use lvmdap_rs::gas_elines_rss::read_fit_elines_rss;
fn main() {
    let stdin = std::io::stdin();
    for line in stdin.lock().lines() {
        let p = line.unwrap();
        match read_fit_elines_rss(&p) {
            Err(e) => println!("ERR {}", e.replace('\n', " ")),
            Ok(r) => {
                let mut s = format!("OK {} {} {}", r.wave_int as u8, r.ns, r.wave.len());
                for v in [&r.wave, &r.flux, &r.eflux, &r.vel, &r.evel, &r.sig, &r.esig] {
                    for x in v.iter() { s.push_str(&format!(" {:016x}", x.to_bits())); }
                }
                println!("{s}");
            }
        }
    }
}
'''

H = "eline 6562.85 1 12.5 0.25 2.4 0.1 150.0 3.5\n"
CASES = {
    # name: (bytes, expected Rust refusal)
    "basic": ("#ID 0\n2 1.5\n" + H + "poly1d 0.1 0.2\n#ID 1\n1 1.0\neline 6583.45 1 3.0 0.2 2.0 0.1 151.0 2.0\n"
              "#ID 2\n1 2.0\n" + H, False),
    "alias_same_seg": ("#ID 0\n1 1\n" + H + "#ID 0\n1 1\neline 4861.3 1 5 0.5 2 0.2 100 1\n"
                       "#ID 1\n1 1\neline 5007 1 9 1 2 0.1 120 4\n#ID 2\n0 1\n", False),
    "no_trailing_newline": ("#ID 0\n1 1\n" + H + "#ID 1\n1 1\neline 6562.85 1 1 2 3 4 5 66", False),
    "crlf": (("#ID 0\n1 1\n" + H + "#ID 1\n1 1\n" + H).replace("\n", "\r\n"), False),
    "lone_cr": ("#ID 0\r1 1\r" + H.replace("\n", "\r") + "#ID 1\r0 0\r", False),
    "int_waves": ("#ID 0\n1 1\neline 6563 1 1 2 3 4 5 6\n#ID 1\n1 1\neline 4861 1 7 8 9 10 11 12\n#ID 2\n1 1\n"
                  "eline 6563 1 0 0 0 0 0 0\n", False),
    "int_with_empty_seg": ("#ID 0\n1 1\neline 6563 1 1 2 3 4 5 6\n#ID 1\n0 1\n#ID 2\n0 1\n", False),
    "mixed_int_float_key": ("#ID 0\n2 1\neline 6563 1 1 2 3 4 5 6\neline 6563.0 1 7 8 9 10 11 12\n#ID 1\n0 0\n",
                            False),
    "literals": ("#ID +0\n1 0x1\neline 6_562.85 _ 1_0.5 .5 5. 1e3 -2.5E-3 --4\n#ID 0_1\n1 1\n"
                 "eline 6562.85 1 0b11 0o17 0x_1F +-+1.25 1E+05 -0\n", False),
    "unicode_space": ("#ID\xa00\n1\x1c1\n" + H.replace(" ", "\u2003") + "#ID 1\n0 0\n", False),
    "segment_jump_index": ("#ID 0\n1 1\n" + H + "#ID 7\n1 1\n" + H + "#ID 8\n1 1\n" + H, False),
    "segment_jump_ok": ("#ID 5\n1 1\n" + H + "#ID 6\n1 1\n" + H, False),
    "negative_ns": ("#ID -3\n1 1\n" + H + "#ID -3\n0 1\n", False),
    "ns_zero": ("#ID 0\n0 1\n", False),
    "non_header_first": ("1 1\n" + H + "#ID 0\n0 1\n" + H, False),
    "empty_file": ("", False),
    "no_header": ("2 1\n" + H + H, False),
    "header_empty": ("#\n1 1\n" + H, False),
    "header_bad_int": ("#ID x\n1 1\n" + H, False),
    "nan_value": ("#ID 0\n1 1\neline 6562.85 1 nan 0 0 0 0 0\n", False),
    "nan_wave": ("#ID 0\n1 1\neline nan 1 1 0 0 0 0 0\n", False),
    "float_nmod": ("#ID 0\n1.0 1\n" + H, False),
    "three_head_tokens": ("#ID 0\n1 1 1\n" + H, False),
    "one_head_token": ("#ID 0\n1\n" + H, False),
    "missing_model_line": ("#ID 0\n2 1\n" + H, False),
    "short_eline": ("#ID 0\n1 1\neline 6562.85 1 1 2 3 4 5\n", False),
    "eof_after_header": ("#ID 0\n", False),
    "leading_zero_int": ("#ID 0\n1 1\neline 6562.85 1 01 0 0 0 0 0\n", True),
    "resolved_name": ("#ID 0\n1 1\neline 6562.85 1 iseg 0 0 0 0 0\n", True),
    "expression": ("#ID 0\n1 1\neline 6562.85 1 1+2 0 0 0 0 0\n", True),
    "comment_tokens": ("#ID 0\n1 1#c\neline 6562.85 1 2.5#x 0 0 0 0 0\n", False),
    "comment_only_token": ("#ID 0\n# 1\n" + H, False),
    "sign_only_token": ("#ID 0\n1 1\neline 6562.85 1 - 0 0 0 0 0\n", False),
    "complex": ("#ID 0\n1 1\neline 6562.85 1 1j 0 0 0 0 0\n", True),
}


def num(rng):
    k = rng.random()
    x = rng.uniform(-1e3, 1e4) * 10 ** rng.randint(-6, 6)
    if k < 0.3:
        return repr(x)
    if k < 0.5:
        return f"{x:.4f}"
    if k < 0.65:
        return f"{x:e}"
    if k < 0.85:
        return str(rng.randint(-5000, 5000))
    return rng.choice(["0", "-0.0", "+3", "1_000.5", ".25", "7.", "1e-300", "2.5E+10", "-0x1A"])


def fuzz(seed):
    rng = random.Random(seed)
    waves = rng.sample(["6562.85", "6583.45", "4861.3", "5007", "6563", "6716.44", "6730.82", "4959.0"],
                       rng.randint(1, 6))
    out, seg = [], 0
    for _ in range(rng.randint(1, 9)):
        r = rng.random()
        seg = seg + 1 if r < 0.75 else seg if r < 0.9 else seg + rng.randint(-1, 3)
        out.append(rng.choice(["#ID {}", "# {}", "#  spaxel {}", "#{}"]).format(seg) + "\n")
        models = []
        for _ in range(rng.randint(0, 5)):
            if rng.random() < 0.7:
                models.append(" ".join(["eline", rng.choice(waves), "1"] + [num(rng) for _ in range(6)]))
            else:
                models.append(" ".join(["poly1d", num(rng), num(rng)]))
        out.append(f"{len(models)} {num(rng)}\n")
        out.extend(m + "\n" for m in models)
    text = "".join(out)
    c = rng.random()
    if c < 0.05:
        text = text.replace("1 ", "nan ", 1)
    elif c < 0.10:
        text = text[: rng.randint(0, len(text))]
    elif c < 0.15:
        text = text.rstrip("\n")
    elif c < 0.20:
        text = text.replace("\n", "\r\n")
    elif c < 0.25:
        lines = text.split("\n")
        del lines[rng.randrange(len(lines))]
        text = "\n".join(lines)
    return text


def main():
    ref = sys.argv[1]
    ns = {"np": np}
    reference(ref, "lvmdap/_cmdline/gas_cube_extractor.py", {"read_fit_elines_rss"}, ns)
    py = ns["read_fit_elines_rss"]
    cases = dict(CASES)
    for seed in range(400):
        cases[f"fuzz{seed}"] = (fuzz(seed), False)
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for i, (name, (text, _)) in enumerate(cases.items()):
            p = Path(tmp) / f"{i:04d}.txt"
            p.write_bytes(text.encode())
            paths.append(p)
        missing = Path(tmp) / "missing.txt"
        cases["missing_file"] = (None, False)
        paths.append(missing)
        directory = Path(tmp) / "adir"
        directory.mkdir()
        cases["directory"] = (None, False)
        paths.append(directory)
        with native_driver(None, DRIVER) as run:
            out = run("".join(f"{p}\n" for p in paths).encode()).decode().splitlines()
        assert len(out) == len(paths)
        bad, counts = [], dict(ok=0, err=0, refused=0, values=0)
        errclasses = set()
        for (name, (_, refuse)), p, line in zip(cases.items(), paths, out):
            try:
                res, exc = py(str(p)), None
            except Exception as e:  # noqa: BLE001
                res, exc = None, type(e).__name__
            if line.startswith("ERR Unsupported"):
                # A listed refusal is honest whatever the reference does (it may evaluate `iseg` or `1+2`).
                if not refuse:
                    bad.append((name, "unexpected refusal", line, exc))
                counts["refused"] += 1
                continue
            if refuse:
                bad.append((name, "expected refusal", line[:80], exc))
                continue
            if exc is not None:
                got = line[4:].split(":")[0] if line.startswith("ERR ") else None
                if got != exc:
                    bad.append((name, "error class", line[:120], exc))
                counts["err"] += 1
                errclasses.add(exc)
                continue
            if not line.startswith("OK "):
                bad.append((name, "rust error", line[:120], None))
                continue
            f = line.split()
            wint, nsg, nw = int(f[1]), int(f[2]), int(f[3])
            bits = np.array([int(x, 16) for x in f[4:]], dtype=np.uint64)
            wave = res[0]
            if (wave.dtype == np.int64) != bool(wint) or wave.dtype not in (np.int64, np.float64):
                bad.append((name, "wave dtype", wint, wave.dtype))
                continue
            exp = [np.asarray(wave, float)] + [np.asarray(m, float).ravel() for m in res[1:]]
            if wave.size != nw or any(m.shape != (nw, nsg) for m in res[1:]):
                bad.append((name, "shape", (nw, nsg), [m.shape for m in res[1:]]))
                continue
            want = np.concatenate([e.view(np.uint64) for e in exp]) if exp else bits[:0]
            if wint and not np.array_equal(np.asarray(wave, np.int64), np.asarray(exp[0]).astype(np.int64)):
                bad.append((name, "int wave", None, None))
            if want.shape != bits.shape or not np.array_equal(want, bits):
                bad.append((name, "values", int((want != bits).sum()) if want.shape == bits.shape else "len", None))
                continue
            counts["ok"] += 1
            counts["values"] += bits.size
    for b in bad[:20]:
        print("MISMATCH", *b)
    print(f"gas_cube_extractor.read_fit_elines_rss: {len(cases)} files ({len(CASES)} handcrafted + 400 fuzzed + 2 OS "
          f"errors); {counts['ok']} results bit-identical ({counts['values']} values), {counts['err']} errors with "
          f"identical class {sorted(errclasses)}, {counts['refused']} expected refusals; mismatches {len(bad)}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
