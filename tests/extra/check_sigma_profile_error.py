"""Replay stellar._sigma_profile_error (np.unique/minimum.at/argmin, polynomial.polyfit -> lstsq/dgelsd) and
NumPy polyfit itself on parabolic, noisy, duplicated, NaN, flat, edge-minimum and short profiles. Bit-identical.
"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

from check_wls import native_driver, reference

DRIVER = r"""
use lvmdap_rs::synthesis::{sigma_profile_error, np_polyfit}; use std::io::Read;
fn main(){let mut b=Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
let v:Vec<f64>=b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
let mut out:Vec<f64>=Vec::new(); let mut p=0;
while p<v.len(){ let kind=v[p] as i64; let n=v[p+1] as usize; p+=2;
 if kind==0 { let pr:Vec<(f64,f64)>=(0..n).map(|i| (v[p+2*i],v[p+2*i+1])).collect(); p+=2*n; let fc=v[p]!=0.0; p+=1; out.push(sigma_profile_error(&pr,fc)); }
 else { let x=v[p..p+n].to_vec(); let y=v[p+n..p+2*n].to_vec(); p+=2*n; match np_polyfit(&x,&y,2) {Some((c,r))=>{out.extend(c); out.push(r as f64);}, None=>{out.extend([f64::NAN;3]); out.push(-1.0);}} } }
std::fs::write(std::env::var("OUT_BIN").unwrap(), out.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();}
"""


def main():
    ref = sys.argv[1]
    g = {"np": np}
    reference(ref, "lvmdap/pyFIT3D/modelling/stellar.py", {"_sigma_profile_error"}, g)
    spe = g["_sigma_profile_error"]
    gen = np.random.default_rng(17)
    inp, want, n_fit = [], [], 0
    profs = []
    for _ in range(400):
        n = int(gen.integers(0, 25))
        s = np.sort(gen.uniform(0, 60, n)) if gen.random() < 0.7 else gen.uniform(0, 60, n)
        c0 = gen.uniform(10, 40)
        chi = gen.uniform(0.5, 50) * ((s - c0) / gen.uniform(2, 30)) ** 2 + gen.uniform(0, 1e4) + gen.normal(0, gen.choice([0, 0.1, 3, 30]), n)
        if n and gen.random() < 0.2: chi[gen.integers(0, n)] = np.nan
        if n and gen.random() < 0.15: s[gen.integers(0, n)] = np.nan
        if n > 3 and gen.random() < 0.2: s[1] = s[0]
        if gen.random() < 0.05: s[:] = 7.0
        profs.append((list(zip(s.tolist(), chi.tolist())), bool(gen.random() < 0.9)))
    for pr, fc in profs:
        want.append(float(spe(pr, fit_curvature=fc)))
        inp += [0, len(pr)] + [x for t in pr for x in t] + [1.0 if fc else 0.0]
    for _ in range(300):
        n = int(gen.integers(3, 12))
        x = gen.uniform(-1, 1, n)
        if gen.random() < 0.1: x[:] = x[0]
        y = gen.normal(size=n) * 10 ** gen.uniform(-3, 4)
        try:
            c, (_, rank, _, _) = np.polynomial.polynomial.polyfit(x, y, deg=2, full=True)
            want += list(c) + [float(rank)]
        except np.linalg.LinAlgError:
            want += [np.nan] * 3 + [-1.0]
        inp += [1, n] + list(x) + list(y)
        n_fit += 1
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["OUT_BIN"] = str(Path(tmp) / "o.bin")
        with native_driver(None, DRIVER) as run:
            run(np.array(inp, float).tobytes())
        got = np.fromfile(Path(tmp) / "o.bin")
    want = np.array(want)
    assert want.shape == got.shape and np.array_equal(want.view(np.int64), got.view(np.int64)), np.flatnonzero(want.view(np.int64) != got.view(np.int64))[:10]
    print(f"_sigma_profile_error: {len(profs)} profiles; polyfit deg 2: {n_fit} fits; {want.size} values bit-identical")


if __name__ == "__main__":
    main()
