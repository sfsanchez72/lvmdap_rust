"""Replay of cube_gen.resample_frame and reconstruct_block (src/cube_resample.rs) against the pinned functions.

Setup:
- The pinned `Frame`, `read_frame`, `make_spatial_grid`, `fiber_footprints`, `resample_frame` and
  `reconstruct_block` are extracted by AST with cube_gen's constants and imports.
- Inputs are the four real binned SFrames (read-only), with their own heliocentric shifts and science-row selections.
- Footprints come from the reference `make_spatial_grid` (astropy WCS) and `fiber_footprints`. Rust receives the
  same frame fields and footprints.

Cases:
- single frames;
- the LMC frame 9379 entered twice (multi-frame accumulation on one grid);
- 4 wavelength blocks per configuration, including blocks that extend beyond the frame range;
- a user pixel size.

Compared bitwise: every resample_frame output, and the five reconstruct_block cubes.
"""
import glob, math, os, shutil, sys, tempfile, warnings
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference

ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"


def main():
    ref = sys.argv[1]
    g = dict(np=np, u=u, SkyCoord=SkyCoord, fits=fits, WCS=WCS, cKDTree=cKDTree, math=math, warnings=warnings, dataclass=dataclass,
             Path=Path, FIBER_RADIUS=35.3 / 2.0, KERNEL_SIGMA=18.5, C_KMS=299792.458, MAX_BLOCK_WAVE=256,
             SPECTRAL_IMAGES=('FLUX', 'IVAR', 'MASK', 'LSF', 'SKY'))
    reference(ref, "lvmdap/_cmdline/cube_gen.py", {"Frame", "read_frame", "make_spatial_grid", "fiber_footprints", "resample_frame", "reconstruct_block"}, g)
    tmp = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
    frames_all = sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits")))
    # Multi-frame accumulation: the LMC frame entered twice (a repeated pointing). The 6101+6109 pair would span
    # two distant fields (a 3044x2895 grid, about 32 GB per 64-wave block), which exhausted memory once.
    configs = [[f] for f in frames_all] + [[f for f in frames_all if "00009379" in f] * 2]
    gen = np.random.default_rng(20261230)
    code = [r"""
use lvmdap_rs::cube_resample::{resample_frame, reconstruct_block, CubeFrame};
fn rd(p:&str)->Vec<f64>{ std::fs::read(p).unwrap().chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect() }
fn ri(p:&str)->Vec<usize>{ std::fs::read(p).unwrap().chunks(8).map(|c| i64::from_ne_bytes(c.try_into().unwrap()) as usize).collect() }
fn put(bytes: &mut Vec<u8>, v: &[f64]) { for x in v { bytes.extend_from_slice(&x.to_ne_bytes()); } }
fn main(){
"""]
    cases = []
    for ci, paths in enumerate(configs):
        frames = [g["read_frame"](Path(p)) for p in paths]
        psize = None if ci != 1 else 9.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            wcs, shape, pos, pixel_size, kernel = g["make_spatial_grid"](frames, psize)
        ny, nx = shape
        offs = np.cumsum([0] + [len(f.rows) for f in frames])
        fps = [list(g["fiber_footprints"](pos[offs[k]:offs[k + 1]], shape, pixel_size, kernel)) for k in range(len(frames))]
        sw0 = frames[0].wave * frames[0].shift
        blocks = [sw0[100:164] + 0.13, sw0[5000:5040], np.linspace(sw0[0] - 5.0, sw0[0] + 15.0, 48), np.linspace(sw0[-1] - 12.0, sw0[-1] + 4.0, 40)]
        if ci == 4:
            blocks = blocks[:2]
        frame_lits = []
        for fi, f in enumerate(frames):
            np.asarray(f.rows, dtype=np.int64).tofile(tmp / f"c{ci}_f{fi}_rows.bin"); np.asarray(f.wave, float).tofile(tmp / f"c{ci}_f{fi}_wave.bin")
            frame_lits.append(f'CubeFrame{{path:"{f.path}".into(), rows: ri("{tmp}/c{ci}_f{fi}_rows.bin"), wave: rd("{tmp}/c{ci}_f{fi}_wave.bin"), shift: {float(f.shift)!r}, flux_unit: "{f.flux_unit}".into()}}')
            pix = np.concatenate([p for p, _ in fps[fi]]).astype(np.int64); wts = np.concatenate([w for _, w in fps[fi]]); cnt = np.array([len(p) for p, _ in fps[fi]], np.int64)
            pix.tofile(tmp / f"c{ci}_f{fi}_pix.bin"); wts.tofile(tmp / f"c{ci}_f{fi}_w.bin"); cnt.tofile(tmp / f"c{ci}_f{fi}_n.bin")
        code.append(f"""{{ let frames = vec![{", ".join(frame_lits)}];
 let fps: Vec<Vec<(Vec<usize>, Vec<f64>)>> = (0..{len(frames)}).map(|fi| {{
   let pix = ri(&format!("{tmp}/c{ci}_f{{fi}}_pix.bin")); let w = rd(&format!("{tmp}/c{ci}_f{{fi}}_w.bin")); let n = ri(&format!("{tmp}/c{ci}_f{{fi}}_n.bin"));
   let mut o = 0; n.iter().map(|&k| {{ let r = (pix[o..o+k].to_vec(), w[o..o+k].to_vec()); o += k; r }}).collect() }}).collect();
""")
        for bi, wave in enumerate(blocks):
            k = len(cases)
            np.asarray(wave, float).tofile(tmp / f"k{k}_wave.bin")
            want = bytearray()
            for f in frames:
                good, fl, var, ws, sky = g["resample_frame"](f, wave, frames[0].flux_unit)
                for a in (good.astype(float), fl, var, ws, sky):
                    want += np.ascontiguousarray(a, dtype=float).tobytes()
            cube = g["reconstruct_block"](frames, fps, wave, shape, pixel_size)
            for a in cube:
                want += np.ascontiguousarray(a, dtype=float).tobytes()
            (tmp / f"k{k}_want.bin").write_bytes(bytes(want))
            code.append(f"""  {{ println!("@@CASE"); let wave = rd("{tmp}/k{k}_wave.bin"); let mut bytes = Vec::new(); let unit = frames[0].flux_unit.clone();
   let mut ok = true;
   for f in &frames {{ match resample_frame(f, &wave, &unit) {{ Ok((good, fl, var, ws, sky)) => {{
       for r in &good {{ put(&mut bytes, &r.iter().map(|&b| b as u8 as f64).collect::<Vec<_>>()); }}
       for m in [&fl, &var, &ws, &sky] {{ for r in m.iter() {{ put(&mut bytes, r); }} }} }}
     Err(e) => {{ println!("@@E {{e}}"); ok = false; }} }} }}
   if ok {{ match reconstruct_block(&frames, &fps, &wave, {ny}, {nx}, {float(pixel_size)!r}) {{
     Ok((a, b, m, l, s)) => {{ put(&mut bytes, &a); put(&mut bytes, &b); put(&mut bytes, &m.iter().map(|&x| x as u8 as f64).collect::<Vec<_>>()); put(&mut bytes, &l); put(&mut bytes, &s);
         std::fs::write("{tmp}/k{k}_got.bin", &bytes).unwrap(); println!("@@OK"); }}
     Err(e) => println!("@@E {{e}}") }} }} }}
""")
            cases.append(dict(cfg=[Path(p).name[-13:-5] for p in paths], block=bi, shape=shape, n=len(wave), psize=pixel_size))
        code.append("}\n")
    code.append('println!("@@END"); }')
    with native_driver(None, "".join(code)) as run:
        out = run(b"").decode()
    blocks_out = out.split("@@CASE")[1:]
    assert len(blocks_out) == len(cases), (len(blocks_out), len(cases), out[-2000:])
    nbad = 0; nval = 0
    for k, (blk, c) in enumerate(zip(blocks_out, cases)):
        got = [l for l in blk.split("@@END")[0].splitlines() if l.startswith("@@")][0]
        ok = got == "@@OK"
        if ok:
            a = np.frombuffer((tmp / f"k{k}_got.bin").read_bytes(), float); b = np.frombuffer((tmp / f"k{k}_want.bin").read_bytes(), float)
            ok = a.size == b.size and not (a.view("u8") != b.view("u8")).any()
            if not ok:
                d = np.flatnonzero(a.view("u8") != b.view("u8")) if a.size == b.size else []
                print(f"   sizes {a.size}/{b.size}, {len(d)} differ, first {[(int(i), a[i], b[i]) for i in d[:4]]}")
            nval += b.size
        print(f"case {k} frames {c['cfg']} block {c['block']} ({c['n']} waves) cube {c['shape']} spaxel {c['psize']:.4g}: {'ok' if ok else 'DIFF ' + got}")
        nbad += not ok
    shutil.rmtree(tmp, ignore_errors=True)
    assert nbad == 0, f"{nbad} mismatches"
    print(f"cube_gen.resample_frame/reconstruct_block: {len(cases)} blocks on the 4 real binned SFrames and a two-frame 9379 accumulation, "
          f"{nval} values bit-identical")


if __name__ == "__main__":
    main()
