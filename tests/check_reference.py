"""Re-run the reference numerical checks from an unpacked, trusted 2.1.6 tree.
This script tests the release binaries and uses only NumPy for Python moments.
"""
import ast,sys,subprocess,csv,io,tempfile,base64,gzip
from pathlib import Path
import numpy as np
root=Path(sys.argv[1]).resolve()
bin_dir=Path(__file__).resolve().parents[1]/'target/release'
def run(command,*args):
    return subprocess.check_output([bin_dir/command,*map(str,args)],text=True)
def load_moments():
    path=root/'lvmdap/flux_elines_tools.py'
    module=ast.parse(path.read_text())
    module.body=[n for n in module.body if isinstance(n,ast.FunctionDef) and n.name in ('momana_spec_wave_corrected','_gaussian_kinematic_error')]
    scope=dict(np=np,_C_KMS=299792.458,_SIGMA_TO_FWHM=2*np.sqrt(2*np.log(2)))
    exec(compile(module,str(path),'exec'),scope)
    return scope['momana_spec_wave_corrected']
measure=load_moments()
data=root/'_examples/data'
files=[data/(p+'m_lvmSCFrame-00006109.fits') for p in ('','e_')]
# These two pinned PDL examples have a single 2880-byte header block.
def read_file(f):
    b=f.read_bytes()
    keys={b[i:i+8].strip():b[i+10:i+30].strip() for i in range(0,2880,80)}
    assert [int(keys[k]) for k in (b'BITPIX',b'NAXIS1',b'NAXIS2')]==[-32,12401,2]
    return np.frombuffer(b,dtype='>f4',count=24802,offset=2880).astype(float).reshape(2,-1)
flux,err=map(read_file,files)
lines=[5006.84,6562.8,6583.45]
worst=0.
for seed in [0,216,4294967295]:
    rng=np.random.default_rng(seed)
    rows=list(csv.DictReader(io.StringIO(run('lvmdap-rs','moments',*files,0,1,seed,30,*lines))))
    assert len(rows)==6
    for i,row in enumerate(rows):
        j=i//3
        rest=lines[i%3]
        assert int(row['row'])==j and float(row['rest_A'])==rest and row['status']=='moment'
        result=measure(flux[j],rest,0.,1.,3600.,0.5,n_MC=30,egas_flux__w=err[j],random_state=rng,f_width=2.)
        expected=np.array(result)[[0,1,2,4,5,6]]
        expected[[2,5]]*=rest/299792.458
        got=np.array([float(row[k]) for k in ('flux','velocity_kms','disp_A','e_flux','e_velocity_kms','e_disp_A')])
        np.testing.assert_allclose(got,expected,rtol=1e-10,atol=1e-10)
        worst=max(worst,np.max(abs(got-expected)))
print('18 measurements, 108 values, maximum absolute difference',worst)

def header(cards):
    return ''.join(x.ljust(80) for x in cards+['END']).encode().ljust(2880,b' ')
def kv(key,val):
    return f'{key:8}= {val:>20}'
with tempfile.TemporaryDirectory() as d:
    p=Path(d)/'dap.fits'
    out=p.with_suffix('.yaml')
    primary=header([kv('SIMPLE','T'),kv('BITPIX',8),kv('NAXIS',0),kv('EXTEND','T')])
    text='random_seed: 216\nname: "Hα"\nchannels: [blue, red, infrared]\n' * 3
    enc=base64.b64encode(text.encode()).decode()
    parts=[enc[i:i+56] for i in range(0,len(enc),56)]
    cards=[('REPLAY  = ' if i==0 else 'CONTINUE  ')+"'"+part+("&'" if i<len(parts)-1 else "'") for i,part in enumerate(parts)]
    ext=header(["XTENSION= 'BINTABLE'",kv('BITPIX',8),kv('NAXIS',2),kv('NAXIS1',0),kv('NAXIS2',0),kv('PCOUNT',0),kv('GCOUNT',1),kv('TFIELDS',0),"EXTNAME = 'INFO'",*cards])
    for f,b in [(p,primary+ext),(p.with_suffix('.fits.gz'),gzip.compress(primary+ext))]:
        f.write_bytes(b)
        run('lvm-dap-info-yaml',f,out)
        assert out.read_text()==text
    p.write_bytes(primary)
    assert subprocess.run([bin_dir/'lvm-dap-info-yaml',p,out],capture_output=True).returncode==1
    assert out.read_text()==text
print('INFO replay, long strings, gzip and missing INFO passed')

# Compare catalogue and direct moments in the absence of fallback.
a=run('lvmdap-rs','moments',*files,0,1,216,30,*lines)
b=run('lvmdap-rs','catalogue',*files,0,1,216,30,*lines)
assert a.replace(',moment\n',',Moments\n')==b

def pad(arr):
    b=arr.astype('>f8').tobytes()
    return b+b'\0'*(-len(b)%2880)
def cube_hdu(data):
    return header(["XTENSION= 'IMAGE   '",kv('BITPIX',-64),kv('NAXIS',3),kv('NAXIS1',3),kv('NAXIS2',2),kv('NAXIS3',3),kv('PCOUNT',0),kv('GCOUNT',1),kv('CRVAL3',5450),kv('CD3_3',50),kv('CRPIX3',1),kv('CRVAL1',25.5),kv('CRVAL2',-10.25),"CTYPE1  = 'RA---TAN'","CTYPE2  = 'DEC--TAN'"])+pad(data)
with tempfile.TemporaryDirectory() as d:
    p=Path(d)/'cube.fits'
    primary=header([kv('SIMPLE','T'),kv('BITPIX',8),kv('NAXIS',0),kv('EXTEND','T'),"OBJECT  = 'field'"])
    f=np.arange(18,dtype=float).reshape(3,2,3)
    e=np.ones_like(f)*2
    f[0,0,0]=np.nan
    e[:,1,2]=0
    e[1,0,2]=np.nan
    p.write_bytes(primary+cube_hdu(f)+cube_hdu(e))
    run('lvm-dap-cube2map',p,'-w',5450,5500,'-o',d)
    raw=gzip.decompress((Path(d)/'cube_5450-5500.map.fits.gz').read_bytes())
    mean=np.nanmean(f[:2],axis=0)
    rms=np.sqrt(np.nansum(e[:2]**2,axis=0)/2.)
    snr=np.divide(mean,rms,where=rms>0,out=np.zeros_like(rms))
    for k,target in enumerate((mean,rms,snr)):
        np.testing.assert_allclose(np.frombuffer(raw,'>f8',6,2880*(1+2*k)).reshape(2,3),target)
    # WCS(naxis=2) needs both celestial axes (the pinned cube2map raises "Unmatched celestial axes." otherwise)
    assert all(t in raw[:2880] for t in (b'RA---TAN',b'DEC--TAN',b'field',b'WLINI',b'WLFIN'))
    assert b'ERROR_MAP' in raw and b'SNR_MAP' in raw
print('Cube flux, RMS, S/N, endpoints, NaNs, simple WCS and gzip passed')

# Isolate the original bounded nonlinear Gaussian fit and compare signed amplitudes.
module=ast.parse((root/'lvmdap/flux_elines_tools.py').read_text())
module.body=[n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=='_fit_emission_components_mc']
scope=dict(np=np,_C_KMS=299792.458)
exec(compile(module,'reference','exec'),scope)
with tempfile.TemporaryDirectory() as d:
    x=np.arange(4900.,5100.25,0.25)
    centers=np.array([5000.,5002.])
    y=sum(a*np.exp(-0.5*((x-c)/0.9)**2)/(np.sqrt(2*np.pi)*0.9) for c,a in zip(centers,[20.,-3.]))
    y+=np.random.default_rng(42).normal(size=len(x))*0.1
    e=np.full_like(x,0.1)
    hdr=header([kv('SIMPLE','T'),kv('BITPIX',-64),kv('NAXIS',2),kv('NAXIS1',x.size),kv('NAXIS2',1),kv('CRVAL1',4900),kv('CDELT1',0.25)])
    p,q=Path(d)/'gas.fits',Path(d)/'err.fits'
    p.write_bytes(hdr+pad(y))
    q.write_bytes(hdr+pad(e))
    ref=scope['_fit_emission_components_mc'](x,y,e,np.zeros_like(x,bool),centers,0.,1.,30,rng=np.random.default_rng(216))
    result=run('lvmdap-rs','catalogue',p,q,0,1,216,30,'5000b','5002b')
    rows=list(csv.DictReader(io.StringIO(result)))
    assert len(rows)==2 and all(r['status']=='Blend' for r in rows)
    fields=('flux','velocity_kms','disp_A','e_flux','e_velocity_kms','e_disp_A')
    got=np.array([[float(r[key]) for r in rows] for key in fields])
    delta=got-ref[[0,1,2,4,5,6]]
    print('Blend maximum deviations per field',abs(delta).max(axis=1))
    # The reference uses two-point finite differences of wavelength centers near
    # 5000 A for sub-km/s velocities. Check the derivative sensitivity separately.
    from scipy import optimize
    from unittest.mock import patch
    original=optimize.least_squares
    def symmetric(fun,x0,**kw):
        return original(fun,x0,jac="3-point",**kw)
    with patch.object(optimize,'least_squares',symmetric):
        sym=scope['_fit_emission_components_mc'](x,y,e,np.zeros_like(x,bool),centers,0.,1.,30,rng=np.random.default_rng(216))
    print("Three-point Jacobian differences",abs(got-sym[[0,1,2,4,5,6]]).max(axis=1))
    np.testing.assert_allclose(got,sym[[0,1,2,4,5,6]],rtol=1.e-4,atol=1.e-4)
    np.testing.assert_allclose(got[[0,1,2,3,5]],ref[[0,1,2,4,6]],rtol=1.e-4,atol=1.e-4)
    # This fixture has a known velocity uncertainty discrepancy. Track it explicitly.
    np.testing.assert_allclose(got[4],ref[5],rtol=0,atol=0.001)
    if np.max(abs(delta[4]))>1e-4:
        print("KNOWN DIFFERENCE: two-point velocity uncertainty exceeds 0.0001 km/s")

import yaml
with tempfile.TemporaryDirectory() as d:
    p=root/'_legacy'/'lvm-dap_SN5_general_2.1.6.yaml'
    q=Path(d)/'result.yaml'
    run('lvm-dap-yaml-edit',p,q,'--N_MC=25','--sigma[3]','90')
    ref=yaml.safe_load(p.read_text())
    ref['N_MC']=25
    ref['sigma'][3]=90
    assert ref==yaml.safe_load(q.read_text())
    assert subprocess.run([bin_dir/'lvm-dap-yaml-edit',p,q,'--absent.value=1'],capture_output=True).returncode!=0
    assert ref==yaml.safe_load(q.read_text())
print('Survey YAML, duplicate top-level keys, array override and error handling passed')
