"""Compare the release executable with the trusted pinned Python numerical routines."""
import ast,csv,io,sys,tempfile,subprocess
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import BSpline
from scipy.linalg import solveh_banded
from scipy.optimize import nnls
root=Path(sys.argv[1])/'lvmdap'
repo=Path(__file__).resolve().parents[1]
exe=repo/'target/release/lvmdap-stellar'
def build_exe():
    """Build lvmdap-stellar against the OpenBLAS/LAPACK of the pinned NumPy and SciPy (grid mode uses the exact
    stellar_grid port, which issues the same LAPACK calls as np.linalg), and return its runtime environment."""
    import os
    import scipy
    lib,=(Path(np.__file__).resolve().parents[1]/'numpy.libs').glob('libscipy_openblas64_*.so')
    slib,=(Path(scipy.__file__).resolve().parents[1]/'scipy.libs').glob('libscipy_openblas-*.so')
    links=repo/'target/openblas-links'
    links.mkdir(parents=True,exist_ok=True)
    for name,target in (('libscipy_openblas64_.so',lib),('libscipy_openblas.so',slib)):
        (links/name).unlink(missing_ok=True)
        (links/name).symlink_to(target)
    subprocess.run(['cargo','rustc','--release','--locked','--offline','--features','openblas64','--bin','lvmdap-stellar',
                    '--','-L',f'native={links}'],cwd=repo,check=True)
    return dict(os.environ,OPENBLAS_NUM_THREADS='1',LD_LIBRARY_PATH=f'{lib.parent}:{slib.parent}')
ENV=build_exe()
def same_bits(rust_text,python_value):
    """Bit-exact float64 equality of the CSV value with the Python result (NaN equals NaN)."""
    a,b=np.float64(float(rust_text)),np.float64(python_value)
    return (np.isnan(a) and np.isnan(b)) or a.view(np.uint64)==b.view(np.uint64)
def functions(path):
    tree=ast.parse(path.read_text())
    tree.body=[node for node in tree.body if isinstance(node,(ast.FunctionDef,ast.ClassDef,ast.Assign))]
    exec(compile(tree,str(path),'exec'),globals())
functions(root/'pyFIT3D/modelling/dust.py')
functions(root/'stellar_nnls.py')
functions(root/'stellar_grid.py')

def image(path,array,first):
    a=np.atleast_2d(array).astype('>f8')
    entries=dict(SIMPLE='T',BITPIX=-64,NAXIS=2,NAXIS1=a.shape[1],NAXIS2=a.shape[0],CRVAL1=first,CRPIX1=1,CDELT1=0.5)
    header=''.join(f'{k:8}= {v:>20}'.ljust(80) for k,v in entries.items())+'END'
    data=a.tobytes()
    path.write_bytes(header.encode().ljust(2880,b' ')+data+b'\0'*(-len(data)%2880))

tw=np.arange(3780.,4180.,0.5)
w=np.arange(3900.,4060.,0.5)
def template(lines):
    return 1.-sum(0.3*np.exp(-0.5*((tw-c)/0.82)**2) for c in lines)
templates=np.array([template([3923.,3933.,3955.,3971.,4003.,4024.,4036.]),template([3918.,3963.,3998.,4041.])])
def load_templates(path,w_min,w_max):
    return tw,templates,0.5
e=np.full_like(w,0.012)
lsf=np.full_like(w,0.85)
bad=np.zeros_like(w,bool)
with tempfile.TemporaryDirectory() as d:
    p,q,r=[Path(d)/(t+'.fits') for t in ('flux','err','basis')]
    image(q,e,w[0])
    image(r,templates,tw[0])
    for method in ('grid','nnls'):
        for true_v,true_s in [(17.,54.),(145.,155.)]:
            temp=templates[0] if method=='grid' else templates[0]+0.3*templates[1]
            data=np.interp(w/(1.+true_v/C_KMS),tw,gaussian_filter1d(temp,true_s*3975./C_KMS/0.5,mode='nearest'))
            flux=data+np.random.default_rng(216).normal(scale=e)
            image(p,flux,w[0])
            kwargs=dict(w_range_nl=(3900.,4060.),z0=0.,z_range=(-80./C_KMS,80./C_KMS),sigma_range=(0.,120.),av=0.)
            if method=='grid':
                ref=fit_stellar_kinematics_grid(w,flux,e,lsf,bad,template=(tw,templates[0]),step_kms=10.,**kwargs)
            else:
                ref=fit_stellar_kinematics_nnls(w,flux,e,lsf,bad,rsp_file=None,line_rest=None,tol_kms=60.,**kwargs)
            result=subprocess.check_output([exe,method,p,q,r,'3900','4060','-80','80','120','0','0.85','10'],text=True,env=ENV)
            row=next(csv.DictReader(io.StringIO(result)))
            print(method, true_v, 'Rust',row, 'Python',[ref[k] for k in ('z','e_z','sigma','e_sigma','chi2')])
            for k,field in zip(('z','e_z','sigma','e_sigma','chi2'),('z','e_z','sigma_kms','e_sigma_kms','chi2')):
                # Check the pinned result with an absolute velocity budget of 1e-4 km/s.
                tol={'sigma':1e-4,'z':1e-4/C_KMS}.get(k,1e-11) if method=='grid' else 1e-11
                np.testing.assert_allclose(float(row[field]),ref[k],rtol=1.e-8,atol=tol)
                if method=='grid':
                    # D2: the grid fit (quadratic on physical axes) must equal Python 2.1.6 bit for bit.
                    assert same_bits(row[field],ref[k]),(k,row[field],repr(ref[k]))
            for k in ('z','sigma'):
                assert (row[k+'_edge']=='true')==ref[k+'_at_edge']
            assert int(row['n_pixels'])==ref['n_pixels']

# Load just the original spline routine to avoid Astropy and unrelated imports.
import types
from scipy.interpolate import UnivariateSpline
from scipy.signal import correlate
from scipy.signal.windows import tukey
tree=ast.parse((root/'dap_tools.py').read_text())
tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='median_fit_spectrum']
exec(compile(tree,'dap_tools.py','exec'),globals())
fake=types.ModuleType('lvmdap.dap_tools')
fake.median_fit_spectrum=median_fit_spectrum
sys.modules[fake.__name__]=fake
functions(root/'stellar_ccf.py')
with tempfile.TemporaryDirectory() as d:
    p,q,r=[Path(d)/(t+'.fits') for t in ('flux','err','basis')]
    image(q,e,w[0])
    image(r,templates,tw[0])
    for method in ('ccf','grid2'):
        width=1.05 if method=='ccf' else 0.68
        flux=np.interp(w/(1.+18./C_KMS),tw,gaussian_filter1d(templates[0],width/0.5,mode='nearest'))+np.random.default_rng(216).normal(scale=e)
        if method=='grid2':
            flux+=0.7*np.exp(-0.5*((w-3987.5)/0.88)**2)
        image(p,flux,w[0])
        args=[exe,method,p,q,r,'3900','4060','-80','80','120','0','0.85','10']
        row=next(csv.DictReader(io.StringIO(subprocess.check_output(args,text=True,env=ENV))))
        print(method,row)
        if method=='ccf':
            ref=measure_stellar_ccf(w,flux,e,lsf,bad,(tw,templates[0]),0.,(-80./C_KMS,80./C_KMS),(3900.,4060.),5.,seed=216)
            print('Python CCF',[ref[key] for key in CCF_COLUMNS])
            assert ref['ccf_valid']==3
            for key in CCF_COLUMNS:
                np.testing.assert_allclose(float(row[key]),ref[key],rtol=1e-7,atol=1e-8)
        else:
            ref=fit_stellar_kinematics_grid(w,flux,e,lsf,bad,template=(tw,templates[0]),step_kms=10.,refine_bad=bad,**kwargs)
            print('Python two pass',ref)
            assert ref['lines_masked'] and int(row['n_pixels'])==ref['n_pixels']
            np.testing.assert_allclose(float(row['sigma_kms']),ref['sigma'],atol=1.e-4)
            np.testing.assert_allclose(float(row['z']),ref['z'],atol=1.e-4/C_KMS)
            np.testing.assert_allclose(float(row['chi2']),ref['chi2'],rtol=1.e-7)
            for k,field in zip(('z','e_z','sigma','e_sigma','chi2'),('z','e_z','sigma_kms','e_sigma_kms','chi2')):
                assert same_bits(row[field],ref[k]),('grid2',k,row[field],repr(ref[k]))
            for k in ('z','sigma'):
                assert (row[k+'_edge']=='true')==ref[k+'_at_edge']
