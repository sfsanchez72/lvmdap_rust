"""Counts of the per-fibre differences (v* km/s, sigma* km/s, A_V) between two DAP products, directly fitted fibres
only, and the 8 fibres with the largest v* difference.   usage: sim_gridself_diffcounts.py A.dap.fits.gz B.dap.fits.gz"""
import sys, numpy as np
from astropy.io import fits
C=299792.458
a,b=fits.open(sys.argv[1])['RSP'].data, fits.open(sys.argv[2])['RSP'].data
ia={str(i).strip():k for k,i in enumerate(a['id'])}; ib={str(i).strip():k for k,i in enumerate(b['id'])}
ids=[i for i in ia if i in ib and np.isfinite(float(a['ccf_peak'][ia[i]]))]
for col,s in (('z',C),('disp',1),('Av',1)):
    d=np.array([abs(float(a[col][ia[i]])-float(b[col][ib[i]]))*s for i in ids])
    print(col, 'n',len(d), ' >1e-6:',(d>1e-6).sum(),' >1e-3:',(d>1e-3).sum(),' >0.1:',(d>0.1).sum(),' >1:',(d>1).sum(), ' >5:',(d>5).sum())
d=np.array([abs(float(a['z'][ia[i]])-float(b['z'][ib[i]]))*C for i in ids])
big=[ids[k] for k in np.argsort(-d)[:8]]
for i in big: print(i, 'v py %.2f rs %.2f'%(float(a['z'][ia[i]])*C,float(b['z'][ib[i]])*C), 'sig py %.1f rs %.1f'%(float(a['disp'][ia[i]]),float(b['disp'][ib[i]])), 'Av %.3f %.3f'%(float(a['Av'][ia[i]]),float(b['Av'][ib[i]])))
