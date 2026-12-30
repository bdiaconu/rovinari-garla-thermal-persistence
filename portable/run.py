"""Reproduce the two final experiments from an extracted input package."""
import argparse, csv, hashlib, json, os, subprocess, sys
from pathlib import Path
from datetime import datetime,timezone
from tqdm import tqdm
if not __debug__:raise RuntimeError('Run without -O')
base=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def inputs():
    files=json.loads((base/'cache.json').read_text())
    for k,item in json.loads((base/'reference/17/configuration.json').read_text())['source_provenance'].items():
        for n,h in item['members_sha256'].items():files[k+'/'+n]=h
    assert len(files)==156
    for name,h in tqdm(files.items(),desc='Input hashes',leave=True):
        assert sha(base/'inputs'/name)==h,name
def compare(ref,out):
    import pandas as pd,numpy as np,rasterio
    details=[]
    for p in tqdm(sorted(ref.rglob('*')),desc='Reference checks',leave=True):
        if not p.is_file():continue
        rel=p.relative_to(ref);q=out/rel
        identical=sha(p)==sha(q)
        if p.name.startswith('software_version'):status='environment'
        elif identical:status='identical'
        elif p.suffix=='.csv':
            x,y=pd.read_csv(p),pd.read_csv(q)
            assert x.shape==y.shape and x.columns.equals(y.columns),str(rel)
            for col in x:
                a,b=x[col],y[col]
                if a.dtype.kind==b.dtype.kind=='f':
                    np.testing.assert_allclose(a,b,rtol=0,atol=1e-8,equal_nan=True,err_msg=str(rel)+' '+col)
                else:pd.testing.assert_series_equal(a,b,check_dtype=False,check_exact=True)
            status='equal within tolerance'
        elif p.suffix=='.tif':
            with rasterio.open(p) as x,rasterio.open(q) as y:
                for attr in ['crs','transform','shape','count','nodata','descriptions','dtypes']:assert getattr(x,attr)==getattr(y,attr)
                np.testing.assert_array_equal(x.read_masks(),y.read_masks())
                np.testing.assert_array_equal(x.read(),y.read())
            status='raster equal'
        else:
            assert json.loads(p.read_bytes())==json.loads(q.read_bytes()),str(rel)
            status='JSON equal'
        details.append(dict(file=str(rel),byte_equal=identical,status=status))
    return details
if __name__=='__main__':
    dest=base.parent/'results'/datetime.now(timezone.utc).strftime('portable_%Y%m%dT%H%M%S%fZ')
    dest.mkdir(parents=True)
    print('Output',dest,flush=True)
    inputs()
    reports={}
    for k in ['17','18']:
        subprocess.run([sys.executable,'-u',str(base/('run'+k+'.py')),str(dest)],check=True,env={**os.environ,'MPLBACKEND':'Agg'})
        reports[k]=compare(base/'reference'/k,dest/k)
        (dest/'validation.json').write_text(json.dumps(reports,indent=2))
    print('PASS | 17 and 18 | archived derived inputs',flush=True)
