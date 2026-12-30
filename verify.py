"""Verify the release inventory, scientific code and archived checks using standard Python."""
import csv,hashlib,json,sys,subprocess
from pathlib import Path
if not __debug__: raise RuntimeError('Run Python without -O')
root=Path(__file__).resolve().parent
def read(n):return (root/n).read_bytes()
def sha(b):return hashlib.sha256(b).hexdigest()
def rows(n):
    with (root/n).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def meter(i,n):
    print('\r[{}{}] {}/{} files'.format('#'*(25*i//n),'-'*(25-25*i//n),i,n),end='\n' if i==n else '',flush=True)
files=json.loads(read('SHA256_manifest.json'))
for i,(n,h) in enumerate(files.items(),1):
    assert sha(read(n))==h,n
    if i%10==0 or i==len(files):meter(i,len(files))
nodes=rows('provenance/workflow_nodes.csv')
assert len(nodes)==19 and sum(x['final_experiment']=='True' for x in nodes)==18
for x in nodes:
    nb=json.loads(read('notebooks/'+x['notebook']))
    code=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
    assert sha(json.dumps(code,ensure_ascii=False,separators=(',',':')).encode())==x['canonical_drive_code_sha256']
    k=x['node'][:2] if x['final_experiment']=='True' else '13_v1.0'
    for f in ('configuration','software_versions'):
        assert sha(read(f'config/{k}/{f}.json'))==x[f+'_sha256']
index=rows('audit/index.csv')
assert len(index)==20 and {int(x['experiment']) for x in index}==set(range(1,19))
for x in index:
    path='audit/'+x['stage']+'/'
    m=read(path+'SHA256_manifest.json')
    b=read(path+x['summary'])
    assert sha(m)==x['manifest_sha256'] and sha(b)==json.loads(m)[x['summary']]
    assert json.loads(b)[x['check']] is True
members=rows('archive_evidence_manifest.csv')
links=rows('manuscript_evidence_matrix.csv')
keys=lambda a:{(x['archive'],x['member'],x['sha256']) for x in a}
assert len(members)==728 and len(links)==207 and keys(links)<=keys(members)
print('Verified 19 notebook versions, 20 stage records and 207 evidence links.',flush=True)
subprocess.run([sys.executable,str(root/'verify_claims.py')],check=True)
