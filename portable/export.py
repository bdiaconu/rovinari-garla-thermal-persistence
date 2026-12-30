"""Read the custodian's original archives once and copy the minimum derived inputs."""
from pathlib import Path
import sys,hashlib,zipfile,json
from tqdm import tqdm
from run import base,inputs
if not __debug__:raise RuntimeError('Run without -O')
root=Path(sys.argv[1])
def save(n,b,h):
    assert hashlib.sha256(b).hexdigest()==h,n
    p=base/'inputs'/n
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():assert p.read_bytes()==b,n
    else:p.write_bytes(b)
cfg=json.loads((base/'reference/17/configuration.json').read_text())
for k,item in tqdm(cfg['source_provenance'].items(),desc='Read verified archive members',leave=True):
    p=root/'03_results'/item['name']
    with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==item['archive_sha256'],str(p)
    with zipfile.ZipFile(p) as z:
        for n,h in item['members_sha256'].items():save(k+'/'+n,z.read(n),h)
for n,h in tqdm(json.loads((base/'cache.json').read_text()).items(),desc='Export cached arrays',leave=True):
    save(n,(root/n).read_bytes(),h)
inputs()
