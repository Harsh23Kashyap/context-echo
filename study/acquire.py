"""Acquire pinned external inference dependencies; never vendor them into the public tree."""
import hashlib,json,subprocess
from pathlib import Path
import requests
ROOT=Path(__file__).resolve().parents[1]
metadata=json.loads((ROOT/'inputs/upstream-files.json').read_text())
folder=ROOT/'sources';folder.mkdir(exist_ok=True)
repo=folder/'outformer-code'
if not repo.exists():
    subprocess.run(['git','clone','--depth','1','--filter=blob:none',metadata['repository'],str(repo)],check=True)
actual=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()
if actual!=metadata['commit']:
    subprocess.run(['git','fetch','--depth','1','origin',metadata['commit']],cwd=repo,check=True)
    subprocess.run(['git','checkout','--detach',metadata['commit']],cwd=repo,check=True)
for n,sha in metadata['sha256'].items():assert hashlib.sha256((repo/n).read_bytes()).hexdigest()==sha,n
target=folder/'outformer.ckpt'
if not target.exists():
    url=f"https://huggingface.co/{metadata['checkpoint_repository']}/resolve/{metadata['checkpoint_revision']}/outformer.ckpt"
    response=requests.get(url,stream=True,timeout=60);response.raise_for_status()
    with target.open('xb') as f:
        for chunk in response.iter_content(1024*1024):f.write(chunk)
assert target.stat().st_size==metadata['checkpoint_bytes']
assert hashlib.sha256(target.read_bytes()).hexdigest()==metadata['checkpoint_sha256']
print('Pinned external source and checkpoint verified; no inference or training.')
