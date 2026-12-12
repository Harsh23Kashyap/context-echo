"""Exact first-result, prospective protocol and runtime-byte publication gate."""
import gzip,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def check(manifest):
    entries=json.loads((ROOT/manifest).read_text())
    if 'sha256' in entries:entries=entries['sha256']
    for path,digest in entries.items():
        if isinstance(digest,dict):continue
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest,(manifest,path)

if __name__=='__main__':
    check('FIRST_RESULTS_SEAL.json')
    freeze=json.loads((ROOT/'FREEZE.json').read_text())
    files=freeze.get('sha256',freeze.get('files',freeze))
    for p,h in files.items():
        if isinstance(h,str) and len(h)==64:assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p
    assert gzip.decompress((ROOT/'website/evidence.json.gz').read_bytes())==(ROOT/'website/evidence.json').read_bytes()
    if (ROOT/'runtime-manifest.json').exists():
        check('runtime-manifest.json')
        expected=set(json.loads((ROOT/'runtime-manifest.json').read_text()))
        actual={str(p.relative_to(ROOT)) for p in (ROOT/'website').rglob('*') if p.is_file()}
        assert actual==expected,(actual-expected,expected-actual)
    print('First output, frozen protocol and runtime checks pass')
