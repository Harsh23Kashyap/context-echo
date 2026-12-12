"""Publish a compact, source-bound review projection without changing first outputs."""
import gzip,hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def main():
    path=ROOT/'results/first-cells.jsonl'
    cells=[json.loads(s) for s in path.read_text().splitlines()]
    out=[]
    def metrics(m):return {k:v for k,v in m.items() if k!='selected_query_positions'}
    for c in cells:
        z=np.load(ROOT/c['logits_file'],allow_pickle=False)
        ids=z['row_ids'].tolist()
        positions=sorted(range(512),key=lambda i:hashlib.sha256(f'context-echo:{ids[i]}'.encode()).hexdigest())[:12]
        a=1/(1+np.exp(-(z['a'].astype(float)[:,:,1]-z['a'].astype(float)[:,:,0])))
        b=1/(1+np.exp(-(z['b'].astype(float)[:,:,1]-z['b'].astype(float)[:,:,0])))
        out.append({k:c[k] for k in ['dataset','seed','mode','nominal_rate','actual_context_pollution','logits_file','logits_sha256','route']}|{
            'methods':{k:{'metrics':metrics(v['metrics']),'layer_equivalents':v['layer_equivalents']} for k,v in c['methods'].items()},
            'layers':[{'depth':v['depth'],**{k:metrics(v[k]) for k in ['single_a','single_b','paired']}} for v in c['layers']],
            'queries':[{'position':i,'row_id':ids[i],'label':int(z['labels'][i]),'a':a[:,i].tolist(),'b':b[:,i].tolist()} for i in positions]})
    data={'schema':1,'title':'Context Echo','protocol_commit':'fc64fe240d0826bbaee500538fd8960f4ae2f080','first_results_commit':'eb52dd0',
          'cells_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'summary':json.loads((ROOT/'results/summary.json').read_text()),
          'sample_rule':'Lowest SHA256(context-echo:<original row ID>), 12 of 512 queries; selection does not use scores or labels.',
          'cells':out}
    body=json.dumps(data,separators=(',',':'),allow_nan=False)+'\n'
    (ROOT/'website/evidence.json').write_text(body)
    (ROOT/'website/evidence.json.gz').write_bytes(gzip.compress(body.encode(),mtime=0))
    print(f'Projected {len(out)} conditions, {len(body.encode())} bytes')
if __name__=='__main__':main()
