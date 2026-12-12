"""Check published summaries and query samples against sealed first outputs."""
import hashlib,itertools,json,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def main():
    d=json.loads((ROOT/'website/evidence.json').read_text());cells=[json.loads(s) for s in (ROOT/'results/first-cells.jsonl').read_text().splitlines()]
    assert len(d['cells'])==len(cells)==256
    assert d['cells_sha256']==hashlib.sha256((ROOT/'results/first-cells.jsonl').read_bytes()).hexdigest()
    count=0
    for c,p in zip(cells,d['cells']):
        for k in ['dataset','seed','mode','nominal_rate','actual_context_pollution','logits_file','logits_sha256','route']:assert c[k]==p[k]
        z=np.load(ROOT/c['logits_file'],allow_pickle=False);ids=z['row_ids'].tolist(); bags={k:z[k] for k in ['a','b']}
        selected=sorted(range(512),key=lambda i:hashlib.sha256(f'context-echo:{ids[i]}'.encode()).hexdigest())[:12]
        assert [q['position'] for q in p['queries']]==selected
        for q in p['queries']:
            i=q['position'];assert q['row_id']==ids[i] and q['label']==int(z['labels'][i])
            for bag in ['a','b']:
                for depth,score in enumerate(q[bag]):
                    expected=1/(1+math.exp(-(float(bags[bag][depth,i,1])-float(bags[bag][depth,i,0]))))
                    assert abs(score-expected)<1e-14;count+=1
    primary=[c for c in cells if c['mode']=='heldout' and c['nominal_rate']==.2]
    means=[sum(c['methods']['agreement']['metrics']['auroc']-c['methods']['pair5']['metrics']['auroc'] for c in primary if c['dataset']==ds)/8 for ds in ['optdigits','pendigits','landsat','pageblocks']]
    assert means==list(d['summary']['primary']['dataset_means'].values())==[0]*4
    assert d['summary']['primary']['mean']==sum(means)/4
    assert d['summary']['primary']['cluster_bootstrap_ci95']==[0,0]
    for row in d['summary']['secondary']:
        group=[c for c in cells if c['mode']==row['mode'] and c['nominal_rate']==row['nominal_rate']];assert len(group)==32
        for out,key in [('mean_auroc','auroc'),('mean_average_precision','average_precision'),('mean_precision_at_102','precision_at_102')]:
            assert abs(row[out]-sum(c['methods'][row['method']]['metrics'][key] for c in group)/32)<1e-14
        assert row['mean_layer_equivalents']==sum(c['methods'][row['method']]['layer_equivalents'] for c in group)/32
    print(json.dumps({'status':'pass','query_scores':count,'secondary_rows':56,'primary':'independently checked zero differences on four datasets','scope':'Saved outputs and authored projection; not an independent backbone or preprocessing implementation.'}))
if __name__=='__main__':main()
