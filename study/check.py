"""Independent rank-statistic/count/routing reconstruction from saved logits; no model import."""
import hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parents[1]

def sigmoid(logits):
    values=np.asarray(logits,dtype=np.float64)
    return np.array([[1/(1+math.exp(float(row[0])-float(row[1]))) for row in layer] for layer in values])

def chosen(scores,ids):
    tie=[hashlib.sha256(f'context-echo:{int(i)}'.encode()).hexdigest() for i in ids]
    return sorted(range(len(scores)),key=lambda i:(-float(scores[i]),tie[i]))[:102]

def jaccard(a,b):
    inter=len(set(a)&set(b));return inter/(len(a)+len(b)-inter)

def metric(y,s,ids):
    npos=int(sum(y));nneg=len(y)-npos
    ranks=rankdata(s,method='average')
    auc=(float(sum(ranks[y==1]))-npos*(npos+1)/2)/(npos*nneg)
    order=sorted(range(len(s)),key=lambda i:-float(s[i]));ap=0;tp=0;stop=0
    for _,group in itertools.groupby(order,key=lambda i:float(s[i])):
        group=list(group);extra=int(sum(y[group]));tp+=extra;stop+=len(group);ap+=extra/npos*tp/stop
    ids_chosen=chosen(s,ids);true=int(sum(y[ids_chosen]))
    return dict(auroc=auc,average_precision=ap,precision_at_102=true/102,recall_at_102=true/npos,true_positive_at_102=true,selected_query_positions=ids_chosen)

def compare(actual,expected,key):
    for name,value in expected.items():
        if isinstance(value,float):assert math.isclose(actual[name],value,abs_tol=2e-12,rel_tol=0),(key,name,actual[name],value)
        else:assert actual[name]==value,(key,name)

def main():
    terminal=json.loads((ROOT/'results/terminal.json').read_text());assert terminal['status']=='complete' and terminal['conditions']==256
    cells=[json.loads(s) for s in (ROOT/'results/first-cells.jsonl').read_text().splitlines()]
    manifest=json.loads((ROOT/'inputs/cohort-manifest.json').read_text());assert len(cells)==len(manifest)==256
    unique=set();metrics_checked=0
    for c,cohort in zip(cells,manifest):
        key=(c['dataset'],c['seed'],c['mode'],c['nominal_rate']);assert key not in unique;unique.add(key)
        assert key==(cohort['dataset'],cohort['seed'],cohort['mode'],cohort['nominal_rate'])
        path=ROOT/c['logits_file'];assert hashlib.sha256(path.read_bytes()).hexdigest()==c['logits_sha256']
        a=np.load(path,allow_pickle=False);y=a['labels'];ids=a['row_ids']
        assert a['a'].shape==a['b'].shape==(10,512,2)
        assert np.isfinite(a['a']).all() and np.isfinite(a['b']).all() and int(sum(y))==128
        source=np.load(ROOT/f"inputs/{c['dataset']}.npz",allow_pickle=False)
        q=cohort['provenance']['query_test_indices'];assert len(set(q))==512
        assert source['test_y'][q].tolist()==y.tolist() and source['test_ids'][q].tolist()==ids.tolist()
        bags=cohort['provenance']['bags'];assert not set(bags[0]['clean_train_indices'])&set(bags[1]['clean_train_indices'])
        for b in bags:
            assert len(b['clean_train_indices'])==512 and not source['train_y'][b['clean_train_indices']].any()
            assert b['count']==int(512*c['nominal_rate'])
            if c['mode']=='heldout':assert len(b['heldout_pollution_indices'])==b['count'] and source['train_y'][b['heldout_pollution_indices']].all()
            else:assert len(b['target_query_positions'])==b['count'] and y[b['target_query_positions']].all()
        pa,pb=sigmoid(a['a']),sigmoid(a['b']);combined=(pa+pb)/2
        streak=0;depth=5;reason='depth_cap';trace=[]
        for layer in range(5):
            cross=jaccard(chosen(pa[layer],ids),chosen(pb[layer],ids))
            prior=jaccard(chosen(combined[layer],ids),chosen(combined[layer-1],ids)) if layer else None
            stable=layer>0 and cross>=.8 and prior>=.9
            streak=streak+1 if stable else 0
            trace.append(dict(depth=layer+1,cross_context_jaccard=cross,previous_layer_jaccard=prior,stable=stable,streak=streak))
            if layer>=2 and streak>=2:depth=layer+1;reason='agreement';break
        expected=dict(depth=depth,layer_equivalents=2*depth,reason=reason,trace=trace)
        assert c['route']==expected,(key,'routing')
        methods={'agreement':(combined[depth-1],2*depth),'pair3':(combined[2],6),'pair4':(combined[3],8),'pair5':(combined[4],10),'single5':(pa[4],5),'single10':(pa[9],10),'matched_single':(pa[2*depth-1],2*depth)}
        for name,(scores,cost) in methods.items():
            compare(c['methods'][name]['metrics'],metric(y,scores,ids),(key,name));assert c['methods'][name]['layer_equivalents']==cost;metrics_checked+=1
        for i,row in enumerate(c['layers']):
            assert row['depth']==i+1
            for name,scores in [('single_a',pa[i]),('single_b',pb[i]),('paired',combined[i])]:
                compare(row[name],metric(y,scores,ids),(key,i,name));metrics_checked+=1
    assert metrics_checked==9472
    out=dict(status='pass',conditions=256,metric_records=metrics_checked,saved_logits=512*10*512*2,
             scope='Independent rank-sum AUROC, grouped-threshold AP, exact top102 counts and label-free routing; source split/identity checks. Does not refit the foundation model or independently regenerate all transformed inputs.')
    (ROOT/'results/independent-validation.json').write_text(json.dumps(out,indent=2)+'\n');print(out)

if __name__=='__main__':main()
