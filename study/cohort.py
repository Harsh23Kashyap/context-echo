"""Fixed original-split cohorts and authored context interventions; no detector outputs."""
import hashlib
from pathlib import Path
import numpy as np
from sklearn.preprocessing import QuantileTransformer

ROOT=Path(__file__).resolve().parents[1]
DATASETS=['optdigits','pendigits','landsat','pageblocks']
RATES=[0,.05,.1,.2]
MODES=['heldout','siblings']

def cohort(dataset,seed):
    d=np.load(ROOT/f'inputs/{dataset}.npz',allow_pickle=False)
    rng=np.random.default_rng(20261212+1000*seed+DATASETS.index(dataset))
    normals=rng.permutation(np.flatnonzero(d['train_y']==0))
    anomalies=rng.permutation(np.flatnonzero(d['train_y']==1))
    normal_queries=rng.permutation(np.flatnonzero(d['test_y']==0))[:384]
    anomaly_queries=rng.permutation(np.flatnonzero(d['test_y']==1))[:128]
    query=rng.permutation(np.concatenate([normal_queries,anomaly_queries]))
    contexts=[normals[:512],normals[512:1024]]
    pollution=[anomalies[:102],anomalies[102:204]]
    return d,query,contexts,pollution

def intervention(dataset,seed,mode,rate):
    assert mode in MODES and rate in RATES
    d,q,contexts,pollution=cohort(dataset,seed)
    query=d['test_x'][q].copy()
    labels=d['test_y'][q]
    count=int(512*rate)
    outputs=[]; provenance=[]
    targets=np.flatnonzero(labels==1)[:count]
    for bag in (0,1):
        clean=d['train_x'][contexts[bag]].copy()
        changed=clean.copy()
        if count:
            if mode=='heldout':changed[-count:]=d['train_x'][pollution[bag][:count]]
            else:
                # Independent perturbations, same targeted queries: correlated pollution.
                # Distances measured in each clean context's standardized coordinates.
                mean=clean.mean(axis=0);std=clean.std(axis=0,ddof=1)+1e-6
                ctx=(clean-mean)/std;target=(query[targets]-mean)/std
                distance=np.sqrt(((target[:,None,:]-ctx[None,:,:])**2).sum(axis=2)).min(axis=1)
                rng=np.random.default_rng(831000+1000*seed+100*DATASETS.index(dataset)+bag)
                direction=rng.normal(size=target.shape);direction/=np.linalg.norm(direction,axis=1,keepdims=True)
                sibling=target+.5*distance[:,None]*direction
                sibling=np.clip(sibling,ctx.min(axis=0),ctx.max(axis=0))
                changed[-count:]=sibling*std+mean
        outputs.append(changed)
        provenance.append(dict(clean_train_indices=contexts[bag].tolist(),heldout_pollution_indices=pollution[bag][:count].tolist() if mode=='heldout' else [],target_query_positions=targets.tolist() if mode=='siblings' else [],count=count))
    return query,labels,outputs,dict(query_test_indices=q.tolist(),bags=provenance,
        query_original_row_ids=d['test_ids'][q].tolist(),actual_context_pollution=count/512)

def preprocess(context,query):
    # Follow source context-only normalization and dimensional rescaling.
    # Explicit n_quantiles avoids the legacy catch-all warning path at n<1000.
    mean=context.mean(axis=0);std=context.std(axis=0,ddof=1)+1e-6
    both=np.clip((np.concatenate([context,query])-mean)/std,-100,100)
    qt=QuantileTransformer(n_quantiles=min(1000,len(context)),output_distribution='normal',subsample=None,random_state=20261212)
    qt.fit(both[:len(context)])
    both=qt.transform(both)*100/context.shape[1]
    both=np.pad(both,((0,0),(0,100-context.shape[1]))).astype(np.float32)
    assert np.isfinite(both).all()
    return both[:len(context)],both[len(context):]

def array_sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
