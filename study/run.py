"""First saved pretrained-model layer sweep; no training, label-based routing or overwrite."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import json,hashlib,time,platform,sys
from pathlib import Path
import numpy as np
import torch
from model import load_model,layer_logits
from cohort import intervention,preprocess,array_sha
from policies import evaluate
ROOT=Path(__file__).resolve().parents[1]

def save(name,obj):(ROOT/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def main():
    first=ROOT/'results/first-cells.jsonl'
    if first.exists():raise RuntimeError('First outputs exist; refuse overwrite.')
    for name,sha in json.loads((ROOT/'FREEZE.json').read_text())['sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==sha,name
    source=json.loads((ROOT/'inputs/upstream-files.json').read_text())
    for name,sha in source['sha256'].items():assert hashlib.sha256((ROOT/'sources/outformer-code'/name).read_bytes()).hexdigest()==sha,name
    torch.manual_seed(20261212);torch.set_num_threads(1)
    model=load_model('mps');start=time.time();n=0;original_checks=[]
    conditions=json.loads((ROOT/'inputs/cohort-manifest.json').read_text())
    (ROOT/'results/logits').mkdir(exist_ok=True)
    with first.open('x') as f:
        for c in conditions:
            name,seed,mode,rate=c['dataset'],c['seed'],c['mode'],c['nominal_rate']
            query,labels,contexts,provenance=intervention(name,seed,mode,rate)
            assert provenance==c['provenance'] and array_sha(labels)==c['labels_sha256']
            logits=[]
            for bag,context in enumerate(contexts):
                ctx,q=preprocess(context,query)
                assert array_sha(ctx)==c['bags'][bag]['context_sha256'] and array_sha(q)==c['bags'][bag]['query_sha256']
                values=layer_logits(model,ctx,q,'mps');assert values.shape==(10,512,2) and np.isfinite(values).all()
                logits.append(values)
                if bag==0 and mode=='heldout' and rate==0:
                    with torch.inference_mode():
                        direct=model(torch.from_numpy(ctx).unsqueeze(1).to('mps'),None,torch.from_numpy(q).unsqueeze(1).to('mps')).squeeze(1).cpu().numpy()
                    error=float(np.max(np.abs(direct-values[-1])))
                    assert error<=1e-5,error
                    original_checks.append(dict(dataset=name,seed=seed,max_error=error))
            tag=f'{name}-{seed}-{mode}-{round(100*rate)}'
            filename=f'results/logits/{tag}.npz'
            np.savez_compressed(ROOT/filename,a=logits[0],b=logits[1],labels=labels,row_ids=np.array(provenance['query_original_row_ids']))
            evidence=evaluate(labels,*logits,provenance['query_original_row_ids'])
            cell=dict(dataset=name,seed=seed,mode=mode,nominal_rate=rate,actual_context_pollution=provenance['actual_context_pollution'],logits_file=filename,
                logits_sha256=hashlib.sha256((ROOT/filename).read_bytes()).hexdigest(),**evidence)
            f.write(json.dumps(cell,allow_nan=False)+'\n');f.flush();n+=1
            save('results/progress.json',dict(status='running',complete=n,total=256,condition=tag))
            if n%8==0:print(f'{n}/256 conditions complete',flush=True)
    save('results/original-forward-checks.json',original_checks)
    save('results/terminal.json',dict(status='complete',conditions=n,context_forward_sweeps=512,layer_head_outputs=5120,original_forward_checks=len(original_checks),elapsed_seconds=time.time()-start,
         environment=dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,platform=platform.platform(),device='mps'),cost_scope='All10 layers were collected for research; routing layer-equivalents are a logical policy cost, not measured deployment speedup.'))
    print('Terminal complete',n,flush=True)

if __name__=='__main__':main()
