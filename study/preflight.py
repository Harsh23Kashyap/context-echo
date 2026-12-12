"""Synthetic-only compatibility check. No real-data labels or accuracy outcomes."""
import json,time
from pathlib import Path
import numpy as np
import torch
from model import load_model,layer_logits
ROOT=Path(__file__).resolve().parents[1]
start=time.time();model=load_model('mps')
rng=np.random.default_rng(20261212)
context=rng.normal(size=(512,100)).astype(np.float32)
queries=rng.normal(size=(512,100)).astype(np.float32)
with torch.inference_mode():
    partial=layer_logits(model,context,queries,'mps')
    full=model(torch.from_numpy(context).unsqueeze(1).to('mps'),None,torch.from_numpy(queries).unsqueeze(1).to('mps')).squeeze(1).cpu().numpy()
error=float(np.max(np.abs(partial[-1]-full)))
assert error <= 1e-5,error
assert partial.shape==(10,512,2) and np.isfinite(partial).all()
result=dict(status='pass',scope='Synthetic Gaussian inputs only, no labels or empirical test outcomes',
            shape=list(partial.shape),max_final_layer_error=error,parameters=sum(p.numel() for p in model.parameters()),
            checkpoint_load='weights_only=True; strict state match',torch=torch.__version__,device='mps',elapsed_seconds=time.time()-start)
(ROOT/'sources/synthetic-preflight.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
