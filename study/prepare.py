"""Freeze every input identity and transformed-array hash before model outcomes."""
import json,hashlib
from pathlib import Path
import numpy as np
from cohort import DATASETS,RATES,MODES,intervention,preprocess,array_sha
ROOT=Path(__file__).resolve().parents[1]
rows=[]
for name in DATASETS:
 for seed in range(8):
  for mode in MODES:
   for rate in RATES:
    query,labels,contexts,provenance=intervention(name,seed,mode,rate)
    assert len(query)==512 and int(labels.sum())==128
    bags=[]
    for bag,ctx in enumerate(contexts):
     c,q=preprocess(ctx,query)
     bags.append(dict(context_sha256=array_sha(c),query_sha256=array_sha(q)))
    rows.append(dict(dataset=name,seed=seed,mode=mode,nominal_rate=rate,bags=bags,
                     labels_sha256=array_sha(labels),provenance=provenance))
out=ROOT/'inputs/cohort-manifest.json'
if out.exists():raise RuntimeError('Cohort manifest already exists; no overwrite.')
out.write_text(json.dumps(rows,separators=(',',':'))+'\n')
print(len(rows),'cohort identities and preprocessing hashes frozen; no detector outputs.')
