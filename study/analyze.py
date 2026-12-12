"""Frozen primary, exact four-dataset bootstrap and all registered secondary comparisons."""
import itertools,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
DATASETS=['optdigits','pendigits','landsat','pageblocks']

def main():
    cells=[json.loads(s) for s in (ROOT/'results/first-cells.jsonl').read_text().splitlines()]
    primary=[c for c in cells if c['mode']=='heldout' and c['nominal_rate']==.2];assert len(primary)==32
    differences=[]
    for dataset in DATASETS:
        rows=[c for c in primary if c['dataset']==dataset]
        differences.append(float(np.mean([c['methods']['agreement']['metrics']['auroc']-c['methods']['pair5']['metrics']['auroc'] for c in rows])))
    bootstrap=[float(np.mean([differences[i] for i in indices])) for indices in itertools.product(range(4),repeat=4)]
    observed=float(np.mean(differences));signflip=[abs(float(np.mean(np.array(differences)*sign))) for sign in itertools.product([-1,1],repeat=4)]
    primary_summary=dict(mode='heldout',nominal_rate=.2,actual_rate=int(512*.2)/512,comparison='agreement minus fixed paired layer5 AUROC',conditions=32,dataset_means=dict(zip(DATASETS,differences)),
        mean=observed,cluster_bootstrap_ci95=np.quantile(bootstrap,[.025,.975]).tolist(),exact_bootstrap_resamples=256,
        two_sided_four_dataset_signflip_p=sum(v>=abs(observed)-1e-15 for v in signflip)/16,
        mean_layer_equivalents=float(np.mean([c['route']['layer_equivalents'] for c in primary])),
        agreement_stops=sum(c['route']['reason']=='agreement' for c in primary),cap_stops=sum(c['route']['reason']=='depth_cap' for c in primary),
        inference_limit='Four selected datasets, two related digit tasks; repeated seeds share data. Logical layer budget is not measured speedup. No general population guarantee.')
    secondary=[]
    for mode in ['heldout','siblings']:
      for rate in [0,.05,.1,.2]:
       rows=[c for c in cells if c['mode']==mode and c['nominal_rate']==rate]
       for method in ['agreement','pair3','pair4','pair5','single5','single10','matched_single']:
        secondary.append(dict(mode=mode,nominal_rate=rate,method=method,conditions=len(rows),
          mean_auroc=float(np.mean([c['methods'][method]['metrics']['auroc'] for c in rows])),
          mean_average_precision=float(np.mean([c['methods'][method]['metrics']['average_precision'] for c in rows])),
          mean_precision_at_102=float(np.mean([c['methods'][method]['metrics']['precision_at_102'] for c in rows])),
          mean_layer_equivalents=float(np.mean([c['methods'][method]['layer_equivalents'] for c in rows]))))
    out=dict(primary=primary_summary,secondary=secondary)
    (ROOT/'results/summary.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(primary_summary,indent=2))

if __name__=='__main__':main()
