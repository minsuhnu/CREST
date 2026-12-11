import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
from pathlib import Path
import json,time
from retrieval import load_split,mask_and_scale,pair_stats,tune_scores
ROOT=Path(__file__).resolve().parents[1]
out=[]
for name in ['pendigits','letter','drybean','satimage','optdigits','sensorless']:
    parts=load_split(ROOT/'data'/f'{name}.npz',cap_train=3000,cap_val=600,cap_test=1000)
    for regime in ['hetero','0.5']:
        t=time.perf_counter();arr,_,_=mask_and_scale(parts,regime,147)
        D,E,S=pair_stats(arr[1],arr[0]);ytr=parts[0][1];yv=parts[1][1]
        base,_=tune_scores(D,E,S,ytr,yv,grid=(0,))
        var,trials=tune_scores(D,E,S,ytr,yv)
        count,ct=tune_scores(D,E,S,ytr,yv,grid=(0,.01,.03,.1,.3,1),mode='count')
        row={'dataset':name,'regime':regime,'baseline':base,'variance':var,'count':count,
             'seconds':time.perf_counter()-t,'trials':trials,'count_trials':ct}
        out.append(row);print(json.dumps({k:v for k,v in row.items() if 'trials' not in k}),flush=True)
        (ROOT/'results').mkdir(exist_ok=True)
        (ROOT/'results'/'pilot_validation_only.json').write_text(json.dumps(out,indent=2))
