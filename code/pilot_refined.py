import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('OMP_NUM_THREADS','2')
from pathlib import Path
import json,numpy as np
from retrieval import *
ROOT=Path(__file__).resolve().parents[1]
out=[]
for name in ['pendigits','letter','drybean','satimage','optdigits','sensorless']:
    parts=load_split(ROOT/'data'/f'{name}.npz',cap_train=3000,cap_val=600,cap_test=1000)
    for regime in ['hetero','0.5']:
        arr,masks,_=mask_and_scale(parts,regime,147)
        D,E,S=pair_stats(arr[1],arr[0]);d=arr[0].shape[1]
        q=masks[1].sum(1)[:,None];ytr=parts[0][1];yv=parts[1][1];C=int(ytr.max()+1)
        # Feature-frequency weights from observed training memory.
        wf=masks[0].mean(0);sharedw=(masks[1]*wf)@masks[0].T
        fwpen=1-sharedw/wf.sum()
        # An all-shared reference diameter is estimated from training only.
        Z=np.nan_to_num(arr[0],nan=0.)
        raw=np.sqrt(np.where(np.isfinite(D),D,0)*S)
        tD,_,tS=pair_stats(arr[0][:300],arr[0]);dmax=np.sqrt(np.max(np.where(np.isfinite(tD),tD,0)*tS))
        scores={
          'global_support':(D,np.sqrt(np.maximum(1-S/d,0)/np.maximum(S,1)),[0,.01,.03,.1,.3,1]),
          'query_support':(D,np.sqrt(np.maximum(q-S,0)/np.maximum(q*S,1)),[0,.01,.03,.1,.3,1]),
          'query_serfling':(D,np.where(S<q,np.sqrt(np.maximum(q-S+1,0)/np.maximum(q*S,1)),0),[0,.01,.03,.1,.3,1]),
          'fwpd':(raw/max(dmax,1e-8),fwpen,[0,.1,.3,.5,.7,.9]),
        }
        row={'dataset':name,'regime':regime,'results':{}}
        for mode,(base,pen,lams) in scores.items():
            best=None
            for lam in lams:
                score=(1-lam)*base+lam*pen if mode=='fwpd' else base+lam*pen
                score[S==0]=np.inf
                for k in [3,7,15,31]:
                    pp,ix=probabilities(score,ytr,k,C)
                    acc=float((pp.argmax(1)==yv).mean())
                    key=(acc,-lam,-k)
                    if best is None or key>best[0]:best=(key,{'accuracy':acc,'lambda':lam,'k':k})
            row['results'][mode]=best[1]
        print(json.dumps(row),flush=True);out.append(row)
        (ROOT/'results'/'pilot_refined_validation_only.json').write_text(json.dumps(out,indent=2))
