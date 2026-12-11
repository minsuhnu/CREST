"""Frozen-anchor memory-expansion study for incomplete-data retrieval.

Validation selects parameters once at core512 + lowcoverage512. Subsequent
memory sizes reuse those parameters. Test outcomes are evaluated only after
the selected parameters have been written to a frozen JSON record.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from retrieval import pair_stats, probabilities, metrics

ROOT = Path(__file__).resolve().parents[1]
ADDITIONS = [0,256,512,1024,2048,4096,8192]
LAMBDA_GRID = [0.,.01,.03,.1,.3,1.]
ALPHA_GRID = [0.,.1,.3,.5,.7,.9]
KS = [3,7,15,31,63]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def proportional_order(ids, y, seed=407):
    """Nested random within-class order, with proportional class interleaving."""
    rng = np.random.default_rng(seed)
    values=[]; priorities=[]
    for label in np.unique(y[ids]):
        group=ids[y[ids] == label].copy()
        rng.shuffle(group)
        values.extend(group.tolist())
        priorities.extend(((np.arange(len(group))+rng.random())/len(group)).tolist())
    return np.asarray(values,dtype=np.int64)[np.argsort(priorities,kind='stable')]


def partition(name):
    path = ROOT/'data'/f'{name}.npz'
    source=np.load(path,allow_pickle=False)
    X,y,split=source['X'],source['y'],source['official_split']
    _,keep=np.unique(X,axis=0,return_index=True)
    keep=np.sort(keep)
    if np.any(split==2):
        pool=keep[split[keep]==0]
        test=keep[split[keep]==2]
        if len(test)>1500:
            test=train_test_split(test,train_size=1500,stratify=y[test],random_state=409)[0]
    else:
        pool,test=train_test_split(keep,test_size=1500,stratify=y[keep],random_state=409)
    pool,val=train_test_split(pool,test_size=600,stratify=y[pool],random_state=408)
    pool,scaler=train_test_split(pool,test_size=256,stratify=y[pool],random_state=410)
    order=proportional_order(pool,y,407)
    core=order[:512]
    low=order[512:512+8192]
    actual_additions=sorted(set(min(n,len(low)) for n in ADDITIONS))
    assert 512 in actual_additions
    index=dict(scaler=scaler,core=core,low_pool=low,val=val,test=test)
    metadata=dict(dataset=name,source_path=str(path),source_sha256=digest(path),
                  source_rows=len(X),deduplicated_rows=len(keep),features=X.shape[1],
                  classes=int(y.max()+1),core_count=512,scaler_count=256,
                  validation_count=len(val),test_count=len(test),
                  low_pool_count=len(low),requested_additions=ADDITIONS,
                  actual_additions=actual_additions,
                  partition_seed=407,validation_seed=408,test_seed=409,scaler_seed=410,
                  memory_order='random within class and proportional class interleaving',
                  original_official_test=bool(np.any(split==2)))
    return X,y,index,metadata


def apply_mask(X,rate,seed):
    observed=np.random.default_rng(seed).random(X.shape)>=rate
    result=X.copy()
    result[~observed]=np.nan
    return result,observed


def prepare_masked(X,idx,seed):
    scaler,_=apply_mask(X[idx['scaler']],.15,seed+11000)
    low=np.nanquantile(scaler,.01,axis=0)
    high=np.nanquantile(scaler,.99,axis=0)
    if not np.isfinite(low).all() or not np.isfinite(high).all():
        raise ValueError('Independent scaler has an entirely missing feature')
    scale=np.maximum(high-low,1e-6)
    def transform(a):
        return np.clip((a-low)/scale,0,1).astype(np.float32)
    core,_=apply_mask(X[idx['core']],.10,seed+22000)
    additions,_=apply_mask(X[idx['low_pool']],.80,seed+33000)
    val,_=apply_mask(X[idx['val']],.40,seed+44000)
    test,_=apply_mask(X[idx['test']],.40,seed+55000)
    memory=transform(np.concatenate([core,additions]))
    return memory,transform(val),transform(test),transform,low,high


def prefix_diameters(memory,ns,batch=128):
    """Exact largest pairwise observed-coordinate Euclidean distance, training only."""
    B=np.nan_to_num(memory,nan=0.).astype(np.float64)
    M=np.isfinite(memory).astype(np.float64)
    B2=B*B
    maxima={n:0. for n in ns}
    for start in range(0,len(memory),batch):
        end=min(start+batch,len(memory))
        sq=np.maximum(B2[start:end]@M.T+M[start:end]@B2.T-2*B[start:end]@B.T,0)
        for n in ns:
            if start<n:
                maxima[n]=max(maxima[n],float(sq[:min(end,n)-start,:n].max()))
    return {n:max(np.sqrt(v),1e-8) for n,v in maxima.items()}


def score_matrix(method,D,S,d,param,*,fwpen=None,diameter=None,n=None,anchor_n=1024):
    if method=='partial':
        score=D.copy()
    elif method in ('crest','crest_logn'):
        lam=param
        if method=='crest_logn':
            lam*=np.sqrt(np.log(2*n)/np.log(2*anchor_n))
        score=D+lam*np.sqrt(np.maximum(d-S,0)/np.maximum(d*S,1))
    elif method=='linear':
        score=D+param*(1-S/d)
    elif method=='fwpd':
        raw=np.sqrt(np.where(np.isfinite(D),D,0)*S)
        # probabilities() applies inverse sqrt(score). Squaring therefore
        # gives the conventional inverse FWPD distance, not its square root.
        score=((1-param)*raw/diameter+param*fwpen)**2
    else:
        raise ValueError(method)
    # FWPD is defined without shared features: observed distance is zero,
    # feature-weight penalty is one, hence its distance is alpha. The
    # observed-subspace estimators instead have no estimate at zero overlap.
    if method!='fwpd':
        score[S==0]=np.inf
    return score


def fwpd_penalty(Q,memory):
    MQ=np.isfinite(Q).astype(np.float32)
    MM=np.isfinite(memory).astype(np.float32)
    weights=MM.mean(0)
    return 1-(MQ*weights)@MM.T/max(float(weights.sum()),1e-8)


def tune(method,D,S,d,ytrain,yval,fwpen,diameter):
    grid=[0.] if method=='partial' else ALPHA_GRID if method=='fwpd' else LAMBDA_GRID
    trials=[];best=None
    C=int(ytrain.max()+1)
    for param in grid:
        score=score_matrix(method,D,S,d,param,fwpen=fwpen,diameter=diameter,n=1024)
        for k in KS:
            p,_=probabilities(score,ytrain,k,C)
            evaluated=metrics(yval,p)
            trial={'parameter':param,'k':k,**evaluated}
            trials.append(trial)
            key=(evaluated['accuracy'],-param,-k)
            if best is None or key>best[0]:best=(key,trial)
    return best[1],trials


def clean_distances(Q,T,batch=256):
    result=np.empty((len(Q),len(T)),np.float32)
    B=T.astype(np.float64)
    b2=(B*B).sum(1)
    for start in range(0,len(Q),batch):
        A=Q[start:start+batch].astype(np.float64)
        sq=np.maximum((A*A).sum(1)[:,None]+b2[None,:]-2*A@B.T,0)/Q.shape[1]
        result[start:start+len(A)]=sq
    return result


def mechanism(selected,score,S,clean,yq,ym,core_n=512):
    selected_scores=np.take_along_axis(score,selected,axis=1)
    valid=np.isfinite(selected_scores)
    denom=valid.sum(1)
    def avg(a):
        return np.divide(np.where(valid,a,0).sum(1),denom,
                         out=np.full(len(selected),np.nan),where=denom>0)
    overlap=avg(np.take_along_axis(S,selected,axis=1))
    purity=avg(ym[selected]==yq[:,None])
    clean_mse=avg(np.take_along_axis(clean,selected,axis=1))
    lowfraction=avg(selected>=core_n)
    return {'neighbor_overlap_mean':overlap,'neighbor_label_purity':purity,
            'neighbor_clean_mse':clean_mse,'neighbor_lowcoverage_fraction':lowfraction,
            'valid_neighbor_count':denom}


def run_dataset(name,seeds):
    X,y,idx,meta=partition(name)
    ns=[512+a for a in meta['actual_additions']]
    memory_ids=np.concatenate([idx['core'],idx['low_pool']])
    ym=y[memory_ids];yv=y[idx['val']];yt=y[idx['test']]
    all_y=np.concatenate([yv,yt]);nv=len(yv);d=X.shape[1];C=int(y.max()+1)
    rows=[]
    outdir=ROOT/'results';outdir.mkdir(exist_ok=True)
    indices_path=outdir/f'expansion_{name}_indices.npz'
    np.savez_compressed(indices_path,**idx,memory_order=memory_ids)
    meta['indices_file']=str(indices_path)
    meta['indices_sha256']=digest(indices_path)
    for seed in seeds:
        started=time.perf_counter()
        memory,val,test,transform,scale_low,scale_high=prepare_masked(X,idx,seed)
        diameters=prefix_diameters(memory,ns)
        Da,_,Sa=pair_stats(val,memory[:1024])
        fwpa=fwpd_penalty(val,memory[:1024])
        frozen={};trials={}
        for method in ['partial','crest','linear','fwpd']:
            frozen[method],trials[method]=tune(method,Da,Sa,d,ym[:1024],yv,fwpa,diameters[1024])
        frozen['crest_logn']=dict(frozen['crest'])
        freeze_record={**meta,'seed':seed,'anchor_total_memory':1024,
                       'mask_seed_offsets':{'scaler':11000,'core':22000,'additions':33000,'val':44000,'test':55000},
                       'missing_rates':{'scaler':.15,'core':.10,'additions':.80,'queries':.40},
                       'frozen_parameters':frozen,'validation_trials':trials,
                       'test_predictions_computed_at_freeze':False,
                       'tuning_rule':'maximize validation accuracy, ties prefer lower parameter then lower k',
                       'fwpd_normalizer':'exact observed-coordinate training-pair diameter, recomputed for each memory prefix',
                       'fwpd_feature_weights':'observed feature frequencies in the current memory prefix',
                       'zero_overlap':'FWPD distance=alpha; partial/CREST/linear have infinite score; training prior only when no finite neighbor exists',
                       'scale_low':scale_low.tolist(),'scale_high':scale_high.tolist()}
        freeze_path=outdir/f'expansion_{name}_{seed}_frozen.json'
        freeze_path.write_text(json.dumps(freeze_record,indent=2))
        # The test set is first used below, after the tuning record is saved.
        queries=np.concatenate([val,test])
        D,E,S=pair_stats(queries,memory);del E,Da,Sa,fwpa
        clean=clean_distances(transform(X[np.concatenate([idx['val'],idx['test']])]),
                              transform(X[memory_ids]))
        arrays={'val_ids':idx['val'],'test_ids':idx['test'],'val_y':yv,'test_y':yt,
                'memory_order':memory_ids,'scale_low':scale_low,'scale_high':scale_high}
        seed_rows=[]
        for n in ns:
            fwpen=fwpd_penalty(queries,memory[:n])
            for method,config in frozen.items():
                score=score_matrix(method,D[:,:n],S[:,:n],d,config['parameter'],
                                   fwpen=fwpen,diameter=diameters[n],n=n)
                p,selected=probabilities(score,ym[:n],config['k'],C)
                diagnostics=mechanism(selected,score,S[:,:n],clean[:,:n],all_y,ym[:n])
                prefix=f'{method}_N{n}'
                arrays[prefix+'_val_proba']=p[:nv].astype(np.float32)
                arrays[prefix+'_test_proba']=p[nv:].astype(np.float32)
                arrays[prefix+'_val_prediction']=p[:nv].argmax(1).astype(np.int32)
                arrays[prefix+'_test_prediction']=p[nv:].argmax(1).astype(np.int32)
                row={'dataset':name,'seed':seed,'method':method,'memory_n':n,
                     'lowcoverage_added':n-512,'frozen_parameter':config['parameter'],'frozen_k':config['k'],
                     'effective_parameter':config['parameter']*np.sqrt(np.log(2*n)/np.log(2048)) if method=='crest_logn' else config['parameter'],
                     'fwpd_diameter':diameters[n],
                     'validation':metrics(yv,p[:nv]),'test':metrics(yt,p[nv:]),
                     'diagnostics':{}}
                for key,values in diagnostics.items():
                    arrays[prefix+'_'+key]=values.astype(np.float32)
                    row['diagnostics'][key]={
                        'validation_mean':float(np.nanmean(values[:nv])),
                        'test_mean':float(np.nanmean(values[nv:]))}
                seed_rows.append(row)
            print(name,seed,n,{r['method']:round(r['test']['accuracy'],4) for r in seed_rows[-len(frozen):]},flush=True)
        predictions_path=outdir/f'expansion_{name}_{seed}_predictions.npz'
        np.savez_compressed(predictions_path,**arrays)
        seed_record={**meta,'seed':seed,'frozen_parameters':frozen,
                     'freeze_record_file':str(freeze_path),'freeze_record_sha256':digest(freeze_path),
                     'predictions_file':str(predictions_path),'predictions_sha256':digest(predictions_path),
                     'elapsed_seconds':time.perf_counter()-started,'sweep':seed_rows}
        (outdir/f'expansion_{name}_{seed}.json').write_text(json.dumps(seed_record,indent=2))
        rows.append(seed_record)
        (outdir/f'expansion_{name}.json').write_text(json.dumps(rows,indent=2))
        print('COMPLETED',name,seed,round(seed_record['elapsed_seconds'],2),flush=True)
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--datasets',nargs='+',default=['letter','sensorless','pendigits'])
    parser.add_argument('--seeds',nargs='+',type=int,default=[1801,1802,1803])
    args=parser.parse_args()
    with threadpool_limits(limits=2):
        for name in args.datasets:
            run_dataset(name,args.seeds)


if __name__=='__main__':main()
