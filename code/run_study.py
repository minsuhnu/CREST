"""Frozen CREST study. Pilot development used validation labels only.

Each case is fitted/tuned before its test predictions are evaluated. Inputs,
IDs, parameters, probabilities and summaries are saved for independent review.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
from pathlib import Path
import argparse,hashlib,json,time,platform,warnings
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier,ExtraTreesClassifier
from sklearn.impute import SimpleImputer,KNNImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits
from retrieval import load_split,pair_stats,metrics

ROOT=Path(__file__).resolve().parents[1]
KS=[3,7,15,31,63]
LAM=[0,.01,.03,.1,.3,1]
ALPHA=[0,.1,.3,.5,.7,.9]
METHODS=['partial','crest','linear','query_radius','variance','heom','fwpd']

def get_parts(name):
    parts=load_split(ROOT/'data'/f'{name}.npz',cap_train=3256,cap_val=600,cap_test=1500,seed=407)
    X,y,ids=parts[0]
    m,c=train_test_split(np.arange(len(X)),test_size=256,stratify=y,random_state=619)
    return [(X[m],y[m],ids[m]),parts[1],parts[2]],(X[c],y[c],ids[c])

def draw_mask(shape,regime,rng):
    if regime=='hetero':rates=rng.choice([.15,.75],size=(shape[0],1))
    else:rates=float(regime) if regime!='block' else .5
    M=rng.random(shape)>=rates
    if regime=='block':
        M[:]=True
        for i,start in enumerate(rng.integers(0,shape[1],shape[0])):
            M[i,(start+np.arange(shape[1]//2))%shape[1]]=False
    return M

def prep(parts,cal,regime,seed):
    rng=np.random.default_rng(seed+9911)
    Z=cal[0].copy();Z[rng.random(Z.shape)<.25]=np.nan
    lo=np.nanquantile(Z,.01,axis=0);hi=np.nanquantile(Z,.99,axis=0)
    scale=np.maximum(hi-lo,1e-6)
    clean=[np.clip((p[0]-lo)/scale,0,1).astype(np.float64) for p in parts]
    rng=np.random.default_rng(seed)
    masks=[draw_mask(X.shape,regime,rng) for X in clean]
    arr=[]
    for X,M in zip(clean,masks):
        A=X.copy();A[~M]=np.nan;arr.append(A)
    return arr,masks,clean,lo,hi

def distances(Q,T):
    MT=np.isfinite(T).astype(float);B=np.nan_to_num(T,nan=0.)
    D=np.empty((len(Q),len(T)),np.float32);S=np.empty_like(D)
    for i in range(0,len(Q),192):
        AQ=Q[i:i+192];MA=np.isfinite(AQ).astype(float);A=np.nan_to_num(AQ,nan=0.)
        s=np.rint(MA@MT.T)
        val=np.maximum(A*A@MT.T+MA@(B*B).T-2*A@B.T,0)
        D[i:i+len(A)]=val;S[i:i+len(A)]=s
    return D,S

def vote(score,y,k,C,voting='distance',power=.5):
    ix=np.argpartition(score,k-1,axis=1)[:,:k]
    val=np.take_along_axis(score,ix,axis=1)
    valid=np.isfinite(val)
    w=valid.astype(float) if voting=='uniform' else np.where(valid,1/np.maximum(val,1e-12)**power,0)
    p=np.zeros((len(score),C),float)
    np.add.at(p,(np.repeat(np.arange(len(score)),k),y[ix].ravel()),w.ravel())
    den=p.sum(1,keepdims=True);prior=np.bincount(y,minlength=C)/len(y)
    return np.divide(p,den,out=np.tile(prior,(len(score),1)),where=den>0),ix

def score_for(method,D,E,S,q,d,sharedw,wsum,dmax,param):
    finite=np.where(np.isfinite(D),D,0)
    if method=='partial':out=D.copy();power=.5
    elif method=='crest':out=D+param*np.sqrt(np.maximum(1-S/d,0)/np.maximum(S,1));power=.5
    elif method=='linear':out=D+param*(1-S/d);power=.5
    elif method=='query_radius':out=D+param*np.sqrt(np.maximum(q-S,0)/np.maximum(q*S,1));power=.5
    elif method=='variance':out=D+param*E;power=.5
    elif method=='heom':out=(finite*S+d-S)/d;power=.5
    elif method=='fwpd':
        out=(1-param)*np.sqrt(finite*S)/max(dmax,1e-12)+param*(1-sharedw/wsum);power=1.
    else:raise ValueError(method)
    # FWPD and HEOM are defined at zero overlap. Keep their genuine behavior.
    if method not in ['heom','fwpd']:out[S==0]=np.inf
    return out,power

def search(method,D,E,S,q,d,sharedw,wsum,dmax,ytr,yv):
    params=ALPHA if method=='fwpd' else ([0] if method in ['partial','heom'] else LAM)
    if method=='variance':params=[0,.25,.5,1,2,4]
    C=int(ytr.max()+1);rows=[];best=None
    for param in params:
        score,power=score_for(method,D,E,S,q,d,sharedw,wsum,dmax,param)
        for k in KS:
            for voting in ['distance','uniform']:
                p,_=vote(score,ytr,k,C,voting,power)
                acc=float((p.argmax(1)==yv).mean())
                row={'parameter':param,'k':k,'voting':voting,'accuracy':acc};rows.append(row)
                key=(acc,-param,-k,voting=='distance')
                if best is None or key>best[0]:best=(key,row,p)
    return best[1],best[2],rows

def run_case(name,regime,seed,with_baselines=True):
    dest=ROOT/'results'/'frozen'/name/f'{regime}_{seed}'
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'summary.json').exists():
        old=json.loads((dest/'summary.json').read_text())
        if old.get('format_version')==2:
            print('SKIP',name,regime,seed,flush=True);return
        # Precision correction changes serialization/geometry accounting only.
        # Keep the original output for a transparent deterministic rerun check.
        (dest/'summary_v1_before_precision_correction.json').write_text(json.dumps(old,indent=2))
    start=time.perf_counter();parts,cal=get_parts(name)
    arr,masks,clean,lo,hi=prep(parts,cal,regime,seed)
    Xt,Xv,Xe=arr;yt,yv,ye=[p[1] for p in parts];C=int(yt.max()+1);d=Xt.shape[1]
    freq=masks[0].mean(0);wsum=freq.sum()
    rv,sv=distances(Xt,Xt);dmax=float(np.sqrt(rv.max()));del rv,sv
    dv,ev,sv=pair_stats(Xv,Xt);qv=masks[1].sum(1)[:,None]
    wv=(masks[1]*freq)@masks[0].T
    selections={};valprobs={};grids={};tuning_seconds={}
    for method in METHODS:
        t=time.perf_counter()
        selections[method],valprobs[method],grids[method]=search(method,dv,ev,sv,qv,d,wv,wsum,dmax,yt,yv)
        tuning_seconds[method]=time.perf_counter()-t
    # Fit competing learners on precisely the same incomplete memory.
    models={};training_seconds={}
    if with_baselines:
        hbest=None;hgrid=[]
        for leaves in [15,31,63]:
            for l2 in [0.,1.]:
                t=time.perf_counter()
                h=HistGradientBoostingClassifier(max_iter=150,learning_rate=.1,max_leaf_nodes=leaves,
                    l2_regularization=l2,early_stopping=False,random_state=seed).fit(Xt,yt)
                p=h.predict_proba(Xv);acc=float((p.argmax(1)==yv).mean());elapsed=time.perf_counter()-t
                row={'leaves':leaves,'l2':l2,'accuracy':acc,'seconds':elapsed};hgrid.append(row)
                if hbest is None or (acc,-leaves,-l2)>hbest[0]:hbest=((acc,-leaves,-l2),h,p,row)
        models['hgb']=hbest[1];valprobs['hgb']=hbest[2];selections['hgb']=hbest[3];grids['hgb']=hgrid
        training_seconds['hgb']=sum(x['seconds'] for x in hgrid)
        imp=SimpleImputer(strategy='median',add_indicator=True).fit(Xt)
        A=imp.transform(Xt);V=imp.transform(Xv)
        ebest=None;egrid=[]
        for mf in ['sqrt',1.0]:
            t=time.perf_counter()
            et=ExtraTreesClassifier(n_estimators=200,max_features=mf,n_jobs=2,random_state=seed).fit(A,yt)
            p=et.predict_proba(V);acc=float((p.argmax(1)==yv).mean());elapsed=time.perf_counter()-t
            row={'max_features':mf,'accuracy':acc,'seconds':elapsed};egrid.append(row)
            if ebest is None or acc>ebest[0]:ebest=(acc,et,p,row)
        models['extra_trees']=(imp,ebest[1]);valprobs['extra_trees']=ebest[2];selections['extra_trees']=ebest[3]
        grids['extra_trees']=egrid;training_seconds['extra_trees']=sum(x['seconds'] for x in egrid)
        for imethod in ['mean','knn']:
            t=time.perf_counter()
            imputer=SimpleImputer(strategy='mean') if imethod=='mean' else KNNImputer(n_neighbors=5,weights='distance')
            A=imputer.fit_transform(Xt);V=imputer.transform(Xv)
            best=None;grid=[]
            for k in KS:
                for voting in ['distance','uniform']:
                    model=KNeighborsClassifier(n_neighbors=k,weights=voting,n_jobs=2).fit(A,yt)
                    p=model.predict_proba(V);acc=float((p.argmax(1)==yv).mean())
                    row={'k':k,'voting':voting,'accuracy':acc};grid.append(row)
                    if best is None or (acc,-k,voting=='distance')>best[0]:best=((acc,-k,voting=='distance'),model,p,row)
            mname=imethod+'_impute';models[mname]=(imputer,best[1]);valprobs[mname]=best[2];selections[mname]=best[3];grids[mname]=grid
            training_seconds[mname]=time.perf_counter()-t
        # Drop-in integration: tune a single convex mixing weight on validation.
        # Apply this identically to partial, FWPD and CREST retrieval controls.
        for local in ['partial','fwpd','crest']:
            mname=local+'_hgb';best=None
            for alpha in [0,.25,.5,.75,1]:
                p=alpha*valprobs[local]+(1-alpha)*valprobs['hgb']
                acc=float((p.argmax(1)==yv).mean())
                if best is None or (acc,-alpha)>best[0]:best=((acc,-alpha),alpha,p)
            selections[mname]={'retrieval_weight':best[1],'accuracy':best[0][0]};valprobs[mname]=best[2]
    # This is the boundary: all test outputs below use frozen selections.
    (dest/'selected_before_test.json').write_text(json.dumps(selections,indent=2))
    (dest/'validation_grid.json').write_text(json.dumps(grids,indent=2))
    del dv,ev,sv,wv
    t=time.perf_counter();de,ee,se=pair_stats(Xe,Xt);pair_seconds=time.perf_counter()-t
    qe=masks[2].sum(1)[:,None];we=(masks[2]*freq)@masks[0].T
    diag_valid=qe[:,0]>0
    truth=np.maximum((clean[2]**2).sum(1)[:,None]+(clean[0]**2).sum(1)[None,:]-2*clean[2]@clean[0].T,0)/d
    oracleix=np.argpartition(truth,14,axis=1)[:,:15]
    result={};testprobs={};neighbors={};predict_seconds={}
    for method in METHODS:
        t=time.perf_counter();cfg=selections[method]
        score,power=score_for(method,de,ee,se,qe,d,we,wsum,dmax,cfg['parameter'])
        p,ix=vote(score,yt,cfg['k'],C,cfg['voting'],power);testprobs[method]=p
        _,ix15=vote(score,yt,15,C,cfg['voting'],power);neighbors[method]=ix15
        predict_seconds[method]=time.perf_counter()-t
        pur=float((yt[ix15[diag_valid]]==ye[diag_valid,None]).mean())
        recall=np.mean([len(set(a)&set(b))/15 for a,b in zip(ix15[diag_valid],oracleix[diag_valid])])
        result[method]={**metrics(ye,p),'neighbor_purity_k15':pur,
            'true_distance_k15':float(np.take_along_axis(truth,ix15,axis=1)[diag_valid].mean()),
            'oracle_recall_k15':float(recall),
            'mean_overlap_k15':float(np.take_along_axis(se,ix15,axis=1)[diag_valid].mean()),
            'mean_shared_fraction_k15':float(np.take_along_axis(se,ix15,axis=1)[diag_valid].mean()/d)}
    if with_baselines:
        for method,obj in models.items():
            t=time.perf_counter()
            p=obj.predict_proba(Xe) if method=='hgb' else obj[1].predict_proba(obj[0].transform(Xe))
            testprobs[method]=p;result[method]=metrics(ye,p);predict_seconds[method]=time.perf_counter()-t
        for local in ['partial','fwpd','crest']:
            mname=local+'_hgb';a=selections[mname]['retrieval_weight']
            p=a*testprobs[local]+(1-a)*testprobs['hgb'];testprobs[mname]=p;result[mname]=metrics(ye,p)
    for method,p in testprobs.items():
        result[method]['log_loss']=float(log_loss(ye,p,labels=np.arange(C)))
    info={'format_version':2,'dataset':name,'regime':regime,'seed':seed,'counts':{'train':len(yt),'validation':len(yv),'test':len(ye),'scaler':256,'features':d,'classes':C},
          'test_metrics':result,'selected':selections,'training_seconds':training_seconds,
          'tuning_seconds':tuning_seconds,'test_prediction_seconds':predict_seconds,'test_pair_stats_seconds':pair_seconds,
          'all_missing_test_queries':int((qe==0).sum()),'geometry_diagnostic_query_count':int(diag_valid.sum()),'total_seconds':time.perf_counter()-start}
    np.savez_compressed(dest/'predictions.npz',truth=ye,**testprobs,
        **{'predicted__'+k:v.argmax(1) for k,v in testprobs.items()})
    np.savez_compressed(dest/'split_and_masks.npz',train_ids=parts[0][2],validation_ids=parts[1][2],test_ids=parts[2][2],
        scaler_ids=cal[2],mask_train=masks[0],mask_validation=masks[1],mask_test=masks[2],scale_low=lo,scale_high=hi)
    np.savez_compressed(dest/'neighbors_k15.npz',**neighbors)
    (dest/'summary.json').write_text(json.dumps(info,indent=2))
    print(json.dumps({'dataset':name,'regime':regime,'seed':seed,'seconds':round(info['total_seconds'],2),
          'accuracy':{k:round(v['accuracy'],4) for k,v in result.items()}}),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--datasets',nargs='+',required=True)
    ap.add_argument('--regimes',nargs='+',default=['hetero']);ap.add_argument('--seeds',nargs='+',type=int,default=[1701,1702,1703,1704,1705])
    ap.add_argument('--retrieval-only',action='store_true');args=ap.parse_args()
    with threadpool_limits(limits=2):
        for name in args.datasets:
            for regime in args.regimes:
                for seed in args.seeds:run_case(name,regime,seed,not args.retrieval_only)
