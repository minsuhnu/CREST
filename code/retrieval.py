"""Observed-subspace retrieval. All absent entries are represented by NaN."""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score

def load_split(path, cap_train=4000, cap_val=600, cap_test=1500, seed=407):
    a=np.load(path, allow_pickle=False)
    X=a['X']; y=a['y']; split=a['official_split']
    # Keep a single representative of each identical feature vector. This also
    # prevents exact duplicates from crossing newly constructed partitions.
    _, keep=np.unique(X,axis=0,return_index=True)
    keep=np.sort(keep)
    if np.any(split==2):
        tr=keep[split[keep]==0]; te=keep[split[keep]==2]
        # A repeated feature row shared by official splits retains its earliest
        # representative and therefore cannot leak between those splits.
    else:
        tr,te=train_test_split(keep,test_size=.25,stratify=y[keep],random_state=seed)
    tr,va=train_test_split(tr,test_size=.20,stratify=y[tr],random_state=seed+1)
    def cap(ids,n):
        if len(ids)<=n:return ids
        return train_test_split(ids,train_size=n,stratify=y[ids],random_state=seed+2)[0]
    tr,va,te=cap(tr,cap_train),cap(va,cap_val),cap(te,cap_test)
    return [(X[i].astype(np.float32),y[i],i) for i in [tr,va,te]]

def mask_and_scale(parts, regime, seed):
    rng=np.random.default_rng(seed)
    masked=[]; masks=[]
    for X,y,ids in parts:
        if regime=='hetero':
            rates=rng.choice([.15,.75],size=(len(X),1))
        elif regime=='block':
            rates=.50
        else: rates=float(regime)
        M=rng.random(X.shape)>=rates
        if regime=='block':
            # Contiguous feature blocks, uniformly placed, each covering half.
            M=np.ones_like(X,dtype=bool);d=X.shape[1]
            for i,start in enumerate(rng.integers(0,d,len(X))):
                M[i,(start+np.arange(d//2))%d]=False
        Z=X.copy();Z[~M]=np.nan;masked.append(Z);masks.append(M)
    # Only observed training cells fit scaling parameters.
    low=np.nanquantile(masked[0],.01,axis=0)
    high=np.nanquantile(masked[0],.99,axis=0)
    scale=np.maximum(high-low,1e-6)
    out=[np.clip((Z-low)/scale,0,1).astype(np.float32) for Z in masked]
    return out,masks,{'low':low,'high':high}

def pair_stats(Q,T,batch=192):
    """Pairwise mean squared discrepancy and estimated sampling s.e.

    Mean is the nan-Euclidean squared distance divided by d. Fourth moments
    yield the across-coordinate variance without a Q x T x d tensor.
    """
    d=T.shape[1];MT=np.isfinite(T).astype(np.float64)
    B=np.nan_to_num(T,nan=0.).astype(np.float64)
    B2=B*B;B3=B2*B;B4=B2*B2
    D=np.empty((len(Q),len(T)),np.float32)
    E=np.empty_like(D);S=np.empty_like(D)
    for start in range(0,len(Q),batch):
        A=np.nan_to_num(Q[start:start+batch],nan=0.).astype(np.float64)
        MA=np.isfinite(Q[start:start+batch]).astype(np.float64)
        A2=A*A;A3=A2*A;A4=A2*A2
        s=np.rint(MA@MT.T)
        n=np.maximum(s,1)
        second=np.maximum(A2@MT.T+MA@B2.T-2*A@B.T,0)
        fourth=np.maximum(A4@MT.T+MA@B4.T-4*A3@B.T-4*A@B3.T+6*A2@B2.T,0)
        mean=second/n
        var=np.maximum((fourth-second*second/n)/np.maximum(s-1,1),0)
        var[s==1]=d/(4*max(d-1,1))
        se=np.sqrt(np.maximum(1-s/d,0)*var/n)
        mean[s==0]=np.inf;se[s==0]=0
        sl=slice(start,start+len(A));D[sl]=mean;E[sl]=se;S[sl]=s
    return D,E,S

def probabilities(score,y,k,classes,prior=None):
    k=min(k,len(y));ix=np.argpartition(score,k-1,axis=1)[:,:k]
    dist=np.take_along_axis(score,ix,axis=1)
    weights=np.where(np.isfinite(dist),1/np.sqrt(np.maximum(dist,1e-8)),0.)
    out=np.zeros((len(score),classes),np.float64)
    rr=np.repeat(np.arange(len(score)),k)
    np.add.at(out,(rr,y[ix].ravel()),weights.ravel())
    den=out.sum(1,keepdims=True)
    if prior is None:prior=np.bincount(y,minlength=classes)/len(y)
    out=np.divide(out,den,out=np.tile(prior,(len(score),1)),where=den>0)
    return out,ix

def metrics(y,p):
    pred=p.argmax(1)
    return {'accuracy':float(accuracy_score(y,pred)),
            'macro_f1':float(f1_score(y,pred,average='macro',zero_division=0)),
            'balanced_accuracy':float(balanced_accuracy_score(y,pred))}

def tune_scores(D,E,S,ytr,yval,grid=(0,.25,.5,1,2,4),ks=(3,7,15,31),mode='variance',d=None):
    C=int(max(ytr.max(),yval.max())+1)
    trials=[];best=None
    for lam in grid:
        if mode=='variance':penalty=E
        elif mode=='count':
            if d is None:raise ValueError('count score requires original dimension d')
            penalty=np.sqrt(np.maximum(1-S/d,0)/np.maximum(S,1))
        else:raise ValueError(mode)
        score=D+lam*penalty
        for k in ks:
            p,ix=probabilities(score,ytr,k,C)
            m=metrics(yval,p)
            row={'lambda':lam,'k':k,**m};trials.append(row)
            key=(m['accuracy'],-lam,-k)
            if best is None or key>best[0]:best=(key,row)
    return best[1],trials
