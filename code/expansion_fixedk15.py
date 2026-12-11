"""Post-hoc neighbor-mechanism audit; fixed k=15, no parameter retuning."""
from pathlib import Path
import json
import numpy as np
from threadpoolctl import threadpool_limits

from expansion import (ROOT,partition,prepare_masked,fwpd_penalty,score_matrix,
                       clean_distances,mechanism,pair_stats)


def main():
    results={'purpose':'post-hoc mechanism diagnostic at largest memory; no model changes or retuning',
             'fixed_k':15,'excluded_queries':'zero observed features',
             'parameters':'frozen validation-selected lambda/alpha from the expansion anchor',
             'datasets':{}}
    for name in ['letter','pendigits','sensorless']:
        X,y,idx,meta=partition(name)
        archived=np.load(ROOT/'results'/f'expansion_{name}_indices.npz')
        for key in idx:assert np.array_equal(idx[key],archived[key])
        ids=np.concatenate([idx['core'],idx['low_pool']]);n=len(ids);nv=len(idx['val'])
        query_ids=np.concatenate([idx['val'],idx['test']]);yq=y[query_ids];ym=y[ids]
        runs=[]
        for seed in [1801,1802,1803]:
            frozen=json.loads((ROOT/'results'/f'expansion_{name}_{seed}_frozen.json').read_text())
            saved=json.loads((ROOT/'results'/f'expansion_{name}_{seed}.json').read_text())
            diameter=next(row['fwpd_diameter'] for row in saved['sweep'] if row['memory_n']==n)
            memory,val,test,transform,_,_=prepare_masked(X,idx,seed)
            Q=np.concatenate([val,test]);eligible=np.isfinite(Q).sum(1)>0
            D,E,S=pair_stats(Q,memory);del E
            full=clean_distances(transform(X[query_ids]),transform(X[ids]))
            penalty=fwpd_penalty(Q,memory)
            row={'seed':seed,'memory_n':n,'excluded_q0_val':int((~eligible[:nv]).sum()),
                 'excluded_q0_test':int((~eligible[nv:]).sum()),'methods':{}}
            query_arrays={'query_ids':query_ids,'eligible_query':eligible,'validation_count':np.array(nv)}
            for method in ['partial','crest','fwpd','linear']:
                param=frozen['frozen_parameters'][method]['parameter']
                score=score_matrix(method,D,S,X.shape[1],param,fwpen=penalty,diameter=diameter,n=n)
                selected=np.argpartition(score,14,axis=1)[:,:15]
                values=mechanism(selected,score,S,full,yq,ym)
                record={'frozen_parameter':param,'k':15}
                for subset,sl in [('validation',slice(0,nv)),('test',slice(nv,None))]:
                    mask=eligible[sl]
                    record[subset]={'queries_included':int(mask.sum())}
                    for key,v in values.items():
                        record[subset][key]=float(np.nanmean(v[sl][mask]))
                        query_arrays[method+'_'+key]=v
                row['methods'][method]=record
            np.savez_compressed(ROOT/'results'/f'expansion_fixedk15_{name}_{seed}_queries.npz',**query_arrays)
            runs.append(row)
            print(name,seed,{m:round(v['test']['neighbor_label_purity'],4) for m,v in row['methods'].items()},flush=True)
        summary={}
        for method in ['partial','crest','fwpd','linear']:
            summary[method]={}
            for metric in ['neighbor_overlap_mean','neighbor_label_purity','neighbor_clean_mse','neighbor_lowcoverage_fraction','valid_neighbor_count']:
                vals=np.array([run['methods'][method]['test'][metric] for run in runs])
                summary[method][metric]={'mean':float(vals.mean()),'sd':float(vals.std(ddof=1)),'per_seed':vals.tolist()}
        results['datasets'][name]={'features':X.shape[1],'largest_memory':n,'runs':runs,'test_summary':summary}
        (ROOT/'results'/'expansion_fixedk15_diagnostics.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=2):main()
