"""Aggregate frozen expansion outputs without fitting or tuning any model.

  python code/summarize_expansion.py
  python code/summarize_expansion.py --check --verify-predictions

--check requires exact numeric agreement with the existing summary and does
not overwrite it. --verify-predictions independently recounts saved exact
class predictions, not argmax of the reduced-precision probability arrays.
"""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ['letter','sensorless','pendigits']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize():
    result={
        'protocol':'Parameters tuned once on validation at total memory1024, then frozen over all memory sizes. Three independent masks per fixed partition. All test outcomes retained.',
        'mask_seeds':[1801,1802,1803], 'datasets':{},
        'script_sha256':sha(ROOT/'code/expansion.py'),
        'retrieval_sha256_at_summary':sha(ROOT/'code/retrieval.py'),
    }
    for name in DATASETS:
        runs=json.loads((ROOT/'results'/f'expansion_{name}.json').read_text())
        if [run['seed'] for run in runs] != result['mask_seeds']:
            raise ValueError(f'Unexpected or incomplete seed ordering: {name}')
        groups={}
        for run in runs:
            for row in run['sweep']:
                groups.setdefault((row['memory_n'],row['method']),[]).append(row)
        stats=[]
        for (n,method),rows in groups.items():
            if len(rows)!=3:
                raise ValueError(f'Expected three seeds: {name}, N={n}, {method}')
            values=np.array([row['test']['accuracy'] for row in rows])
            vals=np.array([row['validation']['accuracy'] for row in rows])
            diagnostics={key:float(np.mean([row['diagnostics'][key]['test_mean'] for row in rows]))
                         for key in rows[0]['diagnostics']}
            stats.append({'memory_n':n,'method':method,
                          'test_accuracy_mean':float(values.mean()),
                          'test_accuracy_sd':float(values.std(ddof=1)),
                          'test_accuracy_per_seed':values.tolist(),
                          'validation_accuracy_mean':float(vals.mean()),
                          'diagnostics_test_mean':diagnostics})
        result['datasets'][name]={
            'counts':{key:runs[0][key] for key in ['source_rows','deduplicated_rows','features',
                      'core_count','scaler_count','validation_count','test_count',
                      'low_pool_count','actual_additions']},
            'frozen_parameters':{str(run['seed']):run['frozen_parameters'] for run in runs},
            'sweep_summary':stats,
        }
    return result


def numeric_fields(value,path=''):
    result={}
    if isinstance(value,dict):
        for key,child in value.items():result.update(numeric_fields(child,path+'/'+key))
    elif isinstance(value,list):
        for i,child in enumerate(value):result.update(numeric_fields(child,path+'/'+str(i)))
    elif isinstance(value,(int,float)):
        result[path]=value
    return result


def verify_predictions():
    checked=0;cast_disagreements=0
    for name in DATASETS:
        source=np.load(ROOT/'data'/f'{name}.npz',allow_pickle=False)
        runs=json.loads((ROOT/'results'/f'expansion_{name}.json').read_text())
        for run in runs:
            bundle=np.load(ROOT/'results'/f"expansion_{name}_{run['seed']}_predictions.npz",allow_pickle=False)
            for subset in ['val','test']:
                truth=bundle[subset+'_y']
                if not np.array_equal(truth,source['y'][bundle[subset+'_ids']]):
                    raise AssertionError('Stored labels differ from source row identities')
            for row in run['sweep']:
                prefix=f"{row['method']}_N{row['memory_n']}"
                for subset in ['val','test']:
                    truth=bundle[subset+'_y']
                    prediction=bundle[prefix+f'_{subset}_prediction']
                    probability=bundle[prefix+f'_{subset}_proba']
                    count=probability.shape[1]
                    confusion=np.zeros((count,count),dtype=np.int64)
                    np.add.at(confusion,(truth,prediction),1)
                    tp=confusion.diagonal().astype(float)
                    actual=confusion.sum(1);predicted=confusion.sum(0)
                    both=actual+predicted
                    f1=np.divide(2*tp,both,out=np.zeros(count),where=both>0)
                    recall=np.divide(tp,actual,out=np.zeros(count),where=actual>0)
                    values={'accuracy':float(tp.sum()/len(truth)),
                            'macro_f1':float(f1[both>0].mean()),
                            'balanced_accuracy':float(recall[actual>0].mean())}
                    expected=row['validation' if subset=='val' else 'test']
                    for key,val in values.items():
                        if abs(val-expected[key])>1e-12:
                            raise AssertionError((name,run['seed'],prefix,subset,key,val,expected[key]))
                    if not np.isfinite(probability).all() or np.max(np.abs(probability.sum(1)-1))>1e-5:
                        raise AssertionError('Invalid stored probability array')
                    cast_disagreements+=int((probability.argmax(1)!=prediction).sum())
                    checked+=1
    print(f'Prediction audit passed: {checked} outputs, all three metrics and source row labels verified.')
    print(f'Float32 probability re-argmax disagreements: {cast_disagreements}; saved exact predictions are authoritative.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--verify-predictions',action='store_true')
    args=parser.parse_args()
    if args.verify_predictions:verify_predictions()
    result=summarize();path=ROOT/'results'/'expansion_summary.json'
    if args.check:
        previous=json.loads(path.read_text())
        old=numeric_fields(previous);new=numeric_fields(result)
        if old!=new:
            changes=[key for key in old.keys()|new.keys() if old.get(key)!=new.get(key)]
            raise AssertionError(f'Numeric summary differs at: {changes[:20]}')
        print(f'Exact numeric summary match: {len(old)} fields. Existing summary unchanged.')
    else:
        path.write_text(json.dumps(result,indent=2))
        print(path)


if __name__=='__main__':main()
