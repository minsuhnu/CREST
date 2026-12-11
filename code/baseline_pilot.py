"""Validation-only baseline pilot. Never predict or inspect test outcomes."""
from pathlib import Path
import json
import time
import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits

from retrieval import load_split, mask_and_scale, metrics

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ['pendigits','letter','drybean','satimage','optdigits','sensorless']
REGIMES = ['hetero', '0.5']
OUTPUT = ROOT/'results'/'baseline_pilot_validation_only.json'
OUTPUT.parent.mkdir(parents=True, exist_ok=True)


def main():
    results = {
        'purpose': 'exploratory validation-only baseline pilot',
        'test_predictions_computed': False,
        'split_seed': 407, 'mask_seed': 147,
        'cap_train':3000, 'cap_val':600, 'cap_test':1000,
        'threads':2, 'datasets':{},
    }
    for name in DATASETS:
        # Loading split indices does not inspect test predictions or scores.
        parts = load_split(ROOT/'data'/f'{name}.npz', cap_train=3000,
                           cap_val=600, cap_test=1000, seed=407)
        Xtrain,ytrain,_ = parts[0]
        Xval,yval,_ = parts[1]
        results['datasets'][name] = {}
        for regime in REGIMES:
            masked,_,_ = mask_and_scale(parts[:2], regime, 147)
            train, val = masked
            rows=[]
            def evaluate(model, train_data, val_data, params):
                start=time.perf_counter()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    with threadpool_limits(limits=2):
                        model.fit(train_data,ytrain)
                        probs=model.predict_proba(val_data)
                row={'method':type(model).__name__,'params':params,
                     **metrics(yval,probs),
                     'fit_plus_validation_seconds':time.perf_counter()-start,
                     'warnings':[str(w.message) for w in caught]}
                rows.append(row)
                print(name,regime,row,flush=True)
            for leaves in [15,31]:
                params=dict(max_iter=150,max_leaf_nodes=leaves,l2_regularization=1.,
                            learning_rate=.1,random_state=407,early_stopping=False)
                evaluate(HistGradientBoostingClassifier(**params),train,val,params)
            imputer=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)
            imputed=imputer.fit_transform(train);imputed_val=imputer.transform(val)
            params=dict(n_estimators=200,max_features=1.0,random_state=407,n_jobs=2)
            evaluate(ExtraTreesClassifier(**params),imputed,imputed_val,
                     {**params,'preprocess':'observed-train median imputation + missing indicators'})
            params=dict(C=1.,max_iter=1000,random_state=407)
            evaluate(LogisticRegression(**params),imputed,imputed_val,
                     {**params,'preprocess':'observed-train median imputation + missing indicators'})
            mean=SimpleImputer(strategy='mean',keep_empty_features=True)
            mean_train=mean.fit_transform(train);mean_val=mean.transform(val)
            for k in [3,7,15,31]:
                params=dict(n_neighbors=k,weights='distance',n_jobs=2)
                evaluate(KNeighborsClassifier(**params),mean_train,mean_val,
                         {**params,'preprocess':'observed-train mean imputation, no indicator'})
            results['datasets'][name][regime]={
                'train_count':len(train),'val_count':len(val),'features':train.shape[1],
                'observed_train_fraction':float(np.isfinite(train).mean()),
                'observed_validation_fraction':float(np.isfinite(val).mean()),
                'results':rows,
            }
            OUTPUT.write_text(json.dumps(results,indent=2))
    print('WROTE',OUTPUT,flush=True)


if __name__=='__main__':main()
