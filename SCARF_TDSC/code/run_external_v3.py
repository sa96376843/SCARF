#!/usr/bin/env python3
"""External temporal validation with EMBER2018 initialization and BODMAS forward tests."""
from pathlib import Path
import argparse,warnings,shutil
import numpy as np,pandas as pd,pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score
from run_experiments import model,metrics,weighted_quantile,CAL_MONTH,TEST_MONTHS
from run_scarf_v3 import (fit_ensemble,predict,pseudo_batch,acquisition,QUERY_WEIGHT,PSEUDO_WEIGHT,
    RELIABILITY_AUC,RELIABILITY_SCALE,ENSEMBLE_TREES,ENSEMBLE_LEARNING_RATE)

def main(bodmas,out,cache):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);cache=Path(cache)
    Xe=np.load(cache/'ember_selected_X.npy');ye=np.load(cache/'ember_y.npy');X=np.load(cache/'X_external.npy',mmap_mode='r')
    meta=pq.read_table(bodmas,columns=['Label','timestamp']).to_pandas();meta['timestamp']=pd.to_datetime(meta.timestamp,utc=True,format='mixed');meta['month']=meta.timestamp.dt.to_period('M').astype(str);y=meta.Label.to_numpy(np.int8)
    cal=np.flatnonzero(meta.month==CAL_MONTH);tests={m:np.flatnonzero(meta.month==m) for m in TEST_MONTHS};rows=[];diagnostics=[]
    for method in ['Random','Uncertainty','SCARF']:
        print(method,flush=True);seed=42;budget=100;rng=np.random.default_rng(142);recent=[]
        if method=='SCARF':clfs=fit_ensemble(Xe,ye,np.arange(len(ye)),seed,len(ye))
        else:
            clf=model(seed);clf.fit(Xe,ye);clfs=[clf]
        pc=predict(clfs,np.asarray(X[cal]));thr=float(np.quantile(pc[y[cal]==0],.99));cal_auc=float(roc_auc_score(y[cal],pc))
        explore=float(np.clip((RELIABILITY_AUC-cal_auc)/RELIABILITY_SCALE,0,1)) if method=='SCARF' else 0.
        diagnostics.append(dict(method=method,calibration_auc=cal_auc,calibration_score_std=float(pc.std()),explore_fraction=explore))
        for month,idx in tests.items():
            Xt=np.asarray(X[idx]);yt=y[idx];p=predict(clfs,Xt);m=metrics(yt,p,thr)
            m.update(seed=seed,budget=budget,method=method,month=month,corpus='EMBER2018-to-BODMAS',calibration_auc=cal_auc,explore_fraction=explore);rows.append(m)
            if method=='Random':q=rng.choice(len(idx),budget,replace=False)
            elif method=='Uncertainty':q=np.argsort(1-np.abs(2*p-1))[-budget:]
            else:q,u,flags=acquisition(p,budget,explore,rng)
            recent.extend(idx[q].tolist());replay=np.arange(20000)
            if method=='SCARF':
                pX,py=pseudo_batch(Xt,p);pw=PSEUDO_WEIGHT*(1-explore)
                # External arrays have different sources: concatenate initial replay and queried BODMAS explicitly.
                trainX=np.concatenate([Xe[replay],np.asarray(X[recent])]);trainy=np.concatenate([ye[replay],y[recent]])
                weights=np.concatenate([np.ones(len(replay),np.float32),np.full(len(recent),QUERY_WEIGHT,np.float32)])
                if pw>0:
                    trainX=np.concatenate([trainX,pX]);trainy=np.concatenate([trainy,py]);weights=np.concatenate([weights,np.full(len(py),pw,np.float32)])
                clfs=[]
                for k in range(3):
                    clf=model(seed+1009*k,ENSEMBLE_TREES);clf.set_params(learning_rate=ENSEMBLE_LEARNING_RATE)
                    clf.fit(trainX,trainy,sample_weight=weights);clfs.append(clf)
            else:
                clf=model(seed);clf.fit(np.concatenate([Xe[replay],np.asarray(X[recent])]),np.concatenate([ye[replay],y[recent]]));clfs=[clf]
            pool=np.concatenate([cal,np.asarray(recent,dtype=int)]);cp=predict(clfs,np.asarray(X[pool]));cy=y[pool]
            cw=np.concatenate([np.ones(len(cal)),np.full(len(recent),4.)]);thr=weighted_quantile(cp[cy==0],.99,cw[cy==0])
        pd.DataFrame(rows).to_csv(out/'external_metrics.csv',index=False);pd.DataFrame(diagnostics).to_csv(out/'external_diagnostics.csv',index=False)
    clf=model(42);clf.fit(Xe,ye);pc=clf.predict_proba(np.asarray(X[cal]))[:,1];thr=float(np.quantile(pc[y[cal]==0],.99));static=[]
    for month,idx in tests.items():
        p=clf.predict_proba(np.asarray(X[idx]))[:,1];m=metrics(y[idx],p,thr);m.update(seed=42,budget=100,method='Static',month=month,corpus='EMBER2018-to-BODMAS');static.append(m)
    pd.DataFrame(static).to_csv(out/'external_static.csv',index=False)
    shutil.copyfile(cache/'external_training_manifest.json',out/'external_training_manifest.json')
if __name__=='__main__':
    warnings.filterwarnings('ignore',category=UserWarning)
    p=argparse.ArgumentParser();p.add_argument('--bodmas',required=True);p.add_argument('--out',required=True);p.add_argument('--cache',required=True);a=p.parse_args();main(a.bodmas,a.out,a.cache)
