#!/usr/bin/env python3
"""Development-only comparison of SCARF-v3 components on the first six test months."""
from pathlib import Path
import argparse,json
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
from run_experiments import load_data,model,metrics,weighted_quantile,TRAIN_MONTHS,CAL_MONTH,TEST_MONTHS

DEV_MONTHS=TEST_MONTHS[:6]

def fit_ensemble(X,y,replay,cols,seed,initial_n,pseudo_X=None,pseudo_y=None,query_weight=1.,pseudo_weight=.1,members=3):
    trainX=np.asarray(X[replay][:,cols]);trainy=y[replay]
    weights=np.ones(len(replay),dtype=np.float32)
    weights[initial_n:]=query_weight
    if pseudo_X is not None and len(pseudo_X):
        trainX=np.concatenate([trainX,pseudo_X[:,cols]])
        trainy=np.concatenate([trainy,pseudo_y])
        weights=np.concatenate([weights,np.full(len(pseudo_y),pseudo_weight,np.float32)])
    clfs=[]
    for k in range(members):
        clf=model(seed+1009*k);clf.fit(trainX,trainy,sample_weight=weights);clfs.append(clf)
    return clfs

def predict(clfs,X):
    return np.mean([c.predict_proba(X)[:,1] for c in clfs],axis=0)

def pseudo_batch(X,p,cols,cap=500):
    # Post-evaluation only. Confidence, not family or ground truth, determines inclusion.
    outX=[];outy=[]
    for c in [0,1]:
        ids=np.flatnonzero((p<=.005) if c==0 else (p>=.995))
        if len(ids)>cap:ids=ids[np.argsort(np.abs(p[ids]-c))[:cap]]
        outX.append(X[ids]);outy.append(np.full(len(ids),c,np.int8))
    if not outX:return None,None
    return np.concatenate(outX),np.concatenate(outy)

def run(data,out,cache):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    meta,y,X,base=load_data(data,cache);tr=np.flatnonzero(meta.month.isin(TRAIN_MONTHS));cal=np.flatnonzero(meta.month==CAL_MONTH)
    tests={m:np.flatnonzero(meta.month==m) for m in DEV_MONTHS};rows=[]
    configs=[
      ('EnsU',3,0,1.,0),('EnsUST',3,0,1.,.1),('EnsUSTw2',3,0,2.,.1),
      ('SingleUST',1,0,1.,.1),('EnsUw2',3,0,2.,0)]
    for name,members,explore,qw,pw in configs:
        print(name,flush=True);seed=42;budget=100;rng=np.random.default_rng(142);recent=[]
        cols=np.arange(X.shape[1]);clfs=fit_ensemble(X,y,tr,cols,seed,len(tr),members=members)
        pc=predict(clfs,np.asarray(X[cal][:,cols]));thr=float(np.quantile(pc[y[cal]==0],.99))
        cal_auc=roc_auc_score(y[cal],pc);explore=float(np.clip((.995-cal_auc)/.05,0,1))
        for month,idx in tests.items():
            Xt=np.asarray(X[idx][:,cols]);yt=y[idx];p=predict(clfs,Xt)
            z=metrics(yt,p,thr);z.update(seed=seed,budget=budget,method=name,month=month,cal_auc=cal_auc,explore=explore);rows.append(z)
            u=1-np.abs(2*p-1);nr=int(round(budget*explore));nu=budget-nr
            qi=[]
            if nu:qi.extend(np.argsort(u)[-nu:].tolist())
            remaining=np.setdiff1d(np.arange(len(idx)),np.asarray(qi,dtype=int))
            if nr:qi.extend(rng.choice(remaining,size=nr,replace=False).tolist())
            q=np.asarray(qi,dtype=int);recent.extend(idx[q].tolist())
            pX,py=pseudo_batch(Xt,p,cols) if pw>0 else (None,None)
            replay=tr.tolist()+recent
            clfs=fit_ensemble(X,y,np.asarray(replay),cols,seed,len(tr),pX,py,query_weight=qw,members=members,pseudo_weight=pw)
            pool=np.concatenate([cal,np.asarray(recent,dtype=int)]);cp=predict(clfs,np.asarray(X[pool][:,cols]));cy=y[pool]
            cw=np.concatenate([np.ones(len(cal)),np.full(len(recent),4.)]);thr=weighted_quantile(cp[cy==0],.99,cw[cy==0])
        pd.DataFrame(rows).to_csv(out/'development_v3_metrics.csv',index=False)
    print(pd.DataFrame(rows).groupby('method')[['auc','tpr_at_1fpr','f1','fpr','brier']].mean().to_string(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--cache',required=True);a=p.parse_args();run(a.data,a.out,a.cache)
