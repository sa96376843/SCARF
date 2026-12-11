#!/usr/bin/env python3
"""Second development round: robust ensemble scoring and capacity on early months only."""
from pathlib import Path
import argparse,warnings
import numpy as np,pandas as pd
from scipy.special import expit,logit
from sklearn.metrics import roc_auc_score
from run_experiments import load_data,model,metrics,weighted_quantile,TRAIN_MONTHS,CAL_MONTH,TEST_MONTHS
from run_scarf_v3 import pseudo_batch,acquisition,PSEUDO_WEIGHT,RELIABILITY_AUC,RELIABILITY_SCALE

def fit(X,y,replay,seed,members,trees,lr,pX,py):
    tx=np.asarray(X[replay]);ty=y[replay];w=np.ones(len(replay),np.float32)
    # Initial prefix is August; all following genuine query labels receive weight two.
    w[len(tr_global):]=2.
    if pX is not None:
        tx=np.concatenate([tx,pX]);ty=np.concatenate([ty,py]);w=np.concatenate([w,np.full(len(py),PSEUDO_WEIGHT,np.float32)])
    clfs=[]
    for k in range(members):
        c=model(seed+1009*k,trees);c.set_params(learning_rate=lr);c.fit(tx,ty,sample_weight=w);clfs.append(c)
    return clfs

def pred(clfs,X,mode):
    p=np.asarray([c.predict_proba(X)[:,1] for c in clfs])
    if mode=='logit':return expit(np.mean(logit(np.clip(p,1e-6,1-1e-6)),axis=0))
    return p.mean(0)

def main(data,out,cache):
    global tr_global
    out=Path(out);out.mkdir(parents=True,exist_ok=True);meta,y,X,base=load_data(data,cache)
    tr_global=np.flatnonzero(meta.month.isin(TRAIN_MONTHS));cal=np.flatnonzero(meta.month==CAL_MONTH);rows=[]
    configs=[('V4-Logit',3,120,.08,'logit'),('V4-Trees240',3,240,.05,'mean'),('V4-LogitTrees240',3,240,.05,'logit'),('V4-Members5',5,120,.08,'mean')]
    for name,members,trees,lr,mode in configs:
        print(name,flush=True);seed=42;budget=100;rng=np.random.default_rng(142);recent=[]
        clfs=fit(X,y,tr_global,seed,members,trees,lr,None,None);pc=pred(clfs,np.asarray(X[cal]),mode);thr=float(np.quantile(pc[y[cal]==0],.99))
        cal_auc=roc_auc_score(y[cal],pc);explore=float(np.clip((RELIABILITY_AUC-cal_auc)/RELIABILITY_SCALE,0,1))
        for month in TEST_MONTHS[:6]:
            idx=np.flatnonzero(meta.month==month);Xt=np.asarray(X[idx]);yt=y[idx];p=pred(clfs,Xt,mode)
            z=metrics(yt,p,thr);z.update(seed=seed,budget=budget,method=name,month=month,cal_auc=cal_auc,explore=explore);rows.append(z)
            q,u,flags=acquisition(p,budget,explore,rng);recent.extend(idx[q].tolist());pX,py=pseudo_batch(Xt,p)
            replay=np.concatenate([tr_global,np.asarray(recent,dtype=int)]);clfs=fit(X,y,replay,seed,members,trees,lr,pX,py)
            pool=np.concatenate([cal,np.asarray(recent,dtype=int)]);cp=pred(clfs,np.asarray(X[pool]),mode);cy=y[pool]
            cw=np.concatenate([np.ones(len(cal)),np.full(len(recent),4.)]);thr=weighted_quantile(cp[cy==0],.99,cw[cy==0])
        pd.DataFrame(rows).to_csv(out/'development_v4_metrics.csv',index=False)
    print(pd.DataFrame(rows).groupby('method')[['auc','tpr_at_1fpr','f1','fpr','brier']].mean().to_string(),flush=True)
if __name__=='__main__':
    warnings.filterwarnings('ignore',category=UserWarning)
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--cache',required=True);a=p.parse_args();main(a.data,a.out,a.cache)
