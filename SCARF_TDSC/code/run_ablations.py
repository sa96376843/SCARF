#!/usr/bin/env python3
"""Component-wise ablations for SCARF under the frozen B=100, seed=42 protocol."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
from sklearn.decomposition import PCA
from run_experiments import (load_data,model,metrics,psi_matrix,diverse_select,weighted_quantile,
    TRAIN_MONTHS,CAL_MONTH,TEST_MONTHS,N_STABLE_FEATURES)

def main(data,out,cache):
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 meta,y,X,base=load_data(data,cache);tr=np.flatnonzero(meta.month.isin(TRAIN_MONTHS));cal=np.flatnonzero(meta.month==CAL_MONTH)
 tests={m:np.flatnonzero(meta.month==m) for m in TEST_MONTHS};rows=[]
 for method in ['SCARF-NoGate','SCARF-TopRisk','SCARF-NoCalibration','SCARF-NoReplay']:
  print(method,flush=True);seed=42;budget=100;rng=np.random.default_rng(seed+budget)
  replay=list(tr);recent=[];cols=np.arange(X.shape[1]);clf=model(seed);clf.fit(np.asarray(X[replay]),y[replay])
  pc=clf.predict_proba(np.asarray(X[cal]))[:,1];thr=float(np.quantile(pc[y[cal]==0],.99));fixed=thr
  ref=np.asarray(X[cal]);pca=PCA(n_components=16,random_state=seed).fit(ref[::4]);zc=pca.transform(ref[::4]);yc=y[cal][::4]
  centers=np.array([zc[yc==c].mean(0) for c in [0,1]]);scales=np.array([zc[yc==c].std(0)+1e-4 for c in [0,1]])
  for month,idx in tests.items():
   Xt=np.asarray(X[idx][:,cols]);yt=y[idx];p=clf.predict_proba(Xt)[:,1]
   z=metrics(yt,p,thr);z.update(seed=seed,budget=budget,method=method,month=month);rows.append(z)
   uncertainty=1-np.abs(2*p-1);Z=pca.transform(Xt)
   novelty=np.min(np.stack([np.mean(((Z-centers[c])/scales[c])**2,axis=1) for c in [0,1]]),axis=0)
   rank=lambda a:np.argsort(np.argsort(a))/max(len(a)-1,1)
   risk=.9*rank(uncertainty)+.1*rank(novelty);psi=psi_matrix(ref,Xt)
   q=np.argsort(risk)[-budget:] if method=='SCARF-TopRisk' else diverse_select(Xt,risk,budget,rng)
   recent.extend(idx[q].tolist())
   replay=(list(tr[::4])+recent[-3*budget:]) if method=='SCARF-NoReplay' else (list(tr)+recent)
   if method!='SCARF-NoGate':
    gains=clf.feature_importances_;stability=1/(1+np.maximum(psi,0));cols=np.sort(np.argsort(np.log1p(gains)*(.25+.75*stability))[-N_STABLE_FEATURES:])
    ref=np.asarray(X[cal][:,cols]);pca=PCA(n_components=16,random_state=seed).fit(ref[::4]);zc=pca.transform(ref[::4]);yc=y[cal][::4]
    centers=np.array([zc[yc==c].mean(0) for c in [0,1]]);scales=np.array([zc[yc==c].std(0)+1e-4 for c in [0,1]])
   clf=model(seed);clf.fit(np.asarray(X[replay][:,cols]),y[replay])
   if method!='SCARF-NoCalibration':
    pool=np.concatenate([cal,np.asarray(recent,dtype=int)]);cp=clf.predict_proba(np.asarray(X[pool][:,cols]))[:,1];cy=y[pool]
    cw=np.concatenate([np.ones(len(cal)),np.full(len(recent),4.)]);thr=weighted_quantile(cp[cy==0],.99,cw[cy==0])
   else:thr=fixed
  pd.DataFrame(rows).to_csv(out/'ablation_metrics.csv',index=False)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--cache',required=True);a=p.parse_args();main(a.data,a.out,a.cache)
