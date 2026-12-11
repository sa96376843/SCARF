#!/usr/bin/env python3
"""Sanity-check cross-corpus feature alignment before any adaptive comparison."""
from pathlib import Path
import argparse,json
import numpy as np,pandas as pd,pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score
from run_experiments import model,metrics,CAL_MONTH,TEST_MONTHS

def main(bodmas,cache,out):
    cache=Path(cache);Xe=np.load(cache/'ember_selected_X.npy');ye=np.load(cache/'ember_y.npy');X=np.load(cache/'X_external.npy',mmap_mode='r')
    meta=pq.read_table(bodmas,columns=['Label','timestamp']).to_pandas();meta['timestamp']=pd.to_datetime(meta.timestamp,utc=True,format='mixed');meta['month']=meta.timestamp.dt.to_period('M').astype(str);y=meta.Label.to_numpy(np.int8)
    clf=model(42);clf.fit(Xe,ye);rows=[]
    calidx=np.flatnonzero(meta.month==CAL_MONTH);pc=clf.predict_proba(np.asarray(X[calidx]))[:,1];thr=float(np.quantile(pc[y[calidx]==0],.99))
    for month in [CAL_MONTH,TEST_MONTHS[0]]:
        idx=np.flatnonzero(meta.month==month);p=clf.predict_proba(np.asarray(X[idx]))[:,1];m=metrics(y[idx],p,thr)
        m.update(month=month,score_std=float(p.std()),score_min=float(p.min()),score_max=float(p.max()),calibration_auc=float(roc_auc_score(y[idx],p)));rows.append(m)
    print(pd.DataFrame(rows)[['month','auc','tpr_at_1fpr','score_std','score_min','score_max','calibration_auc']].to_string(index=False))
    pd.DataFrame(rows).to_csv(out,index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--bodmas',required=True);p.add_argument('--cache',required=True);p.add_argument('--out',required=True);a=p.parse_args();main(a.bodmas,a.cache,a.out)
