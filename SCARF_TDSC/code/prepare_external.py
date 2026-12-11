#!/usr/bin/env python3
"""Prepare official vectorized EMBER2018 vectors and aligned BODMAS columns."""
from pathlib import Path
import argparse,json
import numpy as np,pandas as pd,pyarrow.parquet as pq
from run_experiments import model,metrics,CAL_MONTH,TEST_MONTHS

def main(ember_x,ember_y,bodmas,cache,limit=50000):
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    yall=np.memmap(ember_y,dtype=np.float32,mode='r')
    Xall=np.memmap(ember_x,dtype=np.float32,mode='r',shape=(len(yall),2381))
    ids=[]
    for start in range(0,len(yall),10000):
        block=np.arange(start,min(start+10000,len(yall)))
        ids.extend(block[np.isin(yall[block],[0,1])].tolist())
        if len(ids)>=limit:break
    ids=np.asarray(ids[:limit]);ye=np.asarray(yall[ids],np.int8)
    if not (cache/'external_features.json').exists():
        print('Fit selector on official EMBER vectors',flush=True)
        Xe=np.asarray(Xall[ids]);clf=model(42,160);clf.fit(Xe,ye)
        gain=clf.booster_.feature_importance('gain');base=np.sort(np.argsort(gain)[-384:])
        (cache/'external_features.json').write_text(json.dumps(base.tolist()))
        np.save(cache/'ember_selected_X.npy',Xe[:,base]);np.save(cache/'ember_y.npy',ye)
        del Xe,clf
    base=np.asarray(json.loads((cache/'external_features.json').read_text()))
    if not (cache/'ember_selected_X.npy').exists():
        Xe=np.asarray(Xall[ids]);np.save(cache/'ember_selected_X.npy',Xe[:,base]);np.save(cache/'ember_y.npy',ye);del Xe
    if not (cache/'X_external.npy').exists():
        meta=pq.read_table(bodmas,columns=['Label']).to_pandas();names=[f'F{i+1}' for i in base]
        X=np.lib.format.open_memmap(cache/'X_external.npy',mode='w+',dtype=np.float32,shape=(len(meta),384));pos=0
        for b in pq.ParquetFile(bodmas).iter_batches(batch_size=10000,columns=names):
            a=b.to_pandas().to_numpy(np.float32);X[pos:pos+len(a)]=a;pos+=len(a)
        X.flush()
    print('Prepared',len(ids),'EMBER objects and',384,'aligned features',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--ember-x',required=True);p.add_argument('--ember-y',required=True);p.add_argument('--bodmas',required=True);p.add_argument('--cache',required=True);a=p.parse_args();main(a.ember_x,a.ember_y,a.bodmas,a.cache)
