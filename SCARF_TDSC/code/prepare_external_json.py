#!/usr/bin/env python3
"""Prepare EMBER2018 raw JSONL using process-only official v2 feature semantics."""
from pathlib import Path
import argparse,json
import numpy as np,pyarrow.parquet as pq
from ember_vectorizer import vectorize_raw
from run_experiments import model

def main(ember,bodmas,cache,limit=50000):
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    if not (cache/'ember_selected_X.npy').exists():
        X=[];y=[];counts=[0,0];per_class=limit//2
        for ember_path in ember:
            with open(ember_path) as f:
                for line in f:
                    z=json.loads(line);label=int(z['label'])
                    if label not in [0,1] or counts[label]>=per_class:continue
                    X.append(vectorize_raw(z));y.append(label);counts[label]+=1
                    if counts==[per_class,per_class]:break
            if counts==[per_class,per_class]:break
        if counts!=[per_class,per_class]:raise RuntimeError(f'Insufficient balanced labels: {counts}')
        X=np.asarray(X,np.float32);y=np.asarray(y,np.int8)
        order=np.random.default_rng(42).permutation(len(y));X=X[order];y=y[order]
        print('Raw matrix',X.shape,'nonzero',np.count_nonzero(X)/X.size,'classes',np.bincount(y),flush=True)
        clf=model(42,160);clf.fit(X,y);gain=clf.booster_.feature_importance('gain');base=np.sort(np.argsort(gain)[-384:])
        (cache/'external_features.json').write_text(json.dumps(base.tolist()));np.save(cache/'ember_selected_X.npy',X[:,base]);np.save(cache/'ember_y.npy',y)
        manifest={'objects':int(len(y)),'class_counts':np.bincount(y,minlength=2).astype(int).tolist(),'feature_dimensions':2381,'selected_dimensions':384,'source_files':[str(p) for p in ember],'conversion':'EMBER v2 process-only raw-feature semantics'}
        (cache/'external_training_manifest.json').write_text(json.dumps(manifest,indent=2))
    base=np.asarray(json.loads((cache/'external_features.json').read_text()))
    if not (cache/'X_external.npy').exists():
        import pandas as pd
        meta=pq.read_table(bodmas,columns=['Label']).to_pandas();names=[f'F{i+1}' for i in base]
        X=np.lib.format.open_memmap(cache/'X_external.npy',mode='w+',dtype=np.float32,shape=(len(meta),384));pos=0
        for b in pq.ParquetFile(bodmas).iter_batches(batch_size=10000,columns=names):
            a=b.to_pandas().to_numpy(np.float32);X[pos:pos+len(a)]=a;pos+=len(a)
        X.flush()
    print('External matrices ready',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--ember',required=True,nargs='+');p.add_argument('--bodmas',required=True);p.add_argument('--cache',required=True);a=p.parse_args();main(a.ember,a.bodmas,a.cache)
