#!/usr/bin/env python3
"""External temporal validation: EMBER2018 training -> forward BODMAS testing."""
from pathlib import Path
import json,gc,sys,os
import numpy as np,pandas as pd,pyarrow.parquet as pq
sys.path.insert(0,os.environ.get('EMBER_REPO','/tmp/ember_repo'))
import ember.features as ember_features
# Compatibility with modern scikit-learn: the official EMBER raw converter passes
# a list of strings to FeatureHasher where recent versions require nested iterables.
_original_hasher_transform=ember_features.FeatureHasher.transform
def _compatible_transform(self,X):
 if len(X)>0 and isinstance(X[0],str):X=[X]
 return _original_hasher_transform(self,X)
ember_features.FeatureHasher.transform=_compatible_transform
_extractor=ember_features.PEFeatureExtractor(2)
from sklearn.decomposition import PCA
from run_experiments import (model,metrics,psi_matrix,diverse_select,weighted_quantile,
 CAL_MONTH,TEST_MONTHS,N_STABLE_FEATURES)

def load_ember(path,limit=50000):
 X=[];y=[]
 with open(path) as f:
  for line in f:
   z=json.loads(line)
   if int(z['label']) not in [0,1]:continue
   X.append(_extractor.process_raw_features(z));y.append(int(z['label']))
   if len(y)>=limit:break
 return np.asarray(X,np.float32),np.asarray(y,np.int8)
def main(ember,bodmas,out,cache,methods=None):
 out=Path(out);out.mkdir(parents=True,exist_ok=True);cache=Path(cache);cache.mkdir(exist_ok=True)
 meta=pq.read_table(bodmas,columns=['Label','family','timestamp','category']).to_pandas();meta['timestamp']=pd.to_datetime(meta.timestamp,utc=True,format='mixed');meta['month']=meta.timestamp.dt.to_period('M').astype(str);y=meta.Label.to_numpy(np.int8)
 if not (cache/'external_features.json').exists():
  print('Loading real EMBER2018 vectors',flush=True);Xe,ye=load_ember(ember);clf=model(42,160);clf.fit(Xe,ye);g=clf.booster_.feature_importance('gain');base=np.sort(np.argsort(g)[-384:]);(cache/'external_features.json').write_text(json.dumps(base.tolist()));np.save(cache/'ember_y.npy',ye);del Xe,clf;gc.collect()
  names=[f'F{i+1}' for i in base];X=np.lib.format.open_memmap(cache/'X_external.npy',mode='w+',dtype=np.float32,shape=(len(meta),384));pos=0
  for b in pq.ParquetFile(bodmas).iter_batches(batch_size=10000,columns=names):
   a=b.to_pandas().to_numpy(np.float32);X[pos:pos+len(a)]=a;pos+=len(a)
  X.flush();np.save(cache/'ember_X.npy',np.asarray([]))
 base=np.array(json.loads((cache/'external_features.json').read_text()));X=np.load(cache/'X_external.npy',mmap_mode='r');ye=np.load(cache/'ember_y.npy')
 # Rebuild only the selected EMBER training matrix; EMBER predates all BODMAS test months.
 Xe=[]
 with open(ember) as f:
  for line in f:
   if len(Xe)>=50000:break
   z=json.loads(line)
   if int(z['label']) in [0,1]:Xe.append(np.asarray(_extractor.process_raw_features(z),np.float32)[base])
 Xe=np.asarray(Xe);assert len(Xe)==len(ye)
 cal=np.flatnonzero(meta.month==CAL_MONTH);tests={m:np.flatnonzero(meta.month==m) for m in TEST_MONTHS};rows=[]
 for method in (methods or ['Random','Uncertainty','SCARF']):
  print(method,flush=True);rng=np.random.default_rng(142);cols=np.arange(384);recent=[];clf=model(42);clf.fit(Xe[:,cols],ye)
  pc=clf.predict_proba(np.asarray(X[cal][:,cols]))[:,1];thr=float(np.quantile(pc[y[cal]==0],.99));ref=np.asarray(X[cal][:,cols]);pca=PCA(n_components=16,random_state=42).fit(ref[::4]);zc=pca.transform(ref[::4]);yc=y[cal][::4]
  centers=np.array([zc[yc==c].mean(0) for c in [0,1]]);scales=np.array([zc[yc==c].std(0)+1e-4 for c in [0,1]])
  for month,idx in tests.items():
   Xt=np.asarray(X[idx][:,cols]);yt=y[idx];p=clf.predict_proba(Xt)[:,1];m=metrics(yt,p,thr);m.update(seed=42,budget=100,method=method,month=month,corpus='EMBER2018-to-BODMAS');rows.append(m)
   u=1-np.abs(2*p-1);Z=pca.transform(Xt);h=np.min(np.stack([np.mean(((Z-centers[c])/scales[c])**2,axis=1) for c in [0,1]]),axis=0);rank=lambda a:np.argsort(np.argsort(a))/max(len(a)-1,1);risk=.9*rank(u)+.1*rank(h);psi=psi_matrix(ref,Xt)
   if method=='Random':q=rng.choice(len(idx),100,replace=False)
   elif method=='Uncertainty':q=np.argsort(u)[-100:]
   else:q=diverse_select(Xt,risk,100,rng)
   recent.extend(idx[q].tolist())
   if method=='SCARF':
    gains=clf.feature_importances_;stab=1/(1+np.maximum(psi,0));cols=np.sort(np.argsort(np.log1p(gains)*(.25+.75*stab))[-N_STABLE_FEATURES:]);ref=np.asarray(X[cal][:,cols]);pca=PCA(n_components=16,random_state=42).fit(ref[::4]);zc=pca.transform(ref[::4]);yc=y[cal][::4];centers=np.array([zc[yc==c].mean(0) for c in [0,1]]);scales=np.array([zc[yc==c].std(0)+1e-4 for c in [0,1]])
   # Bounded external replay: a fixed 20,000-object EMBER subset plus all queried BODMAS labels.
   replay=np.arange(20000);clf=model(42);clf.fit(np.concatenate([Xe[replay][:,cols],np.asarray(X[recent][:,cols])]),np.concatenate([ye[replay],y[recent]]))
   pool=np.concatenate([cal,np.asarray(recent,dtype=int)]);cp=clf.predict_proba(np.asarray(X[pool][:,cols]))[:,1];cy=y[pool];cw=np.concatenate([np.ones(len(cal)),np.full(len(recent),4.)]);thr=weighted_quantile(cp[cy==0],.99,cw[cy==0])
  pd.DataFrame(rows).to_csv(out/'external_metrics.csv',index=False)
 # Static external reference.
 clf=model(42);clf.fit(Xe,ye);pc=clf.predict_proba(np.asarray(X[cal]))[:,1];thr=float(np.quantile(pc[y[cal]==0],.99));static=[]
 for month,idx in tests.items():
  p=clf.predict_proba(np.asarray(X[idx]))[:,1];m=metrics(y[idx],p,thr);m.update(seed=42,budget=100,method='Static',month=month,corpus='EMBER2018-to-BODMAS');static.append(m)
 pd.DataFrame(static).to_csv(out/'external_static.csv',index=False)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--ember',required=True);p.add_argument('--bodmas',required=True);p.add_argument('--out',required=True);p.add_argument('--cache',required=True);p.add_argument('--methods',nargs='+',choices=['Random','Uncertainty','SCARF']);a=p.parse_args();main(a.ember,a.bodmas,a.out,a.cache,a.methods)
