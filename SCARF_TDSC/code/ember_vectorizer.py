"""Process EMBER2018 raw JSON dictionaries into official v2 feature semantics.

This is a process-only implementation of elastic/ember's PEFeatureExtractor v2.
It does not parse or execute PE files and therefore needs no LIEF binary parser.
"""
import numpy as np
from sklearn.feature_extraction import FeatureHasher


def strings(values,dim):
    return FeatureHasher(dim,input_type='string').transform([values]).toarray()[0]

def pairs(values,dim):
    return FeatureHasher(dim,input_type='pair').transform([values]).toarray()[0]

def vectorize_raw(z):
    hist=np.asarray(z['histogram'],np.float32);hist=hist/max(hist.sum(),1)
    ent=np.asarray(z['byteentropy'],np.float32);ent=ent/max(ent.sum(),1)
    s=z['strings'];div=float(s['printables']) if s['printables']>0 else 1.
    string_features=np.hstack([s['numstrings'],s['avlength'],s['printables'],np.asarray(s['printabledist'])/div,
        s['entropy'],s['paths'],s['urls'],s['registry'],s['MZ']]).astype(np.float32)
    g=z['general'];general=np.asarray([g['size'],g['vsize'],g['has_debug'],g['exports'],g['imports'],
        g['has_relocations'],g['has_resources'],g['has_signature'],g['has_tls'],g['symbols']],np.float32)
    h=z['header'];coff=h['coff'];opt=h['optional']
    header=np.hstack([coff['timestamp'],strings([coff['machine']],10),strings(coff['characteristics'],10),
        strings([opt['subsystem']],10),strings(opt['dll_characteristics'],10),strings([opt['magic']],10),
        opt['major_image_version'],opt['minor_image_version'],opt['major_linker_version'],opt['minor_linker_version'],
        opt['major_operating_system_version'],opt['minor_operating_system_version'],opt['minor_subsystem_version'],
        opt['major_subsystem_version'],opt['sizeof_code'],opt['sizeof_headers'],opt['sizeof_heap_commit']]).astype(np.float32)
    sec=z['section'];sections=sec['sections'];entry=sec['entry']
    sg=[len(sections),sum(x['size']==0 for x in sections),sum(x['name']=='' for x in sections),
        sum('MEM_READ' in x['props'] and 'MEM_EXECUTE' in x['props'] for x in sections),sum('MEM_WRITE' in x['props'] for x in sections)]
    section=np.hstack([sg,pairs([(x['name'],x['size']) for x in sections],50),
        pairs([(x['name'],x['entropy']) for x in sections],50),pairs([(x['name'],x['vsize']) for x in sections],50),
        strings([entry],50),strings([p for x in sections for p in x['props'] if x['name']==entry],50)]).astype(np.float32)
    imp=z['imports'];libraries=list({x.lower() for x in imp.keys()})
    imports=[lib.lower()+':'+e for lib,elist in imp.items() for e in elist]
    imports_features=np.hstack([strings(libraries,256),strings(imports,1024)]).astype(np.float32)
    exports=strings(z['exports'],128).astype(np.float32)
    names=['EXPORT_TABLE','IMPORT_TABLE','RESOURCE_TABLE','EXCEPTION_TABLE','CERTIFICATE_TABLE','BASE_RELOCATION_TABLE',
        'DEBUG','ARCHITECTURE','GLOBAL_PTR','TLS_TABLE','LOAD_CONFIG_TABLE','BOUND_IMPORT','IAT',
        'DELAY_IMPORT_DESCRIPTOR','CLR_RUNTIME_HEADER']
    directories=np.zeros(30,np.float32)
    for i in range(min(15,len(z['datadirectories']))):
        directories[2*i]=z['datadirectories'][i]['size'];directories[2*i+1]=z['datadirectories'][i]['virtual_address']
    out=np.hstack([hist,ent,string_features,general,header,section,imports_features,exports,directories]).astype(np.float32)
    assert out.shape==(2381,) and np.isfinite(out).all()
    return out
