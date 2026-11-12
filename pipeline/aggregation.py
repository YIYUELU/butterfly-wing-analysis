# Part of the shared butterfly pipeline; launched by main.py.

from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, dendrogram, to_tree
from scipy.stats import trim_mean, spearmanr


AGG_METHODS = [
    dict(id='M01', name='图块等权：全部图块均值→L2', level='chunk', pool='mean'),
    dict(id='M02', name='每图块先L2→全部图块均值→L2', level='chunk', chunk_norm=True, pool='mean'),
    dict(id='M03', name='图块各维中位数→L2', level='chunk', pool='median'),
    dict(id='M04', name='图块各维10%截尾均值→L2', level='chunk', pool='trim10'),
    dict(id='M05', name='图块各维最大池化→L2', level='chunk', pool='max'),
    dict(id='M06', name='图块各维均方根RMS→L2', level='chunk', pool='rms'),
    dict(id='M07', name='原图内图块均值→原图等权均值→L2', level='image', pool='mean'),
    dict(id='M08', name='原图内图块均值→原图L2→原图等权均值→L2', level='image', image_norm=True, pool='mean'),
    dict(id='M09', name='个体内图块均值→个体等权均值→L2', level='subject_chunk', pool='mean'),
    dict(id='M10', name='图块先L2→个体内均值→个体等权均值→L2', level='subject_chunk', chunk_norm=True, pool='mean'),
    dict(id='M11', name='原图均值→个体内原图均值→个体等权均值→L2', level='hier', pool='mean'),
    dict(id='M12', name='原图均值→个体内原图均值→个体L2→物种均值→L2【原基线】', level='hier', subject_norm=True, pool='mean'),
    dict(id='M13', name='原图均值→原图L2→个体均值→个体L2→物种均值→L2', level='hier', image_norm=True, subject_norm=True, pool='mean'),
    dict(id='M14', name='原图均值→个体内原图中位数→个体L2→物种均值→L2', level='hier', subject_pool='median', subject_norm=True, pool='mean'),
    dict(id='M15', name='原图均值→个体均值→个体L2→物种各维中位数→L2', level='hier', subject_norm=True, pool='median'),
    dict(id='M16', name='原图均值→个体均值→个体L2→物种20%截尾均值→L2', level='hier', subject_norm=True, pool='trim20'),
    dict(id='M17', name='原图均值→个体均值→个体L2→最具代表性个体Medoid→L2', level='hier', subject_norm=True, pool='medoid'),
    dict(id='M18', name='原图均值→个体均值→个体L2→几何中位数→L2', level='hier', subject_norm=True, pool='geomed'),
    dict(id='M19', name='图块先L2→原图均值→个体均值→个体L2→物种均值→L2', level='hier', chunk_norm=True, subject_norm=True, pool='mean'),
    dict(id='M20', name='原图均值→个体均值→个体L2→按个体共识度加权均值→L2', level='hier', subject_norm=True, pool='consensus'),
]

def agg_unit(v):
    v=np.asarray(v, dtype=np.float64)
    if v.ndim==1: v=v[None,:]
    norms=np.linalg.norm(v,axis=1,keepdims=True)
    if not np.isfinite(v).all() or np.any(norms<1e-12):
        raise ValueError('出现 NaN/Inf/零向量；请检查输入特征及聚合方法。')
    return v/norms

def agg_pool(a, how='mean'):
    a=np.asarray(a,dtype=np.float64)
    if len(a)==0: raise ValueError('不能聚合空集合。')
    if how=='mean': return a.mean(axis=0)
    if how=='median': return np.median(a,axis=0)
    if how=='trim10': return trim_mean(a,0.10,axis=0)
    if how=='trim20': return trim_mean(a,0.20,axis=0)
    if how=='max': return a.max(axis=0)
    if how=='rms': return np.sqrt(np.square(a).mean(axis=0))
    if how=='medoid':
        u=agg_unit(a)
        
        return a[np.argmin((1-u@u.T).sum(axis=1))]
    if how=='geomed':
        
        y=np.mean(a,axis=0)
        for _ in range(100):
            d=np.linalg.norm(a-y,axis=1)
            if np.min(d)<1e-10:
                return a[np.argmin(d)]
            w=1/np.maximum(d,1e-10)
            yn=np.average(a,axis=0,weights=w)
            if np.linalg.norm(yn-y)<1e-8:
                y=yn;break
            y=yn
        return y
    if how=='consensus':
        
        u=agg_unit(a)
        center=agg_unit(u.mean(axis=0))[0]
        sim=u@center
        temp=0.15
        w=np.exp((sim-sim.max())/temp)
        return np.average(a,axis=0,weights=w)
    raise ValueError(f'未知聚合方式：{how}')

def agg_group(values, metadata, keys, pool='mean', norm=False):
    values=np.asarray(values)
    records=[]
    vectors=[]
    
    grouped=metadata.reset_index(drop=True).groupby(keys,sort=True,dropna=False).indices
    for key,idx in grouped.items():
        if len(keys)==1: key=(key,)
        pooled=agg_pool(values[np.asarray(idx)],pool)
        if norm: pooled=agg_unit(pooled)[0]
        records.append(dict(zip(keys,key)))
        vectors.append(pooled)
    if not records: raise ValueError('筛选后没有可用图块。')
    return pd.DataFrame.from_records(records),np.vstack(vectors)

def agg_one(method, meta, features):
    f=agg_unit(features) if method.get('chunk_norm') else np.asarray(features,dtype=np.float64)
    level=method['level']
    if level=='chunk':
        sm,sv=agg_group(f,meta,['species'],pool=method['pool'])
    elif level=='image':
        im,iv=agg_group(f,meta,['species','subject_id','image_id'],norm=method.get('image_norm',False))
        sm,sv=agg_group(iv,im,['species'],pool=method['pool'])
    elif level=='subject_chunk':
        su,uv=agg_group(f,meta,['species','subject_id'],pool='mean')
        sm,sv=agg_group(uv,su,['species'],pool=method['pool'])
    elif level=='hier':
        im,iv=agg_group(f,meta,['species','subject_id','image_id'],pool='mean',norm=method.get('image_norm',False))
        su,uv=agg_group(iv,im,['species','subject_id'],pool=method.get('subject_pool','mean'),norm=method.get('subject_norm',False))
        sm,sv=agg_group(uv,su,['species'],pool=method['pool'])
    else:
        raise ValueError(f'未知层级：{level}')
    return sm['species'].astype(str).tolist(),agg_unit(sv)

def agg_newick(z, names):
    def visit(node, parent_height=None):
        height=float(node.dist)/2
        s='' if parent_height is None else f':{max(0.0,parent_height-height):.9g}'
        if node.is_leaf():
            return "'"+str(names[node.id]).replace("'","''")+"'"+s
        return '('+visit(node.left,height)+','+visit(node.right,height)+')'+s
    return visit(to_tree(z))+';'
