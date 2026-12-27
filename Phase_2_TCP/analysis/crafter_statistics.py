"""Paired APFD reporting for DreamerV3–Crafter."""

from pathlib import Path
import hashlib
import json
import os

import numpy as np
import pandas as pd

def clean_json(x):
    if isinstance(x, np.ndarray): return clean_json(x.tolist())
    if isinstance(x, np.generic): return clean_json(x.item())
    if isinstance(x, float) and not np.isfinite(x): return None
    if isinstance(x, dict): return {str(k):clean_json(v) for k,v in x.items()}
    if isinstance(x, (tuple,list)): return [clean_json(v) for v in x]
    return x

def canonical(x):
    return json.dumps(clean_json(x), sort_keys=True, separators=(',',':'), allow_nan=False)

def atomic_csv(path, frame):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.writing'); frame.to_csv(temp,index=False); os.replace(temp,path)

def stable_seed(*parts): return int.from_bytes(hashlib.sha256(canonical(parts).encode()).digest()[:4], 'little')

def exact_paired_p(d):
    d=np.asarray(d,float)
    if not np.isfinite(d).all(): raise ValueError('Nonfinite paired differences.')
    d=d[d!=0]
    if not len(d): return 1.
    if len(d)>20: raise ValueError('Exact enumeration intentionally limited to at most 20 pairs.')
    sums=np.zeros(1)
    for x in d: sums=np.concatenate([sums+x,sums-x])
    observed=abs(d.sum()); tol=1e-12*max(1.,observed)
    return float(np.mean(np.abs(sums)>=observed-tol))

def holm(p):
    p=np.asarray(p,float); out=np.full_like(p,np.nan); good=np.flatnonzero(np.isfinite(p))
    if not len(good): return out
    order=good[np.argsort(p[good],kind='stable')]; m=len(order)
    out[order]=np.minimum(1,np.maximum.accumulate(p[order]*(m-np.arange(m))))
    return out

def paired_stats(results, group_cols, out_prefix):
    """APFD is primary. Other metrics remain descriptive. No winner-only testing."""
    rows=[]
    grouped=results.groupby(group_cols,sort=False) if group_cols else [((),results)]
    for keys,frame in grouped:
        keys=keys if isinstance(keys,tuple) else (keys,)
        meta=dict(zip(group_cols,keys))
        if frame.duplicated(['run_id','TCP']).any(): raise ValueError('Duplicate statistical run/method keys.')
        for reference in ('FIFO','Random'):
            base=frame[frame.TCP.eq(reference)].set_index('run_id').APFD
            for method in frame.TCP.unique():
                if method==reference: continue
                x=frame[frame.TCP.eq(method)].set_index('run_id').APFD
                joined=pd.concat([x.rename('x'),base.rename('b')],axis=1,join='outer').sort_index()
                if joined.index.size!=len(base) or joined.index.size!=len(x): raise ValueError('Unmatched run IDs.')
                good=joined.dropna(); d=(good.x-good.b).to_numpy(); n=len(d)
                row={**meta,'TCP':method,'reference':reference,'n_pairs':n,
                     'n_unusable':len(joined)-n,'delta_mean':float(d.mean()) if n else np.nan,
                     'delta_median':float(np.median(d)) if n else np.nan,
                     'wins':int((d>0).sum()),'ties':int((d==0).sum()),'losses':int((d<0).sum())}
                if n>=2:
                    row['p_raw']=exact_paired_p(d)
                    rng=np.random.default_rng(stable_seed(meta,method,reference,'bootstrap'))
                    boot=d[rng.integers(0,n,(10000,n))].mean(axis=1)
                    row['CI_low'],row['CI_high']=map(float,np.quantile(boot,[.025,.975]))
                    from scipy.stats import rankdata
                    dn=d[d!=0]; ranks=rankdata(np.abs(dn))
                    row['paired_rank_biserial']=float(np.sum(ranks*np.sign(dn))/ranks.sum()) if len(dn) else 0.
                else: row.update(p_raw=np.nan,CI_low=np.nan,CI_high=np.nan,paired_rank_biserial=np.nan)
                rows.append(row)
    stat=pd.DataFrame(rows)
    if stat.empty: return stat
    stat['p_holm_setting']=np.nan;stat['p_holm_joint_references']=np.nan
    fam=group_cols+['reference']
    for _,idx in stat.groupby(fam,dropna=False,sort=False).groups.items():
        stat.loc[idx,'p_holm_setting']=holm(stat.loc[idx,'p_raw'].to_numpy())
    groups=stat.groupby(group_cols,dropna=False,sort=False).groups.values() if group_cols else [stat.index]
    for idx in groups: stat.loc[idx,'p_holm_joint_references']=holm(stat.loc[idx,'p_raw'].to_numpy())
    stat['p_holm_broader_phase']=np.nan
    for _,idx in stat.groupby('reference',sort=False).groups.items():
        stat.loc[idx,'p_holm_broader_phase']=holm(stat.loc[idx,'p_raw'].to_numpy())
    stat['within_setting_result']=np.where(stat.p_holm_setting.le(.05),
             np.where(stat.delta_mean.gt(0),'improvement','deterioration'),'not_resolved')
    atomic_csv(str(out_prefix)+'.csv',stat)
    return stat
