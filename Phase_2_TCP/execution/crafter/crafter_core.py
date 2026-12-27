"""Persistence, scores, metrics, and paired APFD statistics."""
from __future__ import annotations
from pathlib import Path
from contextlib import contextmanager
import copy, datetime, gzip, hashlib, itertools, json, os, random, time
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


def fingerprint(x): return hashlib.sha256(canonical(x).encode()).hexdigest()


def atomic_json(path, obj):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_name(path.name+'.writing')
    with tmp.open('w') as f:
        json.dump(clean_json(obj),f,allow_nan=False,separators=(',',':')); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)


def atomic_csv(path, frame):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.writing'); frame.to_csv(temp,index=False); os.replace(temp,path)


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''): h.update(b)
    return h.hexdigest()


def stable_seed(*parts): return int.from_bytes(hashlib.sha256(canonical(parts).encode()).digest()[:4], 'little')


@contextmanager
def preserve_host_rng():
    ns,ps=np.random.get_state(),random.getstate()
    try: yield
    finally: np.random.set_state(ns); random.setstate(ps)


class Journal:


    def __init__(self,path,chunk_size=25):
        self.path=Path(path); self.path.mkdir(parents=True,exist_ok=True)
        self.chunk_size=int(chunk_size); self.entries={}; self.pending=[]; self.next_chunk=0
        self.last_commit=time.monotonic(); self.before_flush=None
        for p in sorted(self.path.glob('chunk_*.json.gz')):
            if not p.with_suffix(p.suffix+'.sha256').exists():
                raise RuntimeError(f'Unverified committed chunk {p}. Preserve it for inspection, do not silently skip.')
            expected=p.with_suffix(p.suffix+'.sha256').read_text().strip()
            if file_hash(p)!=expected: raise RuntimeError(f'Journal checksum mismatch: {p}')
            with gzip.open(p,'rt') as f: chunk=json.load(f)
            for row in chunk:
                key=row['key']
                if key in self.entries: raise RuntimeError(f'Duplicate journal key: {key}')
                v=row['value']
                if '_mean_latent' in v: v['_mean_latent']=np.asarray(v['_mean_latent'],np.float32)
                self.entries[key]=v
            self.next_chunk=max(self.next_chunk,int(p.name.split('_')[1].split('.')[0])+1)
    def get(self,key): return copy.deepcopy(self.entries.get(key))
    def add(self,key,value):
        if key in self.entries: raise RuntimeError(f'Refusing overwrite of journal key {key}')
        self.entries[key]=copy.deepcopy(value)
        self.pending.append({'key':key,'value':copy.deepcopy(value)})
        if len(self.pending)>=self.chunk_size or time.monotonic()-self.last_commit>60: self.flush()
    def flush(self):
        if not self.pending: return
        if self.before_flush is not None: self.before_flush()
        p=self.path/f'chunk_{self.next_chunk:06d}.json.gz'
        tmp=p.with_name(p.name+'.writing')
        with gzip.open(tmp,'wt') as f: json.dump(clean_json(self.pending),f,allow_nan=False,separators=(',',':'))
        sha=file_hash(tmp)

        hp=p.with_suffix(p.suffix+'.sha256'); hp.write_text(sha+'\n'); os.replace(tmp,p)
        self.pending.clear(); self.next_chunk+=1; self.last_commit=time.monotonic()


def probabilities_to_signals(probs):
    p=np.asarray(probs,dtype=np.float64)
    if p.ndim!=1 or p.size!=17 or not np.isfinite(p).all() or (p<0).any() or (p>1+1e-6).any():
        raise ValueError('Invalid genuine action-probability vector. No fallback.')
    if not np.isclose(p.sum(),1.,rtol=2e-5,atol=2e-5): raise ValueError('Probability mass not one; no added softmax.')
    nonzero=p>0; ordered=np.sort(p)
    return {'Entropy':float(-np.sum(p[nonzero]*np.log(p[nonzero]))),
            'Confidence':float(p.max()),'Margin':float(ordered[-1]-ordered[-2])}


def latent_probe_summary(latents,rewards,policy_rows):
    z=np.asarray(latents,dtype=np.float32); r=np.asarray(rewards,dtype=np.float64)
    if z.ndim!=2 or not len(z) or len(z)!=len(r) or len(r)!=len(policy_rows) or not np.isfinite(z).all():
        raise ValueError('Probe latent/reward/policy trace incomplete.')
    signals={k:float(np.mean([row[k] for row in policy_rows])) for k in ('Entropy','Confidence','Margin')}
    signals.update(LatentNorm=float(np.mean(np.linalg.norm(z,axis=1))),
        DeltaZ=float(np.mean(np.linalg.norm(np.diff(z,axis=0),axis=1))) if len(z)>1 else 0.,
        _mean_latent=z.mean(axis=0), Steps=int(len(r)), PartialReturn=float(r.sum()),
        EarlyReward=float(r[:5].sum()),RewardVar=float(np.var(r)))
    return signals


def metrics_from_records(records, tcp_time=0.):
    if not records: raise ValueError('Cannot evaluate an empty test pool.')
    y=np.asarray([r['failure'] for r in records]); c=np.asarray([r['time'] for r in records],float)
    if not np.isin(y,[0,1]).all() or not np.isfinite(c).all() or (c<=0).any():
        raise ValueError('Outcomes or durations invalid. Never clip invalid metrics.')
    n=len(y); m=int(y.sum()); total=c.sum(); ix=np.flatnonzero(y); cum=c.cumsum()
    vals={'N':n,'Failures':m,'FR':m/n,'Target_execution_time':float(total),
          'TCP_time':float(tcp_time),'Per_test_overhead':float(tcp_time/n),
          'APFD':np.nan,'APFD_time':np.nan,'FailureAUC_time':np.nan,
          'TTF_tests':np.nan,'TTF_time':np.nan}
    if m:
        vals.update(APFD=float(1-(ix+1).sum()/(m*n)+1/(2*n)),
                    APFD_time=float(1-(cum[ix]-c[ix]/2).sum()/(m*total)),
                    FailureAUC_time=float(1-cum[ix].sum()/(m*total)),
                    TTF_tests=int(ix[0]+1),TTF_time=float(cum[ix[0]]))
    return vals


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
