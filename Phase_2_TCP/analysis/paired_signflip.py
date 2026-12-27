"""Paired APFD tests and percentile confidence intervals."""

import hashlib

import numpy as np
from scipy import stats

ALPHA = 0.05
RANDOM_SEED = 20261021
BOOTSTRAP_RESAMPLES = 10000
EXACT_MAX_NONZERO = 18
MONTE_CARLO_RESAMPLES = 99999
MIN_PAIRS_FOR_INFERENCE = 6
_sign_cache = {}

def stable_seed(label):
    return (RANDOM_SEED + int(hashlib.sha256(str(label).encode()).hexdigest()[:8], 16)) % (2**32)

def holm(pvalues):
    p=np.asarray(pvalues,dtype=float)
    if len(p)==0:return p.copy()
    if not np.all(np.isfinite(p)) or np.any((p<0)|(p>1)):
        raise ValueError('Holm input must contain finite p-values in [0,1].')
    order=np.argsort(p,kind='stable')
    adj=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    result=np.empty_like(adj);result[order]=adj
    return result

def sign_flip_p(d, label, rank=False):
    d=np.asarray(d,float);d=d[np.abs(d)>1e-12]
    if len(d)==0:return 1.,'all_zero'
    weights=stats.rankdata(np.abs(d),method='average') if rank else np.abs(d)
    observed=abs(np.dot(np.sign(d),weights))
    tol=max(1e-12,abs(observed)*1e-12)
    k=len(d)
    if k<=EXACT_MAX_NONZERO:
        if k not in _sign_cache:
            bits=np.arange(2**k,dtype=np.uint64)[:,None]>>np.arange(k,dtype=np.uint64)
            _sign_cache[k]=((bits&1).astype(np.int8)*2-1)
        null=np.abs(_sign_cache[k]@weights)
        p=float(np.mean(null>=observed-tol))
        return p,'exact'
    rng=np.random.default_rng(stable_seed(label+('_rank' if rank else '_mean')))
    extreme=0;remaining=MONTE_CARLO_RESAMPLES
    while remaining:
        size=min(10000,remaining)
        null=np.abs(rng.choice([-1.,1.],size=(size,k))@weights)
        extreme+=int(np.sum(null>=observed-tol));remaining-=size
    return (extreme+1)/(MONTE_CARLO_RESAMPLES+1),'Monte_Carlo_plus_one'

def paired_summary(x,y,label):
    x=np.asarray(x,float);y=np.asarray(y,float);d=x-y;n=len(d)
    if n<1:raise ValueError('No matched observations.')
    p,mode=sign_flip_p(d,label)
    pw,_=sign_flip_p(d,label,rank=True)
    nonzero=d[np.abs(d)>1e-12]
    wins=int(np.sum(d>1e-12));losses=int(np.sum(d< -1e-12));ties=n-wins-losses
    sign_p=float(stats.binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.
    if len(nonzero):
        ranks=stats.rankdata(np.abs(nonzero),method='average')
        rbc=float(np.dot(np.sign(nonzero),ranks)/ranks.sum())
    else:rbc=0.
    lo=hi=np.nan
    if n>=2:
        rng=np.random.default_rng(stable_seed(label+'_bootstrap'))
        boot=d[rng.integers(0,n,size=(BOOTSTRAP_RESAMPLES,n))].mean(axis=1)
        lo,hi=np.quantile(boot,[.025,.975])
    return dict(n_pairs=n,mean_method=float(x.mean()),mean_reference=float(y.mean()),
       delta_mean=float(d.mean()),delta_median=float(np.median(d)),ci95_low=float(lo),ci95_high=float(hi),
       p_raw=p,p_signed_rank=pw,p_sign_test=sign_p,rank_biserial=rbc,
       wins=wins,ties=ties,losses=losses,test_mode=mode,
       smallest_possible_two_sided_p=2**(1-len(nonzero)) if len(nonzero) else 1.)
