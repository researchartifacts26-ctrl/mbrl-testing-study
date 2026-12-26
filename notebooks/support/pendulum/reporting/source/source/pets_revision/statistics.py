"""Unit-aware summaries; undefined quantities retain explicit reasons."""
from __future__ import annotations
import itertools
import math
import numpy as np
from scipy import stats


def holm(pvalues):
    p=np.asarray(pvalues,dtype=float)
    if not len(p):return []
    order=np.argsort(p);adjusted=np.empty(len(p));running=0.
    for rank,index in enumerate(order):
        running=max(running,(len(p)-rank)*p[index]);adjusted[index]=min(1.,running)
    return adjusted.tolist()


def bootstrap_mean(values,seed=0,resamples=2000):
    x=np.asarray(values,float)
    if not len(x):return {"mean":None,"ci_low":None,"ci_high":None,"reason":"no_valid_independent_units"}
    if len(x)<2:return {"mean":float(x[0]),"ci_low":None,"ci_high":None,"reason":"one_unit_descriptive_only"}
    rng=np.random.default_rng(seed)
    means=rng.choice(x,(resamples,len(x)),replace=True).mean(1)
    return {"mean":float(x.mean()),"ci_low":float(np.quantile(means,.025)),"ci_high":float(np.quantile(means,.975)),
            "reason":None,"ci_unit":"tester_run_conditional_on_shared_assets","resamples":resamples}


def cliffs_delta(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float)
    if not len(a) or not len(b):return None
    return float(np.sign(a[:,None]-b[None,:]).mean())


def compare_independent(groups,*,seed=0,resamples=9999,family="conditional_framework_comparisons"):
    groups={k:np.asarray(v,float) for k,v in groups.items() if len(v)>=2}
    if len(groups)<2:return {"global":None,"pairs":[],"reason":"fewer_than_two_groups_with_independent_repeats"}
    names=sorted(groups)
    joined=np.concatenate([groups[n] for n in names])
    if np.all(joined==joined[0]):kw={"statistic":0.,"p_value":1.,"reason":"all_observations_identical"}
    else:
        statistic,p=stats.kruskal(*(groups[n] for n in names));kw={"statistic":float(statistic),"p_value":float(p)}
    rows=[]
    for i,(a,b) in enumerate(itertools.combinations(names,2)):
        x,y=groups[a],groups[b]
        result=stats.permutation_test((x,y),lambda x,y,axis=-1:np.mean(x,axis=axis)-np.mean(y,axis=axis),permutation_type="independent",
            vectorized=True,n_resamples=resamples,alternative="two-sided",random_state=seed+i)
        rows.append({"left":a,"right":b,"n_left":len(x),"n_right":len(y),"mean_difference":float(x.mean()-y.mean()),
                     "cliffs_delta":cliffs_delta(x,y),"p_value":float(result.pvalue),"multiplicity_family":family,
                     "test":"independent_run_label_permutation","paired":False,
                     "estimand":"difference_in_mean_run_metric_conditional_on_declared_shared_assets"})
    for row,p in zip(rows,holm([r["p_value"] for r in rows])):row["p_holm"]=p
    return {"global":{**kw,"test":"Kruskal_Wallis","hypothesis":"same_conditional_run_metric_distributions"},
            "pairs":rows,"reason":None,"note":"Rep numbers alone do not create matched blocks. No adaptive episodes are treated as independent repeats."}


def paired_blocks(values_by_method,block_manifest):
    """Optional genuinely blocked analysis; caller supplies independently verified pairing."""
    if not block_manifest.get("genuine_matching_verified"):
        return {"status":"ineligible","reason":"Matching requires a declared shared nuisance/data/training block, not equal run numbers"}
    methods=sorted(values_by_method)
    common=set.intersection(*(set(values_by_method[m]) for m in methods)) if methods else set()
    if len(methods)<3 or len(common)<3:return {"status":"inconclusive","reason":"Insufficient complete matched blocks"}
    blocks=sorted(common);arr=np.asarray([[values_by_method[m][b] for b in blocks] for m in methods],float)
    if np.all(arr==arr[0]):statistic,p=0.,1.
    else:statistic,p=stats.friedmanchisquare(*arr)
    pairs=[]
    for a,b in itertools.combinations(range(len(methods)),2):
        d=arr[a]-arr[b];observed=abs(d.mean())
        if len(d)<=20:
            perm=np.asarray(list(itertools.product([-1,1],repeat=len(d))))@d/len(d)
            pv=float(np.mean(np.abs(perm)>=observed-1e-15))
        else:
            rng=np.random.default_rng(711);perm=rng.choice([-1,1],(9999,len(d)))@d/len(d)
            pv=float((1+np.sum(np.abs(perm)>=observed))/(1+len(perm)))
        pairs.append({"left":methods[a],"right":methods[b],"mean_paired_difference":float(d.mean()),"p_value":pv})
    for row,pv in zip(pairs,holm([x["p_value"] for x in pairs])):row["p_holm"]=pv
    return {"status":"computed","global_test":"Friedman","statistic":float(statistic),"p_value":float(p),
            "block_ids":blocks,"pairs":pairs,"posthoc":"paired sign-flip with Holm; not unpaired universal ranking"}


def apfd_from_matrix(detection_matrix,costs=None,*,catalogue_validated=False):
    if not catalogue_validated:return {"APFD":None,"APFDc":None,"reason":"no_justified_independent_fault_catalogue"}
    d=np.asarray(detection_matrix,dtype=bool)
    if d.ndim!=2 or not d.size:return {"APFD":None,"APFDc":None,"reason":"empty_ordered_test_fault_detection_matrix"}
    n,m=d.shape
    if not d.any(axis=0).all():return {"APFD":None,"APFDc":None,"reason":"catalogue_has_undetected_faults_under_classical_complete_detection_formula",
                                     "detected_fault_fraction":float(d.any(axis=0).mean())}
    first=d.argmax(axis=0)+1
    value=1-float(first.sum())/(n*m)+1/(2*n)
    out={"APFD":value,"APFDc":None,"reason":None,"fault_count":m,"test_count":n}
    if costs is not None:
        c=np.asarray(costs,float)
        if c.shape!=(n,) or not np.isfinite(c).all() or (c<=0).any():
            out["APFDc_reason"]="complete_positive_exclusive_test_costs_required"
        else:out["APFDc"]=float(1-np.sum(np.cumsum(c)[first-1]-.5*c[first-1])/(m*c.sum()))
    else:out["APFDc_reason"]="missing_exclusive_test_costs"
    return out


def censoring_summary(rows):
    """Kaplan-Meier with explicit censoring; no no-failure TTF zeros."""
    durations=np.asarray([r["duration"] for r in rows],float)
    events=np.asarray([r["event"] for r in rows],bool)
    survival=1.;points=[]
    for t in np.unique(durations):
        risk=int(np.sum(durations>=t));deaths=int(np.sum((durations==t)&events));censored=int(np.sum((durations==t)&~events))
        if risk:survival*=1-deaths/risk
        points.append({"duration":float(t),"at_risk":risk,"events":deaths,"censored":censored,"survival":float(survival)})
    median=next((r["duration"] for r in points if r["survival"]<=.5),None)
    return {"points":points,"median":median,"median_reason":"not_reached" if median is None else None}
