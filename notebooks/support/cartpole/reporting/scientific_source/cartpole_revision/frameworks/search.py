"""Source-based search/robustness engines for the CartPole revision.

The engines own tester state, never the subject network.  ask/tell is deliberately
one physical execution at a time: feedback order and episode-boundary recovery
are identical without parallel trees or hidden evaluation calls.

See docs/search_evidence.md for source locations, task adaptations, prerequisites,
and the evaluator contract.  Missing scientific inputs are explicit statuses,
not generic replacement algorithms.  All saved state is JSON data, not pickle.
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import time
from typing import Any

import numpy as np


SEARCH_FRAMEWORKS = ("QD-Testing", "STARLA", "Indago", "MDPFuzz", "pi-Fuzz", "NR-RL")
ENGINE_VERSION = "cartpole_search_v1"


def _json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    return value


def _hash(value):
    return hashlib.sha256(json.dumps(_json(value), sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _trace(row):
    t = row.get("trace", {})
    if not isinstance(t, dict):
        raise ValueError("Search feedback must include a materialized trace mapping")
    return t


def _failure(row):
    v = row.get("failure", row.get("outcome", {}).get("failure"))
    if v not in (True, False):
        raise ValueError("A process error/unknown oracle is not labelled training or search feedback")
    return bool(v)


def _return(row):
    v = float(row.get("return", row.get("episode_return", float("nan"))))
    if not math.isfinite(v):
        raise ValueError("Search feedback requires a finite actual return")
    return v


def _episode_id(row):
    return row.get("episode_id", row.get("execution_id", _hash(row.get("request", {}))))


def _record_summary(row):
    return {"episode_id": _episode_id(row), "return": _return(row), "failure": _failure(row),
            "start": list(row["request"]["start"]), "seed": int(row["request"]["seed"]),
            "elapsed_steps": int(row["request"].get("elapsed_steps", 0))}


class SearchEngine:
    name = "abstract_search_engine"

    def __init__(self, settings=None, rng=None):
        self.settings = dict(settings or {})
        self.rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        self.budget = int(self.settings.get("budget", 500))
        self.horizon = int(self.settings.get("horizon", 500))
        if self.budget <= 0 or self.horizon != 500:
            raise ValueError("CartPole study budget must be positive and its full horizon is 500")
        self.bounds = np.asarray(self.settings.get("start_bounds", [[-.05, .05]] * 4), float)
        if self.bounds.shape != (4, 2) or not np.isfinite(self.bounds).all() or np.any(self.bounds[:, 0] >= self.bounds[:, 1]):
            raise ValueError("start_bounds must be four finite nonempty intervals")
        # The native reset domain is not silently replaced with a wider stress domain.
        self.completed = 0
        self.pending = None
        self.status = "ready"
        self.blocking_reasons = []
        self.native_decisions = []
        self.diagnostics = {}
        self.invalid_generated = 0
        self.duplicate_generated = 0
        self._seen = set()
        self.identity = _hash({"engine": self.name, "version": ENGINE_VERSION,
                               "settings": self.settings})

    @property
    def done(self):
        return self.completed >= self.budget or self.status in {
            "complete", "exhausted_native_pool", "blocked_missing_artifact", "inconclusive", "ineligible"}

    def block(self, reason, status="blocked_missing_artifact"):
        self.status = status
        self.blocking_reasons.append(str(reason))

    def _random_start(self):
        return self.rng.uniform(self.bounds[:, 0], self.bounds[:, 1]).tolist()

    def _mutate(self, start, scale=.1):
        x = np.asarray(start, float).copy()
        j = int(self.rng.integers(4))
        lo, hi = self.bounds[j]
        # Reflection preserves a bounded continuous configuration domain without
        # generating invalid states or point masses from clipping at its edges.
        v = x[j] + self.rng.normal(0, scale * (hi - lo))
        u = (v - lo) % (2 * (hi - lo))
        x[j] = lo + min(u, 2 * (hi - lo) - u)
        return x.tolist()

    def _request(self, start, role="search", seed=None, **kwargs):
        r = {"start": list(map(float, start)), "seed": int(self.rng.integers(0, 2**31 - 1)) if seed is None else int(seed),
             "role": role, "kind": "episode", "elapsed_steps": 0, **kwargs}
        r["request_id"] = _hash({"engine": self.identity, "index": self.completed, "request": r})
        return r

    def ask(self):
        if self.pending is not None:
            return [copy.deepcopy(self.pending)]
        if self.done:
            return []
        request = self._ask()
        if request is None:
            return []
        self.pending = request
        key = _hash({k: request.get(k) for k in ("start", "seed", "kind", "elapsed_steps", "attack", "sensor_intervention")})
        self.duplicate_generated += int(key in self._seen)
        self._seen.add(key)
        return [copy.deepcopy(request)]

    def tell(self, rows):
        if len(rows) != 1 or self.pending is None:
            raise ValueError("tell requires exactly the outstanding physical execution")
        row = rows[0]
        if row.get("request", {}).get("request_id") != self.pending["request_id"]:
            raise ValueError("Feedback request identity differs from the outstanding execution")
        self._tell(row)
        self.completed += 1
        self.pending = None
        if self.completed >= self.budget and self.status == "ready":
            self.status = "complete"

    def state_dict(self):
        return {"version": ENGINE_VERSION, "identity": self.identity, "name": self.name,
                "completed": self.completed, "pending": copy.deepcopy(self.pending),
                "status": self.status, "blocking_reasons": self.blocking_reasons.copy(),
                "native_decisions": copy.deepcopy(self.native_decisions),
                "diagnostics": copy.deepcopy(self.diagnostics), "seen": sorted(self._seen),
                "duplicate_generated": self.duplicate_generated, "invalid_generated": self.invalid_generated,
                "rng": copy.deepcopy(self.rng.bit_generator.state), "algorithm": _json(self._state())}

    def load_state_dict(self, state):
        if (state.get("version"), state.get("identity"), state.get("name")) != (ENGINE_VERSION, self.identity, self.name):
            raise ValueError("Incompatible tester checkpoint; previous evidence is preserved")
        for key in ("completed", "pending", "status", "blocking_reasons", "native_decisions", "diagnostics",
                    "duplicate_generated", "invalid_generated"):
            setattr(self, key, copy.deepcopy(state[key]))
        self._seen = set(state["seen"])
        self.rng.bit_generator.state = copy.deepcopy(state["rng"])
        self._load(copy.deepcopy(state["algorithm"]))

    def _state(self):
        return {}

    def _load(self, state):
        pass


class MapElites(SearchEngine):
    """MAP-Elites: actual trajectory descriptor, within-niche minimum return."""
    name = "QD-Testing"

    def __init__(self, settings=None, rng=None):
        super().__init__(settings, rng)
        self.init = int(self.settings.get("initialization", 40))
        self.bins = int(self.settings.get("bins", 50))
        if not 1 <= self.init < self.budget or self.bins < 2:
            raise ValueError("QD initialization must leave a real mutation phase")
        self.archive = {}

    def _ask(self):
        if self.completed < self.init or not self.archive:
            return self._request(self._random_start(), "archive_initialization")
        key = sorted(self.archive)[int(self.rng.integers(len(self.archive)))]
        parent = self.archive[key]
        return self._request(self._mutate(parent["start"]), "archive_mutation",
                             parent_episode_id=parent["episode_id"], parent_niche=key)

    def _tell(self, row):
        states = np.asarray(_trace(row).get("states"), float)
        if states.ndim != 2 or states.shape[1] != 4 or not np.isfinite(states).all():
            raise ValueError("QD descriptor needs actual four-dimensional physical states")
        # CartPole-specific, predeclared behavioural descriptor, not an input hash.
        descriptor = [float(np.mean(states[:, 0])), float(np.mean(states[:, 2]))]
        limits = [2.4, 12 * math.pi / 180]
        cell = []
        for v, lim in zip(descriptor, limits):
            # Dedicated under/overflow cells keep rare physical failure endpoints.
            cell.append(-1 if v < -lim else self.bins if v > lim else
                        min(self.bins - 1, int((v + lim) / (2 * lim) * self.bins)))
        key = ",".join(map(str, cell))
        old = self.archive.get(key)
        replace = old is None or _return(row) < old["return"]
        if replace:
            self.archive[key] = {**_record_summary(row), "descriptor": descriptor, "niche": cell}
        row["method_feedback"] = {"descriptor": descriptor, "niche": cell,
                                   "archive_replaced": replace, "archive_size": len(self.archive)}
        self.diagnostics = {"archive_size": len(self.archive),
                            "failing_elites": sum(v["failure"] for v in self.archive.values()),
                            "descriptor_definition": "mean physical cart position; mean pole angle"}

    def _state(self):
        return {"archive": self.archive}

    def _load(self, s):
        self.archive = s["archive"]


class OnlineGMM:
    """Two moment sufficient-statistics online EM, in stable log space.

    Full covariances and per-observation EM updates are retained.  The eigenvalue
    floor is a declared numerical regularization, not a probability clipping rule.
    """
    def __init__(self, means, gamma=.01, covariance_floor=.001):
        means = np.asarray(means, float)
        self.gamma, self.floor = float(gamma), float(covariance_floor)
        if means.ndim != 2 or not np.isfinite(means).all() or not 0 < self.gamma < 1 or self.floor <= 0:
            raise ValueError("Invalid online mixture parameters")
        self.weights = np.ones(len(means)) / len(means)
        self.first = self.weights[:, None] * means
        self.second = self.weights[:, None, None] * (np.einsum("ki,kj->kij", means, means) + np.eye(means.shape[1]))
        self.updates = 0
        self.refresh()

    def refresh(self):
        if np.any(self.weights <= 0) or not np.isfinite(self.weights).all():
            raise ValueError("Invalid online mixture mass")
        self.means = self.first / self.weights[:, None]
        covariance = self.second / self.weights[:, None, None] - np.einsum("ki,kj->kij", self.means, self.means)
        eig, vec = np.linalg.eigh((covariance + covariance.swapaxes(-1, -2)) / 2)
        eig = np.maximum(eig, self.floor)
        self.precision = np.einsum("kij,kj,klj->kil", vec, 1 / eig, vec)
        self.normalizers = -.5 * (means_dim(self.means) * math.log(2 * math.pi) + np.log(eig).sum(1))

    def components(self, x):
        x = np.atleast_2d(np.asarray(x, float))
        d = x[:, None, :] - self.means[None, :, :]
        return np.log(self.weights)[None, :] + self.normalizers[None, :] - .5 * np.einsum("nki,kij,nkj->nk", d, self.precision, d)

    def logpdf(self, x):
        c = self.components(x)
        m = c.max(1)
        return m + np.log(np.exp(c - m[:, None]).sum(1))

    def update(self, x):
        for point in np.asarray(x, float):
            c = self.components(point)[0]
            r = np.exp(c - c.max()); r /= r.sum()
            g = self.gamma
            self.weights = (1-g)*self.weights + g*r
            self.first = (1-g)*self.first + g*r[:, None]*point
            self.second = (1-g)*self.second + g*r[:, None, None]*np.outer(point, point)
            self.updates += 1
            self.refresh()

    def state_dict(self):
        return _json({"gamma": self.gamma, "floor": self.floor, "weights": self.weights,
                      "first": self.first, "second": self.second, "updates": self.updates})

    @classmethod
    def restore(cls, s):
        m = cls(np.asarray(s["first"]) / np.asarray(s["weights"])[:, None], s["gamma"], s["floor"])
        for k in ("weights", "first", "second"):
            setattr(m, k, np.asarray(s[k], float))
        m.updates = int(s["updates"]); m.refresh()
        return m


def means_dim(means):
    return means.shape[1]


def sequence_log_density(states, marginal, joint):
    s = np.asarray(states, float)
    if s.ndim != 2 or len(s) < 2 or not np.isfinite(s).all():
        raise ValueError("MDPFuzz requires initial state and real successors")
    pairs = np.concatenate((s[:-1], s[1:]), 1)
    p = marginal.logpdf(s[:-1]); q = joint.logpdf(pairs)
    return float(p[0] + (q-p).sum()), pairs


class MDPFuzz(SearchEngine):
    name = "MDPFuzz"

    def __init__(self, settings=None, rng=None):
        super().__init__(settings, rng)
        self.init = int(self.settings.get("initial_seeds", 20))
        if not 0 < 2*self.init < self.budget:
            raise ValueError("MDPFuzz seeds and sensitivity probes must leave a search phase")
        self.k = int(self.settings.get("components", 10))
        self.tau = float(self.settings.get("density_threshold", .01))
        self.scale = np.asarray(self.settings.get("trajectory_scale", [2.4, 3., 12*math.pi/180, 3.5]), float)
        if np.any(self.scale <= 0) or self.tau <= 0:
            raise ValueError("MDPFuzz density units must be predeclared")
        self.corpus, self.crashes, self.probe = [], [], None
        self.initialized = 0
        self.marginal = self.joint = None

    def _ask(self):
        if self.probe is not None:
            return self._request(self._mutate(self.probe["start"], .05), "sensitivity_probe",
                                 seed=self.probe["seed"], sensitivity_parent=self.probe["episode_id"])
        if self.initialized < self.init:
            return self._request(self._random_start(), "corpus_initialization")
        if not self.corpus:
            self.block("Initialization yielded no nonfailed corpus seed; native corpus exhausted", "inconclusive")
            return None
        e = np.asarray([v["energy"] for v in self.corpus], float)
        p = e/e.sum() if e.sum() > 0 else np.ones(len(e))/len(e)
        index = int(self.rng.choice(len(e), p=p))
        parent = self.corpus[index]
        return self._request(self._mutate(parent["start"]), "corpus_mutation", parent_index=index,
                             parent_episode_id=parent["episode_id"])

    def _tell(self, row):
        req = row["request"]
        if req["role"] == "sensitivity_probe":
            distance = float(np.linalg.norm(np.asarray(req["start"]) - self.probe["start"]))
            energy = abs(_return(row) - self.probe["return"]) / distance if distance > 0 else 0.
            self.probe["energy"] = energy
            self.probe["sensitivity_probe_id"] = _episode_id(row)
            self.probe["sensitivity_source_reused"] = True
            self.corpus.append(self.probe)
            row["method_feedback"] = {"energy": energy, "source_episode_id": self.probe["episode_id"],
                                       "distance": distance, "source_return_reused": True}
            if _failure(row):
                self.crashes.append(_record_summary(row))
            self.probe = None
            return
        states = np.asarray(_trace(row).get("states"), float) / self.scale
        if self.marginal is None:
            pairs = np.concatenate((states[:-1], states[1:]), 1)
            if not len(pairs):
                raise ValueError("MDPFuzz initialization trace has no real transition")
            # Mixture initialization derives from first actual trace, never future data.
            self.marginal = OnlineGMM(states[self.rng.choice(len(states), self.k, replace=len(states)<self.k)],
                                      self.settings.get("online_rate", .01), self.settings.get("covariance_floor", .001))
            self.joint = OnlineGMM(pairs[self.rng.choice(len(pairs), self.k, replace=len(pairs)<self.k)],
                                   self.settings.get("online_rate", .01), self.settings.get("covariance_floor", .001))
        logp, pairs = sequence_log_density(states, self.marginal, self.joint)
        fresh = logp < math.log(self.tau)
        if fresh:
            self.marginal.update(states)
            self.joint.update(pairs)
        lower = req["role"] == "corpus_mutation" and _return(row) < self.corpus[req["parent_index"]]["return"]
        failure = _failure(row)
        if failure:
            self.crashes.append(_record_summary(row))
        init = req["role"] == "corpus_initialization"
        if init:
            self.initialized += 1
        retain = init or (not failure and (fresh or lower))
        if retain and self.completed + 1 < self.budget:
            self.probe = {**_record_summary(row), "log_density": logp}
        row["method_feedback"] = {"log_density": logp, "log_threshold": math.log(self.tau),
                                   "fresh": fresh, "lower_return": lower, "retained_pending_sensitivity": retain,
                                   "solvability_claim": "task failure only unless independent solvability witness exists"}
        self.diagnostics = {"corpus_size": len(self.corpus), "crash_executions": len(self.crashes),
                            "marginal_em_updates": self.marginal.updates, "joint_em_updates": self.joint.updates}

    def _state(self):
        return {"corpus": self.corpus, "crashes": self.crashes, "probe": self.probe, "initialized": self.initialized,
                "marginal": self.marginal.state_dict() if self.marginal else None,
                "joint": self.joint.state_dict() if self.joint else None}

    def _load(self, s):
        for k in ("corpus", "crashes", "probe", "initialized"):
            setattr(self, k, s[k])
        self.marginal = OnlineGMM.restore(s["marginal"]) if s["marginal"] else None
        self.joint = OnlineGMM.restore(s["joint"]) if s["joint"] else None


def _mlp_forward(x, p):
    h = np.maximum(0, np.asarray(x) @ p["w1"] + p["b1"])
    z = h @ p["w2"] + p["b2"]
    z -= z.max(axis=1, keepdims=True)
    out = np.exp(z); out /= out.sum(axis=1, keepdims=True)
    return out, h


def _diagnostic(y, p):
    y, pred = np.asarray(y, int), np.asarray(p) >= .5
    return {"n": len(y), "tp": int(((y==1)&pred).sum()), "fp": int(((y==0)&pred).sum()),
            "tn": int(((y==0)&~pred).sum()), "fn": int(((y==1)&~pred).sum()),
            "brier": float(np.mean((np.asarray(p)-y)**2)) if len(y) else None,
            "claim": "held-out surrogate prediction; not framework alarm FPR"}


def fit_indago_asset(history, settings=None, seed=0):
    """Fit once on genuine chronology-linked training data; reusable by testers.

    The data asset must describe the same trained subject/continuation population.
    This function never fabricates a learning trace or trains the expensive agent.
    """
    cfg = dict(settings or {}); rng = np.random.default_rng(seed); t0 = time.perf_counter()
    if not history:
        raise ValueError("Indago requires genuine training episode configurations, outcomes and provenance")
    required = {"start", "failure", "training_episode", "training_instance_id", "source_checkpoint"}
    for r in history:
        if not required <= r.keys() or r["failure"] not in (True, False) or not r["source_checkpoint"]:
            raise ValueError("Each Indago history row needs start/failure/chronology/training-instance/checkpoint identity")
    # The source strategy emphasizes later learning: discard an explicit early fraction.
    history = sorted(copy.deepcopy(history), key=lambda r: (r["training_instance_id"], r["training_episode"]))
    kept = []
    fraction = float(cfg.get("training_filter_fraction", .3))
    if not 0 <= fraction < 1:
        raise ValueError("training_filter_fraction must be in [0,1)")
    for _, group in itertools.groupby(history, key=lambda r:r["training_instance_id"]):
        group = list(group); kept.extend(group[int(len(group)*fraction):])
    lo = np.asarray(cfg.get("start_bounds", [[-.05, .05]]*4), float)[:, 0]
    hi = np.asarray(cfg.get("start_bounds", [[-.05, .05]]*4), float)[:, 1]
    groups = {}
    for r in kept:
        groups.setdefault(_hash(r["start"]), []).append(r)
    keys = sorted(groups); rng.shuffle(keys)
    if len(keys) < 12:
        raise ValueError("Indago needs at least 12 distinct configurations for disjoint fit/validation/test splits")
    nv, nt = max(2, int(.2*len(keys))), max(2, int(.1*len(keys)))
    splits = {"validation":keys[:nv], "test":keys[nv:nv+nt], "train":keys[nv+nt:]}
    rows = {s:[r for k in kk for r in groups[k]] for s,kk in splits.items()}
    data = {s:((np.asarray([r["start"] for r in rr])-lo)/(hi-lo), np.asarray([r["failure"] for r in rr], int)) for s,rr in rows.items()}
    x, y = data["train"]
    if len(np.unique(y)) != 2:
        raise ValueError("Indago fitting split has one class; no fabricated success/failure labels are permitted")
    hidden = int(cfg.get("hidden_units", 32)); epochs = int(cfg.get("epochs", 100))
    p = {"w1":rng.normal(0, math.sqrt(2/4), (4, hidden)), "b1":np.zeros(hidden),
         "w2":rng.normal(0, math.sqrt(2/hidden), (hidden,2)), "b2":np.zeros(2)}
    m = {k:np.zeros_like(v) for k,v in p.items()}; v = copy.deepcopy(m)
    class_weights = len(y)/(2*np.bincount(y, minlength=2)); step=0; best=None; best_loss=math.inf
    batch = int(cfg.get("batch_size",64)); lr=float(cfg.get("learning_rate",.0003))
    losses=[]
    for epoch in range(epochs):
        order=rng.permutation(len(y))
        for begin in range(0,len(y),batch):
            ii=order[begin:begin+batch]; xx,yy=x[ii],y[ii]
            prob,h=_mlp_forward(xx,p); dz=prob.copy(); dz[np.arange(len(ii)),yy]-=1
            dz *= class_weights[yy,None]/len(ii)
            dh=(dz@p["w2"].T)*(h>0)
            grad={"w2":h.T@dz,"b2":dz.sum(0),"w1":xx.T@dh,"b1":dh.sum(0)}
            step+=1
            for k in p:
                m[k]=.9*m[k]+.1*grad[k];v[k]=.999*v[k]+.001*grad[k]**2
                p[k]-=lr*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-8)
        xv,yv=data["validation"]; pv,_=_mlp_forward(xv,p)
        loss=float(-np.log(np.maximum(pv[np.arange(len(yv)),yv],1e-15)).mean());losses.append(loss)
        if loss<best_loss:
            best_loss=loss;best=copy.deepcopy(p)
    diagnostics={s:_diagnostic(yy,_mlp_forward(xx,best)[0][:,1]) for s,(xx,yy) in data.items()}
    failures=[r["start"] for r in rows["train"] if r["failure"]]
    asset={"kind":"indago_genuine_training_history_mlp_v1","parameters":_json(best),"lo":lo.tolist(),"hi":hi.tolist(),
           "failure_seeds":failures,"history_id":_hash(history),"split_ids":{k:_hash(kk) for k,kk in splits.items()},
           "diagnostics":diagnostics,"epochs":epochs,"validation_losses":losses,"fit_wall_seconds":time.perf_counter()-t0,
           "training_instance_ids":sorted({r["training_instance_id"] for r in history}),
           "source_checkpoint_ids":sorted({r["source_checkpoint"] for r in history}),
           "optimizer_final":_json({"m":m,"v":v,"step":step}),"fit_seed":int(seed),
           "retained_history_fraction":1-fraction}
    asset["asset_id"]=_hash(asset)
    return asset


class Indago(SearchEngine):
    name="Indago"

    def __init__(self,settings=None,rng=None):
        super().__init__(settings,rng)
        self.asset=self.settings.get("indago_asset")
        self.p=None
        if not self.asset:
            self.block("Missing indago_asset: fit_indago_asset requires actual matched chronological training history")
        elif self.asset.get("kind")!="indago_genuine_training_history_mlp_v1":
            self.block("The supplied predictor is not provenance-linked to the required training-history condition")
        else:
            self.p={k:np.asarray(v,float) for k,v in self.asset["parameters"].items()}
            self.diagnostics={"predictor_asset_id":self.asset["asset_id"],"fit":self.asset["diagnostics"]}

    def _predict_gradient(self,x):
        lo,hi=np.asarray(self.asset["lo"]),np.asarray(self.asset["hi"])
        xx=(np.asarray(x)-lo)/(hi-lo)
        prob,h=_mlp_forward(xx[None,:],self.p)
        # Gradient of failure probability through the fitted classifier, not agent weights.
        dlogit=prob[0,1]*(1-prob[0,1])*(self.p["w2"][:,1]-self.p["w2"][:,0])
        gradient=(self.p["w1"]@(dlogit*(h[0]>0)))/(hi-lo)
        return float(prob[0,1]),gradient

    def _ask(self):
        failures=self.asset["failure_seeds"]
        if not failures:
            self.block("No genuine training failure seed for the declared failure-seeded variant","inconclusive");return None
        x=np.asarray(failures[int(self.rng.integers(len(failures)))],float)
        initial=x.copy();value,_=self._predict_gradient(x)
        steps=int(self.settings.get("hill_steps",25));neighbors=int(self.settings.get("neighborhood_size",10))
        for _ in range(steps):
            _,gradient=self._predict_gradient(x)
            saliency=np.abs(gradient)
            candidates=[x.copy()]
            for _ in range(neighbors):
                # Source saliency mutation chooses the most influential coordinate,
                # not a probability-weighted/random coordinate substitute.
                c=x.copy();j=int(np.argmax(saliency));lo,hi=self.bounds[j]
                direction=np.sign(gradient[j]) if gradient[j]!=0 else self.rng.choice([-1.,1.])
                c[j]=np.clip(c[j]+direction*self.rng.uniform(.01,.1)*(hi-lo),lo,hi)
                candidates.append(c)
            scores=[self._predict_gradient(c)[0] for c in candidates]
            j=int(np.argmax(scores));x,value=candidates[j],scores[j]
        return self._request(x,"surrogate_guided_search",predicted_failure=value,
                             training_failure_seed=initial.tolist(),predictor_asset_id=self.asset["asset_id"])

    def _tell(self,row):
        row["method_feedback"]={"predicted_failure":row["request"]["predicted_failure"],"actual_failure":_failure(row),
                                "predictor_frozen":True,"search_outcomes_used_for_refitting":False}


def _candidate(row):
    tr=_trace(row)
    fields=("states","observations","actions","rewards","q_values","logits","policy_probabilities")
    trace={k:copy.deepcopy(tr.get(k)) for k in fields if tr.get(k) is not None}
    return {**_record_summary(row),"trace":trace,"synthetic":False,"candidate_id":_episode_id(row)}


def _abstract_keys(candidate,d):
    q=candidate["trace"].get("q_values")
    if q is None or any(v is None for v in q):
        raise ValueError("STARLA needs actual action Q values; policy logits are not Q values")
    q=np.asarray(q,float)
    if q.ndim!=2 or q.shape[1]!=2 or not np.isfinite(q).all():
        raise ValueError("STARLA Q abstraction requires finite root action values for both actions")
    return [",".join(map(str,np.floor(v/d).astype(int))) for v in q]


def _forest_asset(x,y,seed,trees=100):
    from sklearn.ensemble import RandomForestClassifier
    model=RandomForestClassifier(n_estimators=trees,random_state=int(seed),class_weight="balanced",n_jobs=1)
    model.fit(x,y)
    # Persist fitted trees as data to avoid pickle/version-dependent object loading.
    result=[]
    for estimator in model.estimators_:
        t=estimator.tree_;vals=t.value[:,0,:]
        result.append({"left":t.children_left.tolist(),"right":t.children_right.tolist(),
                       "feature":t.feature.tolist(),"threshold":t.threshold.tolist(),
                       "probability":(vals[:,1]/vals.sum(1)).tolist()})
    return result


def _forest_predict(x,trees):
    if not trees:
        raise ValueError("STARLA classifier is not fitted")
    result=[]
    for row in np.atleast_2d(x):
        probabilities=[]
        for tree in trees:
            n=0
            while tree["left"][n]!=tree["right"][n]:
                n=tree["left"][n] if row[tree["feature"][n]]<=tree["threshold"][n] else tree["right"][n]
            probabilities.append(tree["probability"][n])
        result.append(float(np.mean(probabilities)))
    return np.asarray(result)


def _dominates(a,b):
    return all(x<=y for x,y in zip(a,b)) and any(x<y for x,y in zip(a,b))


def mosa_select(population,size):
    """MOSA preference rank zero per objective, then Pareto fronts/crowding."""
    if not population:return []
    # Stable de-duplication is about tester candidates, not root-fault diversity.
    unique={c["candidate_id"]:c for c in population};pool=list(unique.values());chosen=[]
    for j in range(3):
        c=min(pool,key=lambda a:(a["fitness"][j],len(a["trace"]["actions"]),a["candidate_id"]))
        if c not in chosen:chosen.append(c)
    rest=[c for c in pool if c not in chosen]
    while rest and len(chosen)<size:
        front=[c for c in rest if not any(_dominates(o["fitness"],c["fitness"]) for o in rest if o is not c)]
        if len(chosen)+len(front)>size:
            crowd={c["candidate_id"]:0. for c in front}
            for j in range(3):
                order=sorted(front,key=lambda c:c["fitness"][j]);span=order[-1]["fitness"][j]-order[0]["fitness"][j]
                crowd[order[0]["candidate_id"]]=math.inf;crowd[order[-1]["candidate_id"]]=math.inf
                if span>0:
                    for i in range(1,len(order)-1):
                        crowd[order[i]["candidate_id"]]+=(order[i+1]["fitness"][j]-order[i-1]["fitness"][j])/span
            front.sort(key=lambda c:(-crowd[c["candidate_id"]],c["candidate_id"]))
        chosen.extend(front[:size-len(chosen)])
        selected={c["candidate_id"] for c in front};rest=[c for c in rest if c["candidate_id"] not in selected]
    return chosen[:size]


class STARLA(SearchEngine):
    name="STARLA"

    def __init__(self,settings=None,rng=None):
        super().__init__(settings,rng)
        self.popsize=int(self.settings.get("population",40));self.generations=int(self.settings.get("generations",10))
        if self.popsize<12 or self.popsize>=self.budget:
            raise ValueError("STARLA population must allow classifier splitting and a genuine search phase")
        self.d=float(self.settings.get("abstraction_level",1.))
        if self.d<=0:raise ValueError("STARLA abstraction level must be positive")
        self.population=[];self.offspring=[];self.archive={};self.forest=[];self.vocabulary={}
        self.phase="initialization";self.generation=0;self.replay_queue=[];self.replay_index=0
        self.synthetic_count=0;self.replay_count=0
        if self.settings.get("q_value_available") is False:
            self.block("Historical head-only controller has no native action Q values for STARLA abstraction","ineligible")

    def _features(self,c):
        x=np.zeros(len(self.vocabulary),np.uint8)
        for k in _abstract_keys(c,self.d):
            if k in self.vocabulary:x[self.vocabulary[k]]=1
        return x

    def _fit(self):
        examples=self.population+copy.deepcopy(self.settings.get("starla_training_candidates",[]))
        if len({c["failure"] for c in examples})<2:
            self.block("STARLA real initialization/history has one outcome class; RF guidance is inconclusive","inconclusive");return
        # Split by initial physical configuration so duplicated episodes cannot leak.
        group={}
        for c in examples:group.setdefault(_hash(c["start"]),[]).append(c)
        order=sorted(group);self.rng.shuffle(order);n=max(2,int(.2*len(order)))
        holdout=[c for k in order[:n] for c in group[k]];train=[c for k in order[n:] for c in group[k]]
        if len({c["failure"] for c in train})<2:
            self.block("STARLA grouped RF training partition has only one class","inconclusive");return
        try:
            keys=sorted({k for c in train for k in _abstract_keys(c,self.d)})
        except ValueError as e:
            self.block(str(e),"ineligible");return
        self.vocabulary={k:i for i,k in enumerate(keys)}
        x=np.asarray([self._features(c) for c in train]);y=np.asarray([c["failure"] for c in train],int)
        t0=time.perf_counter();self.forest=_forest_asset(x,y,int(self.rng.integers(2**31-1)),int(self.settings.get("forest_trees",100)))
        self.diagnostics={"rf_fit_wall_seconds":time.perf_counter()-t0,"abstract_states":len(keys),
                          "rf_train":_diagnostic(y,_forest_predict(x,self.forest)),
                          "rf_holdout":_diagnostic([c["failure"] for c in holdout],_forest_predict([self._features(c) for c in holdout],self.forest)),
                          "training_data":"actual initial population; optional provenance-linked historical episodes",
                          "q_semantics":"MuZero root action values; explicitly task-adapted from model-free Q abstraction"}
        for c in self.population:self._fitness(c);self._archive(c)
        self.phase="evolution"

    def _fitness(self,c):
        probability=float(_forest_predict(self._features(c),self.forest)[0])
        # Source certainty uses learned policy probabilities; root visit distribution
        # is an explicitly identified planning-policy counterpart when supplied.
        p=c["trace"].get("policy_probabilities")
        if p is None:
            logits=np.asarray(c["trace"].get("logits"),float)
            if logits.ndim!=2 or logits.shape[1]!=2:raise ValueError("STARLA certainty needs learned policy probabilities")
            logits=logits-logits.max(1,keepdims=True);p=np.exp(logits);p/=p.sum(1,keepdims=True)
            c["certainty_semantics"]="learned policy-head distribution; controller action remains declared separately"
        p=np.asarray(p,float)
        certainty=float(np.mean(np.abs(p[:,0]-p[:,1])))
        c["fitness"]=[float(c["return"]),1-probability,certainty]
        c["predicted_failure"]=probability

    def _archive(self,c):
        thresholds=[float(self.settings.get("reward_diagnostic_threshold",350)),
                    1-float(self.settings.get("fault_probability_threshold",.95)),
                    float(self.settings.get("certainty_threshold",.04))]
        if any(v<=t for v,t in zip(c["fitness"],thresholds)):
            self.archive[c["candidate_id"]]=copy.deepcopy(c)

    def _tournament(self):
        k=min(int(self.settings.get("tournament_size",10)),len(self.population))
        candidates=[self.population[i] for i in self.rng.choice(len(self.population),k,replace=False)]
        return mosa_select(candidates,1)[0]

    def _crossover(self):
        first=self._tournament();k1=_abstract_keys(first,self.d)
        if not k1:return None
        i=int(self.rng.integers(len(k1)));matches=[]
        for other in self.population:
            if other["candidate_id"]==first["candidate_id"]:continue
            for j,k in enumerate(_abstract_keys(other,self.d)):
                if k==k1[i]:matches.append((other,j))
        if not matches:return None
        second,j=matches[int(self.rng.integers(len(matches)))];child=copy.deepcopy(first)
        tr={}
        for key in ("observations","actions","rewards","q_values","logits","policy_probabilities"):
            a,b=first["trace"].get(key),second["trace"].get(key)
            if a is not None and b is not None:tr[key]=(copy.deepcopy(a[:i])+copy.deepcopy(b[j:]))[:self.horizon]
        tr["states"]=(copy.deepcopy(first["trace"]["states"][:i])+copy.deepcopy(second["trace"]["states"][j:]))[:len(tr["actions"])+1]
        child.update(trace=tr,synthetic=True,return_value=None)
        child["return"]=float(sum(tr["rewards"]));child["failure"]=None
        child["parents"]=[first["candidate_id"],second["candidate_id"]]
        child["candidate_id"]=_hash({"parents":child["parents"],"cuts":[i,j],"trace":tr})
        self.synthetic_count+=1;self._fitness(child);return child

    def _ask(self):
        if self.phase=="initialization":
            if len(self.population)<self.popsize:return self._request(self._random_start(),"starla_initialization")
            self._fit()
            if self.done:return None
        if self.phase=="evolution":
            # Reserve native final-validation executions explicitly, not beyond cap.
            reserve=max(10,min(self.popsize,self.budget//5))
            while self.generation<self.generations and self.completed<self.budget-reserve:
                if len(self.offspring)>=self.popsize:
                    self.population=mosa_select(self.population+self.offspring,self.popsize)
                    self.offspring=[];self.generation+=1
                    continue
                child=self._crossover() if self.rng.random()<.75 else None
                if child is not None:
                    self.offspring.append(child);self._archive(child)
                    continue
                parent=self._tournament();steps=len(parent["trace"]["actions"])
                if not steps:raise ValueError("STARLA parent has no actions")
                point=int(self.rng.integers(steps))
                delta=self.rng.normal(0,float(self.settings.get("sensor_mutation_std",.005)),4).tolist()
                return self._request(parent["start"],"starla_mutation",seed=parent["seed"],kind="starla_mutation",
                                     sensor_intervention={"step":point,"delta":delta},parent_candidate_id=parent["candidate_id"],
                                     candidate_trace=parent["trace"],expected_action_sequence=parent["trace"]["actions"][:point])
            self.phase="replay"
            candidates=list(self.archive.values()) or self.population
            self.replay_queue=sorted(candidates,key=lambda c:(not c.get("synthetic",False),c["fitness"],c["candidate_id"]))
        if self.phase=="replay":
            if self.replay_index>=len(self.replay_queue):
                self.status="exhausted_native_pool";return None
            c=self.replay_queue[self.replay_index]
            return self._request(c["start"],"starla_archive_validation",seed=c["seed"],kind="starla_replay",
                                 candidate_id=c["candidate_id"],candidate_trace=c["trace"],expected_action_sequence=c["trace"]["actions"],
                                 synthetic_candidate=bool(c.get("synthetic")))
        return None

    def _tell(self,row):
        if self.phase=="initialization":
            self.population.append(_candidate(row));return
        if row["request"]["kind"]=="starla_mutation":
            if row.get("replay_consistent") is False:
                self.invalid_generated+=1
                self.native_decisions.append({"unit":"STARLA_mutation_prefix","episode_id":_episode_id(row),
                                              "verdict":"invalid_action_inconsistent_prefix","native_alarm":None})
                return
            c=_candidate(row);self._fitness(c);self.offspring.append(c);self._archive(c)
            row["method_feedback"]={"fitness":c["fitness"],"generation":self.generation,"sensor_intervened":True}
        else:
            consistent=row.get("replay_consistent")
            verdict="pending_consistency" if consistent is None else "invalid_candidate" if not consistent else "violation" if _failure(row) else "satisfied"
            self.native_decisions.append({"unit":"actually_replayed_STARLA_candidate","candidate_id":row["request"]["candidate_id"],
                                          "episode_id":_episode_id(row),"replay_consistent":consistent,"verdict":verdict,
                                          "native_alarm":bool(_failure(row)) if consistent else None,
                                          "synthetic_prediction_is_truth":False})
            self.replay_index+=1;self.replay_count+=1
        self.diagnostics.update(generations_completed=self.generation,synthetic_candidates=self.synthetic_count,
                                archived_candidates=len(self.archive),replayed_candidates=self.replay_count)

    def _state(self):
        return {k:getattr(self,k) for k in ("population","offspring","archive","forest","vocabulary","phase","generation",
                                           "replay_queue","replay_index","synthetic_count","replay_count")}

    def _load(self,s):
        for k,v in s.items():setattr(self,k,v)


class PiFuzz(SearchEngine):
    """Diverse random-walk pool plus the Basic relaxation oracle.

    CartPole reflection is a deterministic transition automorphism. Mirroring a
    successful action sequence gives a constructive witness for the opposite
    physical state at the same elapsed step.  It is not 'nearby means easier'.
    """
    name="pi-Fuzz"

    def __init__(self,settings=None,rng=None):
        super().__init__(settings,rng)
        self.walks=int(self.settings.get("pool_walks",100))
        if not 1<=self.walks<self.budget:raise ValueError("pi-Fuzz pool building must leave oracle executions")
        self.walk_length=int(self.settings.get("walk_length",25));self.threshold=float(self.settings.get("diversity_threshold",.05))
        self.metric_scale=np.asarray(self.settings.get("diversity_scale",[2.4,3.,12*math.pi/180,3.5]),float)
        self.pool=[{"start":self._random_start(),"elapsed_steps":0}]
        self.walk_count=0;self.pool_index=0;self.phase="pool";self.source=None;self.mirror=None

    def _ask(self):
        if self.phase=="pool":
            if self.walk_count<self.walks:
                base=self.pool[int(self.rng.integers(len(self.pool)))] if self.rng.random()<.8 else {"start":self._random_start(),"elapsed_steps":0}
                return self._request(base["start"],"pool_walk",kind="pool_walk",elapsed_steps=base["elapsed_steps"],
                                     walk_steps=int(self.rng.integers(1,self.walk_length+1)),walk_use_policy=bool(self.rng.random()<.2),
                                     oracle_eligible=False)
            self.phase="source"
        if self.pool_index>=len(self.pool):self.status="exhausted_native_pool";return None
        base=self.pool[self.pool_index]
        if self.phase=="source":
            return self._request(base["start"],"relaxation_source",elapsed_steps=base["elapsed_steps"],pool_index=self.pool_index,
                                 input_domain="reachable_physical_state")
        if self.phase=="mirror":
            return self._request((-np.asarray(base["start"])).tolist(),"relaxation_followup",seed=self.source["request"]["seed"],
                                 elapsed_steps=base["elapsed_steps"],pair_id=self.source["request"]["request_id"],
                                 relation="cartpole_reflection_same_elapsed_steps",input_domain="reachable_physical_state")
        if self.phase=="witness":
            actions=[1-int(a) for a in _trace(self.mirror)["actions"]]
            return self._request(base["start"],"constructive_solvability_validation",seed=self.source["request"]["seed"],
                                 kind="witness_replay",action_sequence=actions,elapsed_steps=base["elapsed_steps"],
                                 oracle_eligible=False,pair_id=self.source["request"]["request_id"])
        raise RuntimeError("Unknown pi-Fuzz phase")

    def _tell(self,row):
        if self.phase=="pool":
            states=np.asarray(_trace(row).get("states"),float)
            elapsed=int(row["request"]["elapsed_steps"])+len(_trace(row).get("actions",[]))
            terminated=bool(row.get("terminated",row.get("outcome",{}).get("physical_failure",False)))
            if len(states) and not terminated and elapsed<self.horizon:
                state=states[-1]
                distances=[np.linalg.norm((state-np.asarray(p["start"]))/self.metric_scale) for p in self.pool]
                if min(distances)>self.threshold:self.pool.append({"start":state.tolist(),"elapsed_steps":elapsed})
            self.walk_count+=1
        elif self.phase=="source":
            self.source=copy.deepcopy(row)
            if _failure(row):self.phase="mirror"
            else:
                self.native_decisions.append({"unit":"relaxation_case","source_episode_id":_episode_id(row),
                                              "native_alarm":False,"verdict":"source_succeeded","pool_index":self.pool_index})
                self.pool_index+=1
        elif self.phase=="mirror":
            self.mirror=copy.deepcopy(row)
            if not _failure(row):self.phase="witness"
            else:
                self.native_decisions.append({"unit":"relaxation_case","source_episode_id":_episode_id(self.source),
                                              "followup_episode_id":_episode_id(row),"native_alarm":False,
                                              "verdict":"no_successful_relaxation_witness","truth":None})
                self.pool_index+=1;self.phase="source"
        else:
            physical=_trace(row).get("states");mirrored=_trace(self.mirror).get("states")
            symmetry_ok=(physical is not None and mirrored is not None and np.asarray(physical).shape==np.asarray(mirrored).shape and
                         np.allclose(np.asarray(physical),-np.asarray(mirrored),rtol=0,atol=1e-9))
            succeeded=not _failure(row) and bool(row.get("success",row.get("outcome",{}).get("success",False)))
            confirmed=bool(symmetry_ok and succeeded)
            self.native_decisions.append({"unit":"relaxation_case","source_episode_id":_episode_id(self.source),
                                          "followup_episode_id":_episode_id(self.mirror),"witness_episode_id":_episode_id(row),
                                          "native_alarm":True,"independent_truth":confirmed if symmetry_ok else None,
                                          "symmetry_transition_check":bool(symmetry_ok),
                                          "verdict":"verified_avoidable_policy_failure" if confirmed else "unresolved_witness",
                                          "truth_unit":"relaxation_case",
                                          "truth_claim":"CartPole reflection relaxation; independent mirrored-action witness",
                                          "claim":"CartPole reflection relaxation; independent mirrored-action witness"})
            self.pool_index+=1;self.phase="source"
        self.diagnostics={"pool_size":len(self.pool),"pool_walks":self.walk_count,"oracle_cases":self.pool_index,
                          "pending_oracle_stage":self.phase,"reflection_is_exact_state_relation":True}

    def _state(self):
        return {k:getattr(self,k) for k in ("pool","walk_count","pool_index","phase","source","mirror")}

    def _load(self,s):
        for k,v in s.items():setattr(self,k,v)


DIRECTIONS=("same","flip","random","random_individually")


def perturb_vector(vector,attack,rng,space_width=None):
    """NR-RL's nine black-box numeric profiles, with explicit channel units."""
    x=np.asarray(vector,float);e=float(attack["strength"])
    if not math.isfinite(e) or e<0:raise ValueError("Perturbation strength must be finite and nonnegative")
    magnitude=attack["magnitude"];direction=attack.get("direction")
    if magnitude=="random":return x+rng.uniform(-e,e,size=x.shape)
    if magnitude not in ("space","value") or direction not in DIRECTIONS:raise ValueError("Unknown native perturbation profile")
    if direction in ("same","flip"):
        signs=np.sign(x)*(1 if direction=="same" else -1)
    else:
        signs=rng.choice([-1.,1.],size=x.shape if direction=="random_individually" else None)
    if magnitude=="value":
        if direction=="same":return (1+e)*x
        if direction=="flip":return (1-e)*x
        return (1+e*signs)*x
    if space_width is None:raise ValueError("Space-bounded attack needs finite declared widths")
    return x+e*np.asarray(space_width)*signs


def perturb_observation(observation,attack,rng):
    # CartPole velocity observation bounds are infinite. Therefore 'space' uses
    # a predeclared physical scale, rather than silently using +/-infinity.
    scale=np.asarray(attack.get("observation_scale",[2.4,3.,12*math.pi/180,3.5]),float)
    normalized=np.asarray(observation,float)/scale
    return (perturb_vector(normalized,attack,rng,space_width=np.full(4,2.))*scale).astype(np.float32)


def perturb_action(action,attack,rng):
    # The physical force directions are numeric {-1,+1}. Projection ties retain
    # the selected action, and actual changes are recorded by the evaluator.
    value=np.asarray([-1. if int(action)==0 else 1.])
    changed=float(perturb_vector(value,attack,rng,space_width=[2.])[0])
    if changed==0:return int(action)
    return int(changed>0)


def attack_grid(strengths=(.25,.5,1.,2.)):
    for channel,strength in itertools.product(("observation","action"),strengths):
        yield {"kind":"nr_"+channel,"magnitude":"random","direction":None,"strength":float(strength)}
        for magnitude,direction in itertools.product(("value","space"),DIRECTIONS):
            yield {"kind":"nr_"+channel,"magnitude":magnitude,"direction":direction,"strength":float(strength)}


class NaturalRobustness(SearchEngine):
    name="NR-RL"

    def __init__(self,settings=None,rng=None):
        super().__init__(settings,rng)
        self.grid=list(attack_grid(self.settings.get("strengths",[.25,.5,1.,2.])))
        self.cases=int(self.settings.get("cases_per_profile",6))
        if self.cases*(1+len(self.grid))>self.budget:
            raise ValueError("NR-RL complete predeclared profile grid exceeds physical budget; configure the design explicitly")
        self.starts=[self._random_start() for _ in range(self.cases)]
        self.seeds=[int(self.rng.integers(2**31-1)) for _ in self.starts]
        self.controls=[];self.attacked=[];self.profile=0;self.case=0

    def _ask(self):
        if len(self.controls)<self.cases:
            i=len(self.controls)
            return self._request(self.starts[i],"robustness_control",seed=self.seeds[i],case=i)
        if self.profile>=len(self.grid):self.status="exhausted_native_pool";return None
        i=self.case
        attack={**self.grid[self.profile],"observation_scale":self.settings.get("observation_scale",[2.4,3.,12*math.pi/180,3.5])}
        return self._request(self.starts[i],"robustness_attack",seed=self.seeds[i],attack=attack,profile=self.profile,case=i,
                             control_episode_id=self.controls[i]["episode_id"])

    def _tell(self,row):
        summary=_record_summary(row)
        if row["request"]["role"]=="robustness_control":self.controls.append(summary);return
        summary["changed_observation_steps"]=int(row.get("changed_observation_steps",0))
        summary["changed_action_steps"]=int(row.get("changed_action_steps",0))
        self.attacked.append(summary);self.case+=1
        if self.case==self.cases:
            clean=float(np.mean([r["return"] for r in self.controls]));attack=float(np.mean([r["return"] for r in self.attacked]))
            self.native_decisions.append({"unit":"paired_robustness_profile","attack":self.grid[self.profile],
                                          "native_alarm":None,"control_mean_return":clean,"attacked_mean_return":attack,
                                          "return_difference":attack-clean,"return_change_percent":100*(attack-clean)/clean if clean!=0 else None,
                                          "relative_denominator_reason":None if clean!=0 else "zero clean mean",
                                          "paired_cases":self.cases,"control_episode_ids":[r["episode_id"] for r in self.controls],
                                          "attacked_episode_ids":[r["episode_id"] for r in self.attacked],
                                          "changed_observation_steps":sum(r["changed_observation_steps"] for r in self.attacked),
                                          "changed_action_steps":sum(r["changed_action_steps"] for r in self.attacked),
                                          "shared_controls":True,"fpr_applicable":False})
            self.profile+=1;self.case=0;self.attacked=[]
        self.diagnostics={"completed_profiles":self.profile,"expected_profiles":len(self.grid),"cases_per_profile":self.cases,
                          "planned_physical_executions":self.cases*(1+len(self.grid)),
                          "excluded_native_whitebox_operators":["FGSM","PGD","MAS"],
                          "exclusion":"MuZero lacks the original continuous actor training loss; MCTS/discrete action projection is nondifferentiable"}

    def _state(self):
        return {k:getattr(self,k) for k in ("starts","seeds","controls","attacked","profile","case")}

    def _load(self,s):
        for k,v in s.items():setattr(self,k,v)


def make_engine(name,settings=None,rng=None):
    implementations={"QD-Testing":MapElites,"STARLA":STARLA,"Indago":Indago,"MDPFuzz":MDPFuzz,
                     "pi-Fuzz":PiFuzz,"NR-RL":NaturalRobustness}
    if name not in implementations:raise KeyError(name)
    return implementations[name](settings,rng)
