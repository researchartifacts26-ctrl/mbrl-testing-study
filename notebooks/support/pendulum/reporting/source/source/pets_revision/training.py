"""Unique, genuine online deterministic-ensemble training and continuation jobs.

The inference handoff contains no optimizer, replay or full training program.
New from-start jobs therefore have a reconstructed-learner identity. Recovered
continuations start from the actual saved weights with a fresh optimizer and a
separately collected online buffer; they never claim exact historical resumption.
"""
from __future__ import annotations
import copy
import io
import json
from collections.abc import Sequence
from pathlib import Path
import pickle
import time
import uuid
import numpy as np
import torch
from torch import nn
from .subject import EnsembleDynamics,PETSSubject
from .task import rollout
from .persistence import CommitStore,TRACE_ARRAYS
from .util import (digest,hash_file,atomic_bytes,atomic_json,read_json,plain,now,seed_from,
                   PrerequisiteBlocked,EvidenceError,isolated_torch_seed,synchronize)

SUPPORTED_OPERATORS={"M","Ra","R","MSU","ILF","PAC","POC","NEI","SLS"}
NO_NATIVE_SITE={"NDF","MTS","NR","RN","SDF","SNR","SEC","SNU","SPV","SMR"}


class _LazyTrainingTrace(dict):
    """Ordinary public metadata; bulk arrays belong only to its consumer."""
    def __init__(self,record,store):
        super().__init__(record)
        self._store=store;self._arrays=None

    def __getitem__(self,key):
        if key in TRACE_ARRAYS and not dict.__contains__(self,key):
            if self._arrays is None:self._arrays=self._store.read_trace(self)
            return self._arrays[key]
        return dict.__getitem__(self,key)

    def get(self,key,default=None):
        try:return self[key]
        except KeyError:return default

    def __contains__(self,key):
        return dict.__contains__(self,key) or key in dict.get(self,"trace",{}).get("keys",[])


class _LazyTrainingTraces(Sequence):
    """Read-through episodes without a manager-owned metadata/array cache.

    Materializing this sequence retains metadata in the requesting consumer;
    accessing a trace array then verifies and loads that one episode's arrays.
    Inference-only assets never open their training evidence store.
    """
    def __init__(self,root,source_id,asset_id,entry):
        source=entry.get("trace_source",{})
        self.root=Path(root);self.source_id=source_id;self.asset_id=asset_id
        self.owner=source.get("training_instance_id",asset_id)
        request=entry["effective_request"]
        self.count=int(source.get("episode_count",int(request["warmup_episodes"])+int(request["episodes"])))

    def __len__(self):return self.count

    def __iter__(self):
        identity={"kind":"native_training","training_instance_id":self.owner,"source_id":self.source_id}
        store=CommitStore(self.root/self.owner/"evidence",identity,read_only=True)
        rows=[row for row in store.records() if row.get("record_type")=="training_episode"
              and int(row["episode_index"])<self.count]
        rows.sort(key=lambda row:int(row["episode_index"]))
        if [int(row["episode_index"]) for row in rows]!=list(range(self.count)):
            raise EvidenceError("Native training history is missing or duplicates an expected episode")
        for row in rows:
            public=copy.deepcopy(row)
            if self.owner!=self.asset_id:
                public.update(physical_execution_reused=True,origin_training_instance_id=self.owner,
                              asset_training_instance_id=self.asset_id)
            yield _LazyTrainingTrace(public,store)

    def __getitem__(self,index):
        if isinstance(index,slice):return list(self)[index]
        index=int(index)
        if index<0:index+=self.count
        if not 0<=index<self.count:raise IndexError(index)
        for i,row in enumerate(self):
            if i==index:return row
        raise IndexError(index)


def _cpu_state(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu()
    if isinstance(value,dict):return {k:_cpu_state(v) for k,v in value.items()}
    if isinstance(value,list):return [_cpu_state(v) for v in value]
    if isinstance(value,tuple):return tuple(_cpu_state(v) for v in value)
    return value


def canonical_request(request,config,source_id,baseline):
    request=copy.deepcopy(request)
    # Reporting labels never force duplicate scientific preparation.
    for key in ["framework","consumer","tester_rep","requesting_framework"]:request.pop(key,None)
    result={**config.training_defaults,**request}
    result["training_seed"]=int(result.get("training_seed",result.get("seed",0)))
    result["seed"]=result["training_seed"]
    result.setdefault("origin",config.training_origin)
    result.setdefault("operators",[]);result.setdefault("env_options",{});result.setdefault("reward_policy",None)
    result.setdefault("exposure","continuation_window" if result["origin"]!="reconstructed_from_start" else "full_training")
    result.setdefault("training_stream_id",f"native_block_{result.get('training_block',0)}")
    result.setdefault("dataset_split_id","native_training")
    result["source_id"]=source_id
    result["learner_id"]="deterministic_delta_online_bootstrap_reconstructed_v1"
    result["initial_checkpoint_hash"]=baseline.checkpoint_hash if result["origin"] in {"recovered_continuation","continuation"} else None
    result["normalization"]=plain(baseline.normalization) if result["origin"] in {"recovered_continuation","continuation"} else {"kind":"identity"}
    result["planner_config"]=plain(baseline.cfg)
    result["optimizer"]=str(result["optimizer"]).lower();result["activation"]=str(result["activation"]).lower()
    result["loss"]=str(result["loss"]).lower()
    result["training_start_episode"]=int(result["warmup_episodes"])
    if result["origin"] not in {"reconstructed_from_start","recovered_continuation","continuation"}:
        raise PrerequisiteBlocked("Unsupported training origin: exact historical continuation needs full matched checkpoint/data/optimizer/RNG",details={"origin":result["origin"]})
    if result["episode_len"]!=200 and not config.development:raise EvidenceError("Native exposure cannot silently shorten Pendulum horizons")
    if result["episodes"]<0 or result["warmup_episodes"]<0:raise ValueError("Negative training episode count")
    for op in result["operators"]:
        name=op.get("operator")
        if name not in SUPPORTED_OPERATORS:
            raise PrerequisiteBlocked(f"Operator {name} has no implemented compatible native site in this PETS learner",
                                      category="operator_ineligible" if name in NO_NATIVE_SITE else "unknown_operator",
                                      details={"operator":op,"active_sites":sorted(SUPPORTED_OPERATORS)})
    if result["loss"] not in {"mse","l1"} or result["optimizer"] not in {"adam","sgd"} or result["activation"] not in {"relu","tanh"}:
        raise EvidenceError("Unrecognized active learner configuration")
    return result


def prefix_identity(request):
    r=copy.deepcopy(request)
    r.pop("episodes",None)
    r["operators"]=[op for op in r.get("operators",[]) if op.get("operator")!="NEI"]
    # A lower episode budget can reuse exactly the same online prefix. Nothing
    # else (loss, activation, optimizer, seed or data stream) is dropped.
    return digest(r)


class TrainingManager:
    def __init__(self,config,baseline,source_id,heartbeat,profile=None):
        self.config=config;self.baseline=baseline;self.source_id=source_id;self.hb=heartbeat;self.profile=profile
        self.root=Path(config.project_root)/"agents"/"pets"/"pendulum"/"native_learning"
        self.index_path=self.root/"training_index.json"
        self.index=read_json(self.index_path) if self.index_path.exists() else {"schema":"native_asset_index_v3","assets":{}}
        self.loaded={};self.new_jobs=0

    def assets(self):
        rows=[]
        for tid,entry in self.index["assets"].items():
            if entry.get("status")!="complete":continue
            if entry.get("source_id")!=self.source_id:continue
            if tid in self.loaded:rows.append(self.loaded[tid]);continue
            rows.append({"training_instance_id":tid,"request":entry["requested"],"manifest":entry,
                         "subject":None,"training_trace":_LazyTrainingTraces(self.root,self.source_id,tid,entry),
                         "training_starts":copy.deepcopy(entry.get("training_starts")),
                         "checkpoints":entry.get("checkpoints",{}),"reused":True})
        return rows

    def _publish(self,tid,entry):
        # One explicitly assigned native-training worker; no Drive file locks.
        latest=read_json(self.index_path) if self.index_path.exists() else {"schema":"native_asset_index_v3","assets":{}}
        if tid in latest["assets"] and latest["assets"][tid].get("status")=="complete" and latest["assets"][tid]!=entry:
            raise EvidenceError("Conflicting complete native training identity")
        latest["assets"][tid]=entry;atomic_json(self.index_path,latest);self.index=latest

    def _artifact_path(self,tid,entry,pointer):
        owner=pointer.get("storage_training_instance_id",tid)
        allowed={tid,entry.get("prefix_reuse",{}).get("resolved_checkpoint_owner")}
        if owner not in allowed or Path(owner).name!=owner:
            raise EvidenceError("Native artifact has an unverified storage owner")
        base=(self.root/owner).resolve();path=(self.root/tid/pointer["path"]).resolve()
        if not path.is_relative_to(base):raise EvidenceError("Native artifact pointer escapes its verified owner")
        if not path.is_file():raise EvidenceError("Required immutable native artifact is missing")
        return path

    def _export_weights(self,tid,model_state,checkpoint):
        metadata={"format":"native_inference_arrays_v1","created_by":"pets_revision_3.0.0",
                  "training_instance_id":tid,"source_id":self.source_id,
                  "source_checkpoint_sha256":checkpoint["sha256"]}
        arrays={key:value.detach().cpu().numpy() for key,value in model_state.items()}
        arrays["__metadata__"]=np.asarray(json.dumps(metadata,sort_keys=True))
        stream=io.BytesIO();np.savez_compressed(stream,**arrays);data=stream.getvalue()
        sha=__import__("hashlib").sha256(data).hexdigest();rel=f"inference/weights_{sha}.npz"
        atomic_bytes(self.root/tid/rel,data)
        return {"path":rel,"sha256":sha,"format":metadata["format"],"storage_training_instance_id":tid,
                "source_checkpoint_sha256":checkpoint["sha256"],"bytes":len(data)}

    def _load(self,tid,entry):
        pointer=entry["final_checkpoint"]
        weights=pointer.get("inference_weights")
        if weights is None:
            raise PrerequisiteBlocked("Native asset lacks its safe inference export; inference will not deserialize a replay/optimizer snapshot",
                                      category="missing_inference_export",details={"training_instance_id":tid})
        owner=pointer.get("storage_training_instance_id",tid)
        if weights.get("storage_training_instance_id",tid)!=owner:
            raise EvidenceError("Native weights and checkpoint have different storage owners")
        if weights.get("source_checkpoint_sha256")!=pointer["sha256"]:
            raise EvidenceError("Native inference export is not bound to the selected checkpoint")
        path=self._artifact_path(tid,entry,weights)
        if hash_file(path)!=weights["sha256"]:raise EvidenceError("Native inference weights hash mismatch")
        request=entry["effective_request"]
        model=EnsembleDynamics(4,3,self.baseline.cfg.ensemble_size,self.baseline.cfg.hidden_dim,request["activation"])
        expected=model.state_dict()
        with np.load(path,allow_pickle=False) as archive:
            metadata=json.loads(str(archive["__metadata__"].item()))
            required={"format":"native_inference_arrays_v1","created_by":"pets_revision_3.0.0",
                      "training_instance_id":owner,"source_id":self.source_id,
                      "source_checkpoint_sha256":pointer["sha256"]}
            if metadata!=required or set(archive.files)!=(set(expected)|{"__metadata__"}):
                raise EvidenceError("Native inference export metadata or parameter names disagree")
            state={}
            for key,tensor in expected.items():
                value=archive[key]
                if value.shape!=tuple(tensor.shape) or value.dtype!=tensor.numpy().dtype or not np.isfinite(value).all():
                    raise EvidenceError("Native inference parameter shape, dtype or finite-value check failed")
                state[key]=torch.from_numpy(value.copy())
        model.load_state_dict(state)
        subject=PETSSubject(model,self.baseline.cfg,checkpoint_hash=pointer["sha256"],device=self.baseline.device,
                            normalization=request.get("normalization"),backend=self.baseline.backend,origin="native_learning_asset",manifest=entry)
        subject.training_instance_id=tid
        asset={"training_instance_id":tid,"subject":subject,"manifest":entry,"request":entry["requested"],
               "training_trace":_LazyTrainingTraces(self.root,self.source_id,tid,entry),
               "training_starts":copy.deepcopy(entry.get("training_starts")),
               "checkpoints":entry.get("checkpoints",{}),"reused":True}
        self.loaded[tid]=asset;return asset

    def prepare(self,request,consumer=None):
        effective=canonical_request(request,self.config,self.source_id,self.baseline)
        tid=digest(effective)
        if tid in self.loaded:
            self.loaded[tid]["reused"]=True;return self.loaded[tid]
        if tid in self.index["assets"] and self.index["assets"][tid].get("status")=="complete":
            return self._load(tid,self.index["assets"][tid])
        # Exact lower-budget prefix reuse is a provenance check, not a weights-only
        # shortcut. We preserve the original prefix's true training lineage.
        if any(o.get("operator")=="NEI" for o in effective["operators"]):
            borrowed=self._try_prefix(tid,request,effective)
            if borrowed is not None:return borrowed
        if not self.config.learning_enabled:
            raise PrerequisiteBlocked("Native learning disabled by execution selector",category="resource_limited_unexecuted",details={"training_instance_id":tid,"request":effective})
        if self.config.worker_id!=self.config.training_worker_id:
            raise PrerequisiteBlocked("Unique native prerequisite belongs to the declared training worker",category="awaiting_other_worker",details={"training_worker_id":self.config.training_worker_id,"training_instance_id":tid})
        if self.config.require_profile_for_learning and self.profile is None and not self.config.development:
            raise PrerequisiteBlocked("Run the bounded profile first to measure this restored controller before native learning",category="unmeasured_workload",details={"training_instance_id":tid,"request":effective})
        limit=self.config.max_new_training_jobs_first if self.config.mode=="validate_first" else self.config.max_new_training_jobs_campaign
        if self.new_jobs>=limit:
            raise PrerequisiteBlocked("Declared new-learning job ceiling reached; remaining jobs stay unexecuted",category="resource_limited_unexecuted",details={"limit":limit,"request":effective})
        self.new_jobs+=1
        print(f"Native prerequisite {tid[:12]} consumer={consumer} origin={effective['origin']} seed={effective['training_seed']} "
              f"warmup={effective['warmup_episodes']} online_episodes={effective['episodes']} updates/ep={effective['train_batches_per_ep']} "
              f"operators={[x['operator'] for x in effective['operators']]}",flush=True)
        return self._train(tid,request,effective)

    def _try_prefix(self,tid,requested,effective):
        needed=int(effective["episodes"]);pid=prefix_identity(effective)
        for other_id,entry in self.index["assets"].items():
            if entry.get("status")!="complete" or entry.get("prefix_identity")!=pid:continue
            pointer=entry.get("checkpoints",{}).get(str(needed))
            if pointer is None:continue
            fields={"inference_weights","completed_episodes","total_updates","online_transition_count"}
            if not fields.issubset(pointer):
                raise PrerequisiteBlocked("Matching native prefix lacks the safe export/exposure metadata required for inference-only reuse",
                                          category="missing_inference_export",details={"source_training_instance_id":other_id,"epoch":needed})
            src=self._artifact_path(other_id,entry,pointer)
            if hash_file(src)!=pointer["sha256"]:raise EvidenceError("Corrupt proposed native prefix")
            owner=pointer.get("storage_training_instance_id",other_id)
            weights_path=self._artifact_path(other_id,entry,pointer["inference_weights"])
            # Reference the exact immutable prefix; do not unpack optimizer,
            # replay or training arrays to create another inference consumer.
            newpointer=copy.deepcopy(pointer)
            newpointer["path"]=(Path("..")/owner/src.relative_to((self.root/owner).resolve())).as_posix()
            newpointer["storage_training_instance_id"]=owner
            newpointer["inference_weights"]["path"]=(Path("..")/owner/weights_path.relative_to((self.root/owner).resolve())).as_posix()
            completed=int(pointer["completed_episodes"])
            if completed!=int(effective["warmup_episodes"])+needed:
                raise EvidenceError("Native prefix exposure does not match its requested warmup and online epochs")
            starts=entry.get("training_starts")
            if starts is None or len(starts)<completed:
                raise EvidenceError("Native prefix lacks its actual committed training starts")
            trace_owner=entry.get("trace_source",{}).get("training_instance_id",other_id)
            newentry={**entry,"training_instance_id":tid,"requested":plain(requested),"effective_request":effective,
                      "final_checkpoint":newpointer,"checkpoints":{str(needed):newpointer},
                      "prefix_reuse":{"source_training_instance_id":other_id,"source_checkpoint":pointer,
                                      "resolved_checkpoint_owner":owner,"verified_prefix_identity":pid,
                                      "new_physical_training":False,"resume_snapshot_deserialized":False,
                                      "immutable_donor_dependency_retained":True},
                      "trace_source":{"training_instance_id":trace_owner,"episode_count":completed},
                      "training_starts":copy.deepcopy(starts[:completed]),
                      "wall_seconds":None,"cost_reason":"physical_prefix_cost_at_original_asset","complete_at":now()}
            newentry.update(total_updates=int(pointer["total_updates"]),online_transition_count=int(pointer["online_transition_count"]),
                            elapsed_segments=entry["elapsed_segments"][:completed])
            self._publish(tid,newentry);atomic_json(self.root/tid/"manifest.json",newentry)
            return self._load(tid,newentry)
        return None

    def _train(self,tid,requested,spec):
        directory=self.root/tid;directory.mkdir(parents=True,exist_ok=True)
        identity={"kind":"native_training","training_instance_id":tid,"source_id":self.source_id}
        store=CommitStore(directory/"evidence",identity,owner=f"worker_{self.config.worker_id}")
        existing_episodes={r["episode_index"]:r for r in store.records() if r.get("record_type")=="training_episode"}
        checkpoints={};rng=np.random.default_rng(spec["training_seed"])
        initialization="new_seeded_weights"
        with isolated_torch_seed(spec["training_seed"]):
            if spec["origin"] in {"recovered_continuation","continuation"}:
                subject=self.baseline.clone(learning=True);model=subject.model
                if spec["activation"]=="tanh":
                    for m in model.models:m.net[1]=nn.Tanh();m.net[3]=nn.Tanh()
                initialization="verified_saved_weights_new_optimizer_new_online_buffer"
            else:
                model=EnsembleDynamics(4,3,self.baseline.cfg.ensemble_size,self.baseline.cfg.hidden_dim,spec["activation"]).to(self.baseline.device)
                subject=PETSSubject(model,self.baseline.cfg,checkpoint_hash=digest({"seed":spec["training_seed"],"source":self.source_id}),
                                    device=self.baseline.device,backend=self.baseline.backend,origin="native_learning_in_progress")
        opt_class=torch.optim.Adam if spec["optimizer"]=="adam" else torch.optim.SGD
        optimizers=[opt_class(m.parameters(),lr=float(spec["learning_rate"])) for m in model.models]
        replay={"observations":np.empty((0,3),np.float32),"actions":np.empty((0,1),np.float32),
                "next_observations":np.empty((0,3),np.float32),"rewards":np.empty((0,),np.float64)}
        episode=0;updates=0;segments=[];prefix_saved=directory/"latest_checkpoint.json"
        if prefix_saved.exists():
            pointer=read_json(prefix_saved);p=directory/pointer["path"]
            if hash_file(p)!=pointer["sha256"]:raise EvidenceError("Native resumption snapshot corrupt")
            state=pickle.loads(p.read_bytes())
            if state.get("training_instance_id")!=tid or state.get("created_by")!="pets_revision_3.0.0":raise EvidenceError("Foreign native checkpoint")
            model.load_state_dict(state["model_state"])
            for optimizer,os in zip(optimizers,state["optimizer_states"]):optimizer.load_state_dict(os)
            replay=state["replay"];rng.bit_generator.state=state["rng_state"]
            episode=state["completed_episodes"];updates=state["updates"];segments=state["elapsed_segments"]
            checkpoints=state.get("checkpoints",{})
            last_epoch=episode-int(spec["warmup_episodes"])
            if last_epoch>0:checkpoints[str(last_epoch)]=pointer
        training_starts=[copy.deepcopy(existing_episodes[i]["start"]) for i in range(episode)]
        total=int(spec["warmup_episodes"])+int(spec["episodes"])
        session_id=uuid.uuid4().hex;session_path=directory/"sessions"/(session_id+".json")
        begin=time.perf_counter();invocation={"session_id":session_id,"started_at":now(),"status":"running",
            "completed_episodes_at_start":episode,"observed_wall_lower_bound_seconds":0.,"unobserved_tail_possible":True}
        atomic_json(session_path,invocation)
        entry={"status":"running","training_instance_id":tid,"requested":plain(requested),"effective_request":spec,
               "source_id":self.source_id,"initialization":initialization,"historical_reproduction":False,
               "exact_historical_continuation":False,"prefix_identity":prefix_identity(spec),"checkpoints":checkpoints}
        self._publish(tid,entry)
        for ep in range(episode,total):
            ep0=time.perf_counter();warm=ep<int(spec["warmup_episodes"]);epoch=0 if warm else ep-int(spec["warmup_episodes"])+1
            self.hb.update(phase="native_learning",training_instance_id=tid,training_block=spec.get("training_block"),
                           episode=ep+1,episodes_total=total,update=updates,reused=False)
            start_rng=np.random.default_rng(seed_from(spec["training_seed"],"exogenous_training_start",ep))
            start={"theta":float(start_rng.uniform(-np.pi,np.pi)),"omega":float(start_rng.uniform(-1.,1.)),
                   "env_seed":seed_from(spec["training_seed"],"train_env",ep),
                   "planner_seed":seed_from(spec["training_seed"],"train_planner",ep),"elapsed_steps":0}
            prefix_rng=np.random.default_rng(seed_from(spec["training_seed"],"warmup_actions",ep))
            prefix=prefix_rng.uniform(-2.,2.,(200,1)).astype(np.float32) if warm else None
            weight_identity=__import__("hashlib").sha256()
            for name,param in model.state_dict().items():
                weight_identity.update(name.encode());weight_identity.update(param.detach().cpu().numpy().tobytes())
            subject.checkpoint_hash=weight_identity.hexdigest()
            subject.origin="native_learning_in_progress"
            subject.manifest={"training_instance_id":tid,"completed_episodes":ep,"completed_updates":updates}
            subject.refresh_identity()
            envopts=copy.deepcopy(spec["env_options"])
            if spec.get("reward_policy"):envopts["reward_policy"]=spec["reward_policy"]
            if ep in existing_episodes:
                saved=existing_episodes[ep]
                if saved["start"]["theta"]!=start["theta"] or saved["start"]["omega"]!=start["omega"]:
                    raise EvidenceError("Replayed native episode start differs from committed episode")
                result=copy.deepcopy(saved);result.update(store.read_trace(saved));result["recovery_reused_episode"]=True
            else:
                result=rollout(subject,start,action_prefix=prefix,env_options=envopts,
                               planner_options={"reward_policy":spec["reward_policy"]} if spec.get("reward_policy") else None,
                               heartbeat=self.hb,metadata={"native_training":tid})
            if result.get("process_error"):
                invocation.update(status="process_error",error=result["process_error"],
                                  observed_wall_lower_bound_seconds=time.perf_counter()-begin)
                atomic_json(session_path,invocation)
                raise EvidenceError(f"Native learner process error: {result['process_error']}")
            obs=result["observations"][:-1].copy();nxt=result["observations"][1:].copy()
            operator_activation=[]
            for op in spec["operators"]:
                if op["operator"]=="MSU":
                    mutation_rng=np.random.default_rng(seed_from(spec["training_seed"],ep,"MSU"))
                    selected=mutation_rng.random(len(obs))<float(op.get("probability",1.))
                    previous=obs[0].copy()
                    for i in range(len(obs)):
                        actual=obs[i].copy()
                        if i>0 and selected[i]:obs[i]=previous
                        else:previous=actual
                    operator_activation.append({"operator":"MSU","changed_inputs":int(np.count_nonzero(np.any(obs!=result['observations'][:-1],axis=1)))})
            additions={"observations":obs,"actions":result["actions"],"next_observations":nxt,"rewards":result["rewards"]}
            for k in replay:replay[k]=np.concatenate((replay[k],additions[k]),axis=0)
            losses=[]
            if not warm:
                model.train()
                for batch_index in range(int(spec["train_batches_per_ep"])):
                    for member_index,(member,optimizer) in enumerate(zip(model.models,optimizers)):
                        idx=rng.integers(len(replay["actions"]),size=int(spec["batch_size"]))
                        s=replay["observations"][idx].copy();a=replay["actions"][idx].copy();sp=replay["next_observations"][idx].copy()
                        rw=replay["rewards"][idx].copy()
                        for op in spec["operators"]:
                            name=op["operator"]
                            if name not in {"M","Ra","R"}:continue
                            mutation_rng=np.random.default_rng(seed_from(spec["training_seed"],ep,batch_index,member_index,
                                "next_observation_replacement" if name in {"M","Ra"} else name))
                            reward_rng=np.random.default_rng(seed_from(spec["training_seed"],ep,batch_index,member_index,"unused_reward_draw"))
                            mask=mutation_rng.random(len(idx))<float(op.get("probability",1.))
                            if name in {"M","Ra"}:
                                other=mutation_rng.integers(len(replay["actions"]),size=len(idx))
                                sp[mask]=replay["next_observations"][other[mask]]
                                other_reward=reward_rng.integers(len(replay["actions"]),size=len(idx)) if name=="M" else other
                                rw[mask]=replay["rewards"][other_reward[mask]]
                            elif name=="R":
                                prev=np.maximum(idx-1,0);sp[mask]=replay["next_observations"][prev[mask]];rw[mask]=replay["rewards"][prev[mask]]
                        x=torch.as_tensor(np.concatenate((s,a),axis=1),dtype=torch.float32,device=self.baseline.device)
                        target=torch.as_tensor(sp-s,dtype=torch.float32,device=self.baseline.device)
                        norm=spec["normalization"]
                        if norm.get("kind")=="standard":
                            x=(x-torch.as_tensor(norm["input_mean"],device=x.device))/torch.as_tensor(norm["input_std"],device=x.device)
                            target=(target-torch.as_tensor(norm["target_mean"],device=x.device))/torch.as_tensor(norm["target_std"],device=x.device)
                        optimizer.zero_grad(set_to_none=True);prediction=member(x)
                        loss=torch.nn.functional.l1_loss(prediction,target) if spec["loss"]=="l1" else torch.nn.functional.mse_loss(prediction,target)
                        if not torch.isfinite(loss):raise EvidenceError("Nonfinite genuine dynamics-learning loss")
                        loss.backward();optimizer.step();losses.append(float(loss.detach().cpu()));updates+=1
                    self.hb.update(phase="native_learning",episode=ep+1,update=updates,batch=batch_index+1)
                model.eval()
            result.update(record_type="training_episode",episode_id=digest([tid,ep]),trace_id=digest([tid,ep]),
                training_instance_id=tid,training_seed=spec["training_seed"],training_epoch=epoch,learning_epoch=epoch,
                phase="warmup" if warm else "learning",role="training",episode_index=ep,actual_return=result["return"],
                model_loss_mean=float(np.mean(losses)) if losses else None,model_loss_reason="warmup_no_updates" if not losses else None,
                operator_activation=operator_activation,updates_total=updates,training_data_source="actual_online_transitions",
                reward_consumption="planner_data_collection_objective" if spec.get("reward_policy") else "not_in_supervised_dynamics_loss")
            pointer=store.save_trace(result,result["episode_id"])
            public={k:v for k,v in result.items() if k not in TRACE_ARRAYS};public["trace"]=pointer
            if ep not in existing_episodes:store.append(public)
            training_starts.append(copy.deepcopy(result["start"]))
            elapsed=time.perf_counter()-ep0;segments.append({"episode":ep,"observed_seconds":elapsed,"complete":True,"session_id":session_id})
            snapshot={"created_by":"pets_revision_3.0.0","training_instance_id":tid,
                      "model_state":{k:v.detach().cpu() for k,v in model.state_dict().items()},
                      "optimizer_states":[_cpu_state(o.state_dict()) for o in optimizers],"replay":replay,
                      "rng_state":copy.deepcopy(rng.bit_generator.state),"completed_episodes":ep+1,"updates":updates,
                      "elapsed_segments":segments,"checkpoints":copy.deepcopy(checkpoints),
                      "reset_boundary":"episode_boundary","environment_state_restored_by_reproducible_next_start":True}
            data=pickle.dumps(snapshot,protocol=5);rel=f"checkpoints/episode_{ep+1:03d}_{digest([tid,ep])[:12]}.pkl"
            atomic_bytes(directory/rel,data);cp={"path":rel,"sha256":hash_file(directory/rel),
                "storage_training_instance_id":tid,"completed_episodes":ep+1,"total_updates":updates,
                "online_transition_count":len(replay["actions"])}
            cp["inference_weights"]=self._export_weights(tid,snapshot["model_state"],cp)
            if not warm:checkpoints[str(epoch)]=cp
            if prefix_saved.exists():atomic_json(directory/"previous_checkpoint.json",read_json(prefix_saved))
            atomic_json(prefix_saved,cp)
            invocation.update(last_durable_at=now(),completed_episodes=ep+1,
                              observed_wall_lower_bound_seconds=time.perf_counter()-begin,last_checkpoint=cp)
            atomic_json(session_path,invocation);self.hb.update(last_durable_commit=cp["sha256"],phase="native_learning")
        if total==0:raise EvidenceError("A zero-exposure learner cannot be presented as a trained native asset")
        cp=read_json(prefix_saved)
        all_sessions=[read_json(p) for p in (directory/"sessions").glob("*.json")]
        missing_time=any(s["session_id"]!=session_id and s.get("unobserved_tail_possible",True) for s in all_sessions)
        entry.update(status="complete",complete_at=now(),final_checkpoint=cp,checkpoints=checkpoints,
                     wall_seconds=sum(s["observed_seconds"] for s in segments),timing_missing_tail=missing_time,
                     elapsed_segments=segments,total_updates=updates,online_transition_count=len(replay["actions"]),
                     training_starts=training_starts,
                     consumers_are_not_part_of_training_id=True)
        self._publish(tid,entry);atomic_json(directory/"manifest.json",entry)
        invocation.update(status="complete",unobserved_tail_possible=False,
                          observed_wall_lower_bound_seconds=time.perf_counter()-begin)
        atomic_json(session_path,invocation)
        return self._load(tid,entry)
