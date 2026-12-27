"""Single-worker method execution with charged, idempotent physical episodes."""
from __future__ import annotations
import copy
from pathlib import Path
import time
import uuid
import numpy as np
from .persistence import CommitStore,FitCache,CostLedger,TRACE_ARRAYS
from .task import rollout,validate_start
from .util import (digest,seed_from,plain,now,atomic_json,read_json,EvidenceError,
                   BudgetExhausted,PrerequisiteBlocked,hardware)


class MethodContext:
    def __init__(self,study_config,framework,condition,rep,subject,clean_subject,
                 root,*,identity,heartbeat,training_manager=None,training_block=None,
                 population_phase=False):
        self.study_config=study_config;self.framework=framework;self.condition=condition;self.rep=rep
        self.subject=subject;self.clean_subject=clean_subject;self.identity=plain(identity)
        self.config=copy.deepcopy(study_config.method_settings.get(framework,{}))
        self.seed=seed_from(study_config.seed,framework,condition,rep,identity.get("stage"))
        self.rng=np.random.default_rng(self.seed)
        self.cap=int(study_config.evaluation_cap)
        self.caps={"evaluation":self.cap,"native_evaluation":study_config.native_evaluation_cap,
                   "native_population_evaluation":study_config.native_population_evaluation_cap,"calibration":study_config.calibration_cap,
                   "validation":max(500,study_config.counterfactual_per_unit*2)}
        self.caps.update(self.config.get("scope_caps",{}))
        self.scope_counts={k:0 for k in self.caps};self.cursor=0
        self._hb=heartbeat;self.training_manager=training_manager
        self.training_block=training_block if training_block is not None else rep
        self.native_population_required=study_config.native_population_required
        self.is_first_validation=study_config.mode=="validate_first"
        self.population_phase=population_phase
        self.native_finalize=population_phase
        self.population_records=[]
        self.prior_native_results=self.population_records
        self.local_dir=Path(study_config.local_work_root)/"units"/digest(self.identity)
        self.local_dir.mkdir(parents=True,exist_ok=True)
        self.root=Path(root)
        self.store=CommitStore(root,self.identity,owner=f"worker_{study_config.worker_id}")
        self.fit_cache=FitCache(Path(study_config.project_root)/"artifacts"/"pets_pendulum"/"tester_fits")
        self.cost=CostLedger(subject.device)
        self._episodes={};self._keys={};self._decision_hashes=set();self._notes=set()
        for r in self.store.records():
            if r.get("record_type")=="episode":
                if r["request_id"] in self._episodes:raise EvidenceError("Duplicate physical episode in committed unit")
                self._episodes[r["request_id"]]=r
                position=(r["budget_scope"],r["scope_index"])
                if position in self._keys and self._keys[position]!=r["request_id"]:raise EvidenceError("Conflicting request position")
                self._keys[position]=r["request_id"]
            elif r.get("record_type")=="native_decision":self._decision_hashes.add(r["decision_id"])
            elif r.get("record_type")=="note":self._notes.add(r["note_id"])
        self.session_id=uuid.uuid4().hex;self.session_start=time.perf_counter();self.segment_start=self.session_start
        previous_sessions=[read_json(p) for p in (self.root/"sessions").glob("*.json")] if (self.root/"sessions").exists() else []
        self.previous_active_lower_bound=sum(float(s.get("observed_wall_lower_bound_seconds",0.)) for s in previous_sessions)
        self.previous_timing_gap=any(s.get("unobserved_tail_possible",True) for s in previous_sessions)
        self.new_executions=0;self.reused_executions=0
        self.session_path=self.root/"sessions"/(self.session_id+".json")
        self.session={"session_id":self.session_id,"identity":self.identity,"hardware":hardware(),
                      "started_at":now(),"status":"running","observed_wall_lower_bound_seconds":0.,
                      "unobserved_tail_possible":True,"exclusive_cost_complete":False}
        atomic_json(self.session_path,self.session)

    @property
    def used(self):return self.scope_counts["evaluation"]

    @property
    def remaining(self):return max(0,self.cap-self.used)

    @property
    def training_assets(self):
        return self.training_manager.assets() if self.training_manager is not None else []

    def remaining_for(self,scope):return self.caps[scope]-self.scope_counts.get(scope,0)

    def sample_start(self):
        return {"theta":float(self.rng.uniform(-np.pi,np.pi)),"omega":float(self.rng.uniform(-1.,1.)),
                "env_seed":int(self.rng.integers(2**31-1)),"planner_seed":int(self.rng.integers(2**31-1)),
                "hook_seed":int(self.rng.integers(2**31-1)),"elapsed_steps":0,"domain_id":"reset_theta_pi_omega1"}

    def heartbeat(self,**counters):
        self._hb.update(framework=self.framework,condition=self.condition,tester_rep=self.identity.get("tester_rep"),
                        training_block=self.training_block,used=self.used,**counters)

    def _update_session(self,status="running",complete=False):
        self.session.update(status=status,last_durable_commit=self.store.index["last_hash"],last_durable_at=now(),
            observed_wall_lower_bound_seconds=time.perf_counter()-self.session_start,
            unobserved_tail_possible=not complete,exclusive_cost_complete=bool(complete),
            new_executions=self.new_executions,reused_executions=self.reused_executions,
            scopes=self.scope_counts,exclusive_cost_ledger=self.cost.rows)
        atomic_json(self.session_path,self.session)

    def execute(self,start,*,role="search",subject=None,key=None,action_prefix=None,
                env_options=None,state_overrides=None,planner_options=None,budget_scope="evaluation",
                metadata=None,hook=None,hook_spec=None):
        subject=subject or self.subject
        start=validate_start(start)
        metadata=copy.deepcopy(metadata or {})
        if hook_spec is None:hook_spec=metadata.get("hook_spec")
        if hook is not None and hook_spec is None:
            raise EvidenceError("Custom runtime hook needs a serialized identity/specification")
        if hook is None and hook_spec is not None:
            from .methods_guided import build_episode_hook
            hook=build_episode_hook(hook_spec,horizon=200)
        if budget_scope not in self.caps:raise EvidenceError(f"Undeclared physical execution scope: {budget_scope}")
        position=self.scope_counts[budget_scope]
        if position>=self.caps[budget_scope]:raise BudgetExhausted(f"{budget_scope} cap {self.caps[budget_scope]} reached")
        request={"key":key,"subject_id":subject.subject_id,"start":start,"role":role,
                 "action_prefix":action_prefix,"env_options":env_options,"state_overrides":state_overrides,
                 "planner_options":planner_options,"hook_spec":hook_spec,"metadata":metadata,
                 "budget_scope":budget_scope,"scope_index":position}
        rid=digest(request)
        earlier=self._keys.get((budget_scope,position))
        if earlier is not None and earlier!=rid:
            raise EvidenceError("Resume would replace a committed request with a different request at the same position")
        if rid in self._episodes:
            saved=self._episodes[rid];result=copy.deepcopy(saved)
            result.update(self.store.read_trace(saved))
            self.reused_executions+=1
            self.scope_counts[budget_scope]+=1;self.cursor+=1
            self.heartbeat(reused=True,last_durable_commit=self.store.index["last_hash"])
            if result.get("process_error"):raise EvidenceError(f"Previously committed process error requires diagnosis: {result['process_error']}")
            result["execution_reused"]=True
            return result
        self.heartbeat(phase="evaluation",episode=position+1,reused=False)
        with self.cost.scope("physical_evaluation",budget_scope=budget_scope):
            result=rollout(subject,start,action_prefix=action_prefix,env_options=env_options,
                state_overrides=state_overrides,planner_options=planner_options,hook=hook,
                heartbeat=self._hb,metadata={**metadata,"hook_spec":hook_spec})
        episode_id=digest({"unit":self.store.identity_hash,"request":rid})
        result.update(record_type="episode",episode_id=episode_id,trace_id=episode_id,request_id=rid,
                      request=request,role=role,budget_scope=budget_scope,scope_index=position,
                      framework=self.framework,condition=self.condition,tester_rep=self.identity.get("tester_rep"),
                      training_block=self.identity.get("training_block"),session_id=self.session_id,
                      task="Pendulum-v1",agent="PETS-style",fault_instance_id=self.identity.get("fault_instance_id"),
                      dataset_split_id=metadata.get("dataset_split_id",f"search_rep_{self.rep}"),
                      metadata=metadata,committed_at=now())
        result["active_time_lower_bound_seconds"]=self.previous_active_lower_bound+time.perf_counter()-self.session_start
        result["active_time_has_missing_tail"]=self.previous_timing_gap
        # Exact full physical trace is durable before the logical completion flag.
        with self.cost.scope("persistence"):
            pointer=self.store.save_trace(result,episode_id)
            saved={k:v for k,v in result.items() if k not in TRACE_ARRAYS}
            saved["trace"]=pointer
            self.store.append(saved)
        self._episodes[rid]=saved;self._keys[(budget_scope,position)]=rid
        self.scope_counts[budget_scope]+=1;self.cursor+=1;self.new_executions+=1
        self._update_session()
        self.heartbeat(last_durable_commit=self.store.index["last_hash"],reused=False)
        if result.get("process_error"):raise EvidenceError(f"Recorded execution process error: {result['process_error']}")
        result["trace"]=pointer;result["execution_reused"]=False
        return result

    def decision(self,row):
        row=plain(row)
        for field in ["claim","unit","verdict"]:
            if field not in row:raise EvidenceError(f"Native decision missing {field}")
        row.setdefault("truth",None)
        row.setdefault("truth_reason","Independent truth for this native claim/unit is unavailable")
        row.setdefault("evidence_ids",[])
        did=digest({"identity":self.identity,"decision":row})
        if did not in self._decision_hashes:
            self.store.append({"record_type":"native_decision","decision_id":did,**row,
                               "framework":self.framework,"condition":self.condition,
                               "tester_rep":self.identity.get("tester_rep"),"training_block":self.training_block})
            self._decision_hashes.add(did)
        return did

    def note(self,row):
        row=plain(row);nid=digest({"identity":self.identity,"note":row})
        if nid not in self._notes:
            self.store.append({"record_type":"note","note_id":nid,**row});self._notes.add(nid)
        return nid

    def checkpoint(self,state):
        with self.cost.scope("persistence"):
            self.store.save_snapshot(state,cursor=self.cursor,scopes=self.scope_counts,
                                     rng_state=copy.deepcopy(self.rng.bit_generator.state))
        self._update_session()

    def load_state(self):
        value=self.store.load_snapshot()
        if value is None:return None
        self.cursor=value["cursor"];self.scope_counts=dict(value["scopes"])
        for k in self.caps:self.scope_counts.setdefault(k,0)
        self.rng.bit_generator.state=value["rng_state"]
        return value["state"]

    def prepare(self,request):
        if self.training_manager is None:
            raise PrerequisiteBlocked("Native training manager is unavailable",category="execution_configuration")
        with self.cost.scope("native_prerequisite_resolution"):
            asset=self.training_manager.prepare(request,consumer=self.framework)
        self.note({"record_type_detail":"training_asset_consumer","training_instance_id":asset["training_instance_id"],
                   "request":asset["request"],"consumer":self.framework,"reused":asset.get("reused",False)})
        return asset

    def cached_fit(self,kind,scientific_key,fit_fn):
        dependency=scientific_key.get("subject_dependency","current") if isinstance(scientific_key,dict) else "current"
        key={"provided":scientific_key,"source_id":self.identity["source_id"],
             "subject":None if dependency=="none" else (self.clean_subject.subject_id if dependency=="clean" else self.subject.subject_id)}
        with self.cost.scope("shared_fit_resolution"):
            fitted,reused,manifest=self.fit_cache.get_or_fit(kind,key,fit_fn)
        self.note({"mechanism":"tester_fit_asset","fit_id":manifest["fit_id"],"reused":reused,
                   "new_fit_wall_seconds":manifest["new_fit_wall_seconds"] if not reused else None,
                   "cost_reason":"creation_cost_recorded_once_at_owner" if reused else "observed_asset_creation",
                   "kind":kind,"scientific_identity":manifest["identity"]})
        return fitted

    def cost_scope(self,name):return self.cost.scope(name)

    def save_blob(self,key,obj):
        import pickle,hashlib
        from .util import atomic_bytes
        data=pickle.dumps({"created_by":"pets_revision_3.0.0","identity_hash":self.store.identity_hash,
                           "key":key,"object":obj},protocol=5)
        sha=hashlib.sha256(data).hexdigest();rel=f"objects/{sha}.pkl"
        path=self.root/rel
        with self.cost.scope("persistence"):
            if not path.exists():atomic_bytes(path,data)
        return {"path":rel,"sha256":sha,"identity_hash":self.store.identity_hash,"kind":"trusted_local_blob"}

    def load_blob(self,pointer):
        import pickle
        from .util import hash_file
        if pointer["identity_hash"]!=self.store.identity_hash:raise EvidenceError("Foreign private blob")
        path=self.root/pointer["path"]
        if hash_file(path)!=pointer["sha256"]:raise EvidenceError("Private blob hash mismatch")
        value=pickle.loads(path.read_bytes())
        if value.get("created_by")!="pets_revision_3.0.0":raise EvidenceError("Unrecognized blob origin")
        return value["object"]

    def finish(self,summary,status="complete"):
        complete=status=="complete"
        row={"record_type":"method_summary","status":status,"summary":plain(summary),
             "scope_counts":self.scope_counts,"session_id":self.session_id,"committed_at":now()}
        self.store.append(row,complete=complete)
        self._update_session(status=status,complete=True)
        return row
