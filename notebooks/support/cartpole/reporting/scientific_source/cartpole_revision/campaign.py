"""Inspectable bounded work, disjoint ownership, and resumable native dispatch."""
from __future__ import annotations
import copy,gzip,json,os,time,uuid
from dataclasses import asdict
from pathlib import Path
import numpy as np
from .config import Config,coerce,FRAMEWORKS,SEARCH_METHODS,STRUCTURAL_METHODS,NATIVE_LEARNING
from .util import PrerequisiteBlocked,digest,sha256,read_json,write_json,plain,seed_for,utcnow,hardware,capture_rng,restore_rng,synchronize
from .storage import CommitStore,ConflictError,Heartbeat
from .subject import restore_subject,FAULTS,configure_single_device
from .environment import run_episode,NativeAdapter,ORACLE_ID,TAXONOMY_ID

_RESIDENT={}
def _code_identity():
    here=Path(__file__).parent
    return digest({str(p.relative_to(here)):sha256(p) for p in sorted(here.rglob('*.py'))})

def _source(config,heartbeat):
    key=digest({'path':config.checkpoint_path,'root':config.original_agents_root,'hash':config.expected_checkpoint_sha256,'profile':config.planning_profile,'device':config.device,'threads':config.torch_threads})
    if key in _RESIDENT:
        subject,meta=_RESIDENT[key]
        configure_single_device(subject.model)
        heartbeat.update(phase='resident_model_reused',reused=True)
        return subject,{**meta,'resident_reused':True}
    subject,meta=restore_subject(config,heartbeat);_RESIDENT[key]=(subject,meta)
    return subject,meta

def method_settings(config,framework,controller,condition='clean'):
    settings={'budget':config.budget,'horizon':config.horizon,'bounds':list(config.bounds),'start_bounds':np.asarray(config.bounds).T.tolist(),**copy.deepcopy(config.framework_settings.get(framework,{}))}
    if framework=='STARLA':settings['q_value_available']=controller!='historical_head'
    if framework=='AdaStop':settings.update(subject_equals_control=condition in {'clean','sham'},start_low=list(config.bounds[0]),start_high=list(config.bounds[1]))
    if framework=='MDPMorph':settings['deterministic_controller']=True;settings['repeatability_scope']='exact start and private RNG state; conditional deterministic episode replay'
    if framework=='Indago':
        path=settings.get('training_history_path')
        if path and 'indago_asset' not in settings:
            p=Path(path)
            if not p.is_file():raise PrerequisiteBlocked(f'Indago matched chronological history is missing: {p}')
            raw=gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes();payload=json.loads(raw)
            if isinstance(payload,dict):
                history=payload.get('episodes',payload.get('history',[]));history_meta=payload.get('metadata',{})
            else:
                history=payload;meta_path=settings.get('history_metadata_path');history_meta=read_json(meta_path) if meta_path else {}
            if history_meta.get('final_subject_checkpoint_sha256')!=config.expected_checkpoint_sha256:
                raise PrerequisiteBlocked('Indago needs artifact-level final_subject_checkpoint_sha256 matching the tested subject. Per-episode source_checkpoint is an initialization lineage, not a claim that every training episode used final weights. Provide the genuine history metadata alongside the episodes.')
            if controller not in history_meta.get('compatible_deployment_controllers',[]):raise PrerequisiteBlocked('Indago history metadata does not establish compatibility with this declared deployment controller')
            for record in history:
                start=np.asarray(record.get('start',[]),dtype=float)
                if start.shape!=(4,) or not np.isfinite(start).all() or np.any(start<np.asarray(config.bounds[0])) or np.any(start>np.asarray(config.bounds[1])):
                    raise PrerequisiteBlocked('Indago history contains an invalid or out-of-domain starting configuration; provide the genuine compatible reset-domain history')
            identity={'history_sha256':sha256(p),'subject':config.expected_checkpoint_sha256,'controller':controller,'fit_settings':{k:v for k,v in settings.items() if k!='training_history_path'}}
            cached=config.root/'assets'/'indago'/(digest(identity)+'.json')
            if cached.exists():settings['indago_asset']=read_json(cached)
            else:
                from .frameworks.search import fit_indago_asset
                # This is tester fitting. It cannot manufacture missing agent training history.
                try:settings['indago_asset']=fit_indago_asset(history,settings,seed_for(config.base_seed,'indago_fit'))
                except ValueError as error:
                    if str(error).startswith(('Indago needs at least 12 distinct configurations','Indago fitting split has one class')):
                        settings['preparation_support_issue']=str(error)
                    else:raise
                else:write_json(cached,settings['indago_asset'])
    return settings

def make_engine(framework,settings,seed):
    rng=np.random.default_rng(seed)
    if framework in SEARCH_METHODS:
        from .frameworks.search import make_engine as maker
    elif framework in STRUCTURAL_METHODS:
        from .frameworks.structural import make_engine as maker
    elif framework=='AdaStop':
        from .frameworks.learning import make_engine as maker
    else:raise ValueError('Framework has a native population/dataset pipeline, not an episode-search engine')
    engine=maker(framework,settings,rng)
    if settings.get('preparation_support_issue'):
        engine.blocking_reasons=[]
        engine.block(settings['preparation_support_issue'],'inconclusive')
    return engine

def _domain(framework):
    return {'NR-RL':'sensor_action_robustness_profiles','STARLA':'trajectory_sensor_mutations','pi-Fuzz':'reflection_relaxation_cases','SBF':'setup_and_policy_suffix','DLBT':'conditional_safety_pairs','FS':'formal_property_cases','MDPMorph':'metamorphic_pairs','AdaStop':'fixed_checkpoint_score_comparison'}.get(framework,'initial_state_policy_episode')

def _eligibility(framework,controller,condition):
    if framework in NATIVE_LEARNING:return False,'Native dataset/learning/population pipeline; not crossed with acting-time diagnostic faults'
    if controller=='historical_head' and framework=='STARLA':return False,'Native state abstraction requires actual Q estimates; policy logits are not Q values'
    if controller=='historical_head' and condition!='clean':return False,'Historical clean baseline retained; model-inactive/sham behaviour checked once in independent validation, not repeated as a full tester cross-product'
    if framework in {'FS','MDPMorph','NR-RL'} and condition not in {'clean','sham'}:return False,'Native property/robustness scope retained; no claimed component localization from a nested intervention or deterministic repeatability property'
    if framework=='Indago' and condition not in {'clean','sham'}:return False,'Matched native training-history predictor belongs to its clean subject; post-training-fault transfer guidance is not substituted for that native condition'
    if condition not in FAULTS:return False,'Unknown predeclared component condition'
    return True,None

def _build_plan(config,subject,metadata):
    code_id=_code_identity();jobs=[];eligibility=[];budget_table=[]
    for fw in FRAMEWORKS:
        budget_table.append({'framework':fw,'physical_evaluation_cap':config.budget if fw not in NATIVE_LEARNING else None,'prefix':config.prefix if fw not in NATIVE_LEARNING else None,'budget_unit':'charged physical evaluation executions including initializer/probes/source/followup' if fw not in NATIVE_LEARNING else 'explicit native dataset/training/property/population units in native_plan','training_in_common_cap':False,'native_unit':_domain(fw) if fw not in NATIVE_LEARNING else 'see native_plan'})
        for controller in config.controllers:
            for condition in config.conditions:
                eligible,reason=_eligibility(fw,controller,condition)
                eligibility.append({'framework':fw,'controller':controller,'condition':condition,'eligible':eligible,'reason':reason,'pipeline_implemented':True})
                if not eligible or fw not in config.frameworks:continue
                for rep in config.repetitions:
                    definition={'framework':fw,'controller':controller,'condition':condition,'tester_rep':int(rep),'subject_id':subject.subject_id,'controller_id':subject.controller_id(controller),'scientific_id':config.scientific_id,'source_code_id':code_id,'native_unit':_domain(fw),'comparison_group':f'{_domain(fw)}::{controller}::{condition}','independent_tester_trials':True,'pairing_verified':False,'conditional_on_fixed_subject':True}
                    job_id=digest(definition)
                    jobs.append({**definition,'job_id':job_id,'owner_index':int(job_id[:12],16)%config.worker_count,'cap':config.budget,'tester_seed':seed_for(config.base_seed,fw,rep,controller,condition)})
    from .frameworks.learning import native_workload_plan
    adapter=NativeAdapter(subject,config);native_plans=[];unique={}
    for fw in NATIVE_LEARNING:
        if fw not in config.frameworks:continue
        settings=config.native_settings.get(fw,{})
        plan=native_workload_plan(fw,adapter,settings,mode='continue_campaign',first_block=config.first_native_block)
        first=native_workload_plan(fw,adapter,settings,mode='validate_first',first_block=config.first_native_block)
        native_plans.append({'framework':fw,'full':plan,'validate_first':first})
        for job in plan.get('unique_learning_jobs',[]):
            identity=job.get('training_id',digest(job))
            unique.setdefault(identity,{'job':job,'consumers':[]})['consumers'].append(fw)
    validation_cases=config.validation_episodes*len(config.controllers)*(1+len([f for f in config.conditions if f!='clean']))
    first_jobs=[j for j in jobs if j['tester_rep']==config.first_repetition]
    return plain({'schema_version':1,'created_at':utcnow(),'study_id':config.study_id,'scientific_id':config.scientific_id,'source_code_id':code_id,'subject_id':subject.subject_id,'subject_metadata':metadata,'jobs':jobs,'eligibility':eligibility,'budget_table':budget_table,'native_plan':native_plans,'unique_training_jobs':list(unique.values()),'unique_training_jobs_count':len(unique),'native_workload_note':'Data-dependent AlphaTest frontier and RLMutation higher-order work have explicit upper bounds in native plans; unique static jobs are a lower count, not a total runtime forecast.','unique_prerequisites':[{'kind':'historical_inference_checkpoint','source':metadata['import']['source_path'],'sha256':metadata['import']['sha256'],'consumers':'all','new_base_training':False},{'kind':'Indago_training_history_predictor','status':'matched_history_required','consumers':['Indago'],'reused_after_fit':True},{'kind':'per_tester_adaptive_assets','consumers':['CureFuzz','GMBT','STARLA','DLBT','MDPFuzz'],'reuse':'private within each repetition/condition; model-dependent guidance not shared across incompatible subjects'}],'first_repetition':config.first_repetition,'first_repetition_jobs':len(first_jobs),'first_repetition_evaluation_upper_bound':sum(j['cap'] for j in first_jobs),'whole_campaign_evaluation_upper_bound':sum(j['cap'] for j in jobs),'validation_physical_executions_upper_bound':validation_cases,'validation_shared_across_frameworks':True,'model_loads':'once per runtime worker; immutable source staged locally','cost_status':'unmeasured until profile on actual Colab runtime','estimated_time_seconds':None,'estimated_time_reason':'No observed checkpoint/hardware throughput yet','disk_estimate_note':'A 500-step float64 state + float32 feature trace typically uses O(horizon * latent_width) bytes before compression. Actual bytes/execution measured by profile. No video or duplicate full-model fault copies.','recovery_policy':{'commit_every_episodes':config.commit_every_episodes,'commit_every_seconds':config.commit_every_seconds,'replay_boundary':'complete native ask/tell unit (one episode or inseparable pair)','maximum_loss_note':'up to a commit interval plus one in-flight native unit; a long fitting phase is checkpointed at its defined safe boundary','previous_checkpoint_retained':True},'provenance_gates':{'historical_checkpoint_matched':True,'declared_planning_profile_accepted':config.accept_declared_planning_profile,'native_learning_enabled':config.allow_native_learning},'formula':'physical work = unique preparation + unique native learning + fresh evaluation + independent validation + persistence/recovery; child timers are not added to parent wall time'})

def build_plan(config,subject,metadata):
    plan=_build_plan(config,subject,metadata)
    fault_jobs=[j for j in plan['jobs'] if j['condition'] not in {'clean','sham'}]
    first_fault=[j for j in fault_jobs if j['tester_rep']==config.first_repetition]
    plan['independent_generated_failure_confirmation']={'policy':'one clean matched recheck per reported fault-condition failing input, cached only by exact compatible identity; outcomes excluded from search feedback','whole_campaign_execution_upper_bound':sum(j['cap'] for j in fault_jobs),'first_repetition_execution_upper_bound':sum(j['cap'] for j in first_fault),'charged_scope':'independent_validation, additional to the common tester cap'}
    plan['native_test_suite_transfer']={'framework':'μPRL','selection':'predeclared uniform subsample without outcome stratification of completed compatible clean-controller generated cases','cases_per_suite':int(config.native_settings.get('μPRL',{}).get('evaluation_episodes',50)),'source':'completed planning-controller initial-state generator jobs','claim':'adequacy of the selected subsuite against prepared continuation mutants; not the entire 500-case suite','new_training_required_for_each_suite':False,'evaluation_cost':'real evaluations per original/mutant pair, with compatible originals/evaluations reused'}
    plan['native_first_block']=config.first_native_block
    return plan

def _engine_summary(engine):
    if callable(getattr(engine,'summary',None)):
        result=plain(engine.summary());reason=result.get('stop_reason')
        if reason and result.get('status') not in {'complete','complete_declared_search_budget','inconclusive','ineligible'} and result.get('executions',0)<result.get('budget',0):
            result['status']='inconclusive' if any(x in reason for x in ['reference_not_found','no_','unsupported']) else 'native_schedule_exhausted'
        return result
    if callable(getattr(engine,'verdict',None)):return plain(engine.verdict())
    return plain({'status':getattr(engine,'status','unknown'),'completed':getattr(engine,'completed',getattr(engine,'count',None)),'blocking_reasons':getattr(engine,'blocking_reasons',[]),'diagnostics':getattr(engine,'diagnostics',{}),'invalid_generated':getattr(engine,'invalid_generated',None),'duplicate_generated':getattr(engine,'duplicate_generated',None)})

def _native_results(engine):
    if callable(getattr(engine,'verdict',None)):return [plain(engine.verdict())]
    return plain(getattr(engine,'native_results',getattr(engine,'native_decisions',[])))

def run_job(config,subject,job,heartbeat,deadline):
    framework=job['framework'];job_id=job['job_id'];status_file=config.root/'status/jobs'/f'{job_id}.json'
    identity={k:v for k,v in job.items() if k not in {'owner_index','cap','tester_seed','job_id'}}
    store=CommitStore(config.root/'jobs'/job_id,identity)
    old=store.restore()
    if old and old.get('completed'):
        heartbeat.update(reused=True,last_durable_commit=store.head['sha256']);return old.get('native_summary',{})
    import importlib.metadata
    from .native_learning import execution_fingerprint
    execution_profile={**execution_fingerprint(subject.model),'device':subject.device,'torch_threads':config.torch_threads,'numpy':np.__version__,'tester_libraries':{name:importlib.metadata.version(name) for name in ['scipy','scikit-learn','aalpy']},'precision':'float32'}
    if old and old.get('execution_profile') not in (None,execution_profile):raise PrerequisiteBlocked('An unfinished tester job has a different device/thread/library profile. Resume its saved execution profile or use a separately identified new campaign; old evidence is preserved.')
    heartbeat.update(phase='tester_prepare',framework=framework,condition=job['condition'],tester_rep=job['tester_rep'],reused=bool(old))
    try:settings=method_settings(config,framework,job['controller'],job['condition']);engine=make_engine(framework,settings,job['tester_seed'])
    except PrerequisiteBlocked as e:
        result={'job_id':job_id,**identity,'status':'blocked_missing_artifact','reason':str(e),'pipeline_implemented':True};write_json(status_file,result);return result
    totals={'charged_physical_executions':0,'environment_steps':0,'agent_inference_seconds':0.,'environment_seconds':0.,'execution_wall_seconds':0.,'tester_generation_and_fitting_seconds':0.,'persistence_seconds':0.,'active_wall_seconds_lower_bound':0.,'timing_gap':False}
    if old:
        if old.get('native_summary',{}).get('status')=='blocked_missing_artifact' and old.get('totals',{}).get('charged_physical_executions',0)==0:
            # No experimental observation exists to invalidate. Re-check an
            # artifact-blocked empty engine after its real prerequisite arrives.
            old=None
        else:
            engine.load_state_dict(old['engine']);totals.update(old['totals']);restore_rng(old['global_rng'])
        # An interrupted previous invocation has unobserved work beyond its last
        # commit. Do not impute it from wall-clock gaps between notebook sessions.
        if old and not old.get('closed_segment',False):totals['timing_gap']=True
    if any((store.root/'recovery').glob('*.json')):totals['timing_gap']=True
    rows=[];last_commit=time.monotonic();segment_start=last_commit;segment_base=totals['active_wall_seconds_lower_bound']
    def commit(completed=False,closed=False):
        nonlocal rows,last_commit,segment_start,segment_base
        now=time.monotonic();totals['active_wall_seconds_lower_bound']=segment_base+(now-segment_start)
        summary=_engine_summary(engine);summary.update(job_id=job_id,condition=job['condition'],tester_rep=job['tester_rep'],framework=framework)
        state={'engine':engine.state_dict(),'global_rng':capture_rng(),'totals':totals.copy(),'native_results':_native_results(engine),'native_summary':summary,'completed':bool(completed),'closed_segment':closed,'session_id':heartbeat.data['session_id'],'execution_profile':execution_profile}
        segment={'segment_id':heartbeat.data['session_id']+':'+str((store.head['manifest']['sequence']+1) if store.head else 1),'session_id':heartbeat.data['session_id'],'segment_wall_seconds':now-segment_start,'timing_complete':not totals['timing_gap'],'missing_active_time':totals['timing_gap'],'scope':'job_active_segment'}
        t=time.monotonic();commit_id=store.commit(rows,state,progress=totals,timings=segment,status=summary.get('status','complete' if completed else 'running'));persist=time.monotonic()-t
        totals['persistence_seconds']+=persist;rows=[];last_commit=time.monotonic()
        segment_start=now;segment_base=totals['active_wall_seconds_lower_bound']
        write_json(store.root/'cost_receipts'/f'{commit_id}.json',{'commit_sha256':commit_id,'session_id':heartbeat.data['session_id'],'scope':'commit_persistence','exclusive_seconds':persist,'measurement':'observed wall time; receipt write itself is covered by session wall, not this interval'})
        write_json(status_file,{**identity,'job_id':job_id,'status':summary.get('status','running'),'completed':completed,'progress':totals,'last_durable_commit':commit_id,'native_summary':summary,'session_id':heartbeat.data['session_id']})
        heartbeat.update(last_durable_commit=commit_id)
    # Commit the initial engine/RNG before execution; first-unit failure remains reproducible.
    if not old:commit()
    try:
        while not engine.done:
            if time.monotonic()>=deadline:commit(closed=True);return {'status':'session_budget_reached','job_id':job_id}
            heartbeat.update(phase='tester_fitting_or_generation')
            t=time.perf_counter();requests=engine.ask();totals['tester_generation_and_fitting_seconds']+=time.perf_counter()-t
            if not requests:break
            if totals['charged_physical_executions']+len(requests)>config.budget:raise RuntimeError('Engine proposed work beyond physical execution cap')
            batch=[]
            for request in requests:
                heartbeat.update(phase='evaluation')
                row=run_episode(subject,request,job['controller'],job['condition'],heartbeat)
                row.update(framework=framework,tester_rep=job['tester_rep'],job_id=job_id,scientific_id=config.scientific_id,source_code_id=job['source_code_id'],tester_seed=job['tester_seed'],framework_config_id=digest(settings),framework_source_id=framework+'_source_ledger_v1',physical_execution_index=totals['charged_physical_executions']+1,session_id=heartbeat.data['session_id'],device=subject.device,torch_threads=config.torch_threads)
                row['job_condition']=job['condition'];row['comparison_group']=job['comparison_group']
                row['common_endpoint_eligible']=bool(row['common_endpoint_eligible'] and job['native_unit']=='initial_state_policy_episode')
                batch.append(row);totals['charged_physical_executions']+=1;totals['environment_steps']+=row['steps']
                for k in ['agent_inference_seconds','environment_seconds','execution_wall_seconds']:totals[k]+=row['cost'][k]
                heartbeat.update(advance=True,completed_episodes=int(heartbeat.data['completed_episodes'])+1)
            t=time.perf_counter();engine.tell(batch);totals['tester_generation_and_fitting_seconds']+=time.perf_counter()-t
            # Confirmation is independent of the method's feedback and has its
            # own explicitly reported physical-work budget and cache identity.
            from .validation import confirm_generated_failure
            for row in batch:
                if row['condition'] not in {'clean','sham'} and row['physical_failure']:
                    row['counterfactual_confirmation']=confirm_generated_failure(config,subject,row,heartbeat)
            rows.extend(batch)
            if len(rows)>=config.commit_every_episodes or time.monotonic()-last_commit>=config.commit_every_seconds:commit()
        status=getattr(engine,'status','unknown');blocked=status in {'blocked_missing_artifact','ineligible'}
        commit(completed=not blocked,closed=True)
        return _engine_summary(engine)
    except BaseException as e:
        # Do not commit partially executed ask/tell units. Their last valid state
        # already exists and all uncommitted work is explicitly replayable.
        write_json(status_file,{**identity,'job_id':job_id,'status':'interrupted_or_error','error':str(e),'error_type':type(e).__name__,'uncommitted_physical_executions':len(rows),'last_durable_commit':store.head['sha256'] if store.head else None,'timing_gap':True,'active_wall_seconds_lower_bound':segment_base+time.monotonic()-segment_start})
        raise

def validate_panel(config,subject,heartbeat,deadline):
    reports=[]
    # A single designated owner prepares the shared controls and validation.
    # Other workers can test; they cannot use held-out validation to fit guidance.
    if config.worker_index!=0:return reports
    for controller in config.controllers:
        control_identity={'kind':'immutable_validation_controls','subject_id':subject.subject_id,'controller_id':subject.controller_id(controller),'count':config.validation_episodes,'scientific_id':config.scientific_id,'source_code_id':_code_identity()}
        control_store=CommitStore(config.root/'assets/validation_controls'/controller,control_identity)
        control_state=control_store.restore() or {'count':0};controls=list(control_store.rows()) if control_store.head else []
        for i in range(control_state['count'],config.validation_episodes):
            if time.monotonic()>=deadline:return reports
            seed=seed_for(config.base_seed,'independent_validation',i);rng=np.random.default_rng(seed);start=rng.uniform(*np.asarray(config.bounds)).tolist()
            request={'start':start,'seed':seed,'role':'independent_validation','dataset_split_id':'fault_validation','request_id':digest(['validation_control',controller,i,start])}
            heartbeat.update(phase='shared_clean_validation',framework='independent_validation',condition='clean')
            clean=run_episode(subject,request,controller,'clean',heartbeat);controls.append(clean)
            control_store.commit([clean],{'count':i+1},progress={'physical_executions':i+1},status='complete' if i+1==config.validation_episodes else 'running')
            heartbeat.update(advance=True,completed_episodes=int(heartbeat.data['completed_episodes'])+1)
        for fault in config.conditions:
            # Validation is shared and independently seeded; frameworks cannot fit on it.
            identity={'kind':'independent_matched_fault_validation','subject_id':subject.subject_id,'controller':controller,'controller_id':subject.controller_id(controller),'fault':fault,'count':config.validation_episodes,'scientific_id':config.scientific_id,'source_code_id':_code_identity()}
            key=digest(identity)
            store=CommitStore(config.root/'validation'/controller/fault,identity);state=store.restore() or {'count':0,'records':[]};records=state['records']
            for i in range(state['count'],config.validation_episodes):
                if time.monotonic()>=deadline:return reports
                clean=controls[i];request={**clean['request'],'request_id':digest(['validation_fault',controller,fault,i])}
                heartbeat.update(phase='matched_fault_validation',framework='independent_validation',condition=fault,tester_rep=None)
                faulty=clean if fault=='clean' else run_episode(subject,request,controller,fault,heartbeat)
                changes=faulty['activation']['internal_changes'];internal=any(v.get('changed') for v in changes.values());calls=faulty['activation']['component_calls'];site=FAULTS[fault]['component']
                active=(calls.get(site,0)>0 if site not in {'planner','none','instrumentation'} else (faulty['activation']['planner_exercised'] if site=='planner' else True))
                ac=clean['trace']['actions'];af=faulty['trace']['actions'];action_changed=ac!=af
                q0=clean['trace']['q_values'][0] if clean['trace']['q_values'] else None;q1=faulty['trace']['q_values'][0] if faulty['trace']['q_values'] else None
                search_changed=q0!=q1
                induced=not clean['physical_failure'] and faulty['physical_failure'];inherited=clean['physical_failure'] and faulty['physical_failure']
                status='control' if fault in {'clean','sham'} else 'inactive' if not active else 'numerically_ineffective' if not internal else 'behavioural' if action_changed else 'masked'
                pair={'validation_pair_id':digest([key,i]),'controller':controller,'condition':fault,'fault_instance_id':faulty['fault_instance_id'],'clean':clean,'faulty':faulty,'same_initial_state':clean['initial_snapshot']==faulty['initial_snapshot'],'activation_status':status,'internal_changed':internal,'action_changed':action_changed,'root_search_changed':search_changed,'initial_policy_changed':clean['trace']['logits'][:1]!=faulty['trace']['logits'][:1],'induced_failure':induced,'inherited_failure':inherited,'truth':'verified_induced_behavioural_failure' if induced else 'no_induced_failure_in_this_matched_case','mbrl_specific':FAULTS[fault]['mbrl_specific']}
                pair.update(shared_clean_episode_id=clean['episode_id'],control_reused=True,new_physical_executions=0 if fault=='clean' else 1)
                records.append({k:v for k,v in pair.items() if k not in {'clean','faulty'}})
                commit=store.commit([pair],{'count':i+1,'records':records},progress={'matched_cases':i+1,'new_physical_executions':0 if fault=='clean' else i+1},status='complete' if i+1==config.validation_episodes else 'running')
                heartbeat.update(advance=True,last_durable_commit=commit,completed_episodes=int(heartbeat.data['completed_episodes'])+(fault!='clean'))
            reports.extend(records)
    return reports

def _preflight(config,subject,metadata,heartbeat):
    plan=build_plan(config,subject,metadata);folder=config.root/'preflight'/config.scientific_id;folder.mkdir(parents=True,exist_ok=True)
    probes=[]
    for controller in config.controllers:
        for fault in config.conditions:
            heartbeat.update(phase='component_load_check',condition=fault)
            row=run_episode(subject,{'start':[0.01,0.,0.01,0.],'seed':103,'role':'preflight','max_steps':1,'dataset_split_id':'development_preflight'},controller,fault,heartbeat)
            probes.append({'controller':controller,'fault':fault,'activation':row['activation'],'first_state':row['initial_snapshot'],'logits':row['trace']['logits'][0],'q_values':row['trace']['q_values'][0],'action':row['trace']['actions'][0],'physical_failure':row['physical_failure'],'not_production':True})
    report={'mode':'preflight','checkpoint':metadata,'hardware':hardware(),'component_checks':probes,'workload_plan':str(folder/'workload_plan.json'),'code_complete_scope':'Executable declared native/adapted pipelines; exact external prerequisites and exclusions remain per evidence ledger','planning_profile':config.planning_profile,'planning_profile_accepted':config.accept_declared_planning_profile,'next_action':'Run profile to measure this runtime; accept the explicit prospective MCTS profile before planning production. Native learning needs its separate inspected workload.'}
    write_json(folder/'report.json',report);write_json(folder/'workload_plan.json',plan)
    write_json(config.root/'workload_plan.json',plan)
    print(f"Checkpoint restored strictly: {metadata['import']['sha256']}",flush=True)
    print(f"First repetition: {plan['first_repetition_jobs']} eligible tester jobs; at most {plan['first_repetition_evaluation_upper_bound']} physical evaluations. Static unique native jobs across full plan: {plan['unique_training_jobs_count']} (adaptive bounds listed separately).",flush=True)
    print('Independent generated-failure confirmations: at most',plan['independent_generated_failure_confirmation']['first_repetition_execution_upper_bound'],'additional clean executions in the first repetition, with exact-compatible controls cached.',flush=True)
    print('Saved preflight report and exact workload plan:',folder,flush=True)
    return report,plan

def prepare_generated_suites(config,plan):
    """Outcome-blind native adequacy subsuites; compatible trained pairs reused."""
    count=int(config.native_settings.get('μPRL',{}).get('evaluation_episodes',50));sources=[]
    for job in plan['jobs']:
        if job['controller']!='declared_mcts25' or job['condition']!='clean' or job['native_unit']!='initial_state_policy_episode':continue
        path=config.root/'jobs'/job['job_id'];head=path/'HEAD.json'
        if not head.exists():continue
        store=CommitStore(path,read_json(path/'identity.json'),readonly=True);state=store.restore()
        if state and state.get('completed') and state.get('totals',{}).get('charged_physical_executions',0)>0:sources.append((job,store))
    selection={'rule':'uniform_without_replacement_no_outcome_stratification','cases_per_suite':count,'sources':[{'job_id':job['job_id'],'head':store.head['sha256']} for job,store in sources]}
    artifact=config.root/'assets/generated_native_suites'/(digest(selection)+'.json')
    if artifact.exists():return read_json(artifact)['suites']
    suites={};details=[]
    for job,store in sources:
        rows=[r for r in store.rows() if r.get('common_endpoint_eligible')]
        if not rows:continue
        rng=np.random.default_rng(seed_for(config.base_seed,'native_subsuite',job['job_id']));indices=sorted(rng.choice(len(rows),min(count,len(rows)),replace=False).tolist())
        name=f"{job['framework']}/rep_{job['tester_rep']:02d}"
        suites[name]=[rows[i]['request'] for i in indices]
        details.append({'suite':name,'source_job_id':job['job_id'],'source_count':len(rows),'selected_indices_zero_based':indices,'selected_episode_ids':[rows[i]['episode_id'] for i in indices],'selection_independent_of_observed_outcomes':True,'complete_500_suite_claim':False})
    write_json(artifact,{'selection':selection,'suites':suites,'details':details})
    return suites

def run(config):
    config=coerce(config)
    if config.mode=='analyze_only':
        from .analysis import review
        return review(config.root,repetition=config.first_repetition,output_dir=config.root/'reviews'/'analyze_only',final=False)
    config.root.mkdir(parents=True,exist_ok=True)
    session=uuid.uuid4().hex
    status=config.root/'status/sessions'/f'{session}.json'
    deadline=time.monotonic()+config.max_session_hours*3600
    with Heartbeat(status,config.heartbeat_seconds) as heartbeat:
        subject,metadata=_source(config,heartbeat)
        report,plan=_preflight(config,subject,metadata,heartbeat)
        if config.mode=='preflight':return {'status':'preflight_complete','report':report,'plan':plan}
        if config.mode=='profile':
            from .profiling import profile
            return profile(config,subject,metadata,heartbeat,plan=plan)
        if 'declared_mcts25' in config.controllers and not config.accept_declared_planning_profile:
            raise PrerequisiteBlocked('The recovered notebook used the policy head only. The complete candidate MCTS profile is saved in preflight/report.json (25 simulations, discount 0.99, PUCT 19652/1.25). To choose this separately identified prospective controller, set ACCEPT_DECLARED_PLANNING_PROFILE=True; this does not assert historical MCTS settings or retrain the base. Alternatively choose controllers=(historical_head,) to run the historical condition.')
        identity={'scientific_id':config.scientific_id,'source_code_id':plan['source_code_id'],'subject_id':subject.subject_id,'worker_count':config.worker_count}
        identity_path=config.root/'campaign_identity.json'
        if identity_path.exists() and read_json(identity_path)!=identity:raise ConflictError('Campaign scientific/source identity changed. Preserve existing evidence and select a new study_id.')
        write_json(identity_path,identity)
        selected=[j for j in plan['jobs'] if j['owner_index']==config.worker_index and (config.mode!='validate_first' or j['tester_rep']==config.first_repetition)]
        print('EXACT SELECTED WORKLOAD',plain({'tester_jobs':len(selected),'evaluation_upper_bound':sum(j['cap'] for j in selected),'worker_index':config.worker_index,'worker_count':config.worker_count,'native_learning_enabled':config.allow_native_learning,'native_first_block_only':config.mode=='validate_first'}),flush=True)
        if 'validation' in config.stages:validate_panel(config,subject,heartbeat,deadline)
        results=[]
        if 'testing' in config.stages:
            # Repetition-major order produces a reviewable first repetition early.
            for job in sorted(selected,key=lambda j:(j['tester_rep'],j['controller'],FRAMEWORKS.index(j['framework']),j['condition'])):
                if time.monotonic()>=deadline:break
                results.append(run_job(config,subject,job,heartbeat,deadline))
        native_results=[]
        if 'native' in config.stages and time.monotonic()<deadline:
            from .frameworks.learning import execute_native
            adapter=NativeAdapter(subject,config,heartbeat)
            adapter.deadline=deadline
            # One preassigned owner executes the shared population preparation.
            # This prevents duplicate originals across concurrent runtime workers.
            if config.worker_index==0:
                for fw in NATIVE_LEARNING:
                    if fw not in config.frameworks:continue
                    settings={**config.native_settings.get(fw,{}),'allow_native_learning':config.allow_native_learning}
                    if fw=='μPRL' and 'test_suites' not in settings:
                        suites=prepare_generated_suites(config,plan)
                        if suites:settings['test_suites']=suites
                    heartbeat.update(phase='native_pipeline',framework=fw,condition='declared_native_condition',tester_rep=None)
                    from .native_learning import SessionBudgetReached
                    try:result=execute_native(fw,adapter,config.root/'assets/native',settings,mode=config.mode,first_block=config.first_native_block)
                    except SessionBudgetReached as error:
                        result={'framework':fw,'status':'session_budget_reached','reason':str(error),'pause_details':getattr(error,'details',{}),'native_alarm':None,'resumable':True}
                    write_json(config.root/'native'/fw/'result.json',result);native_results.append(result)
                    if time.monotonic()>=deadline:break
        from .analysis import review
        review_result=review(config.root,repetition=config.first_repetition if config.mode=='validate_first' else None,output_dir=config.root/'reviews'/f"{config.mode}_rep_{config.first_repetition:02d}",final=False)
        paused=time.monotonic()>=deadline or any(r.get('status')=='session_budget_reached' for r in results+native_results)
        next_mode='validate_first' if config.mode=='validate_first' and paused else 'continue_campaign'
        print(f"To continue compatible committed work: MODE = '{next_mode}'; rerun the configuration and execution cells. Do not change study_id, scientific settings, worker_count or assigned worker_index.",flush=True)
        if config.mode=='validate_first' and paused:
            print('The first review is partial because this invocation reached its time limit. Keep validate_first to finish its selected first repetition/native block before expanding to the full campaign; completed work is skipped.',flush=True)
        return {'status':('first_review_partial_session_limit' if paused else 'first_review_saved') if config.mode=='validate_first' else ('invocation_paused' if paused else 'invocation_finished'),'recommended_next_mode':next_mode,'tester_results':results,'native_results':native_results,'review':review_result,'production_complete':False,'completion_note':'Use final analysis to verify all expected tester/native counts; returning from run() does not certify complete populations.'}

def progress(config):
    """Read compact status only; safe while another runtime executes."""
    config=coerce(config);rows=[]
    folder=config.root/'status'
    for p in sorted((folder/'sessions').glob('*.json')) if (folder/'sessions').exists() else []:
        d=read_json(p);rows.append({'kind':'session',**d})
    for p in sorted((folder/'jobs').glob('*.json')) if (folder/'jobs').exists() else []:
        d=read_json(p);rows.append({'kind':'job',**{k:v for k,v in d.items() if k not in {'native_summary'}}})
    return rows

