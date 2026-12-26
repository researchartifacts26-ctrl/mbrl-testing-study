"""Disposable real probes and explicitly partial workload projections.

Observed extrema are an empirical rate scenario, never a confidence interval,
runtime bound or completion-time promise. No production settings are reduced.
"""
from __future__ import annotations
import copy,gzip,json,os,sys,time
from pathlib import Path
import numpy as np
import torch
from .util import digest,seed_for,utcnow,write_json,synchronize,hardware,sha256,plain,canonical,atomic_bytes
from .environment import run_episode,NativeAdapter


def _rates(samples):
    """Summarize measured seconds/unit; a sample can be an update batch."""
    valid=[s for s in samples if s.get('units',0)>0 and s.get('seconds') is not None
           and np.isfinite(s['seconds']) and s['seconds']>=0]
    if not valid:return None
    values=[s['seconds']/s['units'] for s in valid]
    return {'sample_count':len(valid),'observed_units':sum(s['units'] for s in valid),
            'observed_seconds':sum(s['seconds'] for s in valid),
            'min_seconds_per_unit':min(values),'max_seconds_per_unit':max(values),
            'mean_seconds_per_unit':sum(s['seconds'] for s in valid)/sum(s['units'] for s in valid),
            'unit_extrema_are_batch_averages':any(s['units']!=1 for s in valid)}


def _at_cap(units,rates):
    if units==0:return [0.,0.]
    if rates is None:return None
    return [float(units*rates['min_seconds_per_unit']),float(units*rates['max_seconds_per_unit'])]


def _memory_snapshot():
    result={'process_peak_rss_bytes':None,'host_available_ram_bytes':None,'host_total_ram_bytes':None,
        'process_peak_scope':'Cumulative process high-water since process start, including earlier imports/work; not isolated profile usage or a production RAM requirement',
        'host_available_scope':'Host OS estimate at sampling time; not a guaranteed Colab process allocation',
        'gpu_memory_requirement_bytes':None,'production_ram_requirement_bytes':None}
    try:
        import resource
        raw=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        unit='bytes' if sys.platform=='darwin' else 'KiB' if sys.platform.startswith('linux') else 'platform_native_unknown'
        result.update(process_peak_rss_raw=raw,process_peak_rss_raw_unit=unit,
            process_peak_rss_bytes=int(raw*(1024 if unit=='KiB' else 1)) if unit!='platform_native_unknown' else None,
            process_peak_source='resource.getrusage(RUSAGE_SELF).ru_maxrss')
    except (ImportError,OSError,ValueError) as error:
        result['process_peak_unavailable_reason']=str(error)
    try:
        fields={line.split(':',1)[0]:line.split(':',1)[1].strip().split()
                for line in Path('/proc/meminfo').read_text().splitlines() if ':' in line}
        for source,destination in (('MemAvailable','host_available_ram_bytes'),('MemTotal','host_total_ram_bytes')):
            value=fields.get(source)
            if value and len(value)>1 and value[1]=='kB':result[destination]=int(value[0])*1024
        result['host_memory_source']='/proc/meminfo; reported kB converted to bytes'
    except (OSError,ValueError) as error:
        result['host_memory_unavailable_reason']=str(error)
    return result


def _disk_projection(profile_result,common):
    measurements=profile_result.get('compressed_episode_measurements',[])
    sizes={controller:[int(m['compressed_bytes']) for m in measurements if m['controller']==controller]
           for controller in {m['controller'] for m in measurements}}
    scopes={}
    for scope,data in common.items():
        rows=[];covered=[0,0];unknown=0
        for component in data['by_controller']:
            controller=component['controller'];observed=sizes.get(controller,[])
            search=component['search_execution_cap'];confirmation=component['generated_failure_confirmation_cap']
            size_range=[min(observed),max(observed)] if observed else None
            def payload_bytes(count):
                return [0,0] if count==0 else [count*x for x in size_range] if size_range else None
            search_bytes=payload_bytes(search);confirmation_bytes=payload_bytes(confirmation)
            for count,value in ((search,search_bytes),(confirmation,confirmation_bytes)):
                if value is None:unknown+=count
                else:covered=[a+int(b) for a,b in zip(covered,value)]
            rows.append({'controller':controller,'tester_execution_cap':search,'confirmation_execution_cap':confirmation,
                'observed_single_episode_compressed_bytes_min_max':size_range,
                'conditional_tester_payload_bytes_at_cap':None if search_bytes is None else list(map(int,search_bytes)),
                'conditional_confirmation_payload_bytes_at_cap':None if confirmation_bytes is None else list(map(int,confirmation_bytes))})
        scopes[scope]={'by_controller':rows,
            'tester_and_confirmation_episode_payload_cap':sum(r['tester_execution_cap']+r['confirmation_execution_cap'] for r in rows),
            'covered_conditional_compressed_payload_bytes_at_cap':covered,'episode_payloads_without_measured_size':unknown}
    return {'classification':'conditional_measured_episode_payload_size_scenario','scopes':scopes,
        'complete_campaign_storage_bound_bytes':None,
        'basis':'Observed min/max gzip bytes for a one-episode JSON list, multiplied by capped tester and additional confirmation execution counts',
        'assumptions':['All caps used; shorter/longer guided and fault trajectories can change bytes per episode',
            'Production gzip chunks can compress across multiple rows; these are empirical payload scenarios, not guaranteed disk bounds',
            'Already cached or completed evidence is not subtracted from this complete-scope payload scenario'],
        'unknown_storage_components':['Tester engine/RNG states and commit manifests',
            'Native replay, optimizer checkpoints, exact-prefix copies, model weights and auxiliary datasets',
            'Independent validation pair storage and any repeated clean/fault payloads',
            'Native evaluation/filtering/frontier evidence, recovery files and filesystem overhead'],
        'memory_projection':profile_result.get('memory_measurements',{})}


def _unique_jobs(entries):
    jobs={}
    for entry in entries:
        job=entry.get('job',entry);key=job['training_id']
        if key in jobs and digest(jobs[key].get('identity'))!=digest(job.get('identity')):
            raise ValueError('Conflicting training identities in workload projection')
        jobs.setdefault(key,job)
    return jobs


def _completed_native_cache(plan,training_root):
    """Verify small final-weight files, never load replay, optimizer or a model."""
    checked=[];verified=[];training_root=Path(training_root)
    present={p.name for p in training_root.iterdir()} if training_root.is_dir() else set()
    for key,job in _unique_jobs(plan.get('unique_training_jobs',[])).items():
        if key not in present:continue
        directory=training_root/key;receipt=directory/'completed.json'
        if not receipt.exists():continue
        try:
            record=json.loads(receipt.read_text());spec=json.loads((directory/'spec.json').read_text())
            weights=directory/'final_weights.pt'
            valid=(record.get('complete') is True and record.get('training_id')==key and spec==plain(job.get('identity'))
                   and weights.is_file() and sha256(weights)==record.get('final_weights_sha256'))
            if valid:verified.append(key)
            checked.append({'training_id':key,'verified':valid,'receipt':str(receipt),
                            'reason':None if valid else 'identity_or_final_weights_hash_mismatch'})
        except (OSError,ValueError,KeyError) as error:
            checked.append({'training_id':key,'verified':False,'receipt':str(receipt),'reason':str(error)})
    return {'verified_training_ids':verified,'checked':checked,
            'method':'Exact planned identity and final-weight SHA256; no model/replay/optimizer deserialization',
            'unfinished_jobs':'Conservatively retain their full declared caps; no heavy learner-state load just for projection'}


def project_workload(profile_result,plan,validation_by_controller=None,verified_cached_training_ids=()):
    """Pure projection from actual measurements and the inspectable job plan.

    ``verified_cached_training_ids`` must come from compatible hash-verified
    completed assets. This function performs no training or filesystem access.
    The common scope is the full declared cap, not remaining execution time.
    Native static work excludes shared/cache/prefix learning exactly once.
    """
    controller_rates={}
    for controller in sorted({r['controller'] for r in profile_result.get('episode_measurements',[])}):
        controller_rates[controller]=_rates([{'units':1,'seconds':r['seconds']}
            for r in profile_result['episode_measurements'] if r['controller']==controller])
    validation=dict(validation_by_controller or {})
    validation_total=int(plan.get('validation_physical_executions_upper_bound',0))
    if sum(validation.values())>validation_total:
        raise ValueError('Per-controller validation allocation exceeds the saved plan')
    unallocated_validation=validation_total-sum(validation.values())
    common={}
    for scope in ('first_repetition','whole_campaign'):
        jobs=[j for j in plan.get('jobs',[]) if scope=='whole_campaign' or j['tester_rep']==plan['first_repetition']]
        controllers=sorted({j['controller'] for j in jobs}|set(validation))
        components=[];covered=[0.,0.];missing=unallocated_validation
        for controller in controllers:
            selected=[j for j in jobs if j['controller']==controller]
            search=sum(j['cap'] for j in selected)
            confirmations=sum(j['cap'] for j in selected if j['condition'] not in {'clean','sham'})
            validations=int(validation.get(controller,0));cap=search+confirmations+validations
            rates=controller_rates.get(controller);scenario=_at_cap(cap,rates)
            if scenario is None:missing+=cap
            else:covered=[a+b for a,b in zip(covered,scenario)]
            components.append({'controller':controller,'job_count':len(selected),'search_execution_cap':search,
                'generated_failure_confirmation_cap':confirmations,'shared_validation_execution_cap':validations,
                'total_physical_execution_cap':cap,'measured_episode_rates':rates,
                'conditional_seconds_if_all_caps_used':scenario})
        common[scope]={'by_controller':components,'total_physical_execution_cap':sum(x['total_physical_execution_cap'] for x in components)+unallocated_validation,
            'covered_conditional_seconds_if_all_caps_used':covered,'executions_without_measured_rate':missing,
            'unallocated_validation_executions':unallocated_validation,
            'actual_execution_count_may_be_lower':'Early stopping, missing prerequisites, compatible cached confirmations and completed jobs reduce fresh work',
            'scope':'Complete declared scope, not remaining-work ETA; shared validation is counted once per scope'}
    probe=profile_result.get('native_continuation_probe') or {};probe_spec=plain(probe.get('spec',{}))
    native_rates={phase:_rates(probe.get(phase+'_measurements',[])) for phase in ('self_play','optimization')}
    cached=set(verified_cached_training_ids);native={}
    common_keys=('checkpoint_sha256','controller_id','source_hash','support_size')
    match_keys={'self_play':common_keys+('env_parameters','reward_policy','operators'),
                'optimization':common_keys+('batch_size','unroll_steps','td_steps','replay_max_episodes','per_alpha','per_beta','operators')}
    for scope,which in (('first_native_block','validate_first'),('whole_campaign','full')):
        entries=(plan.get('unique_training_jobs',[]) if which=='full' else
                 [j for row in plan.get('native_plan',[]) for j in row.get(which,{}).get('unique_learning_jobs',[])])
        unique=_unique_jobs(entries);details=[];totals={phase:{'covered_units':0,'unmeasured_units':0,'covered_seconds':[0.,0.]}
                                                     for phase in native_rates}
        for key,job in unique.items():
            prefix=(job.get('work_kind')=='exact_saved_prefix_derivation' and
                    job.get('prefix_source_training_id') in (set(unique)|cached))
            route='verified_completed_cache' if key in cached else 'exact_saved_prefix' if prefix else 'new_or_unfinished_continuation'
            counts={'self_play':int(job['effective_episodes']),'optimization':int(job['max_updates'])}
            if route!='new_or_unfinished_continuation':counts={phase:0 for phase in counts}
            row={'training_id':key,'route':route,'prefix_source_training_id':job.get('prefix_source_training_id'),
                 'remaining_episode_cap':counts['self_play'],'remaining_update_cap':counts['optimization'],'components':{}}
            for phase,units in counts.items():
                identity=plain(job.get('identity',{}))
                mismatches=[k for k in match_keys[phase] if identity.get(k)!=probe_spec.get(k)]
                matching=bool(probe_spec) and not mismatches and native_rates[phase] is not None
                estimate=_at_cap(units,native_rates[phase] if matching else None)
                row['components'][phase]={'conditional_seconds_at_cap':estimate,'probe_configuration_mismatches':mismatches,
                    'status':'no_new_learning' if units==0 else 'conditional_measured_rate_extrapolation' if matching else 'unmeasured_matching_configuration'}
                if estimate is not None:
                    totals[phase]['covered_units']+=units
                    totals[phase]['covered_seconds']=[a+b for a,b in zip(totals[phase]['covered_seconds'],estimate)]
                else:totals[phase]['unmeasured_units']+=units
            details.append(row)
        dynamic=[];auxiliary=[]
        for row in plan.get('native_plan',[]):
            sub=row.get(which,{})
            bound=(sub.get('first_validation_new_training_jobs',sub.get('dynamic_job_upper_bound',0)) if which=='validate_first'
                   else sub.get('dynamic_job_upper_bound',0))
            hom=sub.get('additional_HOM_upper_bound',0) if which=='full' else 0
            if bound or hom:dynamic.append({'framework':row['framework'],'adaptive_jobs_upper_bound':bound,
                'additional_HOM_jobs_upper_bound':hom,'conditional_seconds':None,'reason':'Data-dependent identities, environments and operators; absent from static-job subtotal'})
            if sub.get('auxiliary_episodes'):auxiliary.append({'framework':row['framework'],'episodes':sub['auxiliary_episodes'],
                'conditional_seconds':None,'reason':'Behavior policy differs from the clean deployment and training probes'})
        native[scope]={'unique_static_jobs':len(unique),'verified_completed_jobs':sum(d['route']=='verified_completed_cache' for d in details),
            'exact_prefix_derivations_without_new_learning':sum(d['route']=='exact_saved_prefix' for d in details),
            'jobs_requiring_new_or_unfinished_learning':sum(d['route']=='new_or_unfinished_continuation' for d in details),
            'remaining_static_episode_cap':sum(d['remaining_episode_cap'] for d in details),
            'remaining_static_update_cap':sum(d['remaining_update_cap'] for d in details),
            'measured_component_subtotals':totals,'static_jobs':details,'additional_dynamic_work':dynamic,'auxiliary_datasets':auxiliary,
            'prefix_assumption':'Original jobs run first and retain the verified exact quarter/half prefix; derivation/load/storage still have cost',
            'replay_assumption':'Short-probe replay and episode lengths can grow; even matching-configuration extrapolations are conditional'}
    return {'schema_version':1,'profile_id':profile_result.get('profile_id'),'scientific_id':plan.get('scientific_id'),
        'subject_id':plan.get('subject_id'),'source_code_id':plan.get('source_code_id'),'plan_digest':digest(plan),
        'classification':'partial_measured_rate_extrapolation','total_wall_time_estimate_seconds':None,
        'time_range_semantics':'Observed min/max rates multiplied by declared caps; not runtime bounds, confidence intervals or ETA. The lower endpoint is not a minimum actual cost.',
        'execution_configuration':{'device':profile_result.get('recommended_device'),'torch_threads':profile_result.get('recommended_threads'),'hardware':profile_result.get('hardware'),
            'applies_only_when':'Same hardware, software, device and thread settings; the profiler restores the original runtime settings'},
        'common_evaluation':common,'native_learning':native,'native_measured_rates':native_rates,
        'disk_projection':_disk_projection(profile_result,common),
        'measured_memory':profile_result.get('memory_measurements',{}),
        'measured_persistence':profile_result.get('persistence_measurements',{}),
        'cold_import_seconds_observed':profile_result.get('cold_import_seconds'),
        'unknown_cost_components':['Tester fitting/generation at full production settings; small probes are not full-fit forecasts',
            'Native evaluations, replay filters, boundary search, additional generated-suite transfers and dynamic AlphaTest/HOM jobs',
            'CUSUM dataset, FQI and multiplier computation at the declared full dimensions',
            'Production engine-state and growing learner-replay persistence, cache loading/verification and exact-prefix derivation',
            'Additional runtime startups, disconnections, interrupted work and Drive variability'],
        'assumptions':['Every cap in a scenario is used; actual adaptive stopping and reuse may use fewer executions',
            'Clean development episode lengths/throughput are only a scenario for faulty conditions, guided starts and validation',
            'Training identities are deduplicated across consumers; verified complete jobs and available exact prefixes add no new optimizer work',
            'Unmatched batch sizes, operators and other recorded training configurations are not silently scaled',
            'Episode timings already include agent inference and environment execution; do not add decision microbenchmarks again',
            'Native phase and persistence timers are children of the probe wall time; never add parent and child totals'],
        'development_only':True}


def _measure_native(config,subject,heartbeat,root):
    from .native_learning import NativeJobRunner,LearningSpec
    adapter=NativeAdapter(subject,config,heartbeat)
    spec=LearningSpec(checkpoint_sha256=subject.checkpoint_sha,controller_id=adapter.controller_id,source_hash=adapter.source_hash,
        seed=seed_for(config.base_seed,'disposable_native_profile'),support_size=subject.support_size,
        episodes=config.profile_episodes,updates_per_episode=config.profile_native_updates,min_replay_episodes=1,batch_size=4)
    class MeasuredRunner(NativeJobRunner):
        def __init__(self,*args):
            super().__init__(*args)
            self.samples={'self_play':[],'optimization':[],'checkpoint':[]}
            self.previous={'episodes':0,'updates':0,'self_play':0.,'optimization':0.}
        def _checkpoint(self,directory,spec,payload):
            for phase,counter in (('self_play','episodes'),('optimization','updates')):
                count=payload['completed_'+counter];units=count-self.previous[counter]
                seconds=payload['exclusive_cost'][phase]-self.previous[phase]
                if units:self.samples[phase].append({'units':units,'seconds':seconds,'completed_'+counter:count})
                self.previous[counter]=count;self.previous[phase]=payload['exclusive_cost'][phase]
            started=time.perf_counter();super()._checkpoint(directory,spec,payload)
            self.samples['checkpoint'].append({'units':1,'seconds':time.perf_counter()-started,
                'completed_episodes':payload['completed_episodes'],'completed_updates':payload['completed_updates']})
    started=time.perf_counter();runner=MeasuredRunner(adapter,root/'disposable_learning',adapter.progress);out=runner.run(spec)
    return {'training_id':spec.training_id,'spec':spec.identity,'seconds':time.perf_counter()-started,
        'environment_steps':out.get('environment_steps'),'completed_updates':out.get('completed_updates'),
        'completed_episodes':out.get('completed_episodes'),'exclusive_cost':out.get('exclusive_cost'),
        'invocation_cost':out.get('invocation_cost'),'self_play_measurements':runner.samples['self_play'],
        'optimization_measurements':runner.samples['optimization'],'checkpoint_measurements':runner.samples['checkpoint'],
        'measurement_note':'Native exclusive phase deltas between durable checkpoints; update samples can be batch averages, not individual-update extrema',
        'production':False,'initialization':'disposable clone of recovered weights',
        'extrapolation_note':'Short probe; trajectory lengths and replay size can change with learning; batch4 is not the default production batch32.'}


def _run_profile(config,subject,metadata,heartbeat,plan=None):
    stamp=utcnow().replace(':','').replace('+','_');root=config.root/'profiles'/stamp;root.mkdir(parents=True,exist_ok=True)
    if min(config.profile_episodes,config.profile_inferences)<1:raise ValueError('Profiling needs at least one real episode and inference per controller')
    measurements=[];reference=None
    observations=np.random.default_rng(seed_for(config.base_seed,'development_device_profile')).uniform(-.05,.05,(config.profile_inferences,4)).astype(np.float32)
    candidates=[('cpu',1),('cpu',min(2,max(1,os.cpu_count() or 1)))]
    if torch.cuda.is_available():candidates.append(('cuda',1))
    candidates=list(dict.fromkeys(candidates))
    workload={'production':False,'device_candidates':candidates,
        'inference_calls_including_warmups':len(candidates)*len(config.controllers)*(config.profile_inferences+1),
        'direct_profile_episodes':len(config.controllers)*config.profile_episodes,'tester_fit_physical_execution_cap':80,
        'native_self_play_episode_cap':config.profile_episodes if config.profile_native_updates>0 else 0,
        'native_update_cap':config.profile_episodes*max(0,config.profile_native_updates),
        'note':'Fit probes stop at a bounded ask/tell boundary; all episodes preserve the real horizon; no production repetition is consumed'}
    write_json(root/'development_workload.json',workload)
    print('Bounded development profile workload:',workload,flush=True)
    for device,threads in candidates:
        subject.device=device;subject.model.to(device);torch.set_num_threads(threads)
        for controller in config.controllers:
            heartbeat.update(phase='device_profile',condition=controller)
            with subject.instrument('clean') as model:
                # One uncounted warm-up explicitly recorded as development work.
                subject.act(observations[0],controller,np.random.default_rng(17),model)
                synchronize(device);begin=time.perf_counter();outputs=[]
                for i,obs in enumerate(observations):
                    action,info=subject.act(obs,controller,np.random.default_rng(seed_for(17,i)),model);outputs.append({'action':action,'logits':info['logits'],'q_values':info['q_values']})
                synchronize(device);elapsed=time.perf_counter()-begin
            key=controller
            if reference is None:reference={}
            if key not in reference:reference[key]=outputs
            same_actions=[r['action'] for r in reference[key]]==[o['action'] for o in outputs]
            maxlogit=max(float(np.max(np.abs(np.asarray(r['logits'])-o['logits']))) for r,o in zip(reference[key],outputs))
            measurements.append({'device':device,'threads':threads,'controller':controller,'inference_count':len(observations),'warmup_inference_count':1,'seconds':elapsed,'seconds_per_decision':elapsed/len(observations),'actions_match_cpu_reference':same_actions,'max_abs_logit_difference':maxlogit,'not_production':True})
    eligible=[m for m in measurements if m['controller']=='declared_mcts25' and m['actions_match_cpu_reference'] and m['max_abs_logit_difference']<=1e-5]
    if not eligible:eligible=[m for m in measurements if m['actions_match_cpu_reference']]
    best=min(eligible,key=lambda m:m['seconds_per_decision'])
    subject.device=best['device'];subject.model.to(best['device']);torch.set_num_threads(best['threads'])
    episodes=[]
    for controller in config.controllers:
        for i in range(config.profile_episodes):
            request={'seed':seed_for(config.base_seed,'profile_episode',i),'role':'profile','dataset_split_id':'development_profile'}
            episodes.append(run_episode(subject,request,controller,'clean',heartbeat))
    # Representative real tester fitting on development trajectories only.
    fitting=[]
    for fw in ['GMBT','CureFuzz','DLBT','STARLA']:
        from .campaign import make_engine
        opts={'budget':20,'horizon':500,'start_bounds':np.asarray(config.bounds).T.tolist(),'bounds':config.bounds}
        # Profiles do not masquerade as production methods with reduced horizons.
        # Small fit probes below are explicit development settings, not trial data.
        opts.update(population=12,learning_episodes=4,initial_cases=4,generated_batch=2,initial_fit_updates=2,fit_updates=2,surrogate_updates=2,diffusion_steps=4)
        t=time.perf_counter()
        try:
            engine=make_engine(fw,opts,seed_for(config.base_seed,'fit_profile',fw))
            count=0;tester_seconds=0.;target=13 if fw=='STARLA' else 5
            while not engine.done and count<target:
                fit_start=time.perf_counter()
                requests=engine.ask()
                tester_seconds+=time.perf_counter()-fit_start
                if not requests:break
                # Preserve complete native pairs/batches; no partial tell just
                # to meet a profile cap. A pending probe is development-only.
                if count+len(requests)>opts['budget']:break
                rows=[run_episode(subject,{**r,'dataset_split_id':'development_profile'},'declared_mcts25','clean',heartbeat) for r in requests]
                # request_id remains the engine's pending identity despite profile role.
                fit_start=time.perf_counter();engine.tell(rows);tester_seconds+=time.perf_counter()-fit_start;count+=len(rows)
            fitting.append({'framework':fw,'seconds':time.perf_counter()-t,'tester_fitting_and_generation_seconds':tester_seconds,'observed_native_fitting_seconds':getattr(engine,'fitting_seconds',None),'physical_executions':count,'status':getattr(engine,'status','bounded_probe'),'diagnostics':getattr(engine,'diagnostics',{}),'development_settings':opts,'fit_may_be_inconclusive_for_missing_class_or_support':True})
        except Exception as e:fitting.append({'framework':fw,'seconds':time.perf_counter()-t,'status':'probe_inconclusive','reason':str(e),'production_affected':False})
    native_probe=None
    if config.profile_native_updates>0:
        native_probe=_measure_native(config,subject,heartbeat,root)
    raw_trace=canonical(episodes);trace_bytes=len(raw_trace)
    compressed_trace=gzip.compress(raw_trace,mtime=0)
    trace_sizes=[{'controller':r['controller'],'steps':r['steps'],
        'compressed_bytes':len(gzip.compress(canonical([r]),mtime=0))} for r in episodes]
    if plan is None:
        plan_path=config.root/'workload_plan.json'
        if plan_path.exists():
            plan=json.loads(plan_path.read_text())
            if plan.get('scientific_id')!=config.scientific_id or plan.get('subject_id')!=subject.subject_id:
                raise ValueError('Saved workload plan is not compatible with this profiling subject/configuration')
        else:
            from .campaign import build_plan
            plan=build_plan(config,subject,metadata)
    persistence=[]
    for path,encoded,method in ((root/'development_episodes.json.gz',compressed_trace,'gzip JSON'),
                                (root/'workload_plan.json',canonical(plan),'JSON')):
        started=time.perf_counter();atomic_bytes(path,encoded)
        persistence.append({'artifact':path.name,'seconds':time.perf_counter()-started,'bytes':path.stat().st_size,
                            'method':f'Actual atomic {method} write with fsync on the configured artifact filesystem; serialization/compression excluded'})
    started=time.perf_counter();cache=_completed_native_cache(plan,config.root/'assets/native/training')
    cache['verification_seconds']=time.perf_counter()-started
    result={'profile_id':digest([config.scientific_id,stamp]),'scientific_id':config.scientific_id,
        'subject_id':subject.subject_id,'production':False,'hardware':hardware(),'cold_import_seconds':metadata['cold_import_seconds'],
        'development_workload':workload,'device_measurements':measurements,'recommended_device':best['device'],
        'recommended_threads':best['threads'],'recommendation_condition':'Measured small-network latency with equal actions on the development probe; no GPU-speed assumption',
        'episode_measurements':[{'controller':r['controller'],'steps':r['steps'],'seconds':r['cost']['execution_wall_seconds']} for r in episodes],
        'tester_fitting_probes':fitting,'native_continuation_probe':native_probe,'native_cache_inventory':cache,
        'memory_measurements':_memory_snapshot(),'compressed_episode_measurements':trace_sizes,
        'development_episode_evidence':str(root/'development_episodes.json.gz'),
        'compressed_trace_bytes':len(compressed_trace),
        'compressed_trace_bytes_per_observed_episode':len(compressed_trace)/max(1,len(episodes)),
        'compression_measurement_note':'Saved gzip JSON list average; per-controller samples separately compress one-episode lists to provide observed size extrema',
        'persistence_measurements':{'actual_profile_artifact_writes':persistence,
            'native_checkpoint_calls':(native_probe or {}).get('checkpoint_measurements',[]),
            'native_checkpoint_rate_summary':_rates((native_probe or {}).get('checkpoint_measurements',[])),
            'extrapolated_production_persistence_seconds':None,
            'reason':'Production tester states and growing replay checkpoints differ in size; short-probe writes are measured overhead, not a full-campaign forecast'},
        'uncompressed_trace_bytes_per_execution':trace_bytes/max(1,len(episodes)),
        'development_data_used_for':'device/thread engineering selection and explicit rough workload estimation only; excluded from production, calibration and held-out validation',
        'workload_plan':str(root/'workload_plan.json'),'workload_projection':str(root/'workload_projection.json'),'output_directory':str(root)}
    validation={c:config.validation_episodes*(1+len([f for f in config.conditions if f!='clean'])) for c in config.controllers}
    projection=project_workload(result,plan,validation,cache['verified_training_ids'])
    write_json(root/'workload_projection.json',projection);write_json(root/'profile.json',result)
    write_json(config.root/'latest_workload_projection.json',projection)
    write_json(config.root/'latest_profile.json',result)
    print('Measured recommendation:',best['device'],'with',best['threads'],'PyTorch thread(s). Full report:',root/'profile.json',flush=True)
    for scope,row in projection['common_evaluation'].items():
        print(scope,'evaluation-only seconds at every cap, using observed episode min/max:',
              row['covered_conditional_seconds_if_all_caps_used'],'unmeasured executions:',row['executions_without_measured_rate'],flush=True)
    print('Partial workload projection:',root/'workload_projection.json','Full-campaign ETA remains unknown; fit, unmatched native configurations and persistence need further measurements.',flush=True)
    return result


def profile(config,subject,metadata,heartbeat,plan=None):
    """Restore the resident model/device/thread settings even on probe failure."""
    initial_device=subject.device;initial_threads=torch.get_num_threads()
    try:
        return _run_profile(config,subject,metadata,heartbeat,plan)
    finally:
        try:
            subject.model.to(initial_device)
        finally:
            subject.device=initial_device;torch.set_num_threads(initial_threads)

