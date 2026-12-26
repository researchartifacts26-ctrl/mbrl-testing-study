"""CPU-only, read-only cost hierarchy over committed experimental evidence.

Durations are monotonic measurements already recorded by their owners. Calendar
timestamps are identifiers only. Context elapsed times, parent waits, child
receipts and exclusive components are never blindly added together. The exported
work totals are resource-time lower bounds, not campaign makespan.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
import math
from pathlib import Path
import time
import uuid

from .config import paths
from .persistence import Journal
from .util import EvidenceError, digest, now, read_json, write_json


class CostInvocationRecorder:
    """Persist a unique setup/verification invocation at measured boundaries.

    A killed process leaves an active record and an explicitly missing timing
    tail. Catchable errors still record the actually observed endpoint. The
    optional latest receipt preserves compatibility without replacing history.
    """
    def __init__(self, metadata, category, *, latest_name=None, legacy_latest_names=(), clock=None):
        self.metadata=Path(metadata);self.clock=clock or time.monotonic
        self.latest=self.metadata/latest_name if latest_name else None
        self.legacy_latest_names=tuple(legacy_latest_names)
        self.invocation_id=uuid.uuid4().hex
        self.path=self.metadata/'cost_invocations'/category/(self.invocation_id+'.json')
        self.record={'schema_version':'cost_invocation_v1','invocation_id':self.invocation_id,
                     'category':category,'segments':[],'active':True,'closed':False,
                     'status':'running','timing_complete':False,'unobserved_tail_missing':True,
                     'history_coverage':'per_invocation_since_instrumentation',
                     'cost_receipt_path':str(self.path)}
        self.details={};self.started=None

    def _persist(self):
        self.record.update(self.details)
        self.record['elapsed_seconds_observed']=self.clock()-self.started
        self.record['recorded_at']=now()
        write_json(self.path,self.record)
        if self.latest:write_json(self.latest,self.record)

    def __enter__(self):
        self.started=self.clock()
        prior_paths=([self.latest] if self.latest else [])+[self.metadata/name for name in self.legacy_latest_names]
        for prior_path in prior_paths:
            if not prior_path.is_file():continue
            previous=read_json(prior_path)
            if previous.get('schema_version')!='cost_invocation_v1' and not previous.get('cost_invocation_id'):
                # Preserve the last legacy measurement before replacing its
                # pointer. Earlier overwritten legacy invocations stay unknown.
                legacy={'legacy_name':prior_path.name,'receipt':previous}
                write_json(self.metadata/'cost_legacy_receipts'/(digest(legacy)+'.json'),legacy,immutable=True)
        self._persist();return self

    @contextmanager
    def stage(self,name):
        if self.record.get('active_stage'):raise EvidenceError('Setup cost stages must be sequential, not nested.')
        started=self.clock()
        segment={'name':name,'active':True,'completed':False,'timing_complete':False,
                 'observed_seconds_lower_bound':0.0,'duration_seconds':None}
        self.record['segments'].append(segment);self.record['active_stage']=name
        self._persist()
        try:
            yield segment
        except BaseException as exc:
            segment.update(error_type=type(exc).__name__,completed=False)
            raise
        else:segment['completed']=True
        finally:
            elapsed=self.clock()-started
            segment.update(active=False,timing_complete=True,observed_seconds_lower_bound=elapsed,duration_seconds=elapsed)
            self.record['active_stage']=None;self._persist()

    def __exit__(self,exc_type,exc,tb):
        self.record.update(active=False,closed=True,status='failed' if exc else 'completed',
                           timing_complete=True,unobserved_tail_missing=False,
                           incomplete_work=bool(exc))
        if exc:self.record['error_type']=exc_type.__name__
        self._persist()


def _number(value,label,*,default=None):
    if value is None:return default
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
        raise EvidenceError('Invalid nonnegative recorded cost '+label)
    return float(value)


def _journal_sources(config,production_runs):
    result=[];seen={}
    def add(stage,run):
        journal=run['journal'];key=journal.identity_id
        if key in seen:
            if seen[key]!=journal.head_hash:raise EvidenceError('Conflicting copies of the same cost journal.')
            return
        seen[key]=journal.head_hash
        result.append((stage,run))
    for run in production_runs:add('production',run)
    task=paths(config)['task']
    for stage in ('reference','profile','validation'):
        for head_path in sorted((task/stage).glob('rep_*/*/HEAD.json')):
            head=read_json(head_path)
            journal=Journal(head_path.parent,head['identity'],read_only=True)
            add(stage,{'run_id':journal.identity_id,'identity':head['identity'],'journal':journal,
                       'directory':head_path.parent,'rows':[x['result'] for x in journal.requests.values()]})
    return result


def _setup_records(metadata):
    records=[];seen=set()
    for path in sorted((metadata/'cost_invocations').glob('*/*.json')):
        value=read_json(path);key=value.get('invocation_id')
        if value.get('schema_version')!='cost_invocation_v1' or not key:
            raise EvidenceError('Unknown durable cost-invocation schema: '+str(path))
        if key in seen:raise EvidenceError('Duplicate setup invocation identity in durable history.')
        seen.add(key);records.append((path,value,False))
    legacy=[]
    for path in sorted((metadata/'cost_legacy_receipts').glob('*.json')):
        value=read_json(path);legacy.append((path,value['legacy_name'],value['receipt']))
    for name in ('restore_receipt.json','restore_verification.json','dependency_setup_receipt.json'):
        path=metadata/name
        if path.is_file():
            value=read_json(path)
            if value.get('invocation_id',value.get('cost_invocation_id')) in seen:continue
            if value.get('schema_version')=='cost_invocation_v1':
                # A retained compatible pointer can preserve the latest record
                # if a history directory was not included in an older export.
                records.append((path,value,True));seen.add(value['invocation_id'])
            else:legacy.append((path,name,value))
    legacy_seen=set()
    for path,name,value in legacy:
        key=digest({'legacy_name':name,'receipt':value})
        if key in legacy_seen:continue
        legacy_seen.add(key)
        field={'restore_receipt.json':'load_seconds','restore_verification.json':'verification_seconds',
               'dependency_setup_receipt.json':'elapsed_seconds_including_testers'}[name]
        duration=value.get(field)
        if name=='restore_verification.json' and value.get('cost_invocation_id'):
            duration=value.get('verification_call_seconds')
        if duration is None and name=='dependency_setup_receipt.json':duration=value.get('elapsed_seconds')
        category={'restore_receipt.json':'legacy_restore','restore_verification.json':'legacy_verification',
                  'dependency_setup_receipt.json':'legacy_dependency_setup'}[name]
        records.append((path,{'schema_version':'legacy_latest_cost','invocation_id':key,
            'category':category,'elapsed_seconds_observed':duration,'segments':[],
            'active':None,'closed':None,'timing_complete':False,
            'history_coverage':'latest_only_earlier_invocations_unknown','legacy_receipt':value},True))
    return records


def _native_records(config,issues):
    root=paths(config)['artifacts']/'native_learning';groups={}
    for directory in sorted(root.glob('*')):
        if not directory.is_dir():continue
        records=[]
        for name in ('native_receipt.json','learning_progress.json','state/latest.json'):
            path=directory/name
            if path.is_file():records.append((name,read_json(path),str(path)))
        if records:
            key=next((v.get('training_instance_id') for _,v,_ in records if v.get('training_instance_id')),directory.name)
            if key in groups:raise EvidenceError('Duplicate native learning cost directories for one training identity.')
            groups[key]={'records':records,'external':False}
    external=config.get('native_learning',{}).get('saved_assets_manifest')
    if external:
        if not isinstance(external,dict) and not Path(external).is_file():
            issues.append({'scope':'external_native_assets','complete':False,
                'reason':'configured_saved_assets_manifest_unavailable; historical_external_work_not_counted'})
            return groups
        manifest=external if isinstance(external,dict) else read_json(external)
        base=Path.cwd() if isinstance(external,dict) else Path(external).parent
        for entry in manifest.get('assets',[]):
            receipt=entry.get('receipt');path=entry.get('native_receipt')
            if receipt is None:
                path=Path(path);path=path if path.is_absolute() else base/path
                if not path.is_file():
                    issues.append({'scope':'external_native_assets','complete':False,
                        'reason':'declared_external_receipt_unavailable','path':str(path)})
                    continue
                receipt=read_json(path)
            key=receipt.get('training_instance_id')
            if not key:raise EvidenceError('Imported native receipt has no training identity.')
            if key not in groups:groups[key]={'records':[('imported_native_receipt',receipt,str(path or 'inline manifest'))],'external':True}
    return groups


def cost_tables(config,production_runs):
    """Return CSV-ready tables; perform no fitting, environment or learner work.

    Scope: selected production journals plus all recorded shared reference,
    profiling, validation, setup and local native-learning evidence. Imported
    historical native assets are visible but excluded from this campaign's work.
    """
    pp=paths(config);sources=[];components=[];counts=[];episodes=[];exclusions=[];coverage=[]
    scope_totals=Counter();included_scope_totals=Counter();session_keys=set();episode_keys=set();attempt_keys=set()
    journal_elapsed=0.;episode_elapsed=0.;unclosed_sessions=0;missing_sessions=0
    physical_steps=0.;interrupted_steps=0.;interrupted_attempts=0;native_parent_seconds=0.
    unknown_overlap_scopes={'shared_preparation_wait','native_learning','validation_context_idle'}
    named_work=0.
    for stage,run in _journal_sources(config,production_runs):
        journal=run['journal'];identity=run['identity'];source_id='journal:'+journal.identity_id
        base={'source_id':source_id,'journal_id':journal.identity_id,'stage':stage,
              'framework':identity.get('framework'),'condition':identity.get('condition'),
              'tester_rep':identity.get('tester_rep'),'directory':str(run.get('directory',journal.directory))}
        sessions=list(journal.sessions.values());observed=0.;complete=bool(sessions)
        if not sessions:missing_sessions+=1
        for session in sessions:
            sid=session['session_id'];session_key=(journal.identity_id,sid)
            if session_key in session_keys:raise EvidenceError('Duplicate journal session while aggregating costs.')
            session_keys.add(session_key)
            elapsed=_number(session.get('cost',{}).get('inclusive_elapsed_seconds'),'session inclusive elapsed',default=0.)
            closed=bool(session.get('closed') and session.get('timing_complete'))
            complete &= closed;unclosed_sessions+=int(not closed);observed+=elapsed
            exclusive=session.get('cost',{}).get('exclusive_seconds',{});total=0.
            for scope,value in exclusive.items():
                seconds=_number(value,scope);total+=seconds
                scope_totals[(stage,scope)]+=seconds
                if scope=='native_learning':native_parent_seconds+=seconds
                additive=scope not in unknown_overlap_scopes
                if scope=='tester_overhead' and stage=='validation':
                    additive=('validation_context_idle' in exclusive or identity.get('role')=='discovery_validation')
                if additive:named_work+=seconds;included_scope_totals[(stage,scope)]+=seconds
                reason={'shared_preparation_wait':'parent_wait_overlaps_shared_child_work_and_cache_access',
                        'native_learning':'accounted_once_via_parent_receipt_union_lower_bound',
                        'validation_context_idle':'explicit_idle_overlap_not_active_work'}.get(scope)
                if scope=='tester_overhead' and not additive:reason='legacy_or_unlinked_validation_context_lifetimes_may_overlap'
                components.append({**base,'session_id':sid,'scope':scope,'observed_seconds_lower_bound':seconds,
                    'seconds_if_session_complete':seconds if closed else None,'session_timing_complete':closed,
                    'additive_in_named_work_lower_bound':additive,'exclusion_reason':reason,
                    'parent_measurement':'session_inclusive_elapsed_not_an_additional_component'})
            if total>elapsed+max(1e-4,elapsed*1e-5):raise EvidenceError('Recorded exclusive costs exceed their session elapsed time.')
            if elapsed-total>1e-6:
                exclusions.append({'source_id':source_id,'related_source_id':sid,
                    'reason':'unallocated_clock_boundary_residual','observed_seconds':elapsed-total,'additive':False})
        journal_elapsed+=observed
        sources.append({**base,'source_kind':'committed_journal','observed_seconds_lower_bound':observed,
            'total_seconds_if_complete':observed if complete else None,'timing_complete':complete,
            'history_coverage':'all_unique_committed_sessions_in_this_journal','status':journal.status,
            'head_hash':journal.head_hash,'additive_as_elapsed_total':False,
            'exclusion_reason':'context_clocks_may_overlap; exclusive_named_scopes_exported_separately'})
        done_steps=0.;lost_steps=0.;lost=0;done=0
        for request in journal.requests.values():
            row=request['result'];eid=row.get('episode_id') or digest([journal.identity_id,request['request_key']])
            if eid in episode_keys:raise EvidenceError('A physical episode is duplicated across cost journals.')
            episode_keys.add(eid);done+=1
            steps=_number(row.get('cost',{}).get('environment_steps',row.get('length')),'episode physical steps',default=0.)
            seconds=_number(row.get('execution_seconds'),'episode execution seconds')
            done_steps+=steps;episode_elapsed+=seconds or 0.
            episodes.append({**base,'episode_id':eid,'attempt_id':request.get('attempt_id'),
                'role':row.get('role'),'physical_steps':steps,'observed_execution_call_seconds':seconds,
                'additive_to_parent_timing':False,'exclusion_reason':'already_nested_in_journal_scopes',
                'includes_prefix_steps':True,'prefix_steps':row.get('prefix_steps',0)})
        active_path=journal.directory/'active_attempt.json';active=read_json(active_path) if active_path.is_file() else {}
        for aid,attempt in journal.attempts.items():
            if aid in attempt_keys:raise EvidenceError('Duplicate physical attempt identity across journals.')
            attempt_keys.add(aid)
            if attempt.get('completed'):continue
            lost+=1
            recovery=attempt.get('recovery_evidence',{})
            observed_steps=recovery.get('observed_steps_lower_bound')
            observed_elapsed=recovery.get('observed_elapsed_seconds_lower_bound')
            if active.get('attempt_id')==aid:
                observed_steps=max(_number(observed_steps,'lost steps',default=0.),_number(active.get('completed_steps'),'active steps',default=0.))
                observed_elapsed=max(_number(observed_elapsed,'lost seconds',default=0.),_number(active.get('elapsed_seconds'),'active seconds',default=0.))
            lost_steps+=_number(observed_steps,'interrupted physical steps',default=0.)
            exclusions.append({'source_id':source_id,'related_source_id':aid,
                'reason':'interrupted_or_active_attempt_tail_unknown; elapsed_may_overlap_session_snapshot',
                'observed_seconds':observed_elapsed,'physical_steps_lower_bound':observed_steps,'additive':False})
        physical_steps+=done_steps;interrupted_steps+=lost_steps;interrupted_attempts+=lost
        counts.append({**base,'charged_physical_attempts':len(journal.attempts),'committed_episodes':done,
            'committed_physical_steps':done_steps,'interrupted_or_active_attempts':lost,
            'interrupted_physical_steps_lower_bound':lost_steps,
            'physical_steps_observed_lower_bound':done_steps+lost_steps,'physical_step_timing_tail_missing':bool(lost)})

    setup=[];setup_elapsed=0.;setup_missing=0;probe_steps=0.
    for path,record,limited in _setup_records(pp['metadata']):
        sid='setup:'+record['invocation_id'];category=record['category']
        elapsed=_number(record.get('elapsed_seconds_observed'),'setup elapsed')
        complete=bool(record.get('closed') and record.get('timing_complete') and not limited)
        setup_missing+=int(not complete or elapsed is None);setup_elapsed+=elapsed or 0.
        sources.append({'source_id':sid,'source_kind':'setup_invocation','stage':category,'directory':str(path),
            'observed_seconds_lower_bound':elapsed,'total_seconds_if_complete':elapsed if complete else None,
            'timing_complete':complete,'status':record.get('status'),'active':record.get('active'),
            'history_coverage':record.get('history_coverage'),'latest_only_coverage':limited,
            'additive_as_elapsed_total':False,'additive_as_resource_work':True,
            'physical_probe_steps':record.get('physical_probe_steps'),
            'physical_probe_steps_missing':category=='preflight_verification' and 'physical_probe_steps' not in record})
        total_segments=0.
        for segment in record.get('segments',[]):
            seconds=_number(segment.get('observed_seconds_lower_bound'),'setup stage elapsed',default=0.)
            total_segments+=seconds
            setup.append({'source_id':sid,'invocation_id':record['invocation_id'],'category':category,
                'segment':segment['name'],'observed_seconds_lower_bound':seconds,
                'duration_seconds':segment.get('duration_seconds'),'completed':segment.get('completed'),
                'active':segment.get('active'),'timing_complete':segment.get('timing_complete'),
                'additive_to_invocation_total':False,'exclusion_reason':'component_of_already_counted_setup_invocation'})
        if elapsed is not None and total_segments>elapsed+max(1e-4,elapsed*1e-5):
            raise EvidenceError('Setup segments exceed their inclusive invocation clock.')
        if elapsed is not None and record.get('segments'):
            setup.append({'source_id':sid,'invocation_id':record['invocation_id'],'category':category,
                'segment':'setup_recording_and_boundary_overhead','observed_seconds_lower_bound':max(0.,elapsed-total_segments),
                'duration_seconds':max(0.,elapsed-total_segments) if complete else None,'completed':complete,
                'active':False,'timing_complete':complete,'additive_to_invocation_total':False,
                'exclusion_reason':'residual_within_already_counted_setup_invocation'})
        probe_steps+=_number(record.get('physical_probe_steps'),'verification steps',default=0.)
        if limited:coverage.append({'scope':category,'source_id':sid,'complete':False,
            'reason':'latest_only_or_preserved_legacy_receipt; earlier_setup_invocations_may_have_been_overwritten'})

    native=[];native_seconds=0.;native_steps=0.;imagined_steps=0.;updates=0.
    for key,group in _native_records(config,coverage).items():
        records=group['records'];values=[v for _,v,_ in records]
        completed=next((v for _,v,_ in records if v.get('status')=='completed'),None)
        backend=max((_number(v.get('elapsed_seconds_observed'),'native backend elapsed',default=0.) for v in values),default=0.)
        invocation=max((_number(v.get('native_wall_seconds_observed'),'native invocation elapsed',default=0.) for v in values),default=0.)
        observed=max(backend,invocation)
        steps=max((_number(v.get('physical_steps'),'native physical steps',default=0.) for v in values),default=0.)
        imagined=max((_number(v.get('imagined_steps'),'native imagined steps',default=0.) for v in values),default=0.)
        nupdates=max((_number(v.get('optimizer_updates'),'native updates',default=0.) for v in values),default=0.)
        external=group['external']
        if not external:native_seconds+=observed;native_steps+=steps;imagined_steps+=imagined;updates+=nupdates
        native.append({'source_id':'native:'+key,'training_instance_id':key,'status':'completed' if completed else 'partial_or_pending',
            'external_historical_asset':external,'cumulative_backend_seconds_lower_bound':backend,
            'latest_native_invocation_seconds':invocation,'observed_seconds_lower_bound':observed,
            'physical_steps_observed_lower_bound':steps,'imagined_steps_observed_lower_bound':imagined,
            'optimizer_updates_observed_lower_bound':nupdates,'timing_complete':False,
            'timing_reason':'native_receipts_do_not_establish_all_interrupted_tails_or_complete_invocation_history',
            'receipt_paths':[p for _,_,p in records],'receipt_snapshot_summation':'maximum_cumulative_observation; never_sum_snapshots',
            'additive_to_parent_native_scope':False,
            'exclusion_reason':'external_historical_work_not_this_campaign' if external else 'overlaps_parent_native_learning_scopes'})
    # A receipt can extend beyond the last parent session checkpoint; a parent
    # can include initialization/final restoration absent from backend timing.
    # Their unknown overlap permits max(A,B) as a union lower bound, never A+B.
    native_union=max(native_parent_seconds,native_seconds)
    exclusions.append({'source_id':'native_learning_parent_scopes','related_source_id':'unique_local_native_receipts',
        'reason':'unknown_overlap; use_maximum_as_union_lower_bound_not_sum','parent_seconds':native_parent_seconds,
        'child_seconds':native_seconds,'union_seconds_lower_bound':native_union,'additive':False})

    artifacts=[]
    for path in sorted(pp['artifacts'].glob('*/*/artifact_manifest.json')):
        if path.parent.name.endswith('.building'):continue
        value=read_json(path)
        artifacts.append({'artifact_id':value.get('artifact_id'),'kind':value.get('kind'),'manifest_path':str(path),
            'recorded_preparation_seconds':_number(value.get('preparation_seconds'),'artifact preparation'),
            'additive_to_journal_costs':False,'exclusion_reason':'builder_duration_overlaps_tester_preparation_and_possible_nested_execution'})
    for stage in ('production','reference','profile','validation'):
        stage_sources=[x for x in sources if x.get('stage')==stage and x['source_kind']=='committed_journal']
        coverage.append({'scope':stage,'journal_count':len(stage_sources),
            'complete':bool(stage_sources) and all(x['timing_complete'] for x in stage_sources),
            'reason':'no_committed_journals_observed' if not stage_sources else
                     'all_recorded_sessions_closed; context_elapsed_is_not_campaign_makespan' if all(x['timing_complete'] for x in stage_sources) else
                     'unclosed_or_missing_session_measurements; observed_lower_bounds_only'})
    dependency_sources=[r for r in sources if r.get('stage') in ('dependency_setup','legacy_dependency_setup')]
    coverage.extend([
        {'scope':'dependency_setup_history','complete':bool(dependency_sources) and all(r.get('timing_complete') for r in dependency_sources),
         'reason':'per_invocation_installation_history_since_this_release' if dependency_sources and all(r.get('timing_complete') for r in dependency_sources) else
                  'absent_incomplete_or_legacy_latest_only_installation_history; earlier_work_not_imputed'},
        {'scope':'source_inventory_outside_restore','complete':False,'reason':'standalone_inspect_sources_calls_have_no_independent_durable_cost_history'},
        {'scope':'campaign_elapsed','complete':False,'reason':'no_common_supervisor_monotonic_interval; never_derive_duration_from_file_or_calendar_timestamps'},
    ])
    summary=[
        {'metric':'observed_named_work_seconds_lower_bound','value':named_work+native_union+setup_elapsed,
         'unit':'resource_seconds','complete':False,
         'interpretation':'nonidle_named_journal_scopes + native_parent_receipt_union_lower_bound + unique_setup_invocations; not_makespan',
         'exclusions':'legacy_unlinked_validation_overhead; shared_parent_waits; validation_idle; nested_episode/artifact_receipts; missing_tails'},
        {'metric':'observed_context_elapsed_seconds_diagnostic_sum','value':journal_elapsed,'unit':'context_seconds','complete':False,
         'interpretation':'overlapping_context_clock_diagnostic_only; not_an_additive_campaign_cost'},
        {'metric':'observed_episode_execution_call_seconds_lower_bound','value':episode_elapsed,'unit':'execution_call_seconds','complete':False,
         'interpretation':'unique_committed_episode_call_measurements; child_detail_not_added_to_named_scope_total'},
        {'metric':'native_learning_union_seconds_lower_bound','value':native_union,'unit':'resource_seconds','complete':False,
         'interpretation':'max(recorded_parent_native_scopes,unique_local_native_receipt_observations)'},
        {'metric':'setup_and_verification_observed_seconds_lower_bound','value':setup_elapsed,'unit':'resource_seconds','complete':False,
         'interpretation':'unique_invocation_totals_and_latest_only_legacy_measurements'},
        {'metric':'physical_environment_steps_observed_lower_bound','value':physical_steps+interrupted_steps+native_steps+probe_steps,
         'unit':'physical_steps','complete':False,'interpretation':'committed_episode_steps + observed_interrupted_steps + unique_local_native_steps + recorded_verification_probes'},
        {'metric':'imagined_steps_observed_lower_bound','value':imagined_steps,'unit':'imagined_steps','complete':False},
        {'metric':'optimizer_updates_observed_lower_bound','value':updates,'unit':'optimizer_updates','complete':False},
        {'metric':'campaign_elapsed_seconds','value':None,'unit':'seconds','complete':False,
         'interpretation':'not_measured; resource_time_sums_and_timestamps_do_not_establish_makespan'},
        {'metric':'unclosed_sessions','value':unclosed_sessions,'unit':'sessions','complete':True},
        {'metric':'journals_without_session_timing','value':missing_sessions,'unit':'journals','complete':True},
        {'metric':'interrupted_or_active_attempts','value':interrupted_attempts,'unit':'attempts','complete':True},
        {'metric':'setup_records_with_incomplete_history_or_timing','value':setup_missing,'unit':'records','complete':True},
    ]
    scopes=[{'stage':stage,'scope':scope,'observed_seconds_lower_bound':seconds,
             'additive_seconds_in_named_work_lower_bound':included_scope_totals[(stage,scope)],
             'excluded_overlapping_or_idle_seconds':seconds-included_scope_totals[(stage,scope)]}
            for (stage,scope),seconds in sorted(scope_totals.items())]
    return {'cost_sources':sources,'cost_scope_components':components,'cost_scope_totals':scopes,
            'cost_execution_counts':counts,'cost_episode_measurements':episodes,
            'cost_native_learning':native,'cost_setup_segments':setup,'cost_artifact_preparation':artifacts,
            'cost_exclusions':exclusions,'cost_coverage':coverage,'cost_summary':summary}
