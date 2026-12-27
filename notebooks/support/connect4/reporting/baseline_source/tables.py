"""One calculation layer for Connect Four paper/supplement tables and figure data."""
from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from evidence_audit import ORDER, CONDITIONS, COMMON, frame, jcell, clean_json, write_json, write_csv, sha256

TITLE_MAP={
 'T1':('Selected subject and evidence coverage','T1'),
 'T2':('Connect Four design and settings','T1'),
 'T3':('Framework scope and comparison eligibility','T2 / N1'),
 'T4':('Injected-fault effects in the fixed panel','F2'),
 'T5':('Measurement and interpretation rules','T1 / N1 / E1'),
 'S1':('Framework mechanisms, settings and fidelity','S1'),
 'S2':('Execution coverage and physical denominators','S2 / S8'),
 'S3':('Common outcomes and separate native-role outcomes','S2'),
 'S4':('Matched behavioral exposure and inherited failures','S2'),
 'S5':('Native decisions and reference coverage','S3'),
 'S6':('Operational alarm-reference cross-tabs','S3'),
 'S7':('Native claim definitions and accuracy eligibility','N1 / S3'),
 'S8':('MDPMorph relation subset and rationale limits','S1'),
 'S9':('MDPMorph saved repeatability audit','S1 / S3'),
 'S10':('Retained GMBT variant and guidance evidence','S1'),
 'S11':('Statistical analysis reconciliation','S4'),
 'S12':('Within-condition inference coverage and native scope','S4'),
 'S13':('First-failure events, clocks and censoring','S2'),
 'S14':('Computational work, timing scopes and hardware','E1 / S5'),
 'S15':('Timing gaps and missing-cost evidence','S5'),
 'S16':('Prefix-budget observations','S2'),
 'S17':('Observable symptoms and distinctness limits','S6'),
 'S18':('μPRL population outcomes and limits','S1 / S3'),
 'S19':('Oracle sensitivity, unavailable metrics and deferred work','S6 / S7'),
 'S20':('Evidence identity and correction lineage','S8'),
 'S21':('Experimental and reporting environments','S8'),
 'S22':('Machine-readable inventory and schema','S8'),
 'S23':('Training, inference, opponents and seed contract','T1 / S1')}


def number(v):
    return None if v is None or pd.isna(v) else float(v)


def fmt(x,d=3):
    if x is None or (isinstance(x,float) and not math.isfinite(x)):return 'N/A'
    if isinstance(x,(bool,np.bool_)):return 'yes' if x else 'no'
    if isinstance(x,(int,np.integer)):return f'{x:,}'
    if isinstance(x,(float,np.floating)):
        if x==int(x):return f'{int(x):,}'
        return f'{x:.{d}f}'
    if isinstance(x,(dict,list,tuple)):return json.dumps(clean_json(x),ensure_ascii=False,sort_keys=True)
    return str(x)


def make_tables(input_dir, audit_dir, protocol_dir, output_dir, evidence):
    inp,au,pr,out=map(Path,[input_dir,audit_dir,protocol_dir,output_dir]);out.mkdir(parents=True,exist_ok=True)
    r=pd.read_csv(au/'audit_run_metrics.csv')
    ttf=pd.read_csv(au/'audit_ttf.csv')
    prefixes=pd.read_csv(au/'audit_prefixes.csv')
    stats=pd.read_csv(au/'statistics_reconciliation.csv')
    omni=pd.read_csv(au/'omnibus_reconciliation.csv')
    numeric=json.loads((au/'audit_numeric_summary.json').read_text())
    fidelity=json.loads((pr/'framework_fidelity.json').read_text())
    sem=json.loads((pr/'semantics.json').read_text())
    fmap={x['framework']:x for x in fidelity}
    native=evidence['native']; native_status=evidence['native_status'];matched=evidence['matched']
    panel=evidence['panel'];roles=evidence['roles'];costs=evidence['costs']
    receipt=evidence['receipt'];ctx=evidence['context'];config=ctx.get('executed_config',{})
    budget=json.loads((inp/'budget_table.json').read_text())
    complete=r[r.complete & r.valid_allocated_cap_completion.fillna(False) & (r.common_eligible_executions>0)]
    aggregates=frame(inp,'run_aggregates')
    tables=[]

    def add(tid, columns, rows, note, *, details=(), status='produced',display_rows=None,source=None):
        rows=clean_json(rows.to_dict('records') if isinstance(rows,pd.DataFrame) else rows)
        t={'id':tid,'title':TITLE_MAP[tid][0],'unified_contract_mapping':TITLE_MAP[tid][1],
           'placement':'main' if tid.startswith('T') else 'supplement','status':status,
           'columns':[{'key':k,'label':label} for k,label in columns], 'rows':rows,'notes':note,
           'details':list(details),'source':source or 'Selected Connect Four saved export, audited derived records and source mapping.',
           'display_rows':clean_json(display_rows) if display_rows is not None else rows,
           'display_policy':'Compact reported summary; complete per-run/role/contrast records remain in the indicated machine-readable files.'}
        write_csv(out/f'{tid}.csv',rows)
        t['csv']=f'{tid}.csv';t['csv_sha256']=sha256(out/f'{tid}.csv')
        tables.append(t)
        return t

    ncomplete=int(r.complete.sum());inconclusive=int((r.status=='inconclusive_data').sum())
    t1=[{'item':'Reporting configuration','value':receipt['reporting_id'],'status':'verified_in_supplied_export'},
        {'item':'Study','value':receipt['study_id'],'status':'recorded_notebook_and_indexes'},
        {'item':'Campaign identity','value':receipt['campaign_id'],'status':'manifest_and_run_ledger_agree'},
        {'item':'Selected jobs','value':len(r),'status':'indexed'},
        {'item':'Complete / inconclusive jobs','value':f'{ncomplete} / {inconclusive}','status':'separate_terminal_outcomes'},
        {'item':'Indexed physical executions','value':numeric['index']['episode_index_rows'],'status':'index_reconstructed'},
        {'item':'Selected saved traces replayed','value':numeric['representative_trace_replay'].get('selected_traces'),'status':numeric['representative_trace_replay']['status']},
        {'item':'Executed source release','value':receipt['framework_source_verification'].get('release'),'status':receipt['framework_source_verification']['status']},
        {'item':'Raw commit / checkpoint bytes','value':'Not included in supplied export','status':'unverified_pending_Drive_evidence'}]
    add('T1',[('item','Item'),('value','Observed value'),('status','Verification scope')],t1,
        'Contribution for MuZero–Connect Four only. Process completion, index verification, native validity and claim eligibility are distinct. '
        'No claim is made about the other six subjects or a complete combined repository.',details=['../audit/input_verification.json'])

    ctrl=sem['controller'];task=sem['task'];op=sem['opponent']
    t2=[{'setting':'Board and legal actions','value':task['board']+'; '+task['actions']},
        {'setting':'Input and tested player','value':task['test_input']+'; '+task['tested_player']},
        {'setting':'Primary opponent','value':op['primary']},
        {'setting':'Input encoding','value':task['observations']},
        {'setting':'Frozen network','value':json.dumps(sem['subject_metadata']['architecture'],ensure_ascii=False)},
        {'setting':'Evaluation planner','value':f"{ctrl['kind']}; {ctrl['simulations']} simulations; {ctrl['selection']}; discount {ctrl['discount']}; root noise {ctrl['root_noise']}"},
        {'setting':'Randomness','value':f"Tree ties: {ctrl['tree_score_ties']}. Final visits: {ctrl['final_visit_ties']}. {op['rng']}"},
        {'setting':'Primary outcome','value':task['primary_failure']},
        {'setting':'Main testing budget','value':f"Allocated physical cap {config.get('execution_cap')}; prefixes {config.get('report_prefixes')}. Actual games and role denominators are recorded separately."},
        {'setting':'Repetitions / native learning','value':f"Tester labels {config.get('repetitions')}; native population blocks {config.get('native',{}).get('population_blocks')}. {sem['native_learning_limits']}"}]
    add('T2',[('setting','Setting'),('value','Connect Four contract')],t2,
        'Settings come from the saved executed configuration and inspected release. The controller is a declared prospective repaired subject, not an authenticated replay of the historical training run.',
        details=['../audit/notebook_context.json','../protocol/semantics.json'])

    t3=[]
    for fw in ORDER:
        g=r[r.framework==fw];n=int(g.complete.sum());c=int((g.common_eligible_executions>0).sum())
        f=fmap[fw]
        t3.append({'framework':fw,'planned':len(g),'complete':n,'inconclusive':int((g.status=='inconclusive_data').sum()),
            'scope':f['fidelity_class'],'common':f'{c} jobs with common games' if c else 'N/A: native roles kept separate',
            'native_unit':f['native_unit'],'limitation':' '.join(f['limitations']),
            'fidelity_status':'source_and_saved_execution_audited; upstream_equivalence_not_established'})
    add('T3',[('framework','Framework'),('complete','Complete jobs'),('scope','Evaluated scope'),('common','Common endpoint')],t3,
        'All requested framework slots are retained. A completed process need not have a conclusive native decision. '
        'The six common-cohort frameworks were selected by endpoint/budget compatibility, not a top-five result ranking. '
        'GMBT is a substantive correction variant. MDPMorph and FS evaluate declared subsets. Detailed settings, limitations and primary-source links are in S1.',
        details=['S1.csv','S7.csv','../protocol/framework_fidelity.json'])
    t4=[]
    for cond in CONDITIONS[1:]:
        g=panel[panel.condition==cond].set_index('stage')
        row={'condition':cond,'probe_unit':'fixed-panel start/seed pair'}
        for stage in ['component_read','local_component_change','tested_action_sequence_change','new_observable_failure']:
            rr=g.loc[stage];row[stage]=f"{int(rr.numerator)}/{int(rr.denominator)}"
        t4.append(row)
    add('T4',[('condition','Condition'),('component_read','Read'),('local_component_change','Local change'),
              ('tested_action_sequence_change','Tested actions changed'),('new_observable_failure','New failed game')],t4,
        'Each stage has its own measured definition and denominator. Tested action-sequence divergence is not a global policy-equivalence test. '
        'A common loss is an observable task outcome, not a proven implementation defect. No native detection claim is inferred from instrumentation.',
        details=['T4_stage_detail.csv','../audit/matched_run_audit.csv'])
    write_csv(out/'T4_stage_detail.csv',panel)
    rules=[
        ('Common FR','Loss or illegal action / games recorded as valid and eligible for the common complete-game endpoint. Draws remain neutral.','Not native-alarm accuracy; fresh trace replay covers the supplied selected subset.'),
        ('Native outcomes','Retain policy origin, role, endpoint and effective condition.','Do not pool reference/perturbed/derived-learning roles.'),
        ('Matched effect','Faulty failure with a nonfailing matched clean counterpart. Inherited failures remain separate.','Same seed is not the same trajectory; matching assumes exported coupling is authentic.'),
        ('Native reference agreement','Use explicit native claim/unit/alarm/reference; unresolved truth remains missing.','A truth_reason field is not an independent truth certificate.'),
        ('Time to first failure','First common failure on charged execution and recorded marginal-testing clocks.','No common endpoint is unavailable, not censored; missing clocks remain unavailable.'),
        ('Cost','Exclusive active-session scopes, with unique producer costs separate.','Not calendar makespan or uncontrolled hardware speed ranking.'),
        ('APFD / APFD-time','Require a fixed fault universe, valid test–fault matrix, ordering, costs and undetected handling.','Unavailable for this campaign; failed episodes cannot substitute for distinct faults.'),
        ('Diversity','Overlapping observed labels and exact tested/failing-case identities.','Not an estimate of distinct root causes.'),
        ('Statistical unit','Complete tester run conditional on frozen subject and shared assets.','No episode pseudoreplication, automatic paired design, or trained-agent population claim.')]
    add('T5',[('metric','Metric'),('rule','Rule'),('limit','Limit')],
        [{'metric':a,'rule':b,'limit':c} for a,b,c in rules],
        'The reporting audit is post-campaign. It does not retroactively preregister the study. Original and audit values are preserved separately.')

    s1=[]
    for fw in ORDER:
        f=fmap[fw]
        s1.append({'framework':fw,'native_target':f['native_target'],'access':f['access_required'],
            'procedure':f['implemented_procedure'],'adaptation':f['adaptations'],'fidelity':f['fidelity_class'],
            'settings':f['settings'],'limitations':f['limitations'],'omissions':f['omissions'],
            'source_refs':f['source_refs'],'literature':f['literature']})
    add('S1',[('framework','Framework'),('procedure','Implemented procedure'),('adaptation','Adaptation / limitation')],s1,
        'Each variant is compared with source-level intent and available author artifacts. This is not a reproduction of every paper result or certification of unchanged upstream equivalence. '
        'Full setting expressions, observed overrides, source line locators and verified primary URLs are retained in this table CSV and protocol JSON.',
        details=['../protocol/framework_fidelity.json'])

    s2=[]
    for fw in ORDER:
        g=r[r.framework==fw]
        s2.append({'framework':fw,'planned_jobs':len(g),'completed_jobs':int(g.complete.sum()),
            'inconclusive_jobs':int((g.status=='inconclusive_data').sum()),'physical_executions':int(g.physical_evaluations.sum()),
            'common_eligible_games':int(g.common_eligible_executions.sum()),'unit_types':sorted(g.unit.unique()),
            'physical_min':int(g.physical_evaluations.min()),'physical_max':int(g.physical_evaluations.max()),
            'interpretation':'tester runs' if g.unit.eq('tester_run').all() else 'native population unit; internal blocks are not tester repetitions'})
    add('S2',[('framework','Framework'),('planned_jobs','Jobs'),('completed_jobs','Complete'),('inconclusive_jobs','Inconclusive'),
              ('physical_executions','Physical games/probes'),('common_eligible_games','Common games')],s2,
        'All indexed physical executions in the selected export are counted; reference and native roles consume their own budgets. '
        'Inconclusive STARLA units contain initialization observations but no completed classifier-guided procedure. Allocation cap is not a denominator; use the recorded physical counts.',
        details=['../audit/audit_run_metrics.csv','../audit/native_role_outcomes.csv','../inputs/export/budget_table.json'])

    common=[]
    for cond in CONDITIONS:
        for fw in ORDER:
            g=complete[(complete.framework==fw)&(complete.condition==cond)]
            allg=r[(r.framework==fw)&(r.condition==cond)];n=len(g)
            ci=None
            saved=aggregates[(aggregates.framework==fw)&(aggregates.condition==cond)&(aggregates.endpoint=='failure_rate')]
            if n and len(saved)==1:
                if not math.isclose(float(saved.iloc[0]['mean']),g.failure_rate.mean(),rel_tol=1e-12,abs_tol=1e-12):
                    raise ValueError('Completed-run mean disagrees with saved aggregate')
                ci=jcell(saved.iloc[0].ci,{})
            row={'framework':fw,'condition':cond,'n_complete_runs':n,'selected_jobs':len(allg),
                 'failures':int(g.verified_failures.sum()) if n else None,'eligible_games':int(g.common_eligible_executions.sum()) if n else None,
                 'mean_fr':float(g.failure_rate.mean()) if n else None,'sd_fr':float(g.failure_rate.std(ddof=1)) if n>1 else None,
                 'ci_lower':ci.get('lower') if ci else None,'ci_upper':ci.get('upper') if ci else None,
                 'ci_reason':ci.get('reason') if ci else 'No complete compatible cohort',
                 'physical_min':int(g.physical_evaluations.min()) if n else None,
                 'physical_max':int(g.physical_evaluations.max()) if n else None,
                 'metric_status':'available' if n else ('not_applicable' if len(allg)==0 else 'unavailable'),
                 'reason':('Completed-run descriptive mean; outcome-dependent attrition is visible' if n and n<len(allg)
                           else 'Complete compatible tester runs' if n else 'Native role/endpoint/population does not enter this common cohort'),
                 'cohort':'primary subject / common full-game tester assay'}
            common.append(row)
    s3=add('S3',[('framework','Framework'),('condition','Condition'),('n_complete_runs','Runs'),('mean_fr','Mean FR'),
              ('ci_lower','95% lower'),('ci_upper','95% upper'),('metric_status','Status')],common,
        'Unweighted complete-run means. Pointwise bootstrap intervals are retained only when the recorded ten-valid-unit rule permits them; '
        'STARLA clean/reward-sign have no such interval. This complete-case description does not repair outcome-dependent attrition. '
        'All separate native policy/role/condition outcomes are retained in native_role_outcomes.csv; absent common FR does not mean absent execution or no losses.',
        details=['S3_native_roles.csv','../audit/native_role_outcomes.csv','../audit/audit_run_metrics.csv','../audit/run_aggregate_reconciliation.csv'])
    write_csv(out/'S3_native_roles.csv',roles)
    s3['native_display_rows']=clean_json(roles[(~roles.framework.isin(COMMON)) & roles.condition.eq('clean')].to_dict('records'))
    s3['native_display_note']='Native baseline-labelled role observations are shown separately by policy origin and endpoint; all conditions remain in S3_native_roles.csv. These are pooled physical observations, not run-level common FR, independent native trials, or an across-framework ranking. Derived-native-learning rows may contain both original and mutant/evaluation contexts in the exported role aggregation; they are not a clean-policy performance estimate. SBF fuzz_reference_replay uses a fixed winning reference action sequence, not the MuZero policy, despite the preserved exporter policy_origin label. F-Oracle has no eligible game-role row in this export; its learning-history evidence is in S5/S1.'

    ms=[]
    for cond in CONDITIONS[2:]:
        for fw in ORDER:
            g=matched[(matched.framework==fw)&(matched.condition==cond)&matched.full_budget_eligible]
            allg=matched[(matched.framework==fw)&(matched.condition==cond)]
            n=len(g)
            ms.append({'framework':fw,'condition':cond,'eligible_runs':n,'retained_partial_runs':len(allg)-n,
                'runs_with_induced':int(g.at_least_one_external_consequence_found.sum()) if n else None,
                'matched_pairs':int(g.matched_cases.sum()) if n else None,'induced_failures':int(g.induced_failures.sum()) if n else None,
                'inherited_failures':int(g.inherited_failures.sum()) if n else None,
                'unresolved_pairs':int(g.unresolved_cases.sum()) if n else None,'status':'available' if n else 'unavailable',
                'reason':'Completed common-cohort matched execution summaries; not native recall' if n else 'No eligible matched common-cohort run'})
    add('S4',[('framework','Framework'),('condition','Fault'),('eligible_runs','Runs'),('runs_with_induced','Runs with new failure'),
              ('matched_pairs','Pairs'),('induced_failures','New failures'),('inherited_failures','Inherited')],ms,
        'Pair effects were reconstructed from the saved clean/fault verdicts and reconciled with the saved summary. '
        'Each faulty event appears once. Original raw pairing fields, cached references and RNG tapes still require Drive verification. '
        'Partial STARLA data remain in the per-run audit and are not counted as completed guided-search trials.',details=['../audit/matched_run_audit.csv','../audit/matched_reconciliation.json'])

    s5=[]
    for fw in ORDER:
        g=native[native.framework==fw];st=native_status[native_status.framework==fw]
        s5.append({'framework':fw,'records':int(g.decision_records.sum()),'alarm_true':int(g.alarms_true.sum()),
            'alarm_false':int(g.alarms_false.sum()),'alarm_missing':int(g.alarms_missing.sum()),
            'reference_missing':int(g.references_missing.sum()),'native_statuses':dict(st.groupby('status').records.sum()),
            'native_units':fmap[fw]['native_unit']})
    add('S5',[('framework','Framework'),('records','Records'),('alarm_true','Alarm=true'),('alarm_false','Alarm=false'),
              ('alarm_missing','Alarm absent'),('native_statuses','Recorded states')],s5,
        'Decision records include interim learning/search observations and are not independent trials. Missing native_alarm fields are not reconstructed from a favorable status. '
        'Claims and units remain separate in the full decision summary.',details=['../audit/native_status_counts.csv','../audit/native_operational_agreement.csv'])
    s6=native.to_dict('records')
    s6disp=[x for x in s6 if x['negative_reference_denominator'] or x['references_true'] or x['references_false']]
    add('S6',[('framework','Framework'),('condition','Condition'),('claim','Claim'),('negative_reference_denominator','Known-negative pairs'),
              ('operational_false_alarm_fraction','Negative-reference disagreement'),('accuracy_status','Accuracy status')],s6,
        'These are operational cross-tabs of stored fields. The displayed fraction is stored-alarm disagreement with known-negative references, not a general measured native FPR. '
        'Only the structural identical-law AdaStop controls have aligned Boolean pairs. π-Fuzz records a verdict-derived truth but no Boolean native alarm. '
        'A nonempty truth_reason is insufficient to establish independent reference validity. All claims, including those with no eligible pairs, remain in the CSV.',
        details=['../audit/native_cross_tab_reconciliation.csv'],display_rows=s6disp)
    s7=[{'framework':fw,'target':fmap[fw]['native_target'],'unit':fmap[fw]['native_unit'],
         'accuracy_status':'unverified' if fw=='AdaStop' else 'unavailable',
         'reason':'Structural identical-law control agreement only; general native positive/negative reference set not established.' if fw=='AdaStop' else
                  'No independent claim-aligned, unit-aligned Boolean alarm/reference validation set sufficient for a native accuracy rate.'} for fw in ORDER]
    add('S7',[('framework','Framework'),('target','Native target'),('accuracy_status','Rate status'),('reason','Reason')],s7,
        'A clean subject is not automatically negative for every native target, and an injected MBRL fault is not automatically a positive native test. '
        'No alarm is not a false negative without an eligible reference target. Native outcome and procedure-status evidence remain usable separately.')
    md=json.loads((pr/'mdpmorph_audit.json').read_text())
    mr_path=pr/'mdpmorph_relation_coverage.json'
    if mr_path.exists():
        mdrel=json.loads(mr_path.read_text())
        if isinstance(mdrel,dict):mdrel=mdrel.get('relations',mdrel.get('rows',[mdrel]))
    else:
        mdrel=[{'relation':'MR4 / MR5','scope':'Implemented same-state / same-seed repeatability',
                'limit':'Other original relations are omitted; task-specific validity not established.'}]
    add('S8',[('relation','Relation'),('audit_classification','Evaluated scope'),('interpretation','Rationale and limit')],mdrel,
        'No omitted relation is silently reclassified as inapplicable. Same-seed repeatability does not test absence of deterministic faults. '
        'Physical move rewards used by MR5 must not be conflated with signed tested-player scores. See the full source audit for the recorded and corrected rationale.',
        details=['../protocol/mdpmorph_audit.json','../protocol/framework_fidelity.json'])
    mrdf=pd.read_csv(au/'mdpmorph_observed_relations.csv')
    add('S9',[('condition','Condition'),('relation','Relation'),('pair_records','Pair records'),('relation_pass','Pass'),
              ('threshold','Threshold'),('threshold_basis','Basis')],mrdf,
        'Each pair contributes one check to each implemented relation, so relation counts must not be added as distinct pairs. '
        'Thresholds are domain-specified exact-repeatability tolerances, not fitted evidence of bug-free behavior. Distances, native field availability and source are in the dedicated audit.',
        details=['../protocol/mdpmorph_audit.json'])
    gm=json.loads((pr/'gmbt_guidance_audit.json').read_text())
    s10=[{'item':k,'value':v} for k,v in gm['evidence'].items()]
    add('S10',[('item','Recorded guidance item'),('value','Observed value')],s10,
        'The retained Connect Four implementation uses the on-policy reverse-chain likelihood-ratio / score-function correction. '
        'It is not Taxi’s detached-guidance artifact. Positive logged gradients support an active source-connected computation; '
        'they do not prove optimizer-equivalence or published-artifact performance. No correction or retraining was performed in this reporting audit.',
        details=['../protocol/gmbt_guidance_audit.json'])

    s11=[]
    for (cond,ep,family),g in stats.groupby(['condition','endpoint','family'],sort=False):
        og=omni[(omni.condition==cond)&(omni.endpoint==ep)].iloc[0]
        s11.append({'condition':cond,'endpoint':ep,'family':family,'planned':len(g),
            'calculated':int(g.audit_pvalue.notna().sum()),'unavailable':int(g.audit_pvalue.isna().sum()),
            'holm_reject':int(g.audit_reject.eq(True).sum()),'arithmetic_matches':bool(g.arithmetic_matches.all()),
            'omnibus_saved_p':number(og.saved_pvalue),'omnibus_audit_reportable_p':number(og.audit_reportable_pvalue),
            'omnibus_status':og.reporting_status,'omnibus_reason':og.audit_reason})
    add('S11',[('condition','Condition'),('endpoint','Endpoint'),('planned','Planned pairs'),('calculated','Calculated'),
               ('holm_reject','Holm rejections'),('omnibus_status','Omnibus status')],s11,
        'All predeclared pair contrasts remain in their original condition/endpoint family. Exact independent-label permutations, Cliff’s delta, pointwise bootstrap intervals and Holm arithmetic are reconciled. '
        'No new favorable family was selected. The saved mixed-hardware runtime omnibus p-value is retained as an original value but withheld from efficiency inference. '
        'Omnibus tests are exploratory and unadjusted across panels; calculations do not certify exchangeability or hardware comparability.',
        details=['../audit/statistics_reconciliation.csv','../audit/omnibus_reconciliation.csv','../audit/statistic_value_checks.csv','../audit/run_aggregate_reconciliation.csv'])
    s12=[]
    for fw in ORDER:
        participating=stats[(stats.left==fw)|(stats.right==fw)]
        s12.append({'framework':fw,'within_condition_planned_contrasts':len(participating),
            'with_valid_saved_p':int(participating.audit_pvalue.notna().sum()),
            'clean_fault_matched_inference':'not declared: saved tests compare frameworks within each condition',
            'unit':fmap[fw]['native_unit'] if fw not in COMMON else 'independent tester runs conditional on fixed subject/assets',
            'status':'conditional_inference' if fw in COMMON else 'not_applicable_to_common_cohort',
            'native_inference_limit':'See source/procedure audit and native population records; not a rank among all 18.'})
    add('S12',[('framework','Framework'),('within_condition_planned_contrasts','Participating contrasts'),('with_valid_saved_p','Available p'),
               ('status','Scope')],s12,
        'An equal repetition number is not a pairing certificate. No cross-condition paired test, cross-task Friedman/Nemenyi ranking, RL–MBRL comparison or paradigm effect is added. '
        'Native-statistical procedures have their own units; arithmetic checks are not native target validation.',details=['../audit/native_statistic_audit_summary.json'])

    ts=[]
    for fw in ORDER:
        g=ttf[ttf.framework==fw];states=g.observation_status.value_counts()
        clocks=pd.to_numeric(g.first_failure_marginal_seconds,errors='coerce')
        event_indices=pd.to_numeric(g.first_failure_execution_index,errors='coerce').dropna()
        ts.append({'framework':fw,'jobs':len(g),'event_observed':int(states.get('event_observed',0)),
            'right_censored':int(states.get('right_censored',0)),'unavailable':int(states.get('unavailable',0)),
            'timed_events':int(clocks.notna().sum()),'clock_missing_on_event':int((g.observation_status.eq('event_observed')&clocks.isna()).sum()),
            'median_event_execution':float(event_indices.median()) if len(event_indices) else None,
            'native_alarm_clock':'unavailable; native event-to-monotonic-clock join not reconstructed'})
    add('S13',[('framework','Framework'),('jobs','Jobs'),('event_observed','Event'),('right_censored','Censored'),
               ('unavailable','Unavailable'),('timed_events','Timed events')],ts,
        'Observation status is not execution status. The semantic correction removes false common-endpoint censoring from native-only jobs. '
        'The initialization-only STARLA trials retain actual observed events, but their exposure is not extended to a full budget. '
        'All clocks, original flags and revised reasons are preserved per job. No event is imputed at a budget boundary.',details=['../audit/audit_ttf.csv'])
    tc=[]
    aux=frame(inp,'auxiliary_status')
    for fw in ORDER:
        g=r[r.framework==fw];a=aux[aux.framework==fw]
        tc.extend([{'framework':fw,'cohort':'main','jobs':len(g),'complete_timers':int(g.timing_complete.sum()),
                    'reason':'Complete observed main-job timer; no claim of cross-hardware comparability'},
                   {'framework':fw,'cohort':'auxiliary','jobs':len(a),
                    'complete_timers':int((a.complete & a.timing_gaps.map(lambda s:not jcell(s,[]))).sum()),
                    'reason':'Auxiliary complete jobs without recorded timing gaps; native learning is not a tester repetition'}])
    write_csv(out/'S14_timing_coverage.csv',tc)
    s14=[]
    for (origin,scope),g in costs.groupby(['origin','scope'],sort=False):
        s14.append({'origin':origin,'scope':scope,'observed_seconds':float(g.observed_seconds.sum()),
            'segments':int(g.segments.sum()),'hardware_sets':sorted(set(x for v in g.hardware_ids for x in (jcell(v,[]) if isinstance(v,str) else v))),
            'measurement_status':'observed_active_time_sum','additivity':'exclusive scopes within session; not wall makespan'})
    add('S14',[('origin','Ledger'),('scope','Exclusive scope'),('observed_seconds','Observed seconds'),('segments','Segments')],s14,
        'Exclusive component sums reconcile with parent active-session measurements. Do not add parent and component rows again. '
        'Shared-asset producer times, initialization receipts, physical work and unknown historical training are separate source tables, not an automatic end-to-end total. '
        'Different GPUs/session conditions prevent an uncontrolled speed ranking.',details=['../audit/cost_scope_audit.csv','../audit/cost_audit_summary.json',
        '../inputs/export/shared_asset_accounting_all_repetitions.csv','../inputs/export/campaign_initialization_cost_all_repetitions.csv','S14_timing_coverage.csv'])
    gaps=frame(inp,'cost_measurement_gaps').merge(r[['job_id','framework','condition','tester_rep']],on='job_id',how='left',suffixes=('','_run'))
    for col in ['framework','condition','tester_rep']:
        if col+'_run' in gaps:gaps[col]=gaps[col].fillna(gaps[col+'_run'])
    add('S15',[('framework','Framework'),('condition','Condition'),('tester_rep','Tester rep'),('kind','Kind'),('reason','Reason')],gaps,
        'A start without a finished marker produces a lower bound on observed active time. It does not imply the saved scientific result was lost. '
        'Missing tails are not imputed from timestamps and are not replaced by zero.',details=['../inputs/export/cost_measurement_gaps_all_repetitions.csv'])
    s16=[]
    for (fw,co,n),g in prefixes.groupby(['framework','condition','prefix_N'],sort=False):
        observed=g[g.reached & g.failure_rate.notna()]
        s16.append({'framework':fw,'condition':co,'prefix_N':int(n),'selected_jobs':len(g),'prefix_reached':int(g.reached.sum()),
            'common_observed_runs':len(observed),'mean_prefix_fr':number(observed.failure_rate.mean()),
            'status':'available' if len(observed) else 'unavailable',
            'reason':'Fixed prefix of actual charged executions; not oracle sensitivity or a new independent repetition'})
    add('S16',[('framework','Framework'),('condition','Condition'),('prefix_N','Prefix'),('prefix_reached','Reached'),
               ('common_observed_runs','Common runs'),('mean_prefix_fr','Mean prefix FR')],s16,
        'The same committed stream is inspected at declared physical-execution prefixes; larger prefixes are not independent observations. '
        'A run with fewer charged executions does not acquire a fabricated endpoint. Actual phase counts are retained per run.',details=['../audit/audit_prefixes.csv'])

    diversity=frame(inp,'failure_diversity').merge(r[['job_id','complete','valid_allocated_cap_completion']],on='job_id',validate='many_to_one')
    symptoms=[]
    for co in CONDITIONS:
        for fw in ORDER:
            gr=complete[(complete.framework==fw)&(complete.condition==co)];n=int(gr.common_eligible_executions.sum())
            gg=diversity[(diversity.framework==fw)&(diversity.condition==co)&diversity.complete&diversity.valid_allocated_cap_completion.fillna(False)]
            for label in ['loss','illegal_action','immediate_blunder','missed_immediate_block','missed_immediate_win']:
                count=int(gg[gg.label==label]['count'].sum()) if n else None
                symptoms.append({'framework':fw,'condition':co,'symptom':label,'count':count,'eligible_games':n or None,
                    'rate':count/n if n else None,'status':'available' if n else 'unavailable',
                    'reason':'Labels on failures within common full-game cohort; overlapping symptoms, not root causes' if n else 'No eligible common cohort'})
    add('S17',[('framework','Framework'),('condition','Condition'),('symptom','Symptom'),('count','Occurrences'),
               ('eligible_games','Eligible games'),('rate','Fraction')],symptoms,
        'These labels can overlap and are taken from verified failing games. Full exact-case and semantic grouping exports are retained separately. '
        'Failure rate, number of label types and number of distinct cases are different measurements; none counts independent implementation root causes.',
        details=['../inputs/export/failure_semantic_groups_all_repetitions.csv','../inputs/export/failing_case_complementarity_all_repetitions.csv'],
        display_rows=[x for x in symptoms if x['framework'] in COMMON and x['symptom']!='illegal_action'])
    mu=native_status[native_status.framework=='μPRL'].to_dict('records')
    add('S18',[('claim','Native claim'),('unit','Unit'),('status','Observed status'),('records','Records'),('reasons','Reason')],mu,
        'The inspected source and saved records describe trained original/mutant pairs in the retained bounded-continuation setting, not runtime policy substitutions; model byte verification remains separate. '
        'Saved pair Fisher/McNemar arithmetic and filtering can be checked without new games. The exported final generator-population result remains inconclusive; '
        'no complete retained-generator sensitivity estimate is fabricated.',details=['../audit/muprl_pair_reconciliation.csv','../audit/muprl_filter_reconciliation.csv','../protocol/framework_fidelity.json'])

    sens=pd.read_csv(au/'oracle_sensitivity_saved_outcomes.csv')
    sens=sens[sens.job_id.isin(complete.job_id)]
    senssummary=sens.groupby(['framework','condition','oracle'],sort=False).agg(runs=('rate','count'),mean_rate=('rate','mean'),
        failures=('failures','sum'),eligible_games=('eligible_games','sum')).reset_index()
    write_csv(out/'S19_saved_outcome_sensitivity.csv',senssummary)
    write_csv(out/'S19_opponent_sensitivity.csv',evidence['opponents'])
    gapsrows=[
        {'item':'Common oracle rule sensitivity','status':'completed','reason':'Loss-only and loss-plus-draw variants recomputed on saved eligible outcomes; retrospective descriptive check, no new games.'},
        {'item':'Opponent sensitivity','status':'completed','reason':'Supplied held-out clean-controller random/tactical panel summarized; not a framework ranking or broad opponent generalization.'},
        {'item':'APFD and APFD-time','status':'unavailable','reason':'No validated common fixed-fault test-by-fault matrix/order/cost/undetected handling. Legacy values cannot be carried into this revised campaign.'},
        {'item':'Common TTF for native-only roles','status':'not_applicable','reason':'No games in the declared common cohort; native endpoints need their own clocks.'},
        {'item':'STARLA single-class initializations','status':'inconclusive','reason':'Retained both-class prerequisite failures; no rerun, budget extension, synthetic label or negative alarm substitution.'},
        {'item':'Mixed-hardware omnibus efficiency inference','status':'invalid','reason':'The saved omnibus path lacked the hardware-compatibility restriction used by its pairwise path.'},
        {'item':'Full raw provenance / checkpoint bytes','status':'unverified','reason':'Need original manifests, immutable chunks, component weights and dependent assets from Drive.'},
        {'item':'Broader native-alarm accuracy','status':'unavailable','reason':'No independent target-aligned ground-truth set covering every native unit.'},
        {'item':'Combined seven-subject synthesis','status':'pending','reason':'Other subject evidence is not processed in this contribution.'},
        {'item':'Controlled model-free RL versus MBRL','status':'requires_future_experimental_work','reason':'Not present; task-confounded comparisons or literature context do not replace a controlled experiment.'},
        {'item':'Historical action-exact reproduction','status':'unverified','reason':'Historical checkout/complete training lineage/opponent remain unresolved; repaired evaluation is prospective.'},
        {'item':'Additional MDPMorph relations / GMBT repair','status':'not_performed','reason':'No experimental change authorized; retain evaluated variants and document limits.'}]
    add('S19',[('item','Item'),('status','Status'),('reason','Evidence or missing prerequisite')],gapsrows,
        'Statuses are distinct, not collapsed into a single validated flag. Absence of an optional metric is reconciled with the legacy manuscript and reviewer comments.',
        details=['S19_saved_outcome_sensitivity.csv','S19_opponent_sensitivity.csv','../audit/oracle_sensitivity_saved_outcomes.csv'])
    s20=[{'identity':'Campaign','value':receipt['campaign_id'],'verification':'analysis manifest / indexes'},
        {'identity':'Framework source','value':receipt['framework_source_verification'].get('framework_source_id'),'verification':'local source fingerprint matches indexed source'},
        {'identity':'Original source checkpoint','value':ctx.get('preparation_receipt',{}).get('source_checkpoint_sha256'),'verification':'recorded receipt only; actual bytes pending'},
        {'identity':'Aggregate imported checkpoint identity','value':receipt['subject']['checkpoint_sha256'],'verification':'canonical mapping of used imported file hashes; not a single file hash'},
        {'identity':'Weights identity','value':receipt['subject']['weights_id'],'verification':'recorded subject'},
        {'identity':'Controller identity','value':receipt['subject']['controller_id'],'verification':'recorded repaired evaluation contract'},
        {'identity':'Analysis export','value':receipt['analysis_manifest_sha256'],'verification':'local SHA256'},
        {'identity':'Input files / bytes','value':f"{receipt['input_files']} / {receipt['input_bytes']}",'verification':'local hashes; original chunks not included'},
        {'identity':'Correction lineage','value':'Legacy study separated; release 3.0.4 retained; reporting audit changes only TTF semantics and unsupported inference eligibility.','verification':'original values preserved in reconciliation records'}]
    add('S20',[('identity','Identity'),('value','Value'),('verification','Evidence scope')],s20,
        'Different original-checkpoint, exported-weights and aggregate checkpoint identities are not evidence of corruption by themselves. '
        'No late version-string edit or new model restoration is part of this reporting process.',details=['../audit/input_inventory.csv','../audit/source_release_checks.csv'])
    environments=[]
    init=frame(inp,'campaign_initialization_cost')
    seen=set()
    for obj in [jcell(x) for x in init.hardware]+[json.loads((inp/'workload_plan.json').read_text())['hardware']]:
        hid=obj['hardware_id']
        if hid in seen:continue
        seen.add(hid);environments.append({'scope':'experiment recorded','hardware_id':hid,'device':obj.get('device'),
            'python':obj.get('python'),'packages':obj.get('packages'),'platform':obj.get('platform'),'threads':obj.get('threads'),
            'note':'Captured runtime metadata; no current performance comparability assumed.'})
    import importlib.metadata,platform,sys
    packages={k:importlib.metadata.version(k) for k in ['numpy','pandas','scipy','matplotlib','reportlab','pypdf','Pillow']}
    environments.append({'scope':'reporting current','hardware_id':None,'device':'CPU-only data processing; no agent run',
        'python':platform.python_version(),'packages':packages,'platform':platform.platform(),'threads':None,
        'note':'Reporting dependencies are separate from the experimental environment.'})
    add('S21',[('scope','Scope'),('device','Device'),('python','Python'),('packages','Recorded packages')],environments,
        'Retain original runtime metadata verbatim. Reporting pins are not substituted for experimental dependencies. '
        'GPU model and thread metadata alone do not prove equal host load, concurrency or compute performance.',details=['../inputs/export/campaign_initialization_cost_all_repetitions.csv'])
    schema=[]
    selected_names=pd.read_csv(au/'input_inventory.csv')['path'].tolist()
    for p in sorted(inp/name for name in selected_names if str(name).endswith('.csv')):
        headers=pd.read_csv(p,nrows=0).columns.tolist()
        schema.append({'file':p.name,'columns':len(headers),'fields':headers,'bytes':p.stat().st_size,
            'schema_status':'source header inventory; semantic units defined in table notes and field contract'})
    add('S22',[('file','File'),('columns','Columns'),('bytes','Bytes')],schema,
        'The complete exported schema is machine-readable. Rows from different record collections have different units; event IDs and explicit keys govern joins. '
        'Input/code/output hashes and schemas accompany the generated package.',details=['data_dictionary.json','../audit/input_inventory.csv'])
    s23=[]
    for k,v in sem['task'].items():s23.append({'section':'task','setting':k,'value':v})
    for k,v in sem['controller'].items():s23.append({'section':'controller','setting':k,'value':v})
    for k,v in sem['opponent'].items():s23.append({'section':'opponent','setting':k,'value':v})
    for k in ['master_seed','repetitions','opening','split','sensitivity','validation']:
        s23.append({'section':'design','setting':k,'value':config.get(k)})
    s23.append({'section':'native continuation','setting':'scope','value':sem['native_learning_limits']})
    for cond,v in sem['faults'].items():s23.append({'section':'fault','setting':cond,'value':v})
    add('S23',[('section','Section'),('setting','Setting'),('value','Recorded or source-audited contract')],s23,
        'Tree-selection randomness and final visit-count action ties differ. opponent_mix is the probability of a tactical action, not of a random action. '
        'First/second-player assignment follows the side to move after the generated prefix. Historical training and bounded native continuation are distinct.',
        details=['../protocol/semantics.json','../audit/notebook_context.json','../audit/illustrative_saved_examples.json'])

    # Flat typed table data and explicit mappings are the common presentation inputs.
    write_json(out/'publication_tables.json',tables)
    write_json(out/'table_manifest.json',[{k:v for k,v in t.items() if k not in ('rows','display_rows')} for t in tables])
    write_json(out/'data_dictionary.json',{'schema':'connect4_reporting_tables_v1',
        'status_values':['available','unavailable','not_applicable','inconclusive','invalid','unverified','pending','completed','requires_future_experimental_work'],
        'zero_rule':'An observed zero with a valid denominator is numeric. Null always has status/reason in the governing record.',
        'tables':[{ 'id':t['id'],'fields':[{'name':c,'dtype':str(pd.DataFrame(t['rows'])[c].dtype)} for c in pd.DataFrame(t['rows']).columns],
                    'notes':t['notes']} for t in tables], 'source_schemas':schema})
    write_json(out/'reporting_map.json',{t['id']:{'title':t['title'],'unified_contract_mapping':t['unified_contract_mapping'],'status':t['status']} for t in tables})
    return tables,dict(common=common,matched_summary=ms,panel=panel.to_dict('records'),symptoms=symptoms,
        ttf_summary=ts,timing_coverage=tc,gaps=gapsrows,receipt=receipt,numeric=numeric,semantics=sem,
        fidelity=fidelity,opponents=evidence['opponents'].to_dict('records'),statistics_families=s11,
        native_summary=s5,native_roles=roles.to_dict('records'),source_tables=tables,oracle_examples=evidence.get('examples',[]))
