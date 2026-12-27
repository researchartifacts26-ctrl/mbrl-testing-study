"""Assemble final manuscript tables from saved observations and original analyses."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from manuscript_figures import Sources, COMMON, common_runs, require, sha

PROFILES = ['Taxi', 'FrozenLake', 'Connect-4', 'LunarLander', 'CartPole (MCTS)',
            'CartPole (policy head)', 'Crafter', 'Pendulum']
FILES = {3:'Table03_Statistical_Comparisons.csv',4:'Table04_First_Failure.csv',
         5:'Table05_QD_Testing_Cost.csv',8:'Table08_Failure_Types.csv',
         9:'Table09_Fault_Effects.csv',10:'Table10_Taxi_Native_Decisions.csv',
         11:'Table11_Taxi_Input_Selection.csv'}


def original_table(s, configuration, relative, fallback):
    return s.read(fallback, configuration + '/publication/' + relative)


def table3(s, clean):
    rows = []
    counts = clean.assign(profile=lambda d:d.profile.replace({'CartPole (Policy head)':'CartPole (policy head)'})).groupby('profile').framework.nunique()
    for profile in PROFILES:
        rows.append({'profile':profile,'frameworks_with_fr':int(counts[profile]),'overall_p':np.nan,
                     'significant_pairs':np.nan,'tested_pairs':np.nan,'overall_scope':'not_reported',
                     'pairwise_scope':'not_reported','qualification':''})
    result = pd.DataFrame(rows).set_index('profile')
    result.loc['Taxi','qualification'] = 'All observed common FRs are zero; no test is reported.'
    result.loc['LunarLander','qualification'] = 'Observed FRs use ten runs; planned complete-run comparison is unavailable.'

    def pair(profile,d,p,scope):
        valid = d[p].notna()
        result.loc[profile,'tested_pairs'] = int(valid.sum())
        result.loc[profile,'significant_pairs'] = int(d.loc[valid,p].lt(.05).sum())
        result.loc[profile,'pairwise_scope'] = scope

    d = original_table(s,'FrozenLake','tables/pairwise_statistics.csv',
                       'results/FrozenLake/analysis/reference/pairwise_statistics.csv')
    d = d[d.condition.eq('clean') & d.endpoint.eq('task_failure_rate_at_500_charged_executions')]
    pair('FrozenLake',d,'p_holm','Original exact independent-run permutations; original Holm family retained')
    result.loc['FrozenLake','qualification'] = 'GMBT descriptive; four frameworks eligible for comparison.'
    d = s.report('Connect4','tables/current_pairwise_statistics.csv')
    pair('Connect-4',d[d.condition.eq('clean') & d.endpoint.eq('failure_rate')],'holm_pvalue',
         'Original exact independent-run permutations; fifteen planned pairs')
    d = s.report('Connect4','tables/current_omnibus_statistics.csv')
    row = d[d.condition.eq('clean') & d.endpoint.eq('failure_rate')].iloc[0]
    result.loc['Connect-4',['overall_p','overall_scope','qualification']] = [row.pvalue,'exploratory_unadjusted_Kruskal_Wallis',row.assumption]
    d = s.report('Cartpole','machine_readable/common/statistics_all_pairs.csv')
    for controller,profile in [('declared_mcts25','CartPole (MCTS)'),('historical_head','CartPole (policy head)')]:
        group = d[d.condition.eq('clean') & d.metric.eq('fr') & d.controller.eq(controller)]
        overall = group[group.test.eq('Kruskal-Wallis')].iloc[0]
        result.loc[profile,['overall_p','overall_scope']] = [overall.p_holm,'Holm across the original two controller-profile omnibus tests']
        pair(profile,group[group.framework_a.notna()],'p_holm','Original six-pair exact permutation family for this controller and endpoint')
    d = s.report('Crafter','statistics/S24_retrospective_pairwise.csv')
    pair('Crafter',d[d.condition.eq('clean') & d.endpoint.eq('failure_rate')],'p_holm',
         'Original 55-slot planned family; only common compatible cohorts contribute tests')
    d = s.report('Crafter','statistics/S25_retrospective_omnibus.csv')
    row = d[d.condition.eq('clean') & d.endpoint.eq('failure_rate')].iloc[0]
    result.loc['Crafter',['overall_p','overall_scope','qualification']] = [row.p_holm,row.multiplicity_scope,'Overall and pairwise comparisons are separate families.']
    d = s.report('Pendulum','statistics/hardware_overlap_comparisons.csv')
    d = d[d.condition.eq('clean') & d.left_framework.isin(COMMON['Pendulum']) & d.right_framework.isin(COMMON['Pendulum'])]
    pair('Pendulum',d,'holm_adjusted_p','Original 342-slot family; pair-specific matching source/runtime settings')
    result.loc['Pendulum','qualification'] = 'Overlap comparisons are conditional on matching execution settings.'
    return result.reset_index()


def table4(s):
    inputs=[]
    def add(profile,d,rep,first,event,cap):
        d=d.copy()
        require(not d.duplicated(['framework',rep]).any(),'Repeated first-failure unit: '+profile)
        for _,r in d.iterrows():
            observed = bool(event(r))
            value = r[first] if observed else np.nan
            require(not observed or (pd.notna(value) and value>0),'Missing observed first failure: '+profile)
            inputs.append({'profile':profile,'framework':r.framework,'repetition':int(r[rep]),
                           'event_observed':observed,'first_failure_tests':value,
                           'censor_at_tests':np.nan if observed else r[cap]})
    d=s.read('results/Taxi/run_metrics.csv');d=d[d.condition.eq('published')&d.framework.isin(COMMON['Taxi'])]
    add('Taxi',d,'run','first_failure_execution_index',lambda r:r.first_failure_censored==False,'censoring_execution_count')
    d=s.read('results/FrozenLake/analysis/run_metrics.csv');d=d[d.condition.eq('clean')&d.framework.isin(COMMON['FrozenLake'])]
    add('FrozenLake',d,'run','ttf_charged_execution',lambda r:r.ttf_status=='observed','charged_executions')
    d=s.read('results/Connect4/reporting/audit/audit_ttf.csv');d=d[d.condition.eq('clean')&d.framework.isin(COMMON['Connect-4'])&d.framework.ne('STARLA')]
    add('Connect-4',d,'tester_rep','first_failure_execution_index',lambda r:pd.notna(r.first_failure_execution_index),'physical_executions')
    d=s.report('Connect4','tables/STARLA_v2_repetitions.csv');d=d[d.condition.eq('clean')].assign(framework='STARLA')
    add('Connect-4',d,'tester_rep','TTF_execution_index',lambda r:r.TTF_right_censored==False,'TTF_observation_cap')
    d=s.read('results/LunarLander/run_metrics.csv');d=d[d.condition.eq('clean')&d.framework.isin(COMMON['LunarLander'])]
    add('LunarLander',d,'tester_rep','ttf_physical_tests',lambda r:pd.notna(r.ttf_physical_tests),'ttf_censor_at_tests')
    d=s.report('Cartpole','machine_readable/common/job_metrics.csv')
    for controller,profile in [('declared_mcts25','CartPole (MCTS)'),('historical_head','CartPole (policy head)')]:
        group=d[d.condition.eq('clean')&d.controller.eq(controller)&d.framework.isin(COMMON['CartPole'])]
        add(profile,group,'tester_rep','ttf_tests',lambda r:r.ttf_censored==False,'ttf_censor_tests')
    d=s.report('Crafter','tables/tables/S13_first_failure.csv');d=d[d.condition.eq('clean')&d.stage.eq('production')&d.framework.isin(COMMON['Crafter'])]
    add('Crafter',d,'tester_rep','first_failure_physical_execution',lambda r:pd.notna(r.first_failure_physical_execution),'observed_charged_executions')
    d=s.report('Pendulum','full_precision/first_failure_physical_rows.csv');d=d[d.condition.eq('clean')&d.execution_variant.eq('original_AB')&d.framework.isin(COMMON['Pendulum'])]
    add('Pendulum',d,'tester_rep','first_failure_charged_evaluation_count',lambda r:r.event_observed==True,'censor_at_charged_evaluation_count')
    inputs=pd.DataFrame(inputs)
    out=inputs.groupby(['profile','framework'],sort=False,as_index=False).agg(
        repetitions=('repetition','size'),observed_failure_repetitions=('event_observed','sum'),
        median_ttf_tests=('first_failure_tests','median'),minimum_ttf_tests=('first_failure_tests','min'),maximum_ttf_tests=('first_failure_tests','max'),
        no_failure_observation_limit=('censor_at_tests','max'))
    out['scope']='Median of repetitions with an observed common task failure; censored values do not become failure times.'
    require(out.repetitions.eq(10).all(),'First-failure repetition coverage differs')
    return out,inputs


def table5(s):
    rows=[]
    def add(profile,d,wall,cap,execution=None,denominator=None,timed=None,scope=''):
        require(len(d)==10,'Missing QD-Testing timing repetitions: '+profile)
        selected=d if timed is None else d[timed]
        require(d[wall].notna().all(),'Missing recorded tester time: '+profile)
        rows.append({'profile':profile,'test_cap':int(cap),'median_tester_seconds':float(d[wall].median()),
                     'total_execution_seconds':float(selected[execution].sum()) if execution else np.nan,
                     'mean_execution_seconds_per_test':float(selected[execution].sum()/selected[denominator].sum()) if execution else np.nan,
                     'tester_runs':len(d),'execution_runs':len(selected) if execution else np.nan,
                     'timed_tests':float(selected[denominator].sum()) if execution else np.nan,
                     'scope':scope})
    d=s.read('results/Taxi/run_metrics.csv');d=d[d.condition.eq('published')&d.framework.eq('QD-Testing')]
    add('Taxi',d,'wall_seconds',d.actual_executions.iloc[0],scope='Recorded tester wall time; no separate execution timer is reported in this comparison.')
    d=s.read('results/FrozenLake/analysis/run_metrics.csv');d=d[d.condition.eq('clean')&d.framework.eq('QD-Testing')]
    require(d.live_execution_timing_complete.eq(True).all(),'Incomplete FrozenLake execution timers')
    add('FrozenLake',d,'measured_wall_seconds',d.declared_evaluation_cap.iloc[0],'recorded_live_execution_seconds','known_physical_executions',scope='Original measured tester time and live-execution timers.')
    d=s.report('Connect4','tables/current_common_runs.csv');d=d[d.condition.eq('clean')&d.framework.eq('QD-Testing')]
    c=s.read('results/Connect4/reporting/audit/cost_scope_audit.csv');c=c[c.framework.eq('QD-Testing')&c.condition.eq('clean')&c.origin.eq('main')&c.scope.eq('agent_planning_environment_interaction')]
    require(len(c)==1,'Ambiguous Connect4 execution cost scope')
    rows.append({'profile':'Connect-4','test_cap':int(d.physical_evaluations.max()),'median_tester_seconds':d.wall_seconds.median(),
                 'total_execution_seconds':float(c.observed_seconds.iloc[0]),
                 'mean_execution_seconds_per_test':float(c.observed_seconds.iloc[0]/d.physical_evaluations.sum()),
                 'tester_runs':len(d),'execution_runs':len(d),'timed_tests':int(d.physical_evaluations.sum()),
                 'scope':'Original marginal tester clocks and exclusive agent/planning/environment execution scope.'})
    d=s.read('results/LunarLander/run_metrics.csv');d=d[d.condition.eq('clean')&d.framework.eq('QD-Testing')]
    add('LunarLander',d,'invocation_seconds_observed_lower_bound',d.declared_execution_cap.iloc[0],
        'execution_seconds','physical_completed',d.common_eligible_episodes.eq(d.declared_execution_cap)&d.episode_timing_complete.eq(True),
        'Median includes recorded invocation lower bounds; per-test execution uses nine complete runs.')
    d=s.report('Cartpole','machine_readable/common/job_metrics.csv')
    for controller,profile in [('declared_mcts25','CartPole (MCTS)'),('historical_head','CartPole (policy head)')]:
        group=d[d.framework.eq('QD-Testing')&d.condition.eq('clean')&d.controller.eq(controller)]
        add(profile,group,'recorded_active_seconds_lower_bound',group.planned_cap.iloc[0],
            'recorded_execution_seconds','valid_common_episodes',scope='Recorded active tester clocks; execution time divided by all timed episodes.')
    d=s.report('Crafter','tables/tables/S14_cost_by_run.csv');d=d[d.framework.eq('QD-Testing')&d.condition.eq('clean')&d.stage.eq('production')]
    require(d.missing_execution_timer_records.eq(0).all(),'Incomplete Crafter execution timers')
    add('Crafter',d,'observed_invocation_seconds_lower_bound',d.charged_physical_executions.iloc[0],
        'observed_execution_call_seconds','measured_execution_calls',scope='Recorded invocation lower bounds and execution-call timers; reporting tails excluded.')
    d=s.report('Pendulum','full_precision/run_metrics.csv');d=d[d.framework.eq('QD-Testing')&d.condition.eq('clean')&d.stage.eq('testing')&d.execution_variant.eq('original_AB')&d.comparison_candidate.eq(True)]
    c=s.report('Pendulum','full_precision/recorded_store_costs.csv');c=c[c.framework.eq('QD-Testing')&c.condition.eq('clean')&c.stage.eq('testing')&c.kind.eq('unit')&c.comparison_candidate.eq(True)]
    d=d.merge(c[['store_id','closed_recorded_active_method_wall_seconds']],on='store_id',validate='one_to_one')
    add('Pendulum',d,'closed_recorded_active_method_wall_seconds',d.evaluation_episodes.iloc[0],
        'episode_wall_seconds_sum','evaluation_episodes',scope='Recorded closed method clocks; original A/B runtime mixture and omitted process tails remain qualified.')
    return pd.DataFrame(rows)


def table8(s,clean):
    rates=[]
    def add(profile,framework,label,value,unit):
        require(pd.notna(value) and 0<=value<=1,'Unavailable failure-type rate: '+profile+'/'+framework+'/'+label)
        rates.append({'profile':profile,'framework':framework,'failure_type':label,'mean_rate_pct':100*value,'calculation_unit':unit})
    d=s.read('results/Taxi/drive_episode_run_summary.csv');d=d[d.condition.eq('published')&d.framework.isin(COMMON['Taxi'])]
    for f,g in d.groupby('framework'):
        require(len(g)==10 and g.eligible_episodes.gt(0).all(),'Incomplete Taxi label cohort')
        for label in ['illegal_pickup','illegal_dropoff','timeout']:
            add('Taxi',f,label,float((g[label+'_count']/g.eligible_episodes).mean()),'mean of ten per-run label/eligible-episode fractions')
    d=s.read('results/FrozenLake/analysis/failure_types_by_run.csv');d=d[d.condition.eq('clean')&d.framework.isin(COMMON['FrozenLake'])]
    for (f,label),g in d.groupby(['framework','failure_type']):
        require(len(g)==10 and g.eligible_episodes.gt(0).all(),'Incomplete FrozenLake label cohort')
        add('FrozenLake',f,label,float((g.failed_episodes_of_type/g.eligible_episodes).mean()),'mean of ten per-run label/eligible-episode fractions')
    d=s.report('Connect4','tables/S17.csv');d=d[d.condition.eq('clean')&d.framework.isin(COMMON['Connect-4'])&d.symptom.isin(['loss','illegal_action'])]
    for r in d.itertuples(index=False):
        runs=clean[clean.profile.eq('Connect-4')&clean.framework.eq(r.framework)]
        require(len(runs)==10 and runs.episodes.nunique()==1 and runs.episodes.sum()==r.eligible_games,'Unequal Connect4 label denominators require per-run labels')
        add('Connect-4',r.framework,r.symptom,r.count/r.eligible_games,
            'equal within-framework episode denominators; pooled label fraction equals mean run fraction')
    d=s.read('results/LunarLander/failure_types.csv');d=d[d.condition.eq('clean')&d.framework.isin(COMMON['LunarLander'])&
        d.cohort.eq('common_full_reset')&d.policy_origin.eq('primary_subject')&d.comparison_stratum.eq('ordinary_task')&d.outcome_type.isin(['crash','out_of_bounds'])]
    d=d.groupby(['framework','tester_rep','outcome_type'],as_index=False).agg(numerator=('numerator','sum'),denominator=('denominator','sum'))
    for (f,label),g in d.groupby(['framework','outcome_type']):
        require(len(g)==10,'Incomplete LunarLander label cohort')
        add('LunarLander',f,label,float((g.numerator/g.denominator).mean()),'sum eligible roles within each run, then mean of ten run fractions')
    d=s.report('Cartpole','machine_readable/common/run_failure_labels.csv');d=d[d.condition.eq('clean')&d.framework.isin(COMMON['CartPole'])]
    for (controller,f,label),g in d.groupby(['controller','framework','failure_type']):
        profile='CartPole (MCTS)' if controller=='declared_mcts25' else 'CartPole (policy head)'
        require(len(g)==10,'Incomplete CartPole label cohort')
        add(profile,f,label,float((g['count']/g.valid_episodes).mean()),'mean of ten per-run label/eligible-episode fractions')
    d=s.report('Crafter','tables/tables/S17_observed_types_summary.csv');d=d[d.condition.eq('clean')&d.framework.isin(COMMON['Crafter'])&d.family.eq('primary_failure')]
    for r in d.itertuples(index=False):
        runs=clean[clean.profile.eq('Crafter')&clean.framework.eq(r.framework)]
        require(len(runs)==10 and runs.episodes.nunique()==1 and runs.episodes.sum()==r.eligible,'Unequal Crafter label denominators require per-run labels')
        add('Crafter',r.framework,r.label,r.count/r.eligible,'equal within-framework episode denominators; pooled label fraction equals mean run fraction')
    d=s.report('Pendulum','full_precision/run_metrics.csv');d=d[d.condition.eq('clean')&d.framework.isin(COMMON['Pendulum'])&d.stage.eq('testing')&d.execution_variant.eq('original_AB')&d.comparison_candidate.eq(True)]
    for f,g in d.groupby('framework'):
        label_counts=g.taxonomy_label_counts.map(lambda x:json.loads(x)['low_return'])
        require(label_counts.eq(g.failures).all(),'Pendulum low-return labels disagree with common failures')
        add('Pendulum',f,'low_return',float((label_counts/g.primary_eligible_episodes).mean()),'mean of ten per-run label/eligible-episode fractions')
    rates=pd.DataFrame(rates)
    out=rates.groupby(['profile','failure_type'],sort=False,as_index=False).agg(frameworks=('framework','nunique'),
        minimum_mean_rate_pct=('mean_rate_pct','min'),maximum_mean_rate_pct=('mean_rate_pct','max'))
    counts=out.groupby('profile').agg(defined_types=('failure_type','size'),observed_types=('maximum_mean_rate_pct',lambda x:int(x.gt(0).sum())))
    out=out.merge(counts,on='profile',validate='many_to_one')
    out['scope']='Rates use all eligible episodes, not only failing episodes; labels are observable types, not root-cause defects.'
    return out,rates


def table9(s):
    rows=[]
    def add(profile,change,measure,n,d,unit,scope):
        rows.append({'profile':profile,'change':change,'measure':measure,'numerator':int(n),
                     'denominator':int(d),'unit':unit,'scope':scope})
    d=s.read('results/Taxi/fault_observability_by_block.csv');d=d[d.condition.eq('model_transition_repeat')]
    require(d.saved_evidence_identity_verified.eq(True).all(),'Unverified Taxi fault block')
    for measure,n in [('Q_changed_training_repetitions',d.q_changed_from_clean.eq(True).sum()),
                      ('action_changed_training_repetitions',d.changed_greedy_states.gt(0).sum()),
                      ('new_reset_failure_training_repetitions',d.induced_failing_reset_state_count.gt(0).sum())]:
        add('Taxi','Repeated successor',measure,n,len(d),'training repetition','Verified saved block and standard-reset-state census evidence')
    d=s.read('results/FrozenLake/analysis/fault_panel_summary.csv');r=d[d.condition.eq('model_reward_01')].iloc[0]
    path=s.repo/'notebooks/support/frozenlake/DynaQ_FrozenLake_Source.zip'
    member='DynaQ_FrozenLake_Source/configs/dynaq_frozenlake/subject_resolution_v2.json'
    with zipfile.ZipFile(path) as archive:meta=json.loads(archive.read(member))
    s.rows.append({'source':str(path.relative_to(s.repo))+'!/'+member,'source_kind':'original_configuration','sha256':sha(path)})
    for measure,n in [('Q_changed_states',r.q_changed_state_count),('action_changed_states',len(json.loads(r.greedy_policy_changed_states)))]:
        add('FrozenLake','Stored reward',measure,n,meta['encoded_cells'],'encoded state',r.scope)
    d=s.read('results/Connect4/reporting/base/panel.csv');d['condition']=d.condition.map(json.loads);d['stage']=d.stage.map(json.loads)
    d=d[d.condition.eq('backup_player_sign')]
    for measure,stage in [('internal_changed_matched_tests','local_component_change'),('action_changed_matched_tests','tested_action_sequence_change'),('new_task_failures','new_observable_failure')]:
        r=d[d.stage.eq(stage)].iloc[0]
        add('Connect-4','Player sign in backup',measure,r.numerator,r.denominator,'fixed-panel matched test','Fixed heldout start/seed pairs; not framework sensitivity')
    d=s.read('results/LunarLander/fault_stages.csv');d=d[d.condition.eq('dynamics_latent_scale')&d.stage.eq('altered_latent_consumed')]
    add('LunarLander','Latent dynamics scaling','altered_latent_consumed_records',d.numerator.sum(min_count=1),d.denominator.sum(min_count=1),
        'component record','Pooled recorded probe counts across original scopes; not independent episode samples')
    d=s.report('Cartpole','machine_readable/fault/fault_validation_summary.csv');r=d[d.controller.eq('declared_mcts25')&d.condition.eq('dynamics_action_swap')].iloc[0]
    for measure,col in [('internal_changed_matched_tests','internal_changed'),('action_changed_matched_tests','action_changed_recorded'),('new_task_failures','new_failure')]:
        add('CartPole (MCTS)','Dynamics action swap',measure,r[col],r.pairs,'fixed-panel matched test','Fixed saved MCTS panel; not framework detection rate')
    d=s.report('Crafter','tables/tables/T4_component_validation.csv');r=d[d.condition.eq('rssm_memory_scale')].iloc[0]
    for measure,col in [('action_changed_matched_tests','action_sequence_changed'),('new_task_failures','induced_failures')]:
        add('Crafter','Recurrent memory scaling',measure,r[col],r.pairs,'fixed-panel matched test',r.scope)
    d=s.report('Pendulum','full_precision/independent_fixed_panel.csv');r=d[d.condition.eq('dyn_delta_0p9')].iloc[0]
    for measure,col in [('action_changed_matched_tests','action_sequence_changed'),('new_task_failures','new_failures')]:
        add('Pendulum','Dynamics increment scaling',measure,r[col],r.fixed_cases,'fixed-panel matched test','Independent fixed-input panel; distinct from selected framework validation cases')
    return pd.DataFrame(rows)


def table10(s):
    claims={'AdaStop':'frozen_policy_return_distributions_differ','QD-Testing':'qd_illegal_or_blocked_action',
            'MDPFuzz':'task_failure_in_generated_mutation','CureFuzz':'task_failure_in_generated_mutation',
            'pi-Fuzz':'pi_fuzz_policy_failure_with_reachable_success_witness'}
    d=s.read('results/Taxi/native_alarm_rates_by_run.csv')
    d=d[d.framework.isin(claims)&d.condition.isin(['model_reward_sign','planner_successor_min'])]
    d=d[d.apply(lambda r:r.native_claim==claims[r.framework],axis=1)]
    require((d.TP+d.FN).eq(d.positive_reference_cases).all(),'Native known-positive denominator differs')
    audit=None
    if s.analysis is not None:
        audit=s.read('', 'Taxi/native_truth_audit/adastop_reference_summary.csv')
        audit=audit[audit.framework.eq('AdaStop')&audit.condition.isin(['model_reward_sign','planner_successor_min'])]
        require(len(audit)==2 and not audit.condition.duplicated().any() and
                set(audit.condition)=={'model_reward_sign','planner_successor_min'},
                'Incomplete AdaStop saved-census reference audit')
        require(audit.framework.eq('AdaStop').all() and
                audit.reference_status.eq('recalculated_from_saved_exhaustive_censuses').all(),
                'AdaStop saved-census reference audit is unresolved')
        audit=audit.set_index('condition')
    rows=[]
    for (f,c),g in d.groupby(['framework','condition']):
        require(g.native_unit.nunique()==1 and g.native_claim.nunique()==1,'Mixed native decision units')
        row={'framework':f,'condition':c,'detections':int(g.TP.sum()),
                     'positive_resolved_checks':int(g.positive_reference_cases.sum()),'missed_positive_checks':int(g.FN.sum()),
                     'native_claim':g.native_claim.iloc[0],'native_unit':g.native_unit.iloc[0],
                     'reference_scope':'Source-recorded native positive references; counted only within the same claim and unit.',
                     'independent_reference_status':'not_independently_revalidated_in_compact_drive_export' if f=='AdaStop' else 'independent_reference_records_available'}
        if f=='AdaStop' and audit is not None:
            reference=audit.loc[c]
            require(reference.native_claim==row['native_claim'] and reference.native_unit==row['native_unit'],
                    'AdaStop audited native claim or unit differs')
            for field,source in [('detections','true_positives'),('positive_resolved_checks','positive_reference_cases'),
                                 ('missed_positive_checks','false_negatives')]:
                require(row[field]==reference[source],'AdaStop saved-census reference count differs: '+source)
            require(reference.resolved_checks==len(g),'AdaStop audited reference cohort differs')
            row['independent_reference_status']=reference.reference_status
            row['reference_scope']='Saved exhaustive default-reset return censuses compared again; no new policy, trajectory or full journal-chain replay.'
        rows.append(row)
    return pd.DataFrame(rows)


def table11(s):
    folder=s.repo/'results/Taxi/s85_inputs'
    states=defaultdict(set);counts=defaultdict(int)
    for path in sorted(folder.glob('selected_episodes_[0-9]*.csv')):
        s.rows.append({'source':str(path.relative_to(s.repo)),'source_kind':'saved_csv','sha256':sha(path)})
        for d in pd.read_csv(path,usecols=['framework','condition','run','start_state'],chunksize=100000):
            d=d[d.framework.isin(COMMON['Taxi'])&d.condition.isin(['clean','sham','model_reward_sign'])]
            require(d.start_state.notna().all(),'Missing Taxi selected-state identity')
            for key,g in d.groupby(['framework','condition','run']):
                states[key].update(g.start_state.astype(int));counts[key]+=len(g)
    record=[]
    for fw in COMMON['Taxi']:
        reps=sorted({rep for f,c,rep in states if f==fw and c=='clean'})
        require(len(reps)==10,'Missing Taxi input-selection repetitions')
        for rep in reps:
            a=states[(fw,'clean',rep)]
            for condition in ['sham','model_reward_sign']:
                b=states[(fw,condition,rep)]
                require(a and b and counts[(fw,'clean',rep)]==counts[(fw,condition,rep)],'Incomplete Taxi selected-input comparison')
                record.append({'framework':fw,'repetition':rep,'condition':condition,
                               'overlap_pct':100*len(a&b)/len(a|b),'other_only_states':len(b-a),
                               'clean_episodes':counts[(fw,'clean',rep)],'other_episodes':counts[(fw,condition,rep)]})
    record=pd.DataFrame(record)
    means=record.groupby(['framework','condition']).agg(overlap_pct=('overlap_pct','mean'),other_only_states=('other_only_states','mean'))
    matched=s.read('results/Taxi/drive_matched_run_summary.csv');matched=matched[matched.framework.isin(COMMON['Taxi'])&matched.condition.eq('model_reward_sign')]
    require(matched.evaluable.eq(True).all(),'Unresolved Taxi reward-sign matched evidence')
    rows=[]
    for fw,g in matched.groupby('framework'):
        require(len(g)==10,'Missing Taxi matched repetitions')
        rows.append({'framework':fw,'clean_sham_overlap_pct':means.loc[(fw,'sham'),'overlap_pct'],
                     'clean_injected_overlap_pct':means.loc[(fw,'model_reward_sign'),'overlap_pct'],
                     'injected_only_states_mean':means.loc[(fw,'model_reward_sign'),'other_only_states'],
                     'new_failures':int(g.new_failure_count.sum()),'matched_tests':int(g.validated_pairs.sum()),
                     'scope':'Jaccard overlap and distinct-state counts averaged over ten repetitions; matched new failures summed separately.'})
    return pd.DataFrame(rows),record


def validate(s,tables):
    targets=s.reference('manuscript_table_targets.csv')
    checks=[]
    for row in targets.itertuples(index=False):
        d=tables[row.table]
        key=json.loads(row.key)
        for name,value in key.items():d=d[d[name].eq(value)]
        if len(d)!=1:
            checks.append({'table':row.table,'key':row.key,'field':row.field,'status':'missing_or_repeated_output_key','expected':row.expected,'actual':np.nan})
            continue
        value=d.iloc[0][row.field];expected=row.expected
        if pd.isna(expected):ok=pd.isna(value)
        elif pd.isna(value):ok=False
        elif row.comparison=='exact':ok=float(value)==float(expected)
        else:
            method,digits=row.comparison.split(':');spec='.'+digits+('e' if method=='sci' else 'f')
            ok=format(float(value),spec)==format(float(expected),spec)
        checks.append({'table':row.table,'key':row.key,'field':row.field,'status':'match' if ok else 'differs_from_manuscript',
                       'expected':expected,'actual':value,'comparison':row.comparison})
    return pd.DataFrame(checks)


def reproduce(repo,output_dir,analysis_dir=None):
    s=Sources(repo,analysis_dir)
    output=Path(output_dir).resolve()
    require(not output.exists() or not any(output.iterdir()),'Use a new or empty table output directory')
    require(not output.is_relative_to(s.repo/'results') and not output.is_relative_to(s.repo/'notebooks'),'Output overlaps saved inputs')
    output.mkdir(parents=True,exist_ok=True)
    clean=common_runs(s)
    tables={3:table3(s,clean),5:table5(s),9:table9(s),10:table10(s)}
    tables[4],ttf=table4(s)
    tables[8],labels=table8(s,clean)
    tables[11],selection=table11(s)
    cost_scopes=s.read('results/Connect4/reporting/audit/cost_scope_audit.csv')
    cost_scopes=cost_scopes[cost_scopes.origin.eq('main')&cost_scopes.condition.eq('clean')&
        cost_scopes.framework.isin(['QD-Testing','Indago'])&
        cost_scopes.scope.isin(['orchestration_and_generation','agent_planning_environment_interaction'])]
    require(len(cost_scopes)==4,'Incomplete selected Connect4 cost scopes')
    cost_scopes.to_csv(output/'R67_Connect4_Cost_Scopes.csv',index=False)
    for number,d in tables.items():d.to_csv(output/FILES[number],index=False)
    ttf.to_csv(output/'table04_run_inputs.csv',index=False)
    labels.to_csv(output/'table08_framework_rates.csv',index=False)
    selection.to_csv(output/'table11_run_overlaps.csv',index=False)
    checks=validate(s,tables);checks.to_csv(output/'manuscript_table_checks.csv',index=False)
    pd.DataFrame(s.rows).drop_duplicates().to_csv(output/'sources.csv',index=False)
    failures=checks[checks.status.ne('match')]
    adastop_status=tables[10].loc[tables[10].framework.eq('AdaStop'),'independent_reference_status'].unique()
    require(len(adastop_status)==1,'Mixed AdaStop reference-audit statuses')
    limits=['This route checks selected final manuscript table values. Supplementary bootstrap variation and caller provenance are documented separately in notebooks/support/replication/bootstrap_variation.md. It does not establish fresh raw-trajectory verification.']
    if adastop_status[0]!='recalculated_from_saved_exhaustive_censuses':
        limits.append('Table 10 AdaStop counts reproduce source-recorded native references. Run the Taxi native-truth audit and supply --analysis-dir to validate them against saved exhaustive reference censuses.')
    receipt={'status':'matched_final_manuscript_tables_with_source_qualifications' if failures.empty else 'generated_with_final_table_mismatches',
             'tables':sorted(tables),'reference_cells_checked':len(checks),'matching_cells':int(checks.status.eq('match').sum()),
             'mismatched_or_unavailable_cells':len(failures),'table_rows':{str(k):len(v) for k,v in tables.items()},
             'inference_recomputed':False,'statistical_scope':'Table 3 preserves original recalculated tests and multiplicity families; no new test is introduced.',
             'new_experiments':False,'table10_adastop_reference_status':adastop_status[0],'source_limits':limits}
    (output/'validation.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--analysis-dir',type=Path)
    print(json.dumps(reproduce(**vars(parser.parse_args())),indent=2))
