"""Versioned, reporting-only revision of already saved Connect Four evidence.

Inputs are byte-pinned publication objects and completed amendment handoffs.
The original raw-index audit, experiments, policies and learning are NOT rerun.
The old snapshot is preserved separately. Supported descriptive STARLA views
are replaced and the original eligible inferential families are recomputed from
saved independent tester runs; old STARLA inference is never carried forward.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import shutil
import statistics

from amendments import load_amendments
from analysis_closure import complete_saved_analysis
from editorial_content import research_question_contract, rq_findings
from figures import build_figures
from report_io import CONDITIONS, ORDER, safe_relative, sha256, write_csv, write_json
from reports import build_reports
from saved_observations import load_observations

VERSION = 'connect4_seven_rq_reporting_revision_v3_saved_observations'
CODE_ROOT = Path(__file__).resolve().parent
HISTORY = 'Original 2026-11-18 export; not updated STARLA-v2 inference'
CURRENT = 'STARLA selector-v2; original STARLA observations superseded, not pooled'


def require(test, message):
    if not test: raise ValueError(message)


def checked_bytes(root, record):
    relative = safe_relative(record['path'])
    root = Path(root)
    require(not any(p.is_symlink() for p in [root,*root.parents]),'Symlink input root rejected')
    root = root.resolve(strict=True)
    path = root.joinpath(*relative.parts)
    for parent in [path, *path.parents]:
        if parent == root: break
        require(not parent.is_symlink(), 'Symlink input rejected: ' + str(parent))
    require(path.is_file(), 'Missing reviewed input: ' + str(path))
    require(path.stat().st_size == record['bytes'], 'Input size changed: ' + str(path))
    require(record['bytes'] <= 12 * 1024 * 1024, 'Unexpectedly large reporting input')
    raw = path.read_bytes()
    import hashlib
    require(len(raw) == record['bytes'] and hashlib.sha256(raw).hexdigest() == record['sha256'],
            'Input checksum changed: ' + str(path))
    return raw


def load_base(base_publication_dir):
    contract = json.loads((CODE_ROOT / 'revision_input_manifest.json').read_text(encoding='utf-8'))
    values = {}
    for rec in contract['base_publication']:
        values[rec['path']] = checked_bytes(base_publication_dir, rec)
    data = json.loads(values['publication_data.json'])
    tables = json.loads(values['tables/publication_tables.json'])
    require(data['source_tables'] == tables, 'Saved table object and publication data differ')
    require(data['receipt']['campaign_id'] == contract['original_campaign_id'], 'Wrong campaign')
    require(len(tables) == 28 and len({t['id'] for t in tables}) == 28, 'Wrong original table set')
    receipts = {}
    receipt_root = Path(base_publication_dir).parent / 'receipts'
    for key, rec in contract.get('receipts', {}).items():
        receipts[key] = json.loads(checked_bytes(receipt_root, {**rec, 'path': rec['filename']}))
    require(receipts['audit_return']['raw_prefix']['status'] == 'verified_selected_prefix_bytes',
            'Saved raw-prefix receipt did not pass')
    require(receipts['checkpoint']['status'] == 'verified_bytes' and
            receipts['checkpoint']['actual_sha256'] == receipts['checkpoint']['expected_sha256'],
            'Saved checkpoint receipt did not pass')
    require(receipts['audit_return']['report_result']['backend_result']['manifest'].endswith(
        'reports_run_20261121T005849419054Z/publication/publication_manifest.json'), 'Wrong report receipt')
    return data, tables, values, receipts, contract


def set_rows(table, rows, *, display=None, columns=None, note=None, title=None):
    table['rows'] = copy.deepcopy(rows)
    table['display_rows'] = copy.deepcopy(rows if display is None else display)
    if columns is not None: table['columns'] = [{'key': k, 'label': v} for k, v in columns]
    if note is not None: table['notes'] = note
    if title is not None: table['title'] = title


def replace_framework(rows, framework, replacements):
    """Preserve existing order and keys; never append another observation cohort."""
    new = {(r.get('condition'), r.get('symptom')): r for r in replacements}
    result = []
    used = set()
    for row in rows:
        if row.get('framework') != framework:
            result.append(copy.deepcopy(row)); continue
        key = (row.get('condition'), row.get('symptom'))
        require(key in new and key not in used, 'Nonmatching replacement row: ' + str(key))
        result.append(copy.deepcopy(new[key])); used.add(key)
    require(used == set(new), 'Unconsumed replacement rows')
    return result


def revise_data(base_data, base_tables, amendments, receipts):
    data, tables = copy.deepcopy(base_data), copy.deepcopy(base_tables)
    tm = {t['id']: t for t in tables}
    starla = amendments['starla']; native = amendments['native_closure']; mu = amendments['muprl']
    for table in tables:
        table['original_details'] = table.get('details', [])
        table['details'] = []
        table['evidence_version'] = 'original_export_unless_explicitly_amended'
        table['reporting_revision'] = VERSION
    common = []
    for r in starla['common_summaries']:
        common.append({**r, 'n_complete_runs': r['n'], 'selected_jobs': r['n'],
            'physical_min': 500, 'physical_max': 500, 'metric_status': 'available',
            'ci_lower': None, 'ci_upper': None,
            'ci_reason': 'Not recomputed in this descriptive amendment; sample SD is reported.',
            'reason': 'Completed selector-v2 runs; saved summary/ordered fitness reconciliation, not fresh raw-trace replay.',
            'evidence_version': CURRENT})
    data['common'] = replace_framework(data['common'], 'STARLA', common)
    matched = []
    for r in starla['matched_summaries']:
        runs = [v for v in starla['matched_per_run'] if v['condition'] == r['condition']]
        matched.append({'framework': 'STARLA', 'condition': r['condition'],
            'eligible_runs': r['n'], 'retained_partial_runs': 0,
            'runs_with_induced': sum(v['induced_task_failures'] > 0 for v in runs),
            'matched_pairs': r['pairs'], 'induced_failures': r['induced_task_failures'],
            'inherited_failures': r['inherited_task_failures'], 'unresolved_pairs': 0,
            'status': 'available_recorded_verdicts',
            'reason': 'Selector-v2 counterpart classifications recomputed from saved verdicts; no independent paired trajectory replay.',
            'evidence_version': CURRENT})
    data['matched_summary'] = replace_framework(data['matched_summary'], 'STARLA', matched)
    old_symptoms = {r['symptom'] for r in data['symptoms']}
    symptoms = [{**r, 'framework': 'STARLA', 'evidence_version': CURRENT,
                 'reason': ('Recorded fault-verdict labels; not fresh episode replay.' if r['count'] is not None
                            else 'Corrected clean/sham label evidence absent; historical labels are not substituted.')}
                for r in starla['symptoms'] if r['symptom'] in old_symptoms]
    data['symptoms'] = replace_framework(data['symptoms'], 'STARLA', symptoms)
    for row in data['ttf_summary']:
        if row['framework'] == 'STARLA':
            row.update(jobs=50, event_observed=50, right_censored=0, unavailable=0,
                timed_events=0, clock_missing_on_event=50,
                median_event_execution=statistics.median(r['TTF_execution_index'] for r in starla['per_run']),
                native_alarm_clock='Not a detector alarm; elapsed event clock unavailable in the v2 review ZIP.',
                evidence_version=CURRENT)
    for row in data['timing_coverage']:
        if row['framework'] == 'STARLA':
            row.update(jobs=50 if row['cohort'] == 'main' else 0, complete_timers=None,
                reason='V2 observed lower-bound work segments are present, but comparable full-timer coverage is not certified.',
                evidence_version=CURRENT)

    # Retain the original receipt as historical, rather than inventing one merged campaign.
    for row in tm['T1']['rows']:
        if row['item'] in {'Selected jobs', 'Complete / inconclusive jobs', 'Indexed physical executions', 'Selected saved traces replayed'}:
            row['item'] = 'Original snapshot: ' + row['item'].lower()
        if row['item'] == 'Raw commit / checkpoint bytes':
            row.update(value='Selected raw prefixes and original checkpoint: saved 00 byte checks passed',
                       status='saved_receipts_verified_here; raw_checks_not_repeated')
    tm['T1']['rows'].extend([
        {'item': 'Current STARLA descriptive cohort', 'value': '50 complete selector-v2 jobs; 25,000 primary games',
         'status': 'separate_release_replaces_original_STARLA_views'},
        {'item': 'Returned full archive', 'value': 'Incomplete: 20,808 reusable-asset metadata files not recovered',
         'status': 'not_a_dependency_of_this_saved-report_revision; provenance_limit_remains'},
    ])
    set_rows(tm['T1'], tm['T1']['rows'], note='One agent-task contribution. Original-snapshot counts remain historical; later STARLA-v2 and native-verification records are not added to them as one campaign. Byte checks do not certify native scientific validity.')
    for row in tm['T3']['rows']:
        if row['framework'] == 'STARLA':
            row.update(complete=50, inconclusive=0, common='50 v2 jobs with common games',
                scope='corrected selector-v2; task-specific bounded adaptation', evidence_version=CURRENT)
    set_rows(tm['T3'], tm['T3']['rows'], note='All 18 framework slots remain. The six common-endpoint implementations are selected by endpoint/budget compatibility, not result rank. STARLA is selector-v2; other method variants remain as evaluated. This is not an 18-way ranking. A completed workflow need not yield a conclusive native decision.')
    for row in tm['T5']['rows']:
        if row['metric'] == 'Common FR':
            row['limit'] = 'Not native-alarm accuracy. Selected original traces were replay-checked in the prior audit; this revision reconciles saved summaries/v2 verdicts without new replay.'
        if row['metric'] == 'Statistical unit':
            row['limit'] += ' Historical STARLA-dependent hypothesis families are not tests of the replacement v2 cohort.'
    set_rows(tm['T5'], tm['T5']['rows'])

    # Current mechanism statements, leaving original settings in the archived snapshot.
    current_notes = {
        'STARLA': ('Corrected nondominated selector-v2 with 128 initial and 372 guided primary games per job; task-specific abstraction/RF feedback.',
                   '50 completed jobs, sharing inherited condition-specific calibration. 47/50 guided probability sequences are constant; 18,567/18,600 guided episodes have all-zero abstraction features. High common FR does not establish useful classifier guidance or full author-artifact equivalence.'),
        'MDPMorph': ('MR4/MR5 repeat the same start and complete keyed random tape with tolerance 1e-10.',
                     '12,500 same-state/same-random-tape pairs had zero recorded violations. Changing the seed changes actions in 1/12 premise cases and policy vectors in 9/12; state-only determinism is not established. The tolerance is domain-specified, not trained. Omitted relations remain not evaluated; systematic repeatable defects can pass.'),
        'CUSUM-RL': ('The base saved procedure and later Q-function-change feasibility check have separate evidence identities.',
                     'Later declared representation/splits/budget: 20 datasets, 120 attempted fits, no identified fit or available native decision. This is inconclusive feasibility, not zero native fault detection; author-core equivalence remains unestablished. Changed opponents do not establish the target Q* alternative.'),
        'μPRL': ('Saved trained original/mutant calibration and paper-profile filtering; downstream generator gate remains blocked.',
                 'Five matched training blocks and two mutation configurations yield ten calibration comparisons, zero native calibration alarms and no retained configuration. Generator adequacy, mutation scores and sensitivity are unmeasured, not zero. Likely-equivalent is a filter category, not proved equivalence. SDF affects training under the common evaluation discount 1.0.'),
    }
    for f in data['fidelity']:
        fw = f['framework']
        if fw in current_notes:
            f['historical_prior_interpretation'] = {
                'scope':'Original source audit only; superseded wherever the current mechanism/adaptation notes differ.',
                'package_prior_evidence_record':f.pop('package_prior_evidence_record',None),
                'implemented_variant':f.get('implemented_variant'),
                'native_evidence':f.get('native_evidence'),
                'completion_evidence':f.get('completion_evidence')}
            mechanism, note = current_notes[fw]
            f['implemented_procedure'] = mechanism
            f['adaptations'] = note
            f['limitations'] = [note, 'Original source/settings and later verification are versioned; no new experiment is performed for this report.']
            f['claim_boundary'] = note
            f['evidence_level'] = 'saved_original_evidence_plus_explicit_later_verification'
            f['completion_evidence'] = 'See native verification summary and versioned amendment JSON; not automatic native-method success.'
            if fw == 'STARLA':
                f['fidelity_class']='corrected_selector_v2_bounded_task_adaptation'
                f['implemented_variant']='STARLA_MOSA_selector_v2; fixed inherited calibration; not unchanged author artifact'
                f['settings'] = {'effective_constructor_config_reconstructed_from_saved_config': starla.get('executed_config', {}).get('methods', {}).get('STARLA', {}),
                    'observed_method_overrides': {'reporting_variant': 'STARLA_selector_v2', 'calibration_scope': 'inherited shared corpus; not independent retraining'}}
                f['source_refs'] = ['connect4_starla_selector_v2_report.zip: STARLA_EXECUTED_CONFIG.json; PROTOCOL_FROZEN.json source_code/files; STARLA_MANIFEST.json source']
            if fw == 'μPRL':
                f['limitations'].append('Dormant generator-design differences remain: the original uniform weak suite is not the native quality-ranked weak generator, and the original-label strong predictor is not a per-mutant predictor. QOC, independent strong-search wiring, non-singleton selection and sensitivity edge cases remain unresolved. The later audit blocks generator execution rather than validating these components.')
            f['native_evidence'] = 'See protocol/reporting_amendments.json for the current verification scope.'
    fmap = {f['framework']: f for f in data['fidelity']}
    for row in tm['T3']['rows']:
        if row['framework'] in current_notes:
            row['limitation']=fmap[row['framework']]['adaptations']
            row['native_unit']=fmap[row['framework']]['native_unit']
            row['fidelity_status']='original_execution_plus_versioned_verification; no full-author equivalence certification'
    set_rows(tm['T3'],tm['T3']['rows'])
    for row in tm['S1']['rows']:
        if row['framework'] in current_notes:
            f = fmap[row['framework']]
            row.update(procedure=f['implemented_procedure'], adaptation=f['adaptations'], limitations=f['limitations'],
                       settings=f['settings'], source_refs=f['source_refs'],fidelity=f['fidelity_class'])
    set_rows(tm['S1'], tm['S1']['rows'])

    for row in tm['S2']['rows']:
        if row['framework'] == 'STARLA':
            row.update(planned_jobs=50, completed_jobs=50, inconclusive_jobs=0,
                       physical_executions=25000, common_eligible_games=25000, physical_min=500, physical_max=500,
                       interpretation='V2 primary tester games only; counterpart/calibration work is separate.', evidence_version=CURRENT)
    set_rows(tm['S2'], tm['S2']['rows'], note='Current primary procedure views: original export for other frameworks; selector-v2 replaces original STARLA rows. Its 25,000 primary games exclude 13,873 new counterpart games, 1,127 cached lookups and 1,280 inherited calibration games; those work scopes remain separate. Do not sum rows into an independently verified new campaign receipt.')
    for row in data['common']:
        row['mean_sd_display'] = (f"{row['mean_fr']:.4f} +/- {row['sd_fr']:.4f}" if row.get('mean_fr') is not None and row.get('sd_fr') is not None else 'Unavailable')
        row['interval_display'] = (f"[{row['ci_lower']:.4f}, {row['ci_upper']:.4f}]" if row.get('ci_lower') is not None else 'Unavailable')
    set_rows(tm['S3'], data['common'], columns=[('framework','Framework'),('condition','Condition'),('n_complete_runs','Runs'),('mean_sd_display','Mean FR +/- SD'),('interval_display','95% interval'),('metric_status','Status')],
             note='Unweighted complete-run FR with sample SD. Original pointwise intervals are retained for unchanged cohorts; STARLA-v2 intervals are not recomputed in this descriptive amendment (not zero uncertainty). STARLA uses corrected v2 only. Separate native-role rows below retain their original roles and denominators, not common FR or native accuracy.')
    set_rows(tm['S4'], data['matched_summary'], note='Recorded matched behavioral exposure, not native fault-detection recall. STARLA uses v2 counterpart verdicts only; other rows retain original audited summaries. Underlying paired trajectories and RNG coupling are not independently replay-verified by this reporting step. Inherited failures are separate from newly induced failures.')

    # S5-S7 retain their original native-event ledger, with an explicit new interpretation panel.
    for tid in ['S5','S6','S7']:
        tm[tid]['title'] = 'Original-snapshot ledger: ' + tm[tid]['title'][0].lower() + tm[tid]['title'][1:]
        tm[tid]['notes'] = 'Historical original-export records only; not a recalculated current native score. Later MDPMorph, CUSUM-RL and μPRL verification is presented in the Native verification amendment section and protocol/reporting_amendments.json. Original STARLA records here are superseded for current STARLA conclusions. ' + tm[tid]['notes']
        tm[tid]['evidence_version'] = HISTORY
    relation_rows = [{'relation': r['relation'], 'audit_classification': r['status'],
                     'interpretation': r['reason']} for r in native['mdpmorph']['relations']]
    set_rows(tm['S8'], relation_rows, note='MR4/MR5 are coupled repeatability only. Other relations were not evaluated under this reachable-board interface and its stated premises; that is not a universal inapplicability claim. Domain tolerance 1e-10 was not fitted using the author threshold-training workflow.')
    for r in tm['S9']['rows']:
        r['threshold_basis'] = 'domain-specified same-state/full-random-tape repeatability; not state-only determinism'
    set_rows(tm['S9'], tm['S9']['rows'], note='Each pair contributes to MR4 and MR5; do not add relation checks as independent pairs. Later saved-premise verification corroborates 12,500 pairs with zero violations, not an additional 12,500 pairs. Different random tapes changed actions in 1/12 and policy vectors in 9/12 premise cases. Systematic repeatable defects can pass.')

    for tid in ['S11','S12']:
        tm[tid]['title'] = 'Historical audit only: ' + tm[tid]['title'][0].lower() + tm[tid]['title'][1:]
        tm[tid]['status'] = 'historical_not_current_STARLA_v2_inference'
        tm[tid]['evidence_version'] = HISTORY
        tm[tid]['notes'] = ('These original recorded hypothesis families include superseded STARLA data. Their arithmetic is retained for audit, '
            'but no p-value, Holm rejection count or omnibus result here is reported as an inference about the updated cohort. '
            'The v2 amendment is descriptive. Repetition-level SD in S3 addresses RQ5; these counts do not measure stability. '
            'No new hypothesis family is selected or recomputed in this reporting-only revision.')
    set_rows(tm['S13'], data['ttf_summary'], columns=[('framework','Framework'),('jobs','Jobs'),('event_observed','Event'),('right_censored','Censored'),('unavailable','Unavailable'),('median_event_execution','Median event index'),('timed_events','Timed events')],
        note='Median execution index is among observed common-failure events, not a survival-adjusted estimate. STARLA-v2 has 50 observed events with recorded order but no eligible elapsed TTF clock in the review ZIP; 0 timed events means 50 clocks unavailable, not zero elapsed time. No-common-endpoint jobs remain unavailable, not censored. Original initialization-only STARLA observations are not pooled.')

    # Cost ledgers remain separated because old aggregate rows include superseded work.
    old_cost = [{**r, 'origin': 'Original export / ' + r['origin'], 'evidence_version': HISTORY} for r in tm['S14']['rows']]
    new_cost = []
    for r in starla['cost_summaries']:
        for key,value in r.items():
            if key.startswith('exclusive:'):
                new_cost.append({'origin': 'STARLA-v2 / ' + r['condition'], 'scope': key.split(':',1)[1],
                    'observed_seconds': value, 'segments': r.get('exclusive_scope_segment_counts',{}).get(key.split(':',1)[1]), 'evidence_version': CURRENT,
                    'measurement_status': 'observed_lower_bound', 'additivity': 'exclusive categories; not calendar duration'})
    set_rows(tm['S14'], old_cost + new_cost, note='Separate versioned work ledgers, not one current total. Original-export sums include original STARLA work and are retained historically; v2 exclusive scopes are shown separately. Do not add parent/nested times or cached inherited calibration twice. Sums across concurrent jobs are not makespan. Observed lower bounds and different hardware prevent a speed ranking.')
    tm['S15']['title'] = 'Original timing gaps and current amendment limits'
    tm['S15']['notes'] += ' Listed original STARLA gaps are historical, not v2 failures. V2 cost segments are observed lower bounds; its per-episode elapsed discovery clocks are unavailable. No tail is imputed.'
    prefixes = [r for r in tm['S16']['rows'] if r['framework'] != 'STARLA']
    for r in starla['prefix_summaries']:
        if r['executed_cases_per_run'] not in {300,500}: continue
        b = r['executed_cases_per_run']; available = r['status'] == 'available_recorded_failure_proxy'
        n = r['common_failure_count_stats']['n'] if available else 0
        prefixes.append({'framework':'STARLA','condition':r['condition'],'prefix_N':b,'selected_jobs':10,
            'prefix_reached':n if available else None,'common_observed_runs':n if available else None,
            'mean_prefix_fr':r['total_common_failures']/r['eligible_cases'] if available else None,
            'status':r['status'],'reason':'V2 ordered native fitness common-failure indicator reconciles with each saved full-run total and first failure. Not independent raw-trace replay.',
            'evidence_version':CURRENT})
    set_rows(tm['S16'], prefixes, note='Only the recorded 300/500 execution prefixes are displayed. Each is a view of the same stream, not a new trial. STARLA-v2 prefix failures use its ordered terminal loss-or-illegal fitness indicator, checked against each saved full-run failure count and first index; no independent episode-trace replay or elapsed-time reconstruction is claimed.')
    sym_display = [r for r in data['symptoms'] if r['framework'] in ORDER[:6] and r['condition'] in ['clean',*CONDITIONS[2:]] and r['symptom'] in {'loss','immediate_blunder','missed_immediate_block','missed_immediate_win'}]
    set_rows(tm['S17'], data['symptoms'], display=sym_display, note='Overlapping observable labels, not underlying defects. Denominators are common-eligible games. STARLA-v2 fault-condition labels come from explicit saved counterpart verdicts; all corrected clean/sham labels are unavailable in the review ZIP, including the loss-type label. Common failure totals alone cannot distinguish terminal loss from illegal action. Historical STARLA symptom counts are not substituted.')
    for column in tm['S17']['columns']:
        if column['key'] == 'count':
            column['label'] = 'Count'
    mu_rows = [{'configuration':r['configuration_id'], 'blocks':r['matched_calibration_pairs'],
                'eligible':r['filter_eligible_pairs'],'alarms':r['native_alarms'],'retained':r['retained'],
                'generator':r['generator_adequacy'],'selection':r['selection']} for r in mu['configurations']]
    set_rows(tm['S18'], mu_rows, columns=[('configuration','Mutation'),('blocks','Matched blocks'),('eligible','Filter-eligible'),('alarms','Calibration alarms'),('retained','Retained'),('generator','Generator adequacy')],
        note='The later retry verifies 15 saved assets and 5,120 case-arm records for calibration/filtering. SDF excludes four weaker-original pairs under the specified paper profile; NEI retains five eligible comparisons. Neither mutation configuration passes filtering. Likely-equivalent is not proven equivalence. An empty retained set leaves mutation scores, sensitivity and downstream generator adequacy unmeasured, not zero.')
    pending=[]
    for r in tm['S19']['rows']:
        r=copy.deepcopy(r)
        if r['item']=='STARLA single-class initializations':
            r.update(item='Original STARLA initialization outcomes',status='superseded_for_current_STARLA_views',
                reason='Four old inconclusive initializations remain historical. Selector-v2 completed all 50 jobs; this report did not perform that rerun.')
        elif r['item']=='Full raw provenance / checkpoint bytes':
            r.update(item='Selected raw byte checks / complete archive', status='partial_archival_verification',
                reason='Saved 00 receipts record selected-prefix and original-checkpoint byte verification. The returned archive remains incomplete; 20,808 reusable-asset metadata files were not recovered. Full paired-trajectory/native truth provenance is not certified.')
        elif r['item']=='Controlled model-free RL versus MBRL':
            r.update(status='outside_the_seven_RQs',reason='Not part of the requested revised design; no new controlled model-free comparison is required or implied by this report.')
        elif r['item']=='Additional MDPMorph relations / GMBT repair':
            pending.extend([{'item':'Additional MDPMorph relations','status':'not_evaluated','reason':'The declared MR4/MR5 subset is retained; no new relation is introduced.'},
                {'item':'Further GMBT changes','status':'not_performed','reason':'Retain the actually evaluated Connect Four score-function correction variant, not Taxi\'s detached-guidance implementation.'}]);continue
        elif r['item']=='Common oracle rule sensitivity':
            r.update(status='original_snapshot_only',reason='Historical saved-outcome sensitivity remains in the original audit. It is not recomputed for the replacement STARLA-v2 cohort or claimed as a combined revised result.')
        pending.append(r)
    pending.append({'item':'Updated cohort significance comparisons','status':'not_recomputed','reason':'Original STARLA-dependent families are historical only. Current descriptive means, SD and observed-index summaries are reported without carrying those significance claims forward.'})
    set_rows(tm['S19'], pending)
    for r in tm['S20']['rows']:
        if r['identity']=='Original source checkpoint':
            r['verification']='Saved 00 receipt records matching actual/expected bytes; not repeated or deserialized here.'
        if r['identity']=='Correction lineage':
            r['value']='Original evidence preserved; supported STARLA-v2 descriptive views replace historical STARLA; later native-verification interpretation is versioned separately.'
            r['verification']='Reporting-only saved-record reconciliation; no raw-index rerun, policy execution or new statistical family.'
    tm['S20']['rows'].extend([{'identity':k+' amendment ZIP','value':v['archive_sha256'],
                             'verification':'Exact uploaded handoff bytes checked; not full raw trajectory or author-equivalence certification'}
                            for k,v in amendments['provenance'].items()])
    set_rows(tm['S20'], tm['S20']['rows'])
    environments = [r for r in tm['S21']['rows'] if r['scope'] != 'reporting current']
    environments.append({'scope':'STARLA selector-v2 recorded','device':'NVIDIA A100 (see saved software environment)',
        'python':starla.get('software_environment',{}).get('python','See amendment metadata'),
        'packages':starla.get('software_environment',{}).get('packages',{}),
        'note':'Separate cohort hardware; not used as an uncontrolled speed comparison.'})
    environments.append({'scope':'This reporting revision','device':'CPU data processing; no policy execution',
        'python':platform.python_version(),'packages':{p:importlib.metadata.version(p) for p in ['numpy','scipy','pandas','matplotlib','reportlab','pypdf','Pillow']},
        'note':'Rendering and saved-data statistical/oracle reconciliation only; no new games.'})
    set_rows(tm['S21'], environments)
    tm['S22']['title']='Original analysis-export inventory (historical contract)'
    tm['S22']['notes'] += ' This is the original raw-export schema inventory, not a claim all raw files are in this reporting package. Current input and output manifests are supplied separately.'
    tm['S23']['notes'] += ' Original STARLA-specific settings are historical; corrected v2 settings appear in S1 and protocol/reporting_amendments.json. The fixed MuZero subject is not retrained by this revision.'
    for r in tm['S23']['rows']:
        if 'STARLA' in json.dumps(r,ensure_ascii=False):
            r['section']='Historical STARLA setting / ' + str(r.get('section',''))

    data['revision'] = {
        'version':VERSION,'date':'2026-11-21','scope':'Reporting revision of saved evidence; no new experiments or framework adaptations',
        'original_snapshot':{'jobs':base_data['receipt']['selected_jobs'],'statuses':base_data['receipt']['status_counts'],
                             'physical_executions':base_data['numeric']['index']['episode_index_rows']},
        'starla_policy':'Replace only supported descriptive views; original cohort is archived and never pooled.',
        'statistical_policy':'Historical families remain audit records only; no inference about v2 is carried forward.',
        'archive_status':'Incomplete returned raw archive: 20,808 reusable-asset metadata files not recovered; no dependency for this saved-report calculation.',
        'verification_scope':'Hash-pinned saved publication objects and amendment records; no repeat raw-index reconstruction or policy replay.',
        'native_amendments':[
            {'framework':'MDPMorph','unit':f"{native['mdpmorph']['pairs']:,} coupled MR4/MR5 pairs",'outcome':f"{native['mdpmorph']['pair_violations']:,} observed pair violations",
             'interpretation':'Restricted same-state/full-random-tape repeatability; not general correctness or full-method effectiveness.'},
            {'framework':'CUSUM-RL','unit':f"{native['cusum']['datasets']} datasets / {native['cusum']['fits']} attempted fits",'outcome':f"{native['cusum']['valid_native_decisions']} valid native decisions; inconclusive",
             'interpretation':'104 support/rank failures, 14 nonconvergences and 2 nonfinite fits. Native effectiveness and false-positive rate unavailable, not zero.'},
            {'framework':'μPRL','unit':f"{mu['calibration_pairs']} calibration comparisons / {len(mu['configurations'])} configurations",'outcome':f"{mu['native_calibration_alarms']} calibration alarms; {mu['retained_configurations']} retained configurations",
             'interpretation':'Calibration/filtering verified in the later retry; downstream generator adequacy unmeasured, not zero.'},
        ],
        'rq_contract':research_question_contract(),
    }
    data['revision']['selector_degeneracy']=copy.deepcopy(starla['selector_degeneracy'])
    data['evidence_scope_by_key']={
        **{k:'Historical original-export evidence only; not recomputed or newly certified by this revision.' for k in
           ['receipt','numeric','independent_audit','statistics_families','native_summary','native_roles','cost_totals','gaps','analysis_protocol']},
        **{k:'Original unchanged frameworks plus explicitly replaced STARLA-v2 descriptive rows; not a single new campaign.' for k in
           ['common','matched_summary','symptoms','ttf_summary','timing_coverage']},
        'panel':'Unchanged held-out fixed panel; not replaced by tester-specific counterpart observations.',
        'fidelity':'Current scoped interpretation; historical prior blocks explicitly marked.',
        'source_tables':'Current version-labelled presentation tables, including explicitly historical audit-only tables.',
        'reporting_runtime':'Original report-generation runtime; this revision runtime is in S21.',
    }
    data['source_tables'] = tables
    data['rq_findings'] = rq_findings(data,amendments)
    for result in data['rq_findings']:
        if result['id']=='RQ2': result['findings'].append('Counts combine version-labelled current views, not one newly executed campaign. STARLA-v2 elapsed discovery clocks remain unavailable despite completed games.')
        if result['id']=='RQ4': result['findings'].append('S14 retains the original aggregate cost ledger separately because it includes superseded STARLA work; it is not added to the v2 ledger as a current method comparison.')
        if result['id']=='RQ6': result['findings'].append('Corrected STARLA clean/sham tactical labels are unavailable. Its fault-condition labels are saved-verdict reconstructions, not independent raw-trace replay.')
    return data, tables


def validate_revision(base, data, tables, amendments):
    checks=[]
    unchanged=[r for r in base['common'] if r['framework']!='STARLA']
    current=[r for r in data['common'] if r['framework']!='STARLA']
    for old,new in zip(unchanged,current):
        require(all(new[k]==v for k,v in old.items()),'Unchanged framework common value was modified')
    checks.append('All non-STARLA original common-outcome values preserved')
    for name in ['matched_summary','symptoms']:
        require([r for r in base[name] if r['framework']!='STARLA']==[r for r in data[name] if r['framework']!='STARLA'], 'Unchanged rows modified: '+name)
    require(data['panel']==base['panel'],'Held-out fault panel changed')
    rows=[r for r in data['common'] if r['framework']=='STARLA']
    require(len(rows)==5 and all(r['n_complete_runs']==10 and r['eligible_games']==5000 for r in rows),'Incorrect v2 support')
    require(sum(r['failures'] for r in rows)==sum(r['task_failures'] for r in amendments['starla']['per_run']), 'V2 failure totals differ')
    symptom_rows=[r for r in data['symptoms'] if r['framework']=='STARLA' and r['condition'] in {'clean','sham'}]
    if data.get('starla_observation_recovery'):
        require(len(symptom_rows)==10 and all(r['count'] is not None and r['eligible_games']==5000 for r in symptom_rows),
                'Recovered primary symptom support differs')
        clock_row=next(r for r in data['ttf_summary'] if r['framework']=='STARLA')
        require((clock_row['timed_events'],clock_row['clock_missing_on_event'])==(50,0), 'Recovered clock support differs')
        require(all(r['complete_timers'] is None for r in data['timing_coverage'] if r['framework']=='STARLA'),
                'First-failure clocks must not certify full cost-timer coverage')
        require(data['saved_oracle_sensitivity']['closure_summary']['loss_only_unavailable_run_rows']==0,
                'Recovered separate outcome flags not reflected in oracle analysis')
    else:
        require(all(r['count'] is None for r in symptom_rows), 'Unknown current symptom labels coerced to numbers')
    require(amendments['native_closure']['cusum']['native_effectiveness'] is None,'CUSUM inconclusive became zero')
    require(amendments['muprl']['mutation_scores'] is None and amendments['muprl']['generator_effectiveness_measured'] is False, 'Unmeasured generator adequacy became a score')
    require([q['id'] for q in data['rq_findings']]==[f'RQ{i}' for i in range(1,8)],'RQ coverage differs')
    require(all(next(t for t in tables if t['id']==i)['status']=='current_saved_data_recomputation_with_explicit_limits' for i in ['S11','S12']), 'Current inference closure missing')
    require(all(r['ci_lower'] is not None and r['ci_upper'] is not None for r in rows), 'Corrected STARLA intervals unavailable')
    stat=data['saved_statistics']
    require(len(stat['pairwise'])==225 and sum(r['pvalue'] is not None for r in stat['pairwise'])==150, 'Current planned contrast coverage differs')
    require(all(r['pvalue'] is None and r['reject'] is None for r in stat['pairwise'] if r['endpoint']=='wall_seconds'), 'Hardware-incomparable inference exposed')
    checks.extend(['Current STARLA 50x500 support reconciled; no cohort pooling',
                   ('Clean/sham primary symptoms and50first-failure clocks reconciled from the reviewed saved export; full timer coverage remains unavailable'
                    if data.get('starla_observation_recovery') else 'Clean/sham symptom missingness preserved'),
                   'CUSUM inconclusive and muPRL unmeasured outcomes remain null',
                   'All225 original contrasts retained;150 non-time comparisons recomputed;75 time contrasts withheld',
                   'Five corrected STARLA FR intervals recovered;all30 common FR intervals available',
                   'Seven exact canonical RQs and separate native/common roles retained'])
    return {'status':'passed','checks':checks,'not_claimed':['full raw replay','author-equivalence validation','new experiment','complete raw archive']}


def build_revision(base_publication_dir, starla_zip, native_zip, muprl_zip, output_dir, *, observations_zip):
    out=Path(output_dir)
    require(not out.exists() and not out.is_symlink(),'Output must be a new, absent directory; no overwrite/resume is performed')
    inputs=[Path(base_publication_dir).resolve(strict=True),Path(base_publication_dir).parent.resolve(strict=True)/'receipts',CODE_ROOT,
            *(Path(p).resolve(strict=True) for p in [starla_zip,native_zip,muprl_zip,observations_zip])]
    resolved=out.resolve(strict=False)
    require(all(resolved!=p and p not in resolved.parents and resolved not in p.parents for p in inputs),'Output overlaps a scientific input')
    print('1/5 - Verifying the selected saved publication and receipt bytes.',flush=True)
    base_data,base_tables,values,receipts,contract=load_base(base_publication_dir)
    print('2/5 - Reconciling completed STARLA-v2 and native verification records; no policies run.',flush=True)
    amendments=load_amendments(starla_zip,native_zip,muprl_zip)
    observations=load_observations(observations_zip,starla_zip)
    data,tables=revise_data(base_data,base_tables,amendments,receipts)
    closure=complete_saved_analysis(data,tables,amendments,values,starla_zip,observations=observations)
    checks=validate_revision(base_data,data,tables,amendments)
    out.mkdir(parents=True,exist_ok=False)
    for folder in ['tables','figures','protocol','history','audit']: (out/folder).mkdir()
    # Small historical objects are included intact; large raw-index CSVs remain in the original release.
    (out/'history/publication_data_original.json').write_bytes(values['publication_data.json'])
    (out/'history/publication_tables_original.json').write_bytes(values['tables/publication_tables.json'])
    for name,raw in values.items():
        if name.startswith('protocol/'):
            dest=(out/name if name in {'protocol/primary_source_ledger.json','protocol/reviewer_comment_map.json'}
                  else out/'history'/name)
            dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(raw)
        elif name.startswith('audit/') and name.endswith(('.json','.csv')):
            dest=out/name if name=='audit/illustrative_saved_examples.json' else out/'history'/name
            dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(raw)
    for key,receipt in receipts.items():write_json(out/'audit'/f'saved_00_{key}.json',receipt)
    write_json(out/'protocol/reporting_amendments.json',amendments)
    write_json(out/'protocol/research_questions.json',research_question_contract())
    write_json(out/'protocol/reporting_revision.json',data['revision'])
    write_json(out/'protocol/analysis_amendment.json',closure['plan'])
    write_json(out/'protocol/revision_input_manifest.json',contract)
    write_json(out/'protocol/framework_fidelity.json',data['fidelity'])
    write_json(out/'protocol/analysis_protocol.json',{
        'schema':VERSION,'retrospective_reporting_only':True,'new_experiments':False,
        'original_calculation_contract':'history/protocol/analysis_protocol.json',
        'current_RQs':'research_questions.json','amendments':'reporting_amendments.json',
        'aggregation':'Current saved-run means/sample SD,pointwise bootstrap intervals,and original independent-tester permutation/Holm families recomputed; no new family or experiment.',
        'historical_inference':'Old STARLA inference stays in history;S11/S12 describe current recomputation, with unavailable time contrasts retained.',
        'calculation_plan':'analysis_amendment.json',
        'scientific_limits':data['revision']})
    for table in tables:
        write_csv(out/'tables'/f"{table['id']}.csv",table['rows'])
        table['csv']=f"{table['id']}.csv";table['csv_sha256']=sha256(out/'tables'/table['csv'])
    write_csv(out/'tables/S3_native_roles.csv',data['native_roles'])
    write_csv(out/'tables/T4_stage_detail.csv',data['panel'])
    write_csv(out/'tables/S14_timing_coverage.csv',data['timing_coverage'])
    write_csv(out/'tables/STARLA_v2_repetitions.csv',data['starla_recovered_per_run'])
    write_csv(out/'tables/STARLA_v2_first_failure_clocks.csv',data['starla_first_failure_clocks'])
    write_csv(out/'tables/STARLA_v2_first_failure_clock_summary.csv',data['starla_clock_summary'])
    write_json(out/'audit/starla_saved_observations_verification.json',data['starla_observation_recovery'])
    write_csv(out/'tables/STARLA_v2_matched_repetitions.csv',amendments['starla']['matched_per_run'])
    write_csv(out/'tables/STARLA_v2_costs.csv',amendments['starla']['cost_summaries'])
    write_csv(out/'tables/native_verification_amendment.csv',data['revision']['native_amendments'])
    write_csv(out/'tables/current_common_runs.csv',closure['statistics']['runs'])
    write_csv(out/'tables/current_descriptive_statistics.csv',closure['statistics']['descriptives'])
    write_csv(out/'tables/current_pairwise_statistics.csv',closure['statistics']['pairwise'])
    write_csv(out/'tables/current_omnibus_statistics.csv',closure['statistics']['omnibus'])
    write_csv(out/'tables/current_oracle_sensitivity_runs.csv',closure['oracle']['run_rows'])
    write_csv(out/'tables/current_oracle_sensitivity_summary.csv',closure['oracle']['summary'])
    write_json(out/'audit/saved_data_analysis_closure.json',closure)
    write_json(out/'audit/availability_audit.json',closure['availability'])
    write_csv(out/'tables/availability_inventory.csv',closure['availability']['inventory'])
    write_csv(out/'tables/native_outcome_overview.csv',closure['availability']['native_panel'])
    write_json(out/'tables/publication_tables.json',tables)
    write_json(out/'publication_data.json',data)
    require(json.loads((out/'publication_data.json').read_text())['source_tables']==json.loads((out/'tables/publication_tables.json').read_text()),
            'Output data/table identities diverged')
    write_json(out/'audit/revision_data_checks.json',checks)
    print('3/5 - Rebuilding seven figures from the version-labelled saved results.',flush=True)
    figures=build_figures(data,out/'figures')
    print('4/5 - Rendering the revised design and supplementary PDFs.',flush=True)
    reports=build_reports(tables,data,figures,out,out/'protocol')
    print('5/5 - Recording output hashes and reporting scope.',flush=True)
    outputs=[{'path':str(p.relative_to(out)),'bytes':p.stat().st_size,'sha256':sha256(p)} for p in sorted(out.rglob('*')) if p.is_file()]
    manifest={'schema':VERSION,'created_at_utc':datetime.now(timezone.utc).isoformat(),'status':'complete_reporting_revision_with_explicit_limits',
        'input_contract_sha256':sha256(CODE_ROOT/'revision_input_manifest.json'),'reports':reports,'figures':len(figures),'tables':len(tables),
        'new_experiments':False,'raw_index_audit_rerun':False,'source_results_modified':False,'complete_raw_archive':False,
        'statistical_comparisons_recomputed':True,'eligible_non_time_contrasts':150,'unavailable_time_contrasts':75,
        'oracle_sensitivity_recomputed_from_saved_outcomes':True,'outputs':outputs,'excludes_itself':True,
        'starla_saved_observations_verified':True,'recovered_first_failure_clocks':50,'recovered_primary_clean_sham_records':10000,
        'full_cost_timer_coverage_restored':False,'cross_framework_time_comparability_restored':False,
        'notebook_00_or_01_required':False,'visual_review':'rendered-page inspection required after generation'}
    write_json(out/'publication_manifest.json',manifest)
    return {'status':manifest['status'],'output_dir':str(out),'reports':reports['reports'],'figures':figures,
            'manifest':str(out/'publication_manifest.json'),'checks':checks}
