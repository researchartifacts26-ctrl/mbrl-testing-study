"""Derive observed publication cells and captions from recalculated records."""

from collections import defaultdict
import re


def words(value):
    small = ('zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven',
             'eight', 'nine', 'ten', 'eleven', 'twelve', 'thirteen', 'fourteen',
             'fifteen', 'sixteen', 'seventeen', 'eighteen', 'nineteen')
    tens = ('', '', 'twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy', 'eighty', 'ninety')
    if value < len(small):
        return small[value]
    if value < 100:
        return tens[value // 10] + ('-' + small[value % 10] if value % 10 else '')
    return str(value)


def span(values, separator='-'):
    values = sorted(set(values))
    if not values:
        raise ValueError('No observed values for a publication range')
    return str(values[0]) if len(values) == 1 else str(values[0]) + separator + str(values[-1])


def only(values):
    values = list(values)
    if not values or any(value != values[0] for value in values):
        raise ValueError('The publication statement requires a common observed value')
    return values[0]


def substitute(text, pattern, value):
    result, count = re.subn(pattern, lambda _: str(value), text)
    if not count:
        raise ValueError('Original publication wording changed: ' + pattern)
    return result


def row(table, label):
    found = [r for r in table['rows'] if r[0] == label]
    if len(found) != 1:
        raise ValueError('Expected one publication row: ' + label)
    return found[0]


def apply(product, analysis, prefix, evidence, native, guidance, statistics_result, fixed_panel):
    tables = {table['id']: table for table in product['tables']}
    runs = [r for r in analysis['tables']['run_metrics'] if r['comparison_candidate']]
    times = [r for r in evidence['timing_rows'] if r['comparison_candidate']]
    if {r['store_id'] for r in runs} != {r['store_id'] for r in times}:
        raise ValueError('Presentation timing and common-run units differ')
    framework_count = len({r['framework'] for r in runs})
    condition_count = len({r['condition'] for r in runs})
    repeat_count = len({r['tester_rep'] for r in runs})
    coverage = {(r['framework'], r['condition'], r['tester_rep']) for r in runs}
    if len(coverage) != len(runs) or len(runs) != framework_count * condition_count * repeat_count:
        raise ValueError('The complete common coverage statement is not supported')
    total = len(runs)
    denominators = sorted({r['primary_eligible_episodes'] for r in runs})
    episodes = sum(r['primary_eligible_episodes'] for r in runs)
    closed = sum(r['closed_recorded_active_method_wall_seconds'] is not None for r in times)
    first = sum(r['first_failure_recorded_active_clock_no_prior_tail'] for r in times)
    mixed = sum(r['mixed_session_hardware'] for r in times)
    hardware = {r['hardware_id']: r['hardware'] for r in evidence['session_rows']}
    cases = evidence['counterfactual_cases']
    case_stores = len({r['store_id'] for r in cases})
    if any(r['status'] != 'matched' or not r['episode_scalar_crosslinks_passed'] for r in cases):
        raise ValueError('Selected matching completeness wording is unsupported')
    stats = statistics_result['tables']['hardware_overlap_comparisons']
    valid = [r for r in stats if r['exact_two_sided_p'] is not None]
    family = statistics_result['family_size']
    held = len(stats) - len(valid)
    rejected = sum(r['holm_below_0p05'] for r in valid)
    max_allocations = max(r['assignments_evaluated'] for r in valid)
    arm_sizes = [r[k] for r in valid for k in ('n_left_overlap', 'n_right_overlap')]
    gmbt = guidance['tables']['gmbt_guidance_runs']
    updates = guidance['tables']['gmbt_joint_optimizer_updates']
    if len(updates) != sum(r['joint_updates'] for r in gmbt):
        raise ValueError('Guidance update count differs from run measurements')
    active = sum(r['nonzero_novelty_updates'] > 0 for r in gmbt)
    morph = guidance['tables']['mdpmorph_relation_run_results']
    thresholds = guidance['tables']['mdpmorph_numeric_thresholds']
    assets = guidance['mdpmorph_assets']
    morph_decisions = sum(r['groups'] for r in morph)
    morph_pass = sum(r['pass'] for r in morph)
    morph_fail = sum(r['violated'] for r in morph)
    threshold_count = len({r['relation'] for r in thresholds})
    fitting = only(r['train_input_count'] for r in assets)
    heldout = only(r['heldout_input_count'] for r in assets)
    fit_executions = only(r['calibration_executions'] for r in assets)
    heldout_executions = only(r['independent_fit_validation_executions'] for r in assets)
    subjects = 1 + only(r['calibration_mutant_n'] // r['calibration_reference_n'] for r in thresholds)
    heldout_rows = heldout * subjects
    fo = native['tables']['rlmutation_first_order_tests']
    fo_summary = native['tables']['rlmutation_first_order_summary']
    boundary = native['tables']['rlmutation_boundary_search']
    pairs = native['tables']['muprl_training_pair_tests']
    calibration = native['tables']['muprl_configuration_calibration']
    always = [r for r in fo_summary if r['native_killed_environments'] == r['native_environments']]
    never = [r for r in fo_summary if r['native_killed_environments'] == 0]
    fo_operators = len({r['operator'] for r in fo_summary})
    mp_operators = len({r['operator'] for r in calibration})
    mp_killed = [r for r in pairs if r['native_killed']]
    mp_excluded = sum(r['original_weaker'] for r in pairs)
    mp_selected = [r for r in calibration if r['selected_for_generator_comparison']]
    fo_selected = [r for r in fo_summary if r['selected_for_HOM_parent_set']]
    fo_zero = sum(r['p_value'] == 0 for r in fo)
    boundary_zero = sum(r['p_value'] == 0 for r in boundary)
    starla = evidence['starla_resolution']
    starla_sessions = [r for r in evidence['session_rows'] if r['store_id'] == starla['store_id']]
    open_sessions = [r for r in starla_sessions if r['status'] == 'running']
    starla_committed = starla['committed_evaluation_episodes']
    starla_receipt = only(r['scopes']['evaluation'] for r in open_sessions)
    verification = evidence['verification']
    archive_files = verification['audit_archive_manifested_files_checked']

    row(tables['T1'], 'Whole-evaluation candidate runs')[2] = (
        f'{words(framework_count).capitalize()} frameworks x {words(condition_count)} conditions x '
        f'{words(repeat_count)} tester repetitions')
    row(tables['T2'], 'Observed common coverage')[1] = (
        f'{framework_count} frameworks x {condition_count} conditions x {repeat_count} tester repetitions; '
        f'{episodes:,} episodes, ' + ' or '.join(map(str, denominators)) + ' per run')
    row(tables['T2'], 'Runtime')[1] = f'{len(hardware)} saved runtime IDs; not one homogeneous GPU; full metadata S21'
    common_rule = row(tables['T5'], 'Common comparisons')
    common_rule[1] = substitute(common_rule[1], r'\d+-slot Holm family', f'{family}-slot Holm family')
    common_rule[2] = f'Post-hoc conditional; {rejected} rejections'
    efficiency = row(tables['T5'], 'Efficiency')
    efficiency[1] = substitute(efficiency[1], r'\d+ first-failure active clocks', f'{first} first-failure active clocks')

    panel = fixed_panel['case_rows'] if isinstance(fixed_panel, dict) else fixed_panel
    by_condition = defaultdict(list)
    for r in panel:
        by_condition[r['condition']].append(r)
    panel_size = only(len(rr) for rr in by_condition.values())
    if not all(r['draw_consumption_verified_matched'] for r in panel):
        raise ValueError('Fixed-panel all-RNG-matched caption is unsupported')
    controls = [by_condition[name] for name in ('clean', 'sham')]
    control_changes = only(sum(r['internal_changed'] for r in rr) for rr in controls)
    if control_changes != only(sum(r['behaviour_changed'] for r in rr) for rr in controls):
        raise ValueError('Fixed-panel control change counts differ')
    control_failure = only(sum(r['fault_failure'] for r in rr) for rr in controls)
    note = tables['T4']['notes']
    note = substitute(note, r'^\w+ preselected starts, not \d+ independent defects',
                      f'{words(panel_size).capitalize()} preselected starts, not {panel_size} independent defects')
    note = substitute(note, r'All \d+ saved final-RNG checks', f'All {panel_size} saved final-RNG checks')
    note = substitute(note, r'Clean/sham have \w+ internal/action changes and \w+ baseline failure each',
                      f'Clean/sham have {words(control_changes)} internal/action changes and {words(control_failure)} baseline failure each')
    tables['T4']['notes'] = note
    product['figure_specs']['F2']['caption'] = note
    tables['S3']['notes'] = substitute(tables['S3']['notes'], r'All \d+ runs remain descriptive, including \d+ mixed-runtime runs',
                                      f'All {total} runs remain descriptive, including {mixed} mixed-runtime runs')
    tables['S4']['notes'] = substitute(tables['S4']['notes'], r'\d+ recovered terminal summaries and [\d,]+ cases',
                                      f'{case_stores} recovered terminal summaries and {len(cases):,} cases')
    product['figure_specs']['F3']['caption'] = tables['S4']['notes']
    note = tables['S9']['notes']
    note = substitute(note, r'All [\d,]+ numeric decisions agree with the shared \w+ thresholds and terminal totals: [\d,]+ pass and [\d,]+ violated',
                      f'All {morph_decisions:,} numeric decisions agree with the shared {words(threshold_count)} thresholds and terminal totals: {morph_pass:,} pass and {morph_fail:,} violated')
    note = substitute(note, r'Calibration used \d+ fitting inputs and \d+ held-out inputs \(\d+/\d+ executions\)',
                      f'Calibration used {fitting} fitting inputs and {heldout} held-out inputs ({fit_executions}/{heldout_executions} executions)')
    note = substitute(note, r'The \d+ detailed held-out rows', f'The {heldout_rows} detailed held-out rows')
    if any(r['calibration_reference_alarms'] != 0 for r in thresholds):
        note = note.replace('zero fitted-reference alarms', 'fitted-reference alarms')
    tables['S9']['notes'] = note
    values = {
        'Variant': only(r['variant'] for r in gmbt),
        'Validated runs': sum(r['native_guidance_telemetry_verified'] for r in gmbt),
        'Joint updates': f"{span(r['joint_updates'] for r in gmbt)}/run; {len(updates)} total",
        'Nonzero novelty updates': f"{span(r['nonzero_novelty_updates'] for r in gmbt)}/run; " +
            (f'all {len(gmbt)} runs exercised nonzero guidance' if active == len(gmbt) else f'{active}/{len(gmbt)} runs exercised nonzero guidance'),
        'Generated / normal episodes': f"{span(r['generated_episodes'] for r in gmbt)} / {span(r['normal_episodes'] for r in gmbt)} per run",
        'Generated after first nonzero guide': f"{span(r['generated_after_nonzero_guidance'] for r in gmbt)} per run",
        'Unfinished cycle': f"{span(r['unfinished_cycle_generated'] for r in gmbt)} generated + {span(r['unfinished_cycle_normal'] for r in gmbt)} normal episodes in final partial cycle; fixed {evidence['effective_configuration']['scientific_config']['evaluation_cap']}-episode budget boundary, not an incomplete tester run",
    }
    for label, value in values.items():
        row(tables['S10'], label)[1] = value
    note = tables['S11']['notes']
    note = substitute(note, r'All \d+ original slots are retained, including \d+ held slots',
                      f'All {family} original slots are retained, including {held} held slots')
    note = substitute(note, r'No contrast rejects at alpha \.05',
                      'No contrast rejects at alpha .05' if rejected == 0 else f'{rejected} contrasts reject at alpha .05')
    if 1 / max_allocations <= .05 / family:
        raise ValueError('The original exact-resolution-limit caption is unsupported')
    note = substitute(note, r'With at most [\d,]+ allocations, even 1/[\d,]+ exceeds \.05/\d+',
                      f'With at most {max_allocations:,} allocations, even 1/{max_allocations:,} exceeds .05/{family}')
    note = substitute(note, r'The \d+-run descriptive cohort', f'The {total}-run descriptive cohort')
    tables['S11']['notes'] = note
    note = tables['S12']['notes']
    note = substitute(note, r'\d+ eligible within-condition pairs', f'{len(valid)} eligible within-condition pairs')
    note = substitute(note, r'\(\d+-\d+ runs per side\)', f'({span(arm_sizes)} runs per side)')
    note = substitute(note, r'All \d+ slots', f'All {family} slots')
    tables['S12']['notes'] = note

    for r in tables['S13']['rows']:
        r[-1] = sum(x['exact_ttf_seconds'] is not None for x in runs if x['framework'] == r[0])
    events = prefix['first_failure_physical_rows']
    if len(events) != total or any(r['first_failure_charged_evaluation_count'] is None for r in events):
        raise ValueError('The all-common-first-events statement is unsupported')
    note = substitute(tables['S13']['notes'], r'All \d+ common runs', f'All {total} common runs')
    incomplete_first = [r for r in times if not r['first_failure_recorded_active_clock_no_prior_tail']]
    incomplete = only(incomplete_first)
    lower_bound = incomplete['first_failure_record']['active_time_lower_bound_seconds']
    label = f"{incomplete['framework']} {incomplete['source']}/{incomplete['condition']}/rep{incomplete['tester_rep']}"
    note = substitute(note, r'MDPMorph B/clean/rep9 has only a lower bound of [\d.]+ seconds',
                      f'{label} has only a lower bound of {lower_bound} seconds')
    tables['S13']['notes'] = note
    tables['S14']['notes'] = substitute(tables['S14']['notes'], r'\d+/\d+ closed recorded', f'{closed}/{total} closed recorded')
    tables['S15']['notes'] = substitute(tables['S15']['notes'], r'\(\d+ evaluations\) but final-session cost-incomplete \(\d+ in its running receipt\)',
                                      f'({starla_committed} evaluations) but final-session cost-incomplete ({starla_receipt} in its running receipt)')
    product['figure_specs']['SF3']['caption'] = (
        f'{closed} closed active clocks, {first} first-failure clocks without prior tail, {mixed} mixed-runtime runs; '
        f'overlapping indicators across the {total} common runs. Not a speed ranking.')
    product['figure_specs']['SF2']['caption'] = substitute(product['figure_specs']['SF2']['caption'],
        r'support \d+ recorded-active first-failure observations', f'support {first} recorded-active first-failure observations')

    # RLMutation has no weaker-original filter; its zero is structural coverage.
    if any('original_weaker' in r for r in fo):
        raise ValueError('RLMutation filter scope changed; review the shared display column')
    for r in tables['S18']['rows']:
        if r[0] == 'RLMutation':
            r[6] = sum('original_weaker' in x for x in fo if x['configuration'] == r[1])
    note = tables['S18']['notes']
    note = substitute(note, r'RLMutation: \d+ configurations in \d+ operator families, \d+ boundary environments, \d+ training blocks; \w+ killed in all \d+, [^;]+ in none',
        f"RLMutation: {len(fo_summary)} configurations in {fo_operators} operator families, {only(r['native_environments'] for r in fo_summary)} boundary environments, {only(r['training_blocks'] for r in fo_summary)} training blocks; {words(len(always))} killed in all {only(r['native_environments'] for r in fo_summary)}, {'/'.join(sorted(r['configuration'] for r in never))} in none")
    if fo_selected or mp_selected:
        raise ValueError('The original empty-population publication wording is unsupported')
    killed_label = '; '.join(f"{r['configuration']}/block{r['training_block']}" for r in mp_killed)
    note = substitute(note, r'μPRL: \d+ configurations in \d+ operator families; \w+ killed pair \([^)]*\), \w+ weaker-original exclusions, zero configurations',
                      f'μPRL: {len(calibration)} configurations in {mp_operators} operator families; {words(len(mp_killed))} killed pair ({killed_label}), {words(mp_excluded)} weaker-original exclusions, {words(len(mp_selected))} configurations')
    note = substitute(note, r'All \d+ GLM, \d+ boundary-search and \d+ μPRL pair tests',
                      f'All {len(fo)} GLM, {len(boundary)} boundary-search and {len(pairs)} μPRL pair tests')
    note = substitute(note, r'\d+ first-order plus \w+ boundary-search p-values',
                      f'{fo_zero} first-order plus {words(boundary_zero)} boundary-search p-values')
    note = substitute(note, r'Each GLM group has \d+ training-block mean scores',
                      f"Each GLM group has {only(r['n_original'] for r in fo)} training-block mean scores")
    note = substitute(note, r'interpreting \d+ labels as \d+ distinct effective faults',
                      f'interpreting {len(fo_summary)} labels as {len(fo_summary)} distinct effective faults')
    tables['S18']['notes'] = note

    replacements = {
        'Data integrity': f"{archive_files:,} archive files; {verification['compact_stores_reverified']} compact stores / {verification['all_compact_records_reverified']:,} records verified",
        'Native omitted arrays': f'{len(fo)} RLMutation tests, {len(boundary)} search decisions and {len(pairs)} μPRL pair details recovered',
        'GMBT guidance': f'{active}/{len(gmbt)} runs exercised nonzero score-function guidance',
        'MDPMorph testing': f'{threshold_count} thresholds and {morph_decisions:,} numeric decisions reconciled',
        'STARLA final-session dispute': f'{starla_committed} records complete; final-session cost remains incomplete; common eligibility unchanged',
    }
    for label, value in replacements.items():
        row(tables['S19'], label)[2] = value
    note = row(tables['S19'], 'HISTORICAL_COST')[2]
    note = substitute(note, r'\d+/\d+ runs; \d+/\d+ first-failure clocks', f'{closed}/{total} runs; {first}/{total} first-failure clocks')
    row(tables['S19'], 'HISTORICAL_COST')[2] = note
    note = row(tables['S19'], 'INFERENCE_SCOPE')[2]
    if rejected:
        note = note.replace('No hardware-overlap contrast passes', f'{rejected} hardware-overlap contrasts pass')
    note = substitute(note, r'\d+-slot Holm correction', f'{family}-slot Holm correction')
    note = substitute(note, r'All \d+ runs contribute descriptive results', f'All {total} runs contribute descriptive results')
    row(tables['S19'], 'INFERENCE_SCOPE')[2] = note
    note = row(tables['S19'], 'COUNTERFACTUAL_SCOPE')[2]
    row(tables['S19'], 'COUNTERFACTUAL_SCOPE')[2] = substitute(note, r'All [\d,]+ selected cases', f'All {len(cases):,} selected cases')
    note = row(tables['S19'], 'MDPMORPH_OPTIONAL_HELDOUT')[2]
    note = substitute(note, r'The shared \w+ thresholds and [\d,]+ testing decisions',
                      f'The shared {words(threshold_count)} thresholds and {morph_decisions:,} testing decisions')
    note = substitute(note, r'\w+ detailed held-out validation rows', f'{words(heldout_rows).capitalize()} detailed held-out validation rows')
    row(tables['S19'], 'MDPMORPH_OPTIONAL_HELDOUT')[2] = note
    row(tables['S20'], 'STARLA record/cost disposition')[2] = (
        f'Record-complete {starla_committed} evaluations; final session running at {starla_receipt}. Cost remains incomplete; no evidence mutation.')
    row(tables['S20'], 'Recovered metadata archive')[2] = f'All {archive_files:,} manifested files checked; binds later ordered plan'
    row(tables['S20'], 'Strong selected CF verdicts')[1] = len(cases)
    note = tables['S21']['notes']
    note = substitute(note, r'^\w+ exact identities', f'{words(len(hardware)).capitalize()} exact identities')
    threads = only(h['torch_threads'] for h in hardware.values())
    cuda = only(h['cuda_version'] for h in hardware.values())
    platform = only(h['platform'] for h in hardware.values())
    parsed_platform = re.fullmatch(r'Linux-(.+)-x86_64-with-glibc(.+)', platform)
    if not parsed_platform:
        raise ValueError('Recorded runtime platform differs from the preserved display')
    note = substitute(note, r'torch_threads=\d+, CUDA [\d.]+ and Linux [^ ]+ / glibc [\d.]+',
        f'torch_threads={threads}, CUDA {cuda} and Linux {parsed_platform[1]} / glibc {parsed_platform[2]}')
    tables['S21']['notes'] = note
    source_reps = defaultdict(set)
    for r in runs:
        source_reps[r['source']].add(r['tester_rep'])
    rep_text = ' and '.join(f'{source} reps {span(ids)}' for source, ids in sorted(source_reps.items()))
    row(tables['S23'], 'Testing')[2] = f"{evidence['effective_configuration']['scientific_config']['seed']}; {rep_text}; independent context-derived streams"
    lineage = [r for r in analysis['tables']['status_lineage_audit'] if r['source'] == 'C']
    imported = sorted({v for r in lineage for v in r['imported_training_blocks']})
    fresh = sorted({v for r in lineage for v in r['freshly_evaluated_training_blocks']})
    row(tables['S23'], 'Lineage')[2] = f'Imports blocks {span(imported)}; adds block {span(fresh)}; do not count imported training twice'
    row(tables['S20'], 'C lineage')[1] = f'Imported blocks {span(imported, "–")}; new block {span(fresh)}'
    return product


def additional_caption(name, caption, analysis, native):
    if name == 'P1':
        rows = [r for r in analysis['tables']['return_distribution_groups']
                if r['condition'] == 'cem_low_elites' and r['cohort'] == 'whole_evaluation_comparison_candidate']
        n = sum(r['finite_returns'] for r in rows)
        if max(r['maximum'] for r in rows) >= -1000:
            raise ValueError('The original CEM severity caption is unsupported')
        return substitute(caption, r'All [\d,]+ returns', f'All {n:,} returns')
    if name == 'P3':
        fo = native['tables']['rlmutation_first_order_tests']
        groups = defaultdict(list)
        for r in fo:
            groups[r['configuration']].append(r)
        always = sum(all(r['native_killed'] for r in rr) for rr in groups.values())
        never = sum(not any(r['native_killed'] for r in rr) for rr in groups.values())
        if always + never != len(groups):
            raise ValueError('The original empty-HOM-parent caption is unsupported')
        pairs = native['tables']['muprl_training_pair_tests']
        calibration = native['tables']['muprl_configuration_calibration']
        if any(r['selected_for_generator_comparison'] for r in calibration):
            raise ValueError('The original undefined-generator caption is unsupported')
        caption = substitute(caption, r'Left: \d+/\d+ saved RLMutation kill decisions are true; \w+ configurations are killed everywhere and \w+ nowhere',
            f"Left: {sum(r['native_killed'] for r in fo)}/{len(fo)} saved RLMutation kill decisions are true; {words(always)} configurations are killed everywhere and {words(never)} nowhere")
        caption = substitute(caption, r'Right: \w+ of \d+ μPRL training pairs is natively killed and \w+ pairs are excluded',
            f"Right: {words(sum(r['native_killed'] for r in pairs))} of {len(pairs)} μPRL training pairs is natively killed and {words(sum(r['original_weaker'] for r in pairs))} pairs are excluded")
    return caption
