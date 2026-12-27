"""Observed episode outcomes and temporal symptoms, without causal invention.

This module consumes already-recorded scalar state/action evidence. It performs
no environment/model calls and changes no action, random stream or task oracle.
Short-horizon summaries describe the same executed trajectory; they do not
reconstruct an adaptive tester campaign at a different horizon.
"""
from __future__ import annotations

import numpy as np


SCHEMA = 'crafter_observed_outcomes_v2'
EVENT_BITS = {
    'health_loss': 1,
    'food_depleted': 2,
    'drink_depleted': 4,
    'energy_depleted': 8,
    'repeated_action_without_observed_progress': 16,
    'achievement_stagnation': 32,
    'new_achievement': 64,
}


def _settings(config, horizon):
    values = config.get('failure_evidence', {})
    oracle = config.get('oracle', {})
    cuts = sorted({int(x) for x in values.get('policy_horizons', [100, 150, 200, 250])
                   if 0 < int(x) <= int(horizon)} | {int(horizon)})
    repeat = int(values.get('repeated_action_window', 20))
    stagnant = int(oracle.get('stagnation_window', 200))
    if repeat < 2 or stagnant < 1:
        raise ValueError('Diagnostic windows must be positive, with repetition >=2')
    return dict(policy_horizons=cuts, repeated_action_window=repeat,
                achievement_stagnation_window=stagnant,
                minimum_distinct_achievements=int(oracle.get('minimum_distinct_achievements', 1)),
                low_return_diagnostic_threshold=float(oracle.get('low_return_diagnostic', 3.0)))


def classify_execution_issue(error):
    """An execution issue is separate from an observable task requirement."""
    if not error:
        return []
    text = str(error.get('message', '')).lower()
    result = ['execution_error']
    if error.get('type') == 'FloatingPointError' or 'nonfinite' in text or 'non-finite' in text:
        result.append('numerical_error')
    if 'invalid action' in text or 'action outside' in text or 'action domain' in text:
        result.append('action_domain_error')
    return result


def summarize_trace(*, inventory, inventory_keys, achievements, achievement_keys,
                    positions, actions, proposed_actions, rewards, phases,
                    terminated, truncated, horizon, oracle_eligible, setup_target_reached,
                    setup_only, monitor_stopped, process_error, config):
    """Return compact episode statistics and aligned NPZ-only transition columns.

    ``inventory``, ``achievements`` and ``positions`` include the initial state.
    Only successfully completed transitions (one per recorded reward) contribute.
    A proposal/selected action followed by a failed env call is preserved by the
    original trace but never fabricated into a completed transition here.
    """
    cfg = _settings(config, horizon)
    n = len(rewards)
    inv = np.asarray(inventory)
    ach = np.asarray(achievements)
    pos = np.asarray(positions)
    act = np.asarray(actions)[:n]
    proposed = np.asarray(proposed_actions)[:n]
    reward = np.asarray(rewards, dtype=np.float64)
    phase = np.asarray(phases, dtype='U5')[:n]
    issues = classify_execution_issue(process_error)
    if setup_only:
        issues.append('setup_only_no_subject_test')
    if not setup_target_reached:
        issues.append('setup_target_unreached')
    if monitor_stopped:
        issues.append('native_monitor_endpoint_outside_common_horizon')
    if not oracle_eligible and not issues:
        issues.append('incomplete_or_invalid_common_test')
    summary = {
        'schema': SCHEMA, 'status': 'available', 'settings': cfg,
        'outcome_types': [], 'symptom_types': [], 'setup_outcome_types': [],
        'execution_issue_types': issues, 'precursor_counts': {},
        'health_loss_events_by_phase': {'setup': 0, 'test': 0},
        'horizon_outcomes': [], 'death_cause': None,
        'causal_claim': 'observed_temporal_association_only; no_root_cause_identified',
        'symptoms_are_task_failures': False,
        'episode_oracle_eligible': bool(oracle_eligible),
        'physical_transitions_observed': n,
        'proposals_without_completed_transition': max(0, len(proposed_actions) - n),
        'selected_actions_without_completed_transition': max(0, len(actions) - n),
        'source': 'already_recorded_native_inventory_achievements_positions_actions',
        'direct_damage_mechanism_observed': False,
    }
    if (inv.shape != (n + 1, len(inventory_keys)) or
            ach.shape != (n + 1, len(achievement_keys)) or pos.shape != (n + 1, 2) or
            len(act) != n or len(proposed) != n or len(phase) != n or
            any(name not in inventory_keys for name in ('health', 'food', 'drink', 'energy')) or
            not np.issubdtype(inv.dtype, np.number) or not np.isfinite(inv).all() or
            not np.issubdtype(ach.dtype, np.number) or not np.isfinite(ach).all() or
            not np.isfinite(reward).all()):
        summary.update(status='unavailable', reason='unaligned_or_nonfinite_scalar_trace_evidence')
        return summary, {}
    if np.any(~np.isin(phase, ['setup', 'test'])):
        summary.update(status='unavailable', reason='unknown_phase')
        return summary, {}
    policy_indices = np.flatnonzero(phase == 'test')
    if len(policy_indices) and not np.array_equal(policy_indices, np.arange(policy_indices[0], n)):
        summary.update(status='unavailable', reason='policy_phase_not_a_contiguous_suffix')
        return summary, {}
    resource = inv[:, [inventory_keys.index(x) for x in ('health', 'food', 'drink', 'energy')]].astype(np.float64)
    policy_start = int(policy_indices[0]) if len(policy_indices) else n
    policy_n = len(policy_indices)
    policy_step = np.zeros(n, dtype=np.int32)
    policy_step[policy_indices] = np.arange(1, policy_n + 1, dtype=np.int32)
    new_mask = (ach[1:] > 0) & (ach[:-1] <= 0)
    new_count = new_mask.sum(axis=1).astype(np.int32)
    moved = np.any(pos[1:] != pos[:-1], axis=1)
    inventory_gain = np.any(inv[1:] > inv[:-1], axis=1)
    observed_progress = moved | inventory_gain | (new_count > 0)
    health_delta = resource[1:, 0] - resource[:-1, 0]
    event_mask = np.zeros(n, dtype=np.uint16)
    health_loss = health_delta < 0
    event_mask[health_loss] |= EVENT_BITS['health_loss']
    for column, name in enumerate(('food', 'drink', 'energy'), start=1):
        event_mask[resource[1:, column] <= 0] |= EVENT_BITS[name + '_depleted']
    event_mask[new_count > 0] |= EVENT_BITS['new_achievement']
    repeated = np.zeros(n, dtype=np.int32)
    no_new_achievement = np.zeros(n, dtype=np.int32)
    last_action = None
    repeat_length = 0
    last_unlock = 0
    first_unlocks = {}
    for i in policy_indices:
        pstep = int(policy_step[i])
        if new_count[i]:
            last_unlock = pstep
            for key in np.flatnonzero(new_mask[i]):
                first_unlocks[str(achievement_keys[key])] = pstep
        no_new_achievement[i] = pstep - last_unlock
        if observed_progress[i]:
            repeat_length = 0
        else:
            repeat_length = repeat_length + 1 if int(act[i]) == last_action else 1
        last_action = int(act[i])
        repeated[i] = repeat_length
        if repeat_length >= cfg['repeated_action_window']:
            event_mask[i] |= EVENT_BITS['repeated_action_without_observed_progress']
        if no_new_achievement[i] >= cfg['achievement_stagnation_window']:
            event_mask[i] |= EVENT_BITS['achievement_stagnation']
    count_names = ('health_loss', 'food_depleted', 'drink_depleted', 'energy_depleted',
                   'repeated_action_without_observed_progress', 'achievement_stagnation')
    counts = {name: int(np.count_nonzero(event_mask[policy_indices] & EVENT_BITS[name]))
              for name in count_names}
    counts['health_loss_while_food_already_depleted'] = int(np.count_nonzero(health_loss[policy_indices] & (resource[policy_indices, 1] <= 0)))
    counts['health_loss_while_drink_already_depleted'] = int(np.count_nonzero(health_loss[policy_indices] & (resource[policy_indices, 2] <= 0)))
    counts['health_loss_while_energy_already_depleted'] = int(np.count_nonzero(health_loss[policy_indices] & (resource[policy_indices, 3] <= 0)))
    summary['precursor_counts'] = counts
    summary['symptom_types'] = [name for name in count_names if counts[name] > 0]
    summary['health_loss_events_by_phase'] = {name: int(np.count_nonzero(health_loss & (phase == name)))
                                             for name in ('setup', 'test')}
    summary['health_loss_amount_by_phase'] = {name: float(-health_delta[health_loss & (phase == name)].sum())
                                             for name in ('setup', 'test')}
    summary['policy_progress'] = {
        'steps': int(policy_n), 'handover_physical_step': policy_start,
        'last_new_achievement_policy_step': int(last_unlock),
        'max_steps_without_new_achievement': int(no_new_achievement.max()) if n else 0,
        'max_repeated_action_without_observed_progress': int(repeated.max()) if n else 0,
        'movement_steps': int(moved[policy_indices].sum()),
        'steps_with_inventory_gain': int(inventory_gain[policy_indices].sum()),
        'new_achievement_first_policy_steps': first_unlocks,
        'resource_minima': {name: float(resource[policy_start:, k].min())
                            for k, name in enumerate(('health', 'food', 'drink', 'energy'))},
        'return': float(reward[policy_indices].sum()),
    }
    observed_death = bool(terminated and resource[-1, 0] <= 0)
    policy_death = bool(observed_death and policy_n and phase[-1] == 'test')
    if observed_death:
        summary['death_cause'] = 'unresolved'
        summary['death_phase'] = str(phase[-1]) if n else 'initial_state'
        if not policy_death:
            summary['setup_outcome_types'].append('death_before_subject_test')
            summary['execution_issue_types'].append('terminated_during_setup')
    if not setup_target_reached:
        summary['setup_outcome_types'].append('target_not_reached')
    new_final = np.flatnonzero((ach[-1] > 0) & (ach[policy_start] <= 0))
    if oracle_eligible:
        if policy_death:
            summary['outcome_types'].append('death')
        if truncated:
            summary['outcome_types'].append('administrative_truncation')
        if len(new_final) < cfg['minimum_distinct_achievements']:
            summary['outcome_types'].append('no_new_achievement' if not len(new_final) else 'achievement_below_threshold')
    summary['policy_new_distinct_achievements'] = len(new_final) if policy_n else 0
    summary['policy_named_new_achievements'] = [str(achievement_keys[i]) for i in new_final] if policy_n else []
    for cut in cfg['policy_horizons']:
        row = {'policy_horizon': cut, 'available': False,
               'scope': 'same_executed_trajectory; not_counterfactual_adaptive_campaign',
               'source_episode_oracle_eligible': bool(oracle_eligible),
               'common_task_failure': None, 'primary_failure_types': []}
        # Death before a horizon terminates the trajectory. It is fully observed,
        # rather than censored, and achievements cannot subsequently be gained.
        if policy_n < cut and not policy_death:
            row['reason'] = 'insufficient_policy_followup'
        elif not policy_n:
            row['reason'] = 'no_subject_policy_transition'
        else:
            length = min(policy_n, cut)
            endpoint = policy_start + length
            dead_at_cut = bool(policy_death and policy_n <= cut)
            names = [str(achievement_keys[i]) for i in np.flatnonzero((ach[endpoint] > 0) & (ach[policy_start] <= 0))]
            failures = (['death'] if dead_at_cut else [])
            if len(names) < cfg['minimum_distinct_achievements']:
                failures.append('no_achievement' if not names else 'achievement_below_threshold')
            row.update(available=True, observed_policy_steps=length, death=dead_at_cut,
                       administrative_truncation=not dead_at_cut,
                       new_distinct_achievements=len(names), named_new_achievements=names,
                       policy_return=float(reward[policy_start:endpoint].sum()),
                       primary_failure_types=failures if oracle_eligible else [],
                       observed_requirement_violations=failures,
                       common_task_failure=bool(failures) if oracle_eligible else None,
                       terminal_handling='episode_ended_at_death; no_postdeath_actions' if dead_at_cut else 'administrative_cut',
                       final_health=float(resource[endpoint, 0]),
                       source_episode_has_execution_error=bool(process_error))
        summary['horizon_outcomes'].append(row)
    arrays = {
        'evidence_physical_step': np.arange(1, n + 1, dtype=np.int32),
        'evidence_policy_step': policy_step,
        'evidence_resource_state': resource.astype(np.float32),
        'evidence_health_delta': health_delta.astype(np.float32),
        'evidence_new_achievement_count': new_count,
        'evidence_moved': moved,
        'evidence_event_mask': event_mask,
        'evidence_repeated_action_run': repeated,
        'evidence_steps_without_new_achievement': no_new_achievement,
    }
    return summary, arrays
