"""Prospective FS evidence-reader correction; no environment or agent execution.

Domain verdicts, numerical extensions, and narrower diagnostics remain separate.
Missing arrays are unavailable, never successful checks. A projected feature is
never substituted for its unrecorded full latent tensor.
"""
from __future__ import annotations
import numpy as np


SCHEMA = "crafter_fs_recorded_evidence_v2"
INITIAL_SOURCE = "native_health_or_time_limit_at_reset_v1"


def capture_initial_episode_status(health, step, time_limit):
    health, step = float(health), int(step)
    time_limit = float(time_limit) if time_limit else 0.0
    if not np.isfinite(health) or not np.isfinite(time_limit) or step < 0 or time_limit < 0:
        raise ValueError("Invalid observed initial termination inputs")
    terminal = health <= 0
    final = terminal or bool(time_limit and step >= time_limit)
    return dict(source=INITIAL_SOURCE, health=health, step=step,
                time_limit=time_limit, is_terminal=terminal, is_final=final)


def initial_trace_fields(evidence):
    """No observation is invented if reset failed before capture."""
    return {
        "initial_terminal_evidence_source": np.asarray(evidence.get("source", "unavailable")),
        "initial_health": np.asarray(evidence.get("health", np.nan), np.float64),
        "initial_environment_step": np.asarray(evidence.get("step", np.nan), np.float64),
        "initial_native_time_limit": np.asarray(evidence.get("time_limit", np.nan), np.float64),
        "initial_is_terminal": np.asarray(evidence.get("is_terminal", False), bool),
        "initial_is_final": np.asarray(evidence.get("is_final", False), bool),
    }


def _array(trace, key):
    return np.asarray(trace[key]) if key in trace else None


def _check(value=None, source=None, reason=None):
    return dict(value=None if value is None else bool(value), source=source,
                reason=reason, status="unavailable" if value is None else "pass" if value else "fail")


def _finite(trace, key, count, width=None):
    value = _array(trace, key)
    if value is None:
        return _check(source=key, reason="not_recorded")
    if count is None or value.ndim < 2 or value.shape[0] != count or not value.size:
        return _check(source=key, reason="empty_or_misaligned_numeric_witness")
    if width is not None and value.shape != (count, width):
        return _check(source=key, reason="unexpected_shape")
    if not np.issubdtype(value.dtype, np.number):
        return _check(source=key, reason="nonnumeric_witness")
    return _check(np.isfinite(value).all(), source=key)


def _initial_property(trace):
    source = _array(trace, "initial_terminal_evidence_source")
    if source is None or source.ndim != 0 or str(source.item()) != INITIAL_SOURCE:
        return _check(reason="initial_flag_has_no_independent_observation_provenance")
    fields = [_array(trace, name) for name in
              ("initial_health", "initial_environment_step", "initial_native_time_limit")]
    if any(value is None or value.ndim != 0 or not np.issubdtype(value.dtype, np.number)
           or not np.isfinite(value).all() for value in fields):
        return _check(reason="initial_termination_inputs_unavailable")
    health, step, limit = (float(value) for value in fields)
    if step < 0 or step != int(step) or limit < 0:
        return _check(reason="initial_termination_inputs_invalid")
    final = health <= 0 or bool(limit and step >= limit)
    flag = _array(trace, "initial_is_final")
    if flag is None or flag.ndim != 0 or flag.dtype.kind != "b" or bool(flag) != final:
        return _check(reason="initial_final_flag_and_recorded_predicate_inputs_disagree")
    return _check(not final, source=INITIAL_SOURCE)


def evaluate_trace(trace, settings):
    observed = _array(trace, "observations")
    executed = _array(trace, "actions")
    proposed = _array(trace, "proposed_actions")
    count = len(proposed) if proposed is not None and proposed.ndim == 1 else None
    transitions = len(executed) if executed is not None and executed.ndim == 1 else None
    checks = {}
    if observed is None or observed.ndim != 4 or observed.shape[-1] != 3 or not observed.size:
        checks["observation_domain"] = _check(source="observations", reason="RGB_observation_witness_unavailable")
        checks["transition_observation_closure"] = _check(reason="RGB_observation_witness_unavailable")
    else:
        checks["observation_domain"] = _check(
            np.issubdtype(observed.dtype, np.number) and np.isfinite(observed).all()
            and np.all(observed >= settings["observation_low"])
            and np.all(observed <= settings["observation_high"]), source="observations")
        checks["transition_observation_closure"] = (
            _check(len(observed) == transitions + 1, source="observations/actions")
            if transitions is not None else _check(reason="executed_action_witness_unavailable"))
    checks["action_domain"] = (
        _check(np.issubdtype(proposed.dtype, np.integer) and np.all(proposed >= 0)
               and np.all(proposed < 17), source="proposed_actions")
        if count else _check(reason="nonempty_proposed_action_witness_unavailable"))
    checks["initial_not_terminal"] = _initial_property(trace)
    extension_checks = {}
    if settings.get("include_Dreamer_numerical_extension", False):
        extension_checks["actor_probabilities_finite"] = _finite(trace, "action_probabilities", count, 17)
        for key in ("latent_features", "rssm_deter", "rssm_stoch"):
            extension_checks[key + "_finite"] = _finite(trace, key, count)
    diagnostics = {"latent_projection_finite": _finite(trace, "latent_projection", count, 32)}
    if settings.get("check_achievement_monotonicity", False):
        achievements = _array(trace, "achievements")
        diagnostics["achievement_count_monotonicity"] = (
            _check(np.all(np.diff(achievements.astype(np.int64), axis=0) >= 0), source="achievements")
            if achievements is not None and transitions is not None
            and achievements.shape == (transitions + 1, 22)
            and np.issubdtype(achievements.dtype, np.integer)
            else _check(reason="aligned_achievement_count_witness_unavailable"))
    properties = {name: value["value"] for name, value in checks.items()}
    violated = [name for name, value in properties.items() if value is False]
    tested = any(value is not None for value in properties.values())
    return dict(schema=SCHEMA, properties=properties, property_evidence=checks,
                violated_properties=violated, native_alarm=bool(violated) if tested else None,
                Dreamer_extension={name: value["value"] for name, value in extension_checks.items()},
                extension_evidence=extension_checks, narrower_diagnostics=diagnostics,
                status="completed" if all(value is not None for value in properties.values()) else "partially_observed",
                native_alarm_scope="recorded_domain_properties_only; numerical_extensions_are_separate")
