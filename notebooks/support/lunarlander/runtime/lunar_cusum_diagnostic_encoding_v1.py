"""Narrow, explicit CUSUM diagnostic encoding for supplemental recovery.

This module does not patch the original package, read or write experiment files,
collect trajectories, fit a model, change a budget, or alter a statistical gate.
Call ``sanitize_cusum_diagnostics`` on the original procedure's returned result,
then save the returned copy with an amendment identifying this helper and the
original trajectory/checkpoint evidence. Original evidence remains unchanged.

The original FQI implementation can correctly reject a rank-deficient design
while returning an infinite condition number in its diagnostic dictionary.
Strict campaign JSON cannot represent that diagnostic. Only those explicitly
identified diagnostic locations may be converted to null here. Unknown numeric
problems, including nonfinite probabilities or statistics, are rejected.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import math
from numbers import Integral, Real


ENCODING_SCHEMA = "cusum_condition_diagnostics_json_v1"
RECEIPT_FIELD = "diagnostic_encoding_receipt"
CONDITION_FIELDS = frozenset({"design_condition_number", "Bellman_condition_number"})


class DiagnosticEncodingError(ValueError):
    """A result cannot be repaired under the narrow diagnostic-only amendment."""


def _path_text(path):
    return "/" + "/".join(str(part).replace("~", "~0").replace("/", "~1") for part in path)


def _nonfinite_values(value, path=()):
    if isinstance(value, Mapping):
        for key, child in value.items():
            if not isinstance(key, str):
                raise DiagnosticEncodingError(f"Non-string result key at {_path_text(path)}")
            yield from _nonfinite_values(child, path + (key,))
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            yield from _nonfinite_values(child, path + (index,))
    elif isinstance(value, Real) and not isinstance(value, Integral):
        if not math.isfinite(float(value)):
            yield path, float(value)
    elif value is not None and not isinstance(value, (str, bool, Integral)):
        raise DiagnosticEncodingError(
            f"Unsupported diagnostic payload type {type(value).__name__} at {_path_text(path)}"
        )


def _is_condition_diagnostic(path):
    return (
        len(path) == 4
        and path[0] == "split_diagnostics"
        and isinstance(path[1], int)
        and path[2] in {"before", "after"}
        and path[3] in CONDITION_FIELDS
    )


def sanitize_cusum_diagnostics(result):
    """Return a JSON-safe copy of an already-inconclusive CUSUM result.

    Finite results are copied unchanged. For an inconclusive, ineligible result
    whose alarm and p-value are both null, positive infinity or NaN is allowed
    only at ``split_diagnostics[i].before/after.<condition-number field>`` and
    only when that segment already has ``identified=False``. The numeric field
    becomes null and an explicit diagnostic-encoding receipt records its path,
    original numeric class, and reason. No statistical value is recomputed.

    Negative infinite condition numbers, nonfinite values elsewhere, and
    contradictory eligible/computed results raise ``DiagnosticEncodingError``.
    A prior successful application is idempotent. Caller-owned input is never
    mutated, including on errors.
    """
    if not isinstance(result, Mapping) or result.get("framework") != "CUSUM-RL":
        raise DiagnosticEncodingError("Expected an identified CUSUM-RL result")
    if result.get("claim") != "environment_optimal_Q_stationarity":
        raise DiagnosticEncodingError("Unexpected claim; this helper only encodes CUSUM stationarity diagnostics")

    # Validate every numeric location before making any change, including
    # probabilities/statistics that would otherwise be silently masked.
    nonfinite = list(_nonfinite_values(result))
    for path, value in nonfinite:
        if not _is_condition_diagnostic(path):
            raise DiagnosticEncodingError(f"Nonfinite value outside allowed condition diagnostics: {_path_text(path)}")
        if math.isinf(value) and value < 0:
            raise DiagnosticEncodingError(f"Invalid negative condition number: {_path_text(path)}")

    out = deepcopy(dict(result))
    if not nonfinite:
        return out
    if RECEIPT_FIELD in result:
        raise DiagnosticEncodingError("Existing encoding receipt does not authorize additional nonfinite replacements")
    if (
        not str(result.get("status", "")).startswith("inconclusive_")
        or result.get("inference_eligible") is not False
        or result.get("native_alarm") is not None
        or result.get("p_value") is not None
    ):
        raise DiagnosticEncodingError("Nonfinite diagnostic repair requires an already-inconclusive, ineligible result with no alarm or p-value")

    changes = []
    for path, value in nonfinite:
        segment = out[path[0]][path[1]][path[2]]
        if segment.get("identified") is not False:
            raise DiagnosticEncodingError(f"Segment was not already rejected by the original fit: {_path_text(path[:-1])}")
        kind = "nan" if math.isnan(value) else "positive_infinity"
        segment[path[3]] = None
        changes.append({
            "path": _path_text(path),
            "field": path[3],
            "original_numeric_class": kind,
            "replacement": None,
            "reason": "Nonfinite condition-number diagnostic cannot be represented in strict JSON; original unidentified-segment verdict is preserved",
            "original_segment_reason": segment.get("reason"),
        })
    out[RECEIPT_FIELD] = {
        "schema": ENCODING_SCHEMA,
        "scope": "diagnostic_representation_only",
        "changes": changes,
        "replacement_count": len(changes),
        "statistical_gates_changed": False,
        "probabilities_or_statistics_changed": False,
        "original_evidence_mutated": False,
        "additional_physical_executions": 0,
        "interpretation": "This receipt makes an existing inconclusive result serializable; it does not establish support, stationarity, or a successful test",
    }
    # Defensive check of the exact emitted copy, not of a lossy JSON coercion.
    if list(_nonfinite_values(out)):
        raise DiagnosticEncodingError("Nonfinite value remains after diagnostic encoding")
    return out
