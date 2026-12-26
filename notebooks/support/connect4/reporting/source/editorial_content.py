"""Small, data-driven narratives for the revised Connect Four RQ reports.

This module formats already computed reporting data. It never runs experiments,
changes empirical rows, computes inferential tests, reads Drive, or interprets an
unknown amendment schema. The parent adapter must apply verified replacement
rows before calling ``rq_findings`` and render native amendment evidence with its
own explicit provenance. The optional ``amendments`` argument is intentionally
accepted without interpreting undocumented fields.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


CONTRACT_PATH = Path(__file__).with_name("research_questions.json")


def research_question_contract() -> dict[str, Any]:
    return json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _integer(value: Any) -> bool:
    return _finite(value) and float(value).is_integer() and value >= 0


def _human(value: Any) -> str:
    return str(value).replace("_", " ")


def _rows(data: dict[str, Any], name: str) -> list[dict[str, Any]]:
    value = data.get(name, [])
    if not isinstance(value, list):
        return []
    return [row for row in value if isinstance(row, dict)]


def _common_clean(data: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        row for row in _rows(data, "common")
        if row.get("condition") == "clean"
        and _integer(row.get("n_complete_runs"))
        and row["n_complete_runs"] > 0
        and _finite(row.get("mean_fr"))
        and 0 <= row["mean_fr"] <= 1
    ]


def _panel_fraction(row: dict[str, Any] | None) -> str:
    if not row:
        return "unavailable"
    numerator, denominator = row.get("numerator"), row.get("denominator")
    if not (_integer(numerator) and _integer(denominator) and denominator > 0 and numerator <= denominator):
        return "unavailable"
    result = f"{int(numerator)}/{int(denominator)}"
    unknown = row.get("unknown")
    if _integer(unknown) and unknown:
        result += f" ({int(unknown)} unresolved)"
    return result


def rq_findings(data: dict[str, Any], amendments: Any = None) -> list[dict[str, Any]]:
    """Return seven narrative entries using the current presentation snapshot.

    Each result contains ``id``, ``title``, ``question``, ``findings`` (a list of
    plain strings), ``evidence`` (stable table/figure IDs), and ``limits`` (plain
    strings). Numbers are derived only from the supplied, already audited rows.
    Missing data lead to explicit availability prose, never invented zeros.
    ``amendments`` is reserved for the parent renderer's compatibility; native
    conclusions are not guessed from arbitrary dictionaries.
    """
    if not isinstance(data, dict):
        raise TypeError("rq_findings requires a publication-data dictionary")
    contract = research_question_contract()
    by_rq: dict[str, list[str]] = {f"RQ{i}": [] for i in range(1, 8)}
    clean = _common_clean(data)
    recovery = data.get("starla_observation_recovery", {})
    recovered = recovery.get("status") == "verified_saved_observations"

    if clean:
        frameworks = ", ".join(str(row.get("framework", "unnamed method")) for row in clean)
        by_rq["RQ1"].append(
            f"The clean-condition compatible complete-game cohort contains {len(clean)} evaluated implementations: "
            f"{frameworks}. Their common failure measure is loss or illegal action; draws remain neutral."
        )
        means = "; ".join(
            f"{row.get('framework', 'unnamed method')} {100 * row['mean_fr']:.2f}% "
            f"(n={int(row['n_complete_runs'])})" for row in clean
        )
        by_rq["RQ1"].append(
            "Clean-condition means of the complete-run common failure fractions are " + means + ". "
            "These values are conditional on the retained subject, generated starts and specified opponent; "
            "n counts completed tester runs, not independently trained agents."
        )
    else:
        by_rq["RQ1"].append(
            "No evaluable clean-condition complete-run common-failure summaries are supplied to this view. "
            "No missing framework result is replaced with zero."
        )
    by_rq["RQ1"].append(
        "S5-S7 report native decisions, procedure statuses and reference eligibility separately. "
        "Native outcome evidence and common task-failure exposure are not pooled into one detection rate."
    )

    ttf = _rows(data, "ttf_summary")
    count_keys = ("event_observed", "right_censored", "unavailable")
    if ttf and all(all(_integer(row.get(key)) for key in count_keys) for row in ttf):
        totals = {key: sum(int(row[key]) for row in ttf) for key in count_keys}
        by_rq["RQ2"].append(
            "The current first-common-failure summaries record "
            f"{totals['event_observed']:,} observed events, {totals['right_censored']:,} right-censored jobs "
            f"and {totals['unavailable']:,} jobs with unavailable common first-failure outcomes. "
            "These are job-level observation statuses, not native-alarm times or independent training trials."
        )
    else:
        by_rq["RQ2"].append(
            "First-failure status is reported only where the common endpoint and execution clock are available. "
            "An absent endpoint is not assigned an artificial discovery time."
        )
    by_rq["RQ2"].append(
        "S13 retains first-failure execution indices and clock eligibility. S16 reports the recorded "
        "execution-stream prefixes. They describe discovery progress; preparation and other computational "
        "costs are addressed separately in RQ4."
    )
    if recovered:
        by_rq["RQ2"].append(
            f"The verified STARLA-v2 saved-observation export supplies {recovery['eligible_clocks']}/"
            f"{recovery['clock_records']} eligible first-failure active marginal testing clocks. "
            "They are not campaign makespan or native-alarm times and do not repair cross-framework "
            "hardware comparability. Per-job values and provenance are in STARLA_v2_first_failure_clocks.csv."
        )

    by_rq["RQ3"].extend([
        "This report contributes MuZero-Connect Four only. It does not yet establish how effectiveness or "
        "efficiency varies across the seven selected configurations.",
        "The configuration settings, tested method scopes and endpoint eligibility are retained for the "
        "later combined analysis. Differences in agent, task, opponent, budget unit and evaluated variant "
        "must be considered together; they cannot be attributed solely to the MBRL algorithm."
    ])

    by_rq["RQ4"].extend([
        "S14 reports the recorded computational work and exclusive timing scopes; S15 retains missing-cost "
        "evidence. SF3 shows timing-record coverage, not a speed ranking.",
        "Recorded setup, generation, policy execution, native learning and analysis costs retain their "
        "measurement scope where available. Shared-asset production, nested timers, unknown historical "
        "training and hardware differences prevent a universal end-to-end wall-time total."
    ])

    sds = [float(row["sd_fr"]) * 100 for row in clean if _finite(row.get("sd_fr")) and row["sd_fr"] >= 0]
    if sds:
        by_rq["RQ5"].append(
            f"Across the {len(sds)} clean-condition common-cohort summaries with available sample SD, "
            f"between-run SD of the failure fraction ranges from {min(sds):.2f} to {max(sds):.2f} "
            "percentage points. S3 gives each implementation's mean, SD, valid support and recorded "
            "interval availability; the range is descriptive, not a stability ranking."
        )
    else:
        by_rq["RQ5"].append(
            "No clean-condition run-level sample SD is available in this presentation input. "
            "Stability cannot be inferred from an aggregate mean alone."
        )
    partial = [
        row for row in clean if _integer(row.get("selected_jobs"))
        and row["n_complete_runs"] < row["selected_jobs"]
    ]
    if partial:
        support = "; ".join(
            f"{row.get('framework', 'unnamed method')} {int(row['n_complete_runs'])}/{int(row['selected_jobs'])}"
            for row in partial
        )
        by_rq["RQ5"].append(
            "Incomplete clean-condition support remains visible: " + support + ". "
            "Complete-case variation may be affected by outcome-dependent attrition."
        )
    by_rq["RQ5"].append(
        "These repetitions vary the tester conditional on the retained frozen subject and shared assets. "
        "They do not measure independently trained-agent variation, and significance-test non-rejections "
        "do not demonstrate equivalence."
    )

    symptoms = [
        row for row in _rows(data, "symptoms")
        if _integer(row.get("eligible_games")) and row["eligible_games"] > 0
        and _integer(row.get("count")) and row["count"] > 0
    ]
    labels = sorted({str(row["symptom"]) for row in symptoms if row.get("symptom") is not None})
    if labels:
        by_rq["RQ6"].append(
            "The eligible common-game summaries contain the following observed labels: "
            + ", ".join(_human(label) for label in labels) + ". "
            "S17 and SF1/SF4 retain their framework- and condition-specific denominators."
        )
    else:
        by_rq["RQ6"].append(
            "No positive observable-failure label count is available in the supplied symptom summaries. "
            "The availability fields must be checked before interpreting this as an observed zero."
        )
    by_rq["RQ6"].append(
        "The trace-derived labels can co-occur. Their rates describe observed failure types, not independent "
        "underlying defects. Exact distinct failing cases, symptom coverage and failure rate remain separate "
        "measurements."
    )
    if recovered:
        by_rq["RQ6"].append(
            f"The verified supplemental STARLA-v2 export recovers labels for {recovery['primary_label_records']:,} "
            f"clean/sham primary games across {recovery['complete_primary_label_jobs']} complete tester runs. "
            "Only labels on verified failing games contribute to S17; the denominator remains all eligible "
            "games in the relevant condition. Fault-condition labels retain their separate saved-verdict "
            "source. Neither source is an independent trajectory replay."
        )

    panel = _rows(data, "panel")
    conditions = list(dict.fromkeys(str(row["condition"]) for row in panel if row.get("condition") is not None))
    by_rq["RQ7"].append(
        "The fixed held-out panel records component exercise, local component changes, tested-action "
        "changes and newly failing games separately. The injection and activation evidence must be considered "
        "before interpreting an absence of an alarm or behavioral failure."
    )
    panel_parts = []
    stages = (
        ("component_read", "read"),
        ("local_component_change", "local change"),
        ("tested_action_sequence_change", "action change"),
        ("new_observable_failure", "new failure"),
    )
    for condition in conditions:
        rows = [row for row in panel if str(row.get("condition")) == condition]
        indexed = {str(row.get("stage")): row for row in rows}
        if len(indexed) != len(rows):
            raise ValueError(f"Duplicate fixed-panel stage for {condition}")
        values = ", ".join(f"{label} {_panel_fraction(indexed.get(key))}" for key, label in stages)
        panel_parts.append(f"{_human(condition)}: {values}")
    if panel_parts:
        by_rq["RQ7"].append("Fixed-panel observations are " + "; ".join(panel_parts) + ".")
    by_rq["RQ7"].append(
        "F3 and S4 separately report matched behavioral exposure during tester execution: a faulty execution "
        "fails while its matched clean counterpart passes. Those tester denominators differ from the fixed "
        "panel and do not establish native-alarm recall. A panel zero does not prove absence of effects "
        "under every framework-specific intervention."
    )

    result = []
    for question in contract["questions"]:
        result.append({
            "id": question["id"],
            "title": question["title"],
            "question": question["question"],
            "findings": by_rq[question["id"]],
            "evidence": list(question["evidence"]),
            "limits": list(question["interpretation_boundaries"]),
        })
    return result
