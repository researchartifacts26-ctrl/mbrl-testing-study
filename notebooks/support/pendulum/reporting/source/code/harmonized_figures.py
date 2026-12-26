"""Seven publication-aligned PETS figures from typed, audited table-adapter rows.

This renderer performs no experiment, no source recovery and no statistical
inference. Numeric cells are supplied by the adapter. It preserves all 18
framework slots, missingness codes, exact source rows and explicit estimands.
The palette, physical width, typography and figure roles follow the verified
Taxi/Connect Four reporting reference; task-specific endpoints do not transfer.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np


VERSION = "pets_publication_closure_figures_v2"
ORDER = [
    "QD-Testing", "MDPFuzz", "CureFuzz", "Indago", "GMBT", "STARLA",
    "NR-RL", "pi-Fuzz", "SBF", "MDPMorph", "DLBT", "AdaStop", "CUSUM-RL",
    "F-Oracle", "AlphaTest", "RLMutation", "μPRL", "FS",
]
CONDITIONS = ["clean", "sham", "cem_low_elites", "dyn_delta_0p9", "member_lock_0"]
CONDITION_LABELS = {
    "clean": "Clean", "sham": "Sham", "cem_low_elites": "CEM reverse elites",
    "dyn_delta_0p9": "Dynamics delta 0.9", "member_lock_0": "Member lock 0",
}
PALETTE = ["#F6FAF9", "#E0F0EB", "#B9DDD5", "#83BDB5", "#4C9396", "#286A7D"]
MISSING = "#EBEFF0"
SLOTS = ["F1", "F2", "F3", "SF1", "SF2", "SF3", "SF4"]
STEMS = {
    "F1": "F1_pets_common_outcomes",
    "F2": "F2_pets_fault_observability",
    "F3": "F3_pets_selected_matched_exposure",
    "SF1": "SF1_pets_fault_symptoms",
    "SF2": "SF2_pets_first_event_status",
    "SF3": "SF3_pets_timing_coverage",
    "SF4": "SF4_pets_clean_sham_symptoms",
}
TITLES = {
    "F1": "Common task-failure exposure",
    "F2": "Independent fixed-input fault observability",
    "F3": "Selected matched-case failure attribution",
    "SF1": "Observable failure types under injected faults",
    "SF2": "Common first-failure observation status",
    "SF3": "Recorded timing-field coverage",
    "SF4": "Observable failure types in clean/sham conditions",
}
BASE_CAPTIONS = {
    "F1": (
        "Unweighted mean of complete eligible tester-run task-failure fractions, in percent. "
        "The declared primary Pendulum oracle is base task return <= -300 over a full 200-step "
        "episode. All 18 framework slots remain visible; native-only, mixed-role or otherwise "
        "ineligible measurements are not inserted into the common comparison. Numerators and "
        "denominators in the source CSV retain pooled bookkeeping counts, not the denominator "
        "of the unweighted mean. Tester repetitions are conditional on the saved subject, not "
        "independently trained agents. This is not an 18-way ranking."
    ),
    "F2": (
        "Twelve fixed starts were chosen before framework outcomes. The same panel is used "
        "for three fault recipes; A/B copies of the panel are counted once. Internal changes, "
        "action-sequence changes and fault-fail/clean-pass outcomes are separate observations. "
        "The saved fixed-panel draw check compares final RNG states, a weaker check than "
        "the selected-case request/layout validation in F3. Full traces were not replayed here. "
        "This is not framework-specific detection recall or a test-by-distinct-fault matrix."
    ),
    "F3": (
        "Fraction of selected saved-matched cases with a fault failure and clean pass. "
        "Original terminal summaries record successful initial-state, full-request, RNG and "
        "planner-draw checks; field-hash commitments and episode scalar links were reverified. "
        "The original full trace arrays were not newly replayed. Attribution applies only "
        "to these selected cases, not population sensitivity, detector accuracy or unique-bug "
        "counts. Inherited and opposite-direction outcomes remain separate in S4."
    ),
    "SF1": (
        "Recorded observable failure-type fractions for the eligible common cohort under "
        "the injected fault conditions. Numerators count the stated label and denominators "
        "are the adapter's explicit eligible episode counts. Labels may overlap; neither "
        "their sum nor their number is a count of distinct underlying defects. Normal "
        "200-step horizon truncation is administrative context, not itself a failure type. "
        "No missing trajectory-based subtype is invented from aggregate returns."
    ),
    "SF2": (
        "Common first-failure observation statuses across the selected unit stores. "
        "An applicable sequence with no observed failure is distinct from a sequence "
        "outside the declared common comparison. An unavailable common endpoint is not "
        "a right-censored failure. The supported position-counting convention is defined "
        "in S13: eligible-episode ordinals and separately verified recorded charged "
        "evaluation counts must not be confused with whole-campaign cost or elapsed time. "
        "This status display is not a speed ranking."
    ),
    "SF3": (
        "Coverage of recovered common-run session clocks, not a speed ranking. Closed "
        "recorded active clocks and first-failure clocks without a prior missing tail are "
        "distinct, overlapping indicators. A later interruption may leave first-failure time "
        "observed but total active time incomplete. Mixed-hardware runs remain in descriptive "
        "results. No clock is relabelled as complete end-to-end framework cost."
    ),
    "SF4": (
        "Observable common failure-type fractions for clean and sham conditions using "
        "the same definition and eligible episode denominator convention as SF1. Clean "
        "or sham task failure is not a detector false positive. Low return is a behavioral "
        "endpoint, not evidence of a unique implementation bug. Normal horizon truncation "
        "is not a failure type; missing labels are not filled with zero."
    ),
}
MISSING_LEGEND = "OUT outside common assay | NE not evaluated | UD data unavailable | INC inconclusive"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _plain(value):
    return str(value).replace("\u2011", "-").replace("\u2013", "-").replace("\u2014", " - ")


def _label(value):
    value = str(value)
    if value in CONDITION_LABELS:
        return CONDITION_LABELS[value]
    for condition, label in CONDITION_LABELS.items():
        if value.startswith(condition + "/"):
            return label + "\n" + value[len(condition) + 1:].replace("_", " ")
    return _plain(value).replace("_", " ")


def _wrap_label(value, width):
    return "\n".join(textwrap.fill(line, width=width, break_long_words=False,
                                  break_on_hyphens=False) for line in str(value).split("\n"))


def _valid_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _missing_code(row):
    explicit = row.get("missing_code") or row.get("code")
    if explicit:
        if explicit not in ("OUT", "NE", "UD", "INC"):
            raise ValueError(f"Unknown missingness code: {explicit!r}")
        return explicit
    status = str(row.get("status", "unavailable")).lower()
    if "outside" in status or "not_common" in status or status == "out":
        return "OUT"
    if "not_evaluated" in status or "not_allocated" in status or status == "ne":
        return "NE"
    if "inconclusive" in status or status == "inc":
        return "INC"
    return "UD"


def _csv_value(value):
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return value


def _write_csv(path, rows):
    preferred = ["row", "column", "value", "numerator", "denominator", "status", "reason",
                 "missing_code", "missing_reason_category"]
    keys = set().union(*(row.keys() for row in rows)) if rows else set()
    fields = [key for key in preferred if key in keys] + sorted(keys - set(preferred))
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key)) for key in fields})


def _style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "font.weight": "normal",
        "axes.labelweight": "normal", "axes.titleweight": "normal", "axes.titlesize": 8,
        "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "svg.hashsalt": VERSION,
    })


def _ordered_unique(values):
    return list(dict.fromkeys(values))


def _prepare_cells(figure_id, rows, spec):
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{figure_id}: require nonempty, explicitly scoped figure rows")
    lookup = {}
    for row in rows:
        if not isinstance(row, dict) or "row" not in row or "column" not in row:
            raise ValueError(f"{figure_id}: each figure record needs row and column")
        key = (row["row"], row["column"])
        if key in lookup:
            raise ValueError(f"{figure_id}: duplicate cell {key}")
        lookup[key] = dict(row)
    row_order = list(spec.get("row_order") or _ordered_unique(r["row"] for r in rows))
    if figure_id != "F2":
        column_order = list(spec.get("column_order") or ORDER)
        if set(column_order) != set(ORDER) or len(column_order) != len(ORDER):
            raise ValueError(f"{figure_id}: all 18 framework slots must be visible")
    else:
        column_order = list(spec.get("column_order") or _ordered_unique(r["column"] for r in rows))
    if len(set(row_order)) != len(row_order) or len(set(column_order)) != len(column_order):
        raise ValueError(f"{figure_id}: duplicate axis key")
    if any(r not in row_order or c not in column_order for r, c in lookup):
        raise ValueError(f"{figure_id}: supplied axis order would omit evidence")
    arr = np.full((len(row_order), len(column_order)), np.nan)
    complete = []
    for i, row_key in enumerate(row_order):
        for j, column_key in enumerate(column_order):
            row = lookup.get((row_key, column_key), {
                "row": row_key, "column": column_key, "value": None,
                "numerator": None, "denominator": None, "status": "unavailable",
                "reason": "No adapter-supplied observation for this explicit figure cell; not imputed zero",
                "renderer_inserted_missing_cell": True,
            })
            row = dict(row)
            value = row.get("value")
            if value is not None:
                if not _valid_number(value) or not -1e-10 <= float(value) <= 100 + 1e-10:
                    raise ValueError(f"{figure_id}: invalid percentage in {(row_key, column_key)}: {value!r}")
                denominator = row.get("denominator")
                if denominator is not None and (not _valid_number(denominator) or denominator <= 0):
                    raise ValueError(f"{figure_id}: numeric cell has invalid denominator")
                numerator = row.get("numerator")
                if numerator is not None and (not _valid_number(numerator) or numerator < 0):
                    raise ValueError(f"{figure_id}: numeric cell has invalid numerator")
                if numerator is not None and denominator is not None and numerator > denominator:
                    raise ValueError(f"{figure_id}: numerator exceeds denominator")
                # Do not require pooled ratio == unweighted mean run FR (F1).
                arr[i, j] = float(value)
                row["missing_code"] = ""
                row["missing_reason_category"] = "observed_zero" if value == 0 else "available"
            else:
                row["missing_code"] = _missing_code(row)
                row["missing_reason_category"] = row.get("status", "required_data_unavailable")
            complete.append(row)
    return arr, complete, row_order, column_order


def render_figure(figure_id, rows, output_dir, spec=None):
    if figure_id not in SLOTS:
        raise ValueError(f"Unknown publication figure slot {figure_id}")
    spec = dict(spec or {})
    arr, cells, row_order, column_order = _prepare_cells(figure_id, rows, spec)
    lookup = {(r["row"], r["column"]): r for r in cells}
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = STEMS[figure_id]
    _style()
    width = 7.16
    # Two-line row labels and rotated method names remain legible at print size.
    row_labels = spec.get("row_labels", {})
    column_labels = spec.get("column_labels", {})
    ylabel = [_wrap_label(row_labels.get(r, _label(r)), 24) for r in row_order]
    xlabel = [column_labels.get(c, _label(c)) for c in column_order]
    if len(column_order) <= 8:
        xlabel = [_wrap_label(value, 16) for value in xlabel]
    longest_lines = max((str(v).count("\n") + 1 for v in ylabel), default=1)
    row_height = 0.31 if longest_lines == 1 else 0.44
    left = 1.78 if figure_id in ("F2", "SF2", "SF3") else 1.48
    bottom = 1.18 if len(column_order) > 8 else 0.80
    top = 0.32
    has_missing = bool(np.isnan(arr).any())
    legend_height = 0.24 if has_missing else 0.12
    bottom += legend_height
    height = max(2.55, len(row_order) * row_height + bottom + top)
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([left / width, bottom / height,
                       (width - left - 0.66) / width, (height - bottom - top) / height])
    cmap = LinearSegmentedColormap.from_list("publication_soft_teal", PALETTE)
    cmap.set_bad(MISSING)
    im = ax.imshow(np.ma.masked_invalid(arr), vmin=0, vmax=100, cmap=cmap,
                   aspect="auto", interpolation="nearest")
    rotate = 58 if len(column_order) > 8 else 0
    ax.set_xticks(range(len(column_order)), xlabel, rotation=rotate,
                  ha="right" if rotate else "center", rotation_mode="anchor")
    ax.set_yticks(range(len(row_order)), ylabel)
    ax.tick_params(length=0, pad=3)
    ax.set_xticks(np.arange(-0.5, len(column_order), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(row_order), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.7)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    # No Connect Four cohort boundary is transferred into PETS's noncontiguous cohort.
    annotation = spec.get("annotation", "percent")
    for i, row_key in enumerate(row_order):
        for j, column_key in enumerate(column_order):
            record = lookup[(row_key, column_key)]
            value = arr[i, j]
            if np.isnan(value):
                text = record["missing_code"]
            elif annotation == "fraction" and len(column_order) <= 8:
                num, den = record.get("numerator"), record.get("denominator")
                text = f"{num:g}/{den:g}" if _valid_number(num) and _valid_number(den) else f"{value:.1f}"
            else:
                text = "100" if abs(value - 100) < 1e-8 else f"{value:.1f}"
            ax.text(j, i, text, ha="center", va="center",
                    color="white" if not np.isnan(value) and value > 68 else "#25383E",
                    fontsize=7 if len(column_order) > 12 else 8, fontweight="normal")
    cax = fig.add_axes([(width - 0.43) / width, bottom / height,
                       0.10 / width, (height - bottom - top) / height])
    colorbar = fig.colorbar(im, cax=cax, ticks=[0, 50, 100])
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(length=0, pad=2, labelsize=7)
    colorbar.ax.set_title("%", fontsize=8, pad=4)
    fig.text(0.025, 1 - 0.09 / height, f"{figure_id}. {TITLES[figure_id]}",
             fontsize=8, ha="left", va="top", color="#233C43")
    if has_missing:
        fig.text(0.025, 0.10 / height, MISSING_LEGEND, fontsize=6.6,
                 color="#25383E", ha="left", va="bottom")
    else:
        fig.text(0.025, 0.08 / height, "Exact support and scope: companion source-data CSV",
                 fontsize=6.6, color="#566C73", ha="left", va="bottom")
    for ext in ("pdf", "svg", "png"):
        metadata = {"Creator": VERSION} if ext == "pdf" else None
        if ext == "pdf":
            metadata.update({"CreationDate": None, "ModDate": None})
        elif ext == "svg":
            metadata = {"Date": None, "Creator": VERSION}
        fig.savefig(out / f"{stem}.{ext}", dpi=600, metadata=metadata)
    plt.close(fig)
    _write_csv(out / f"{stem}.csv", cells)
    caption = BASE_CAPTIONS[figure_id]
    supplied_caption = spec.get("caption") or spec.get("captions")
    if supplied_caption:
        if isinstance(supplied_caption, list):
            supplied_caption = " ".join(map(str, supplied_caption))
        caption = _plain(supplied_caption) + " " + caption
    caption += " Missingness codes distinguish unavailable or outside-scope cells from observed zero."
    return {
        "id": figure_id, "stem": stem, "title": TITLES[figure_id], "caption": caption,
        "units": "Percent", "scale": [0, 100], "row_order": row_order,
        "column_order": column_order, "framework_order": column_order if figure_id != "F2" else None,
        "font": "DejaVu Sans regular 8 pt; dense cell labels 7 pt",
        "width_inches": width, "height_inches": height, "png_dpi": 600,
        "data_file": f"{stem}.csv", "data_sha256": sha256(out / f"{stem}.csv"),
        "outputs": {ext: {"path": f"{stem}.{ext}", "sha256": sha256(out / f"{stem}.{ext}")}
                    for ext in ("pdf", "svg", "png")},
        "missing": MISSING_LEGEND, "source_rows": len(rows), "display_cells": len(cells),
        "renderer_inserted_missing_cells": sum(bool(r.get("renderer_inserted_missing_cell")) for r in cells),
        "source_reference": spec.get("source", "publication adapter figure_data; full inputs in the report manifest"),
        "generation": "Typed adapter rows only; no empirical arrays embedded in renderer",
        "renderer_version": VERSION,
    }


def build_figures(bundle, output_dir):
    """Render every shared slot; return a list usable by the publication renderer."""
    if not isinstance(bundle, dict) or not isinstance(bundle.get("figure_data"), dict):
        raise TypeError("Expected build_tables output with a figure_data dictionary")
    data = bundle["figure_data"]
    missing = [key for key in SLOTS if key not in data]
    if missing:
        raise ValueError(f"Publication figure slots missing from adapter: {missing}")
    specs = bundle.get("figure_specs", {})
    if isinstance(specs, list):
        specs = {spec["id"]: spec for spec in specs}
    if not isinstance(specs, dict):
        raise TypeError("figure_specs must be a dictionary keyed by figure ID or a list of ID objects")
    result = [render_figure(key, data[key], output_dir, specs.get(key, {})) for key in SLOTS]
    manifest = Path(output_dir) / "figure_manifest.json"
    manifest.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
                        encoding="utf-8")
    return result
