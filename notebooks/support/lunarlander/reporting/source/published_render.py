"""Evidence-neutral table/figure renderer for the LunarLander contribution.

This module contains publication metadata and appearance rules, not results.
It accepts already-normalized records and never estimates an absent observation,
recalculates an experimental endpoint, imports campaign code, or accesses Drive.
Full-precision CSV/JSON data are distinct from compact PDF/LaTeX display views.

``render_report(root, tables, figure_specs, table_metadata=..., report_metadata=...)``
expects tables keyed by T1--T5 / S1--S23 and figure specifications keyed by
F1/F2/F3/SF1--SF4. A heatmap specification has ``columns`` and ``cells``; each
cell supplies ``framework``, ``column``, ``value``, ``status`` and provenance.
Framework heatmaps always retain the 18 declared framework slots. F2 may instead
set explicit ``rows`` and ``row_key='condition'`` for a fault-by-stage view.
Unknown, missing, inconclusive, invalid and inapplicable cells remain missing,
not zero. Numeric values in a missing-status cell are rejected, not concealed.

The rendering manifest records display omissions, exact source checksums, slot
status and generator scope. Successfully creating files does not certify their
scientific validity, campaign completeness or publication readiness.
"""
from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import textwrap
from typing import Any, Mapping, Sequence
import uuid


VERSION = "lunarlander_normalized_renderer_v1"
FRAMEWORK_ORDER = (
    "QD-Testing", "MDPFuzz", "CureFuzz", "Indago", "GMBT", "STARLA", "NR-RL",
    "pi-Fuzz", "SBF", "MDPMorph", "DLBT", "AdaStop", "CUSUM-RL", "F-Oracle",
    "AlphaTest", "RLMutation", "μPRL", "FS",
)
PALETTE = ("#F6FAF9", "#E0F0EB", "#B9DDD5", "#83BDB5", "#4C9396", "#286A7D")
MISSING_COLOR = "#EBEFF0"
FONT_FAMILY = "DejaVu Sans"
FONT_POINTS = 8
FIGURE_WIDTH = 7.16
PNG_DPI = 600

TABLE_TITLES = {
    "T1": "Selected LunarLander subject and evidence coverage",
    "T2": "LunarLander design and settings",
    "T3": "Framework scope, native coverage and comparison eligibility",
    "T4": "Injected-fault activation and observed effects",
    "T5": "Measurement and comparison rules",
    "S1": "Configured framework mechanisms, settings and fidelity",
    "S2": "Execution coverage and physical denominators",
    "S3": "Common task outcomes across runs",
    "S4": "Matched behavioral fault exposure and inherited failures",
    "S5": "Native decisions and reference coverage",
    "S6": "Operational alarm-reference cross-tabulations",
    "S7": "Native-reference claim definitions and rate eligibility",
    "S8": "MDPMorph relation selection and limits",
    "S9": "Recorded MDPMorph decision audit",
    "S10": "Retained GMBT variant and guidance evidence",
    "S11": "Statistical reconciliation and verification scope",
    "S12": "Clean–fault inference coverage and native scope",
    "S13": "First-task-failure events, clocks and censoring",
    "S14": "Recorded computational work and cost intervals",
    "S15": "Recorded cost gaps",
    "S16": "Saved budget-prefix observations",
    "S17": "Observable LunarLander failure types",
    "S18": "Recorded μPRL population outcomes and limits",
    "S19": "Unsupported or deferred metrics and sensitivity analyses",
    "S20": "Provenance and verification scope",
    "S21": "Recorded experimental and reporting environments",
    "S22": "Machine-readable result-table inventory and schemas",
    "S23": "Subject training, inference/search and seed settings",
}
FIGURE_TITLES = {
    "F1": "Common-task outcome overview",
    "F2": "Injected-fault observability",
    "F3": "Matched behavioral fault exposure",
    "SF1": "Fault-condition failure-type panels",
    "SF2": "First-task-failure observation status",
    "SF3": "Cost and timing measurement coverage",
    "SF4": "Baseline failure-type overview",
}
FIGURE_LIMITS = {
    "F1": "All 18 framework slots remain visible. Incompatible policy cohorts must not be pooled or ranked together.",
    "F2": "Stage-specific units and denominators are retained; this is not an assumed nested funnel.",
    "F3": "Matched newly failing episodes or eligible runs measure behavioral exposure, not native detector recall.",
    "SF1": "Observable failure labels may overlap and are not distinct underlying defects; retain every eligible condition in the data.",
    "SF2": "Events, justified right-censoring, interruptions and unavailable or inapplicable endpoints are distinct.",
    "SF3": "Coverage of recorded timing is not a cross-hardware speed ranking; missing time is not zero.",
    "SF4": "Baseline policy cohorts and LunarLander failure labels must remain separate from native-learning cohorts.",
}
MISSING_CODES = {
    "NA": "not applicable", "OUT": "outside this comparison cohort", "NE": "not evaluated",
    "UD": "data unavailable", "INC": "inconclusive", "INV": "invalid",
    "FAIL": "failed", "PART": "incomplete", "PEND": "pending verification",
}
_MISSING_STATUS_WORDS = (
    "unavailable", "inapplicable", "not_applicable", "not_evaluated", "not_allocated",
    "inconclusive", "invalid", "failed", "pending", "blocked", "unsupported",
    "outside", "excluded", "deferred", "incomplete", "insufficient", "unverified",
    "not_comparable", "no_eligible", "missing",
)
_CELL_REQUIRED_EXPORT_FIELDS = (
    "framework", "row", "column", "value", "numerator", "denominator", "status",
    "reason", "source", "aggregation", "missing_code",
)


def _plain(value: Any) -> Any:
    """Require JSON-compatible, finite normalized values; no silent imputation."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite data must be supplied as None with an explicit status and reason")
        return value
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "item"):
        return _plain(value.item())
    raise TypeError(f"Unnormalized value of type {type(value).__name__}")


def _json_text(value: Any) -> str:
    return json.dumps(_plain(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def _safe_directory(path: Path) -> Path:
    """Prevent rendering through a pre-existing link or non-directory ancestor."""
    path = path.absolute()
    for ancestor in [*reversed(path.parents), path]:
        if ancestor.is_symlink() or (ancestor.exists() and not ancestor.is_dir()):
            raise ValueError(f"Unsafe rendering output directory: {ancestor}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _safe_target(path: Path) -> Path:
    path = path.absolute()
    _safe_directory(path.parent)
    if path.is_symlink():
        raise ValueError(f"Rendering output must not be a symlink: {path}")
    if path.exists():
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError(f"Rendering output must be a singly linked regular file: {path}")
    return path


def _write_text(path: Path, text: str) -> None:
    path = _safe_target(path)
    temporary = path.with_name(path.name + ".partial_" + uuid.uuid4().hex)
    with temporary.open("x", encoding="utf-8", newline="") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _columns(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    return list(dict.fromkeys(k for row in rows for k in row))


def _write_records(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str] | None = None) -> None:
    fields = list(columns or _columns(rows) or ["status", "reason"])
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="raise", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        record = {}
        for key in fields:
            value = row.get(key)
            if isinstance(value, (dict, list, tuple)):
                value = json.dumps(_plain(value), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            record[key] = "" if value is None else value
        writer.writerow(record)
    _write_text(path, buffer.getvalue())


def _file_record(path: Path, root: Path) -> dict[str, Any]:
    return {"path": path.relative_to(root).as_posix(), "sha256": _sha256(path), "bytes": path.stat().st_size}


def _status_code(status: str) -> str:
    low = status.lower().replace("-", "_").replace(" ", "_")
    if any(term in low for term in ("outside", "excluded", "not_comparable")):
        return "OUT"
    if any(term in low for term in ("not_applicable", "inapplicable", "unsupported")):
        return "NA"
    if any(term in low for term in ("not_evaluated", "not_allocated")):
        return "NE"
    if "inconclusive" in low:
        return "INC"
    if "invalid" in low:
        return "INV"
    if "failed" in low:
        return "FAIL"
    if any(term in low for term in ("incomplete", "interrupted", "partial")):
        return "PART"
    if any(term in low for term in ("pending", "unverified", "blocked", "deferred")):
        return "PEND"
    return "UD"


def _is_missing_status(status: str) -> bool:
    low = status.lower().replace("-", "_").replace(" ", "_")
    return any(term in low for term in _MISSING_STATUS_WORDS)


def normalize_figure_cells(spec: Mapping[str, Any]) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    """Expand only missing display slots; never derive, average or fill a value.

    Missing placeholders explicitly state that no normalized observation was
    supplied. Existing cell fields, status, precision and provenance are retained.
    Callers must aggregate or stratify distinct cohorts before rendering a cell.
    """
    row_key = str(spec.get("row_key", "framework"))
    framework_view = row_key == "framework"
    if framework_view and "rows" in spec and list(spec["rows"]) != list(FRAMEWORK_ORDER):
        raise ValueError("Framework views must preserve all 18 slots in the declared display order")
    rows = list(FRAMEWORK_ORDER) if framework_view else [str(x) for x in spec.get("rows", [])]
    columns = [str(x) for x in spec.get("columns", [])]
    if not rows or not columns:
        raise ValueError("A figure requires explicit nonempty rows and columns")
    if len(rows) != len(set(rows)) or len(columns) != len(set(columns)):
        raise ValueError("Figure rows and columns must be unique")
    alias_map = dict(spec.get("framework_aliases", {}))
    if any(target not in FRAMEWORK_ORDER for target in alias_map.values()):
        raise ValueError("Framework aliases must map to a declared display name")
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for original in spec.get("cells", []):
        if not isinstance(original, Mapping):
            raise TypeError("Each figure cell must be a mapping")
        cell = _plain(dict(original))
        row = str(cell.get(row_key, cell.get("row", "")))
        if framework_view:
            row = alias_map.get(row, row)
        column = str(cell.get("column", ""))
        if row not in rows or column not in columns:
            raise ValueError(f"Unknown figure coordinate {row!r}, {column!r}; no silent exclusion is allowed")
        if (row, column) in lookup:
            raise ValueError(f"Duplicate figure cell {row!r}, {column!r}; stratify distinct cohorts")
        value = cell.get("value")
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError("Figure values must be finite numbers or None")
            if _is_missing_status(str(cell.get("status", ""))):
                raise ValueError("A missing/ineligible-status cell cannot contain a plotted numeric value")
            if cell.get("denominator") is not None and cell["denominator"] <= 0:
                raise ValueError("A plotted rate/count with a supplied denominator requires a positive denominator")
        cell[row_key] = row
        cell["row"] = row
        cell["column"] = column
        cell["value"] = value
        cell.setdefault("status", "provided_numeric_observation" if value is not None else "unavailable")
        cell.setdefault("reason", "" if value is not None else "The supplied record does not contain an eligible value")
        cell.setdefault("source", str(spec.get("source", "not_supplied")))
        cell.setdefault("aggregation", str(spec.get("aggregation", "caller_supplied; no renderer aggregation")))
        cell.setdefault("numerator", None)
        cell.setdefault("denominator", None)
        cell["missing_code"] = str(cell.get("missing_code") or _status_code(str(cell["status"]))) if value is None else ""
        if cell["missing_code"] and cell["missing_code"] not in MISSING_CODES:
            raise ValueError(f"Unrecognized missing-cell code {cell['missing_code']!r}")
        lookup[(row, column)] = cell
    expanded = []
    for row in rows:
        for column in columns:
            if (row, column) not in lookup:
                status = str(spec.get("missing_status", "unavailable"))
                lookup[(row, column)] = {
                    row_key: row, "row": row, "column": column, "value": None,
                    "numerator": None, "denominator": None, "status": status,
                    "reason": str(spec.get("missing_reason", "No normalized observation supplied for this endpoint/cohort")),
                    "source": str(spec.get("source", "not_supplied")),
                    "aggregation": str(spec.get("aggregation", "not_applicable_to_missing_cell")),
                    "missing_code": _status_code(status),
                }
            expanded.append(lookup[(row, column)])
    return rows, columns, expanded


def _scale(spec: Mapping[str, Any], cells: Sequence[Mapping[str, Any]]) -> tuple[float, float]:
    kind = str(spec.get("value_kind", "percent"))
    if kind not in {"percent", "fraction", "count", "numeric"}:
        raise ValueError(f"Unsupported figure value_kind {kind!r}")
    values = [float(cell["value"]) for cell in cells if cell.get("value") is not None]
    default_max = 100.0 if kind == "percent" else 1.0 if kind == "fraction" else max([1.0, *values])
    vmin = float(spec.get("vmin", 0.0))
    vmax = float(spec.get("vmax", default_max))
    if not math.isfinite(vmin) or not math.isfinite(vmax) or vmin >= vmax:
        raise ValueError("Figure scale must be finite and have vmin < vmax")
    if kind == "percent" and (vmin < 0 or vmax > 100):
        raise ValueError("Percent scale must lie within 0--100")
    if kind == "fraction" and (vmin < 0 or vmax > 1):
        raise ValueError("Fraction scale must lie within 0--1")
    for value in values:
        if not vmin <= value <= vmax:
            raise ValueError(f"Out-of-scale value {value!r}; values are rejected rather than clipped")
    return vmin, vmax


def _annotation(cell: Mapping[str, Any], spec: Mapping[str, Any]) -> str:
    value = cell.get("value")
    if value is None:
        return str(cell["missing_code"])
    mode = str(spec.get("annotation", "value"))
    if mode == "fraction":
        numerator, denominator = cell.get("numerator"), cell.get("denominator")
        if numerator is None or denominator is None or denominator <= 0:
            raise ValueError("Fraction annotations require the actual numerator and positive denominator")
        numerator_text, denominator_text = f"{numerator:g}", f"{denominator:g}"
        text = numerator_text + "/" + denominator_text
        return text if len(text) <= 10 else numerator_text + "/\n" + denominator_text
    if mode != "value":
        raise ValueError("annotation must be 'value' or 'fraction'")
    if spec.get("value_kind") == "count" and float(value).is_integer():
        return f"{int(value):,}"
    precision = int(spec.get("annotation_decimals", 1))
    if not 0 <= precision <= 6:
        raise ValueError("annotation_decimals must be between 0 and 6")
    return f"{value:.{precision}f}"


def _wrapped_label(value: str, width: int = 24) -> str:
    return "\n".join(textwrap.fill(line, width=width, break_long_words=True, break_on_hyphens=False)
                     for line in str(value).splitlines())


def _text_color(rgba: Sequence[float]) -> str:
    def linear(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    luminance = sum(w * linear(c) for w, c in zip((0.2126, 0.7152, 0.0722), rgba))
    dark_luminance = sum(w * linear(c / 255) for w, c in zip((0.2126, 0.7152, 0.0722), (0x25, 0x38, 0x3E)))
    white_contrast = 1.05 / (luminance + 0.05)
    dark_contrast = (luminance + 0.05) / (dark_luminance + 0.05)
    return "white" if white_contrast >= dark_contrast else "#25383E"


def _figure_rc() -> dict[str, Any]:
    """Use the approved typography for both artist creation and file export."""
    return {
        "font.family": FONT_FAMILY, "font.size": FONT_POINTS, "font.weight": "normal",
        "axes.labelweight": "normal", "axes.titleweight": "normal", "axes.titlesize": 8,
        "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    }


def _plot_heatmap(rows: Sequence[str], columns: Sequence[str], cells: Sequence[Mapping[str, Any]],
                  figure_id: str, spec: Mapping[str, Any], vmin: float, vmax: float):
    # Plotting dependencies are lazy: inspecting metadata does not need them.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    import numpy as np

    lookup = {(cell["row"], cell["column"]): cell for cell in cells}
    arr = np.full((len(rows), len(columns)), np.nan)
    for i, row in enumerate(rows):
        for j, column in enumerate(columns):
            if lookup[(row, column)].get("value") is not None:
                arr[i, j] = float(lookup[(row, column)]["value"])
    present_codes = [code for code in MISSING_CODES if any(cell.get("missing_code") == code for cell in cells)]
    legend = " | ".join(f"{code}: {MISSING_CODES[code]}" for code in present_codes)
    legend_lines = textwrap.wrap(legend, width=104, break_long_words=False) if legend else []
    if legend_lines:
        legend_lines.append("Missing statuses do not mean zero. Exact status, reason and denominators are in the companion CSV.")
    title = f"{figure_id}. {spec.get('title', FIGURE_TITLES.get(figure_id, figure_id))}"
    title_lines = textwrap.wrap(title, width=82)
    banner = str(spec.get("banner", ""))
    title_space = 0.18 * len(title_lines) + 0.10 + (0.22 if banner else 0.0)
    row_labels = dict(spec.get("row_labels", {}))
    column_labels = dict(spec.get("column_labels", {}))
    xlabels = [_wrapped_label(column_labels.get(c, c), width=24) for c in columns]
    ylabels = [_wrapped_label(row_labels.get(r, r), width=23) for r in rows]
    longest_xlabel = max((max(map(len, label.splitlines())) for label in xlabels), default=0)
    bottom = max(1.16, 0.054 * longest_xlabel + 0.30) + 0.13 * len(legend_lines)
    left = max(1.18, min(1.90, 0.056 * max(max(map(len, x.splitlines())) for x in ylabels) + 0.12))
    right = 0.76
    max_y_lines = max(len(x.splitlines()) for x in ylabels)
    row_height = max(0.28, 0.13 * max_y_lines + 0.08)
    body_height = max(1.26, row_height * len(rows))
    height = max(3.45, bottom + body_height + title_space + 0.18)

    with plt.rc_context(_figure_rc()):
        fig = plt.figure(figsize=(FIGURE_WIDTH, height))
        ax = fig.add_axes([left / FIGURE_WIDTH, bottom / height,
                           (FIGURE_WIDTH - left - right) / FIGURE_WIDTH,
                           (height - bottom - title_space - 0.13) / height])
        cmap = LinearSegmentedColormap.from_list("agreed_soft_teal", PALETTE)
        cmap.set_bad(MISSING_COLOR)
        norm = Normalize(vmin=vmin, vmax=vmax, clip=False)
        # An image artist embeds a raster even in SVG/PDF. Explicit cell edges
        # retain the same integer cell centers and first-row-at-top orientation
        # while exporting every heatmap cell as vector geometry.
        im = ax.pcolormesh(np.arange(len(columns) + 1) - 0.5,
                          np.arange(len(rows) + 1) - 0.5,
                          np.ma.masked_invalid(arr), cmap=cmap, norm=norm,
                          shading="flat", edgecolors="none", antialiased=False,
                          rasterized=False)
        ax.set_xlim(-0.5, len(columns) - 0.5)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_aspect("auto")
        ax.set_xticks(range(len(columns)), xlabels, rotation=58, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(len(rows)), ylabels)
        ax.tick_params(length=0, pad=3)
        ax.set_xticks(np.arange(-0.5, len(columns), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.7)
        ax.tick_params(which="minor", bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for i, row in enumerate(rows):
            for j, column in enumerate(columns):
                cell = lookup[(row, column)]
                color = "#25383E" if cell.get("value") is None else _text_color(cmap(norm(float(cell["value"]))))
                ax.text(j, i, _annotation(cell, spec), ha="center", va="center", color=color,
                        fontsize=8, fontweight="normal")
        cbax = fig.add_axes([(FIGURE_WIDTH - 0.53) / FIGURE_WIDTH, bottom / height,
                             0.10 / FIGURE_WIDTH, (height - bottom - title_space - 0.13) / height])
        cb = fig.colorbar(im, cax=cbax, ticks=[vmin, (vmin + vmax) / 2, vmax])
        # Matplotlib may rasterize long colorbar gradients independently of the
        # heatmap; keep the legend vector as well.
        if cb.solids is not None:
            cb.solids.set_rasterized(False)
            # Matching vector edges suppress viewer-dependent white stitching
            # between adjacent colorbar strips without rasterizing the legend.
            cb.solids.set_edgecolor("face")
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=0, pad=2, labelsize=7)
        cb.ax.set_title(str(spec.get("color_label", {"percent": "%", "fraction": "Fraction",
                           "count": "Count", "numeric": "Value"}[str(spec.get("value_kind", "percent"))])),
                        fontsize=7, pad=5, loc="left")
        fig.text(0.025, 1 - 0.08 / height, "\n".join(title_lines), ha="left", va="top",
                 fontsize=9, color="#25383E", fontweight="normal")
        if banner:
            fig.text(0.025, 1 - (0.08 + 0.18 * len(title_lines) + 0.05) / height,
                     banner, ha="left", va="top", fontsize=8, color="#286A7D")
        if legend_lines:
            fig.text(0.025, 0.06 / height, "\n".join(legend_lines), ha="left", va="bottom",
                     fontsize=6.7, color="#25383E", linespacing=1.35)
        fig.canvas.draw()
        bbox = fig.get_tightbbox(fig.canvas.get_renderer())
        # Small antialiasing differences are tolerated, but not clipped labels.
        if bbox.x0 < -0.01 or bbox.y0 < -0.01 or bbox.x1 > FIGURE_WIDTH + 0.01 or bbox.y1 > height + 0.01:
            plt.close(fig)
            raise ValueError("Figure labels exceed the fixed-width canvas; shorten display labels or split the supplied columns")
        return fig, height


def render_heatmap(output_root: str | Path, figure_id: str, specification: Mapping[str, Any]) -> dict[str, Any]:
    """Render a verified-normalized figure, with independently auditable data.

    At most six columns are displayed per panel by default. Wide specifications
    retain every supplied column in consecutive panels, without selecting by
    values. A multi-panel figure has one vector multipage PDF plus per-panel
    vector SVG and 600-dpi PNG files. Display width is exactly 7.16 inches.
    """
    if figure_id not in FIGURE_TITLES:
        raise ValueError(f"Unknown publication figure ID {figure_id!r}")
    spec = _plain(dict(specification))
    rows, columns, cells = normalize_figure_cells(spec)
    vmin, vmax = _scale(spec, cells)
    output = _safe_directory(Path(output_root))
    stem = f"{figure_id}_MuZero_Lunar_Lander"
    data_csv, data_json = output / f"{stem}.csv", output / f"{stem}.json"
    fields = list(dict.fromkeys([*_CELL_REQUIRED_EXPORT_FIELDS, *_columns(cells)]))
    _write_records(data_csv, cells, fields)
    _write_text(data_json, _json_text(cells))
    panel_size = int(spec.get("max_columns_per_panel", 6))
    if not 1 <= panel_size <= 8:
        raise ValueError("max_columns_per_panel must be 1--8 to preserve readable 8-point annotations")
    panels = [columns[start:start + panel_size] for start in range(0, len(columns), panel_size)]
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    output_files = []
    panel_metadata = []
    pdf_path = _safe_target(output / f"{stem}.pdf")
    # Backends consult fonttype at save time, after _plot_heatmap's creation
    # context has ended. Keep this context active until PdfPages is closed.
    with plt.rc_context(_figure_rc()), PdfPages(pdf_path, metadata={
            "Title": str(spec.get("title", FIGURE_TITLES[figure_id])),
            "Subject": "Saved-evidence visualization; validity governed by explicit status",
            "Creator": VERSION}) as pdf:
        for index, panel_columns in enumerate(panels, 1):
            panel_cells = [cell for cell in cells if cell["column"] in panel_columns]
            panel_spec = dict(spec)
            if len(panels) > 1:
                panel_spec["title"] = str(spec.get("title", FIGURE_TITLES[figure_id])) + f" - panel {index}/{len(panels)}"
            fig, height = _plot_heatmap(rows, panel_columns, panel_cells, figure_id, panel_spec, vmin, vmax)
            try:
                pdf.savefig(fig)
                panel_stem = stem + (f"_panel_{index:02d}" if len(panels) > 1 else "")
                files = {}
                for ext in ("svg", "png"):
                    path = _safe_target(output / f"{panel_stem}.{ext}")
                    fig.savefig(path, dpi=PNG_DPI)
                    output_files.append(path)
                    files[ext] = path.name
                panel_metadata.append({"panel": index, "columns": panel_columns,
                                       "width_inches": FIGURE_WIDTH, "height_inches": height, "files": files})
            finally:
                plt.close(fig)
    output_files.insert(0, pdf_path)
    caption = str(spec.get("caption", spec.get("note", "")))
    caption += (" " if caption else "") + FIGURE_LIMITS[figure_id]
    caption += " Missing cells retain their explicit status; none is imputed as zero. All numeric values and aggregation definitions are supplied by the analysis, not calculated by this renderer."
    _write_text(output / f"{stem}_caption.txt", caption + "\n")
    return {
        "id": figure_id, "title": str(spec.get("title", FIGURE_TITLES[figure_id])),
        "status": str(spec.get("status", "rendered_supplied_cells")),
        "reason": str(spec.get("reason", "")), "caption": caption,
        "row_key": str(spec.get("row_key", "framework")), "rows": rows, "columns": columns,
        "framework_order": list(FRAMEWORK_ORDER) if spec.get("row_key", "framework") == "framework" else None,
        "cells": len(cells), "numeric_cells": sum(cell["value"] is not None for cell in cells),
        "missing_cells": sum(cell["value"] is None for cell in cells),
        "value_kind": str(spec.get("value_kind", "percent")), "scale": [vmin, vmax],
        "font": "DejaVu Sans regular 8 pt", "palette": list(PALETTE), "missing_color": MISSING_COLOR,
        "png_dpi": PNG_DPI, "width_inches": FIGURE_WIDTH, "panels": panel_metadata,
        "panel_selection": "all declared columns, consecutive fixed-size panels; no value-based selection",
        "data": [_file_record(path, output) for path in (data_csv, data_json)],
        "outputs": [_file_record(path, output) for path in output_files],
        "generation_scope": "appearance only; no empirical reconstruction or validity certification",
    }


def _display_text(value: Any, limit: int = 460) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (dict, list, tuple)):
        value = json.dumps(_plain(value), ensure_ascii=False, separators=(", ", ": "))
    elif isinstance(value, float):
        value = f"{value:.6g}"
    else:
        value = str(value)
    if len(value) > limit:
        value = value[:limit - 42] + "... [display shortened; see complete CSV]"
    return value.replace("\u2011", "-").replace("\u2013", "-").replace("\u2014", " - ").replace("\u2212", "-")


def _display_view(rows: Sequence[Mapping[str, Any]], metadata: Mapping[str, Any]) -> dict[str, Any]:
    fields = _columns(rows)
    selection = metadata.get("display_columns")
    if selection is not None:
        columns = [str(c.get("key")) if isinstance(c, Mapping) else str(c) for c in selection]
        labels = {str(c["key"]): str(c.get("label", c["key"])) for c in selection if isinstance(c, Mapping)}
        unknown = set(columns) - set(fields)
        if unknown and rows:
            raise ValueError(f"Display columns not present in table: {sorted(unknown)}")
    else:
        columns = fields[:6]
        labels = {}
    if not columns:
        columns = ["status", "reason"]
    if len(columns) != len(set(columns)):
        raise ValueError("Duplicate table display columns")
    labels.update({str(k): str(v) for k, v in metadata.get("column_labels", {}).items()})
    limit = metadata.get("max_display_rows", 200)
    if limit is not None and (isinstance(limit, bool) or int(limit) < 1):
        raise ValueError("max_display_rows must be None or a positive integer")
    view_rows = list(rows if limit is None else rows[:int(limit)])
    omitted_fields = [field for field in fields if field not in columns]
    omitted_rows = len(rows) - len(view_rows)
    notes = []
    if omitted_fields:
        notes.append(f"Compact display shows {len(columns)} of {len(fields)} fields. The complete schema and values are in the CSV and JSON.")
    if omitted_rows:
        notes.append(f"Compact display shows the first {len(view_rows)} of {len(rows)} supplied rows in their original order; this is not a value-selected or representative sample. All rows remain in the CSV and JSON.")
    notes.append("Display numbers use at most six significant figures; long text may be explicitly shortened. Machine-readable data retain full precision and complete text.")
    return {"columns": columns, "column_labels": labels, "rows": view_rows,
            "omitted_columns": omitted_fields, "omitted_rows": omitted_rows, "note": " ".join(notes)}


def _latex_escape(value: str) -> str:
    replacements = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
                    "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
                    "^": r"\textasciicircum{}", "μ": r"\ensuremath{\mu}", "µ": r"\ensuremath{\mu}"}
    escaped = []
    for token in re.split(r"(\s+)", value):
        parts = [token[i:i+12] for i in range(0, len(token), 12)] if len(token) > 24 and not token.isspace() else [token]
        escaped.append(r"\allowbreak{}".join("".join(replacements.get(char, char) for char in part) for part in parts))
    return "".join(escaped).replace("\n", r"\newline{} ")


def _table_latex(table_id: str, rows: Sequence[Mapping[str, Any]], metadata: Mapping[str, Any], view: Mapping[str, Any]) -> str:
    columns = list(view["columns"])
    title = str(metadata.get("title", TABLE_TITLES[table_id]))
    parts = ["% Display view only; full-precision complete records: tables/" + table_id + ".csv and .json",
             "% Required packages: array,longtable,booktabs,xcolor. Use LuaLaTeX/XeLaTeX for Unicode.",
             r"\begingroup", r"\fontsize{8}{10.4}\selectfont", r"\setlength{\tabcolsep}{3pt}",
             r"\renewcommand{\arraystretch}{1.15}",
             r"\noindent " + _latex_escape(f"{table_id}. {title}") + r"\par",
             r"\noindent " + _latex_escape("Status: " + str(metadata["status"]) + ". " + str(metadata["reason"])) + r"\par",
             r"\noindent " + _latex_escape(str(metadata.get("notes", ""))) + r"\par"]
    if not rows:
        parts += [r"\noindent No normalized rows were supplied. This is an explicit unavailable/pending slot, not an observed zero.\par"]
    else:
        # Split horizontally, retaining the first identifier on continuation grids.
        groups = [columns] if len(columns) <= 6 else [columns[:6]] + [columns[:1] + columns[start:start+5] for start in range(6, len(columns), 5)]
        for group_i, group in enumerate(groups, 1):
            if len(groups) > 1:
                parts.append(r"\noindent " + _latex_escape(f"Column panel {group_i}/{len(groups)}") + r"\par")
            frac = 0.98 / len(group)
            spec = "@{}" + "".join(r">{\raggedright\arraybackslash}p{\dimexpr" + f"{frac:.6f}" + r"\linewidth-6pt\relax}" for _ in group) + "@{}"
            header = " & ".join(_latex_escape(view["column_labels"].get(c, c.replace("_", " "))) for c in group) + r" \\"
            parts += [r"\begin{longtable}{" + spec + "}", r"\toprule", header, r"\midrule", r"\endfirsthead",
                      r"\toprule", header, r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot"]
            for row in view["rows"]:
                parts.append(" & ".join(_latex_escape(_display_text(row.get(c))) for c in group) + r" \\")
            parts.append(r"\end{longtable}")
    parts += [r"\noindent " + _latex_escape(view["note"]) + r"\par",
              r"\noindent Full records: \texttt{tables/" + table_id + r".csv}; \texttt{tables/" + table_id + r".json}.\par", r"\endgroup"]
    return "\n".join(parts) + "\n"


def _make_tablebooks(output: Path, tables: Mapping[str, Sequence[Mapping[str, Any]]],
                     metadata: Mapping[str, Mapping[str, Any]], views: Mapping[str, Mapping[str, Any]],
                     report_metadata: Mapping[str, Any]) -> list[Path]:
    from matplotlib import font_manager
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, LongTable, TableStyle

    font_name = "LunarReportingSans"
    if font_name not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(font_name, font_manager.findfont(FONT_FAMILY, fallback_to_default=False)))
    teal = colors.HexColor(PALETTE[-1])
    dark = colors.HexColor("#25383E")
    page_width, page_height = A4
    margin = 38
    usable_width = page_width - 2 * margin
    styles = {
        "title": ParagraphStyle("LunarTitle", fontName=font_name, fontSize=17, leading=22, textColor=teal, spaceAfter=12),
        "section": ParagraphStyle("LunarSection", fontName=font_name, fontSize=11, leading=14, textColor=teal, spaceAfter=9, keepWithNext=True),
        "body": ParagraphStyle("LunarBody", fontName=font_name, fontSize=8, leading=10.8, textColor=dark, spaceAfter=7, splitLongWords=True),
        "header": ParagraphStyle("LunarHeader", fontName=font_name, fontSize=8, leading=10.4, textColor=colors.white, splitLongWords=True),
        "cell": ParagraphStyle("LunarCell", fontName=font_name, fontSize=8, leading=10.4, textColor=dark, splitLongWords=True),
    }

    def para(text: Any, sty: str = "body"):
        return Paragraph(html.escape(str(text), quote=False).replace("\n", "<br/>"), styles[sty])

    def footer(canvas, document):
        canvas.saveState()
        canvas.setFont(font_name, 7)
        canvas.setFillColor(dark)
        canvas.setStrokeColor(colors.HexColor("#B9CDD0"))
        canvas.line(margin, page_height - 28, page_width - margin, page_height - 28)
        canvas.drawString(margin, page_height - 21, "MuZero - LunarLander | Configuration-scoped evidence")
        canvas.line(margin, 29, page_width - margin, 29)
        canvas.drawString(margin, 18, "Rendering does not certify scientific validity or campaign completion")
        canvas.drawRightString(page_width - margin, 18, str(document.page))
        canvas.restoreState()

    paths = []
    for placement, ids in (("Main", [key for key in TABLE_TITLES if key.startswith("T")]),
                           ("Supplementary", [key for key in TABLE_TITLES if key.startswith("S")])):
        path = _safe_target(output / f"MuZero_Lunar_Lander_{placement}_Tables.pdf")
        doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=margin, rightMargin=margin,
                                topMargin=42, bottomMargin=42, allowSplitting=1,
                                title=f"MuZero - LunarLander: {placement} tables", author="Saved-evidence reporting")
        story = [para(f"MuZero - LunarLander\n{placement} tables", "title"),
                 para(str(report_metadata.get("title", "Normalized saved-evidence reporting contribution"))),
                 para("Report status: " + str(report_metadata.get("status", "scientific_status_not_certified_by_renderer"))),
                 para(str(report_metadata.get("scope_note", "Values and eligibility are supplied by the analysis. Native alarms, common-task outcomes, execution status and reference validity remain distinct. This is one configuration, not a combined cross-configuration comparison."))),
                 para("Each table has complete CSV/JSON companions and a display-only LaTeX fragment. Empty slots preserve unavailable or pending status. PDF columns/rows may be explicitly abbreviated; no underlying observation is discarded."),
                 para("Contents: " + "; ".join(f"{key} - {metadata[key]['title']}" for key in ids))]
        for table_id in ids:
            story += [PageBreak(), para(f"{table_id}. {metadata[table_id]['title']}", "section"),
                      para("Status: " + str(metadata[table_id]["status"]) + ". " + str(metadata[table_id]["reason"])),
                      para(str(metadata[table_id].get("notes", "")))]
            view = views[table_id]
            rows = tables[table_id]
            if not rows:
                story += [para("No normalized rows were supplied. This is an explicit unavailable/pending slot, not an observed zero.")]
            else:
                columns = list(view["columns"])
                groups = [columns] if len(columns) <= 6 else [columns[:6]] + [columns[:1] + columns[start:start+5] for start in range(6, len(columns), 5)]
                for group_i, group in enumerate(groups, 1):
                    if len(groups) > 1:
                        story += [para(f"Column panel {group_i}/{len(groups)}")]
                    # Equal widths are predictable; long prose is wrapped or explicitly elided.
                    widths = [usable_width / len(group)] * len(group)
                    if len(group) == 2:
                        widths = [usable_width * 0.29, usable_width * 0.71]
                    data = [[para(view["column_labels"].get(c, c.replace("_", " ")), "header") for c in group]]
                    for row in view["rows"]:
                        data.append([para(_display_text(row.get(c)), "cell") for c in group])
                    table = LongTable(data, colWidths=widths, repeatRows=1, hAlign="LEFT", splitByRow=1)
                    table.setStyle(TableStyle([
                        ("BACKGROUND", (0, 0), (-1, 0), teal), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor(PALETTE[0])]),
                        ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                        ("LINEBELOW", (0, -1), (-1, -1), 0.4, colors.HexColor("#B9CDD0")),
                    ]))
                    story += [table, Spacer(1, 8)]
            story += [para(view["note"]), para(f"Complete records: tables/{table_id}.csv and tables/{table_id}.json. Display fragment: latex/{table_id}.tex.")]
        doc.build(story, onFirstPage=footer, onLaterPages=footer)
        paths.append(path)
    return paths


def render_report(output_root: str | Path, tables: Mapping[str, Sequence[Mapping[str, Any]]],
                  figure_specs: Mapping[str, Mapping[str, Any]] | None = None, *,
                  table_metadata: Mapping[str, Mapping[str, Any]] | None = None,
                  report_metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Write the publication inventory from normalized data, without inference.

    Missing table slots have empty full-data exports and a reason in the manifest
    and tablebook. Missing figure specifications have a manifest-only pending
    slot; an all-gray chart is created only when the caller explicitly supplies
    an all-unavailable specification. This cannot manufacture publication-ready
    empirical output from an execution/metadata-only evidence collection.

    ``table_metadata`` supports title, status, reason, notes, display_columns,
    column_labels and max_display_rows (default 200; None displays every row).
    Display reductions affect PDF/LaTeX only and are explicitly documented.
    Output paths are fixed beneath output_root; input mappings are never mutated.
    Callers should choose a fresh/versioned output root for reproducible builds.
    """
    if not isinstance(tables, Mapping):
        raise TypeError("tables must map publication table IDs to normalized row lists")
    unknown = set(tables) - set(TABLE_TITLES)
    if unknown:
        raise ValueError(f"Unknown table slots {sorted(unknown)}; preserve details separately")
    specs = dict(figure_specs or {})
    unknown_figures = set(specs) - set(FIGURE_TITLES)
    if unknown_figures:
        raise ValueError(f"Unknown figure slots {sorted(unknown_figures)}")
    supplied_metadata = _plain(dict(table_metadata or {}))
    context = _plain(dict(report_metadata or {}))
    output = _safe_directory(Path(output_root))
    directories = {name: output / name for name in ("tables", "figures", "latex", "reports")}
    for path in directories.values():
        _safe_directory(path)
    # Avoid leaving prior rendered figures mislabeled as current missing slots.
    for figure_id in FIGURE_TITLES:
        if figure_id not in specs and (directories["figures"] / f"{figure_id}_MuZero_Lunar_Lander.pdf").exists():
            raise FileExistsError("A stale figure exists for an unspecified slot; use a fresh versioned output root")
    normalized_tables: dict[str, list[dict[str, Any]]] = {}
    metadata: dict[str, dict[str, Any]] = {}
    views = {}
    table_manifest = []
    for table_id, title in TABLE_TITLES.items():
        original_rows = tables.get(table_id, [])
        if not isinstance(original_rows, (list, tuple)):
            raise TypeError(f"{table_id}: normalized rows must be a list or tuple")
        if any(not isinstance(row, Mapping) for row in original_rows):
            raise TypeError(f"{table_id}: each normalized row must be a mapping")
        rows = _plain(list(original_rows))
        normalized_tables[table_id] = rows
        item = dict(supplied_metadata.get(table_id, {}))
        item.setdefault("title", title)
        item.setdefault("status", "provided_normalized_records" if rows else "unavailable")
        item.setdefault("reason", "Scientific eligibility is governed by the supplied row statuses and provenance" if rows else "No normalized rows supplied for this reporting slot")
        item.setdefault("notes", "")
        metadata[table_id] = item
        view = _display_view(rows, item)
        views[table_id] = view
        csv_path, json_path = directories["tables"] / f"{table_id}.csv", directories["tables"] / f"{table_id}.json"
        _write_records(csv_path, rows)
        _write_text(json_path, _json_text(rows))
        tex_path = directories["latex"] / f"{table_id}.tex"
        _write_text(tex_path, _table_latex(table_id, rows, item, view))
        table_manifest.append({"id": table_id, "title": item["title"], "status": item["status"],
                               "reason": item["reason"], "placement": "main" if table_id.startswith("T") else "supplement",
                               "rows": len(rows), "columns": _columns(rows),
                               "display_rows": len(view["rows"]), "display_columns": view["columns"],
                               "omitted_display_rows": view["omitted_rows"], "omitted_display_columns": view["omitted_columns"],
                               "display_note": view["note"], "outputs": [_file_record(p, output) for p in (csv_path, json_path, tex_path)]})
    figure_manifest = []
    for figure_id, title in FIGURE_TITLES.items():
        if figure_id in specs:
            item = render_heatmap(directories["figures"], figure_id, specs[figure_id])
        else:
            item = {"id": figure_id, "title": title, "status": "unavailable",
                    "reason": "No verified normalized figure specification supplied; no numeric or all-zero chart was fabricated",
                    "claim_limit": FIGURE_LIMITS[figure_id], "outputs": [], "data": []}
        figure_manifest.append(item)
    books = _make_tablebooks(directories["reports"], normalized_tables, metadata, views, context)
    for placement in ("Main", "Supplementary"):
        ids = [key for key in TABLE_TITLES if (key.startswith("T")) == (placement == "Main")]
        content = ["% Display fragments generated independently from the ReportLab PDF tablebooks."]
        content += [r"\input{" + table_id + ".tex}" for table_id in ids]
        _write_text(directories["latex"] / f"{placement}_Tables.tex", "\n".join(content) + "\n")
        wrapper = r"""\documentclass[10pt,a4paper]{article}
\usepackage[margin=17mm]{geometry}
\usepackage{fontspec}
\setmainfont{DejaVu Sans}
\usepackage{array,longtable,booktabs,xcolor}
\setlength{\parindent}{0pt}
\setlength{\emergencystretch}{2em}
\begin{document}
\section*{MuZero - LunarLander: display-only table preview}
Scientific status and complete machine-readable data accompany these display fragments.
"""
        wrapper += "\n" + r"\input{" + placement + "_Tables.tex}\n" + r"\end{document}" + "\n"
        _write_text(directories["latex"] / f"{placement}_Preview.tex", wrapper)
    manifest = {"schema": VERSION, "reporting_id": 'MuZero_Lunar Lander', "report_metadata": context,
                "generation_scope": "Rendering normalized saved-evidence records only; no campaign execution or metric reconstruction",
                "empirical_results_embedded_in_source": False, "renderer_certifies_scientific_validity": False,
                "renderer_certifies_campaign_completion": False, "renderer_certifies_publication_readiness": False,
                "pdf_generator": "ReportLab", "pdf_compiled_from_latex": False,
                "latex_compilation": "not_attempted_by_renderer; compile preview with LuaLaTeX or XeLaTeX if available",
                "framework_display_order": list(FRAMEWORK_ORDER),
                "tables": table_manifest, "figures": figure_manifest,
                "reports": [_file_record(path, output) for path in books]}
    _write_text(output / "render_manifest.json", _json_text(manifest))
    _write_text(directories["figures"] / "figure_manifest.json", _json_text(figure_manifest))
    _write_text(directories["tables"] / "table_manifest.json", _json_text(table_manifest))
    return manifest
