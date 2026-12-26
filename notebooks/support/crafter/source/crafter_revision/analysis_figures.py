"""Publication-sized views of measured tables; no invented missing curves."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from .config import FRAMEWORKS
from .util import read_json


def supplemental_figures(output, tables, config):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output = Path(output)
    palette = read_json(Path(__file__).resolve().parents[1] / 'config/visual_identity.json')['FRAMEWORK_COLORS']
    saved = []
    for condition in config['conditions']:
        observed = [r for r in tables['cumulative_discovery_curves'] if r['condition'] == condition]
        if observed:
            fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex='col')
            endpoints = ('cumulative_task_failures', 'cumulative_distinct_failing_cases')
            for column, (aggregate_name, aggregate_x, raw_x, axis_label) in enumerate((
                    ('aggregate_physical_discovery_curves', 'physical_execution_prefix', 'physical_execution_index', 'Charged physical executions'),
                    ('aggregate_time_discovery_curves', 'wall_seconds', 'cumulative_inclusive_wall_seconds', 'Observed framework wall time (hours)'))):
                for row_index, endpoint in enumerate(endpoints):
                    axis = axes[row_index, column]
                    aggregate = [r for r in tables[aggregate_name] if r['condition'] == condition and r['endpoint'] == endpoint and r['mean'] is not None]
                    aggregate_names = {r['framework'] for r in aggregate}
                    for framework in FRAMEWORKS:
                        group = sorted((r for r in aggregate if r['framework'] == framework), key=lambda r: r[aggregate_x])
                        scale = 3600. if column else 1.
                        if group:
                            x = np.asarray([r[aggregate_x] for r in group]) / scale
                            axis.step(x, [r['mean'] for r in group], where='post', color=palette[framework], label=framework, linewidth=1.8)
                            axis.fill_between(x, [r['ci_low'] for r in group], [r['ci_high'] for r in group],
                                              step='post', color=palette[framework], alpha=.12)
                        elif framework not in aggregate_names:
                            groups = defaultdict(list)
                            for item in observed:
                                if item['framework'] == framework:
                                    groups[item['run_id']].append(item)
                            labelled = False
                            for group in groups.values():
                                group = sorted(group, key=lambda r: r['physical_execution_index'])
                                x = [np.nan if r.get(raw_x) is None else r[raw_x] / scale for r in group]
                                if not np.isfinite(x).any():
                                    continue
                                axis.step(x, [r[endpoint] for r in group], where='post', color=palette[framework],
                                          alpha=.45, linewidth=1., label=framework if not labelled else None)
                                labelled = True
                    axis.set_xlabel(axis_label)
                    axis.set_ylabel('Cumulative task failures' if row_index == 0 else 'Distinct failing configurations')
                    axis.grid(alpha=.2)
                    handles, labels = axis.get_legend_handles_labels()
                    if handles:
                        axis.legend(handles, labels, fontsize=8, ncols=2, loc='best')
            fig.suptitle(f'DreamerV3–Crafter | {condition}\nObserved individual runs; ten-run means and pointwise 95% intervals only where eligible', fontsize=13)
            fig.text(.5, .01, 'Controls and interrupted attempts remain charged. Missing elapsed tails are omitted; no extrapolated curves.', ha='center', fontsize=9)
            fig.tight_layout(rect=(0, .035, 1, .94))
            path = output / f'discovery_curves_{condition}.png'
            fig.savefig(path, dpi=180); plt.close(fig); saved.append(path)

        costs = [r for r in tables['measured_cost_effectiveness'] if r['condition'] == condition and r.get('rate_reason') is None]
        if costs:
            fig, axes = plt.subplots(1, 2, figsize=(14, max(4.5, len({r['framework'] for r in costs}) * .4)))
            names = [f for f in FRAMEWORKS if any(r['framework'] == f for r in costs)]
            for index, framework in enumerate(names):
                rows = [r for r in costs if r['framework'] == framework]
                for axis, key in zip(axes, ('failures_per_hour', 'distinct_failing_cases_per_hour')):
                    values = [r[key] for r in rows]
                    axis.scatter(values, [index] * len(values), color=palette[framework], alpha=.8, s=30)
                    axis.set_yticks(range(len(names)), names)
                    axis.grid(axis='x', alpha=.2)
            axes[0].set_xlabel('Task failures per measured marginal hour')
            axes[1].set_xlabel('Distinct failing configurations per measured marginal hour')
            fig.suptitle(f'DreamerV3–Crafter | {condition} | measured per-run cost effectiveness')
            fig.text(.5, .01, 'Shared preparation and native learning are reported separately. Hardware/concurrency strata remain in the tables.', ha='center', fontsize=9)
            fig.tight_layout(rect=(0, .04, 1, .94))
            path = output / f'cost_effectiveness_{condition}.png'
            fig.savefig(path, dpi=180); plt.close(fig); saved.append(path)

        overlaps = [r for r in tables['observed_complementarity'] if r['condition'] == condition
                    and r['positive_set_unit'] == 'observed_failure_semantic_groups'
                    and r.get('observed_positive_jaccard') is not None]
        scopes = {(r['model_id'], r['scientific_config_id']) for r in overlaps}
        # Multiple scientific identities are tabulated separately, never mixed
        # into one apparent heatmap of a single experiment.
        if overlaps and len(scopes) == 1:
            names = [f for f in FRAMEWORKS if any(f in (r['left'], r['right']) for r in overlaps)]
            matrix = np.full((len(names), len(names)), np.nan)
            for row in overlaps:
                i, j = names.index(row['left']), names.index(row['right'])
                matrix[i, j] = matrix[j, i] = row['observed_positive_jaccard']
                if row.get('left_positive_count', 0): matrix[i, i] = 1.
                if row.get('right_positive_count', 0): matrix[j, j] = 1.
            fig, axis = plt.subplots(figsize=(max(7, len(names) * .65), max(6, len(names) * .55)))
            cmap = plt.get_cmap('viridis').copy(); cmap.set_bad('#dce2e8')
            plot = axis.imshow(np.ma.masked_invalid(matrix), vmin=0, vmax=1, cmap=cmap)
            axis.set_xticks(range(len(names)), names, rotation=45, ha='right')
            axis.set_yticks(range(len(names)), names)
            for tick, framework in zip(axis.get_yticklabels(), names): tick.set_color(palette[framework])
            for i in range(len(names)):
                for j in range(len(names)):
                    if np.isfinite(matrix[i, j]):
                        axis.text(j, i, f'{matrix[i,j]:.2f}', ha='center', va='center', fontsize=8,
                                  color='white' if matrix[i,j] < .45 else '#132030')
            fig.colorbar(plot, ax=axis, label='Observed-positive semantic-group Jaccard')
            axis.set_title(f'DreamerV3–Crafter | {condition}\nObserved behaviour overlap; unobserved truth remains unknown')
            fig.text(.5, .015, 'Descriptive adaptive-suite overlap, not exhaustive root-fault recall. Grey cells are undefined.', ha='center', fontsize=9)
            fig.tight_layout(rect=(0, .045, 1, 1))
            path = output / f'observed_semantic_overlap_{condition}.png'
            fig.savefig(path, dpi=180); plt.close(fig); saved.append(path)
    return saved
