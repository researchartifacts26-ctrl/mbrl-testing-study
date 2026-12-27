#!/usr/bin/env python3
"""Render the Crafter saved-evidence tables, figures and reports.

This module reads derived CSV/JSON files only. It never imports the evaluated
framework code, restores a checkpoint, or constructs an environment. The table
builder owns numerical analysis. This renderer keeps full machine-readable
tables alongside compact publication displays and records every output hash.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import os
from pathlib import Path
import re
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

ID = 'dreamer_V3_Crafter'
WIDTH = 7.16
TEAL = '#4C9396'
DARK = '#286A7D'
INK = '#25383E'
MISSING = '#EBEFF0'
PALETTE = ['#F6FAF9', '#E0F0EB', '#B9DDD5', '#83BDB5', TEAL, DARK]
CMAP = LinearSegmentedColormap.from_list('soft_teal', PALETTE)
METHODS = ['QD-Testing', 'MDPFuzz', 'CureFuzz', 'Indago', 'GMBT',
           'STARLA', 'NR-RL', 'pi-Fuzz', 'SBF', 'MDPMorph', 'DLBT',
           'AdaStop', 'CUSUM-RL', 'F-Oracle', 'AlphaTest', 'RLMutation',
           'μPRL', 'FS']
COMMON = ['QD-Testing', 'NR-RL', 'MDPFuzz', 'GMBT', 'CureFuzz', 'MDPMorph']
CONDITIONS = ['clean', 'sham', 'rssm_memory_scale', 'rssm_posterior_permute']
CLABEL = {'clean': 'Clean', 'sham': 'Sham', 'rssm_memory_scale': 'Memory scaling',
          'rssm_posterior_permute': 'Posterior rotation',
          'memory_scale': 'Memory scaling', 'memory': 'Memory scaling',
          'posterior': 'Posterior rotation'}
VARIANT = {'GMBT': 'GMBT, connected variant', 'MDPMorph': 'MDPMorph, MR4',
           'NR-RL': 'NR-RL, observation subset'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                     'axes.labelcolor': INK, 'text.color': INK,
                     'xtick.color': INK, 'ytick.color': INK,
                     'axes.edgecolor': '#C8D7D7', 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.titleweight': 'normal',
                     'svg.fonttype': 'none', 'pdf.fonttype': 42,
                     'savefig.facecolor': 'white'})

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def read_json(path, default=None):
    p = Path(path)
    return json.loads(p.read_text(encoding='utf-8')) if p.is_file() else default

def serial(value):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)

def fmt(x, digits=2):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return 'Unavailable'
    if isinstance(x, (bool, np.bool_)):
        return 'Yes' if x else 'No'
    if isinstance(x, (int, np.integer)):
        return f'{int(x):,}'
    if isinstance(x, (float, np.floating)):
        if float(x).is_integer():
            return f'{int(x):,}'
        return f'{x:,.{digits}f}'
    s = str(x)
    return s if s else 'Unavailable'

def col(frame, *names, required=True):
    for n in names:
        if n in frame.columns:
            return n
    if required:
        raise ValueError(f'Missing column {names}; available={list(frame.columns)}')
    return None

def numeric(frame, *names):
    return pd.to_numeric(frame[col(frame, *names)], errors='coerce')

def normalized_condition(value):
    v = str(value)
    if 'memory' in v:
        return CONDITIONS[2]
    if 'posterior' in v:
        return CONDITIONS[3]
    return v

def read_frame(path):
    try:
        return pd.read_csv(path, keep_default_na=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()

class Book:
    def __init__(self, root):
        self.root = Path(root).resolve()
        inv = read_json(self.root / 'table_inventory.json')
        if inv is None:
            raise FileNotFoundError(self.root / 'table_inventory.json')
        self.entries = inv if isinstance(inv, list) else inv.get('tables', inv.get('inventory', []))
        self.by_id = {str(x.get('id', x.get('table_id'))): x for x in self.entries}
        expected = [f'T{i}' for i in range(1, 6)] + [f'S{i}' for i in range(1, 24)]
        absent = [x for x in expected if x not in self.by_id]
        if absent:
            raise ValueError(f'Incomplete publication inventory: {absent}')
        self.summary = read_json(self.root / 'report_summary.json', {})
        self.frames = {}

    def path(self, entry):
        value = entry.get('file', entry.get('csv', entry.get('path')))
        if not value:
            raise ValueError(f'No machine-readable file for {entry}')
        p = (self.root / value).resolve()
        if not p.is_relative_to(self.root):
            raise ValueError('Table path escapes table root')
        return p

    def get(self, key):
        if key not in self.frames:
            self.frames[key] = read_frame(self.path(self.by_id[key]))
        return self.frames[key].copy()

    def find(self, *globs):
        for pattern in globs:
            matches = sorted(self.root.glob(pattern))
            if matches:
                return read_frame(matches[0])
        return pd.DataFrame()

def save_figure(fig, name, out, caption, sources, registry):
    fig.tight_layout(pad=1.1)
    paths = []
    for extension in ('pdf', 'svg', 'png'):
        path = out / f'{name}.{extension}'
        fig.savefig(path, dpi=600 if extension == 'png' else None, bbox_inches='tight')
        paths.append(path.name)
    plt.close(fig)
    registry.append({'id': name.split('_')[0], 'name': name, 'caption': caption,
                     'source_tables': sources, 'files': paths,
                     'style': {'width_inches': WIDTH, 'font': 'DejaVu Sans',
                               'palette': PALETTE, 'png_dpi': 600}})

def condition_frame(frame):
    c = col(frame, 'condition', 'fault_condition', required=False)
    if c:
        frame[c] = frame[c].map(normalized_condition)
    return frame

def labels(frame):
    m = col(frame, 'framework', 'method', 'evaluated_method')
    c = col(frame, 'condition', 'fault_condition')
    return m, c

def short_text(value, length=170):
    s = str(value).replace('_', ' ')
    return s if len(s) <= length else s[:length - 1] + '…'

def escaped(value):
    return html.escape(fmt(value), quote=False).replace('\n', '<br/>')

def md_table(frame):
    if frame.empty:
        return '*No applicable numeric rows; see the status and reason in the full table.*\n'
    values = [[fmt(v).replace('|', '\\|').replace('\n', ' ') for v in row]
              for row in frame.itertuples(index=False, name=None)]
    headers = [str(c).replace('_', ' ') for c in frame.columns]
    lines = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    lines += ['| ' + ' | '.join(row) + ' |' for row in values]
    return '\n'.join(lines) + '\n'

def latex_escape(value):
    s = fmt(value).replace('μ', r'\ensuremath{\mu}').replace('π', r'\ensuremath{\pi}')
    s = s.replace('±', r'\ensuremath{\pm}').replace('→', r'\ensuremath{\rightarrow}')
    s = s.replace('≤', r'\ensuremath{\leq}').replace('≥', r'\ensuremath{\geq}')
    s = s.replace('–', '--').replace('—', '---').replace('…', '...')
    # Shield intentional LaTeX substitutions before escaping user/data text.
    tokens = {}
    def stash(match):
        key = f'LATEXTOKEN{len(tokens)}END'
        tokens[key] = match.group(0)
        return key
    s = re.sub(r'\\ensuremath\{\\[A-Za-z]+\}', stash, s)
    for a, b in [ ('\\', r'\textbackslash{}'), ('&', r'\&'), ('%', r'\%'),
                  ('$', r'\$'), ('#', r'\#'), ('_', r'\_'),
                  ('{', r'\{'), ('}', r'\}'), ('~', r'\textasciitilde{}'),
                  ('^', r'\textasciicircum{}') ]:
        s = s.replace(a, b)
    for key, value in tokens.items():
        s = s.replace(key, value)
    return s

def latex_table(frame, title, note, key):
    n = max(1, len(frame.columns))
    width = max(0.055, 0.96 / n - 0.015)
    spec = ''.join([f'>{{\\raggedright\\arraybackslash}}p{{{width:.3f}\\linewidth}}'] * n)
    head = ' & '.join(latex_escape(str(x).replace('_', ' ')) for x in frame.columns) + r' \\'
    lines = [r'\subsection*{' + latex_escape(title) + '}',
             r'{\footnotesize', r'\begin{longtable}{' + spec + '}',
             r'\toprule', head, r'\midrule\endfirsthead',
             r'\toprule', head, r'\midrule\endhead']
    for row in frame.itertuples(index=False, name=None):
        lines.append(' & '.join(latex_escape(x) for x in row) + r' \\')
    lines += [r'\bottomrule', r'\end{longtable}', '}',
              r'\noindent\textit{' + latex_escape(note) + '}', '']
    return '\n'.join(lines)

def compact_display(key, frame, entry):
    """Compact display only; the unabridged CSV remains the numeric source."""
    display = entry.get('compact_display')
    if isinstance(display, dict) and display.get('columns'):
        cols = [x for x in display['columns'] if x in frame]
        return frame[cols], display.get('note', '')
    # Text-heavy small inventories are kept in full, with narrow technical
    # identifier columns left in the CSV when a readable label is present.
    omit = {'source_sha256', 'sha256', 'run_id', 'model_id', 'manifest_id',
            'episode_id', 'config_id', 'scientific_config_id', 'source_refs',
            'source_path', 'csv_sha256'}
    cols = [c for c in frame if c not in omit]
    if len(frame) <= 45 and len(cols) <= 7:
        return frame[cols], ''
    if key in {'S2', 'S13', 'S14'}:
        method = col(frame, 'framework', 'method', required=False)
        stage = col(frame, 'stage', required=False)
        if method:
            group = [x for x in [stage, method] if x]
            counters = [c for c in frame if any(t in c for t in
                        ['physical_executions', 'physical_steps', 'execution_call_seconds',
                         'invocation_wall_seconds', 'common_eligible', 'common_failures'])]
            counters = [c for c in counters if pd.to_numeric(frame[c], errors='coerce').notna().any()]
            if counters:
                work = frame.copy()
                for c in counters:
                    work[c] = pd.to_numeric(work[c], errors='coerce')
                out = work.groupby(group, dropna=False)[counters[:4]].sum(min_count=1).reset_index()
                return out, 'Display groups the saved rows by stage and framework. The CSV retains each run, status, denominator and timing scope.'
    # Large tables are represented by their explicit publication-summary rows
    # when supplied. No numeric row is silently treated as a complete sample.
    typ = col(frame, 'row_type', 'record_type', 'scope', required=False)
    if typ:
        mask = frame[typ].astype(str).str.contains('summary|aggregate|framework_condition', case=False, regex=True)
        if mask.any() and mask.sum() < len(frame):
            reduced = frame[mask]
            candidates = [c for c in cols if not reduced[c].astype(str).isin(['', 'nan']).all()]
            return reduced[candidates[:7]], 'Display shows the explicit aggregate rows. The complete machine-readable table preserves every underlying record.'
    # A schema/coverage display is more honest than arbitrarily truncating a
    # long native-decision or provenance table.
    if len(frame) > 80 or len(cols) > 9:
        rows = []
        for c in cols:
            values = frame[c].astype(str)
            populated = (~values.isin(['', 'nan', 'None', 'null'])).sum()
            unique = values[~values.isin(['', 'nan', 'None', 'null'])].unique()
            if len(unique) <= 7:
                detail = '; '.join(map(str, unique))
            else:
                detail = f'{len(unique):,} distinct saved values; see CSV'
            rows.append({'field': c, 'populated_rows': int(populated), 'coverage_or_values': short_text(detail, 230)})
        return pd.DataFrame(rows), (f'This table contains {len(frame):,} machine-readable rows. The display documents column coverage; '
                                    'the accompanying CSV is the complete result, not an illustrative subset.')
    return frame[cols[:7]], 'The display omits long identifiers and auxiliary columns; the full CSV retains them.'

def truthy(series):
    return series.astype(str).str.lower().isin(['true', '1', 'yes'])

def figures(book, out, resources=None):
    out.mkdir(parents=True, exist_ok=True)
    registry = []
    rates = condition_frame(book.get('S3'))
    available = rates[truthy(rates['balanced_common_cohort'])].copy()
    rate_col = 'common_failure_rate_mean_percent'
    matrix = np.full((len(METHODS), 4), np.nan)
    for i, method in enumerate(METHODS):
        for j, condition in enumerate(CONDITIONS):
            r = available[(available.framework == method) & (available.condition == condition)]
            if len(r) == 1:
                matrix[i, j] = float(r.iloc[0][rate_col])
    fig, ax = plt.subplots(figsize=(WIDTH, 7.5))
    cmap = CMAP.copy(); cmap.set_bad(MISSING)
    im = ax.imshow(np.ma.masked_invalid(matrix), vmin=0, vmax=100, cmap=cmap, aspect='auto')
    ax.set_xticks(range(4), [CLABEL[c].replace(' ', '\n') for c in CONDITIONS])
    ax.set_yticks(range(len(METHODS)), [VARIANT.get(m, m) for m in METHODS])
    for i in range(len(METHODS)):
        for j in range(4):
            v = matrix[i, j]
            ax.text(j, i, f'{v:.2f}' if np.isfinite(v) else 'NA', ha='center', va='center',
                    color='white' if v >= 84 else INK, fontsize=8.7)
    ax.set_title('Common-task failure rate (%)\nMean across ten tester runs; one fixed checkpoint', pad=12)
    fig.colorbar(im, ax=ax, shrink=.64, pad=.025, label='Mean per-run failure rate (%)')
    ax.tick_params(length=0)
    save_figure(fig, 'F1_common_outcomes_all18', out,
        'All 18 frameworks remain visible. Numeric cells show the six methods in the balanced H250 cohort '
        '(four conditions, ten tester repetitions, 500 charged physical executions per run). '
        'NA means this common comparison is unavailable or outside the native unit; reasons are in T3 and S3. '
        'DLBT target-gated subject outcomes remain separate. Values are the saved primary outcomes; '
        'the two known setup-only exclusions are a separately labelled reporting sensitivity. '
        'A common failure is not a framework-native alarm or a detected injected fault.', ['S3', 'T3'], registry)

    fixed = condition_frame(book.get('T4'))
    cols = ['injection_applied', 'numerically_effective', 'actor_read', 'replay_verified',
            'action_sequence_changed', 'induced_failures']
    field_labels = ['Injection\napplied', 'Component\neffect', 'Actor\nread',
                    'Recorded\nreplay check', 'Executed\nactions differ', 'Induced\ncommon failure']
    values = fixed[cols].apply(pd.to_numeric, errors='coerce').to_numpy()
    fig, ax = plt.subplots(figsize=(WIDTH, 2.95))
    ax.imshow(np.ma.masked_invalid(values), vmin=0, vmax=max(1, pd.to_numeric(fixed.pairs).max()),
              cmap=cmap, aspect='auto')
    ax.set_yticks(range(len(fixed)), [CLABEL.get(c, c) for c in fixed.condition])
    ax.set_xticks(range(len(cols)), field_labels, fontsize=8)
    for i in range(len(fixed)):
        for j in range(len(cols)):
            val = values[i, j]
            ax.text(j, i, f'{int(val)}/{int(fixed.iloc[i].pairs)}' if np.isfinite(val) else 'NA',
                    ha='center', va='center', fontsize=9,
                    color='white' if val >= 10 else INK)
    ax.set_title('Fixed component-validation panel', pad=10)
    ax.tick_params(length=0)
    save_figure(fig, 'F2_component_validation', out,
        'Counts within the saved fixed 36-pair component panel. Each condition has 12 pairs. '
        'Stages measure different facts and are not a funnel or framework accuracy. '
        'The sham is intentionally inactive; its absent action-change field is NA. '
        'The saved checks do not establish fresh cross-session reproduction or resolve discovery-panel mismatches.',
        ['T4'], registry)

    discovery = book.find('tables/S4_discovery_selected_summary.csv', 'S4_discovery_selected_summary.csv')
    components = ['inherited', 'induced', 'changed_without_task_failure', 'unresolved_composite', 'unresolved_replay']
    for c in ['selected_pairs'] + components:
        discovery[c] = pd.to_numeric(discovery[c], errors='coerce')
    discovery = discovery[discovery.selected_pairs.notna()]
    ds = discovery.groupby('framework', sort=False)[components + ['selected_pairs']].sum()
    order = [m for m in METHODS if m in ds.index]
    ds = ds.reindex(order)
    fig, ax = plt.subplots(figsize=(WIDTH, 4.2))
    left = np.zeros(len(ds))
    colors = [DARK, TEAL, '#B9DDD5', '#C9CDD0', '#7B8791']
    legend = ['Inherited failure', 'Induced common failure', 'Actions differ, no common failure',
              'Unresolved composite', 'Unresolved replay']
    for c, color, label in zip(components, colors, legend):
        vals = ds[c].to_numpy(float)
        ax.barh(range(len(ds)), vals, left=left, label=label, color=color, height=.65)
        left += vals
    ax.set_yticks(range(len(ds)), [VARIANT.get(m, m) for m in ds.index])
    ax.invert_yaxis(); ax.set_xlabel('Selected matched pairs (count)')
    ax.set_title('Discovery-selected classifications')
    ax.legend(loc='upper center', bbox_to_anchor=(.4, -.21), ncol=2, frameon=False, fontsize=8)
    ax.grid(axis='x', alpha=.15); ax.set_axisbelow(True)
    save_figure(fig, 'F3_selected_matched_classifications', out,
        'Saved classifications across the failure-focused discovery panels. Selection prioritizes up to '
        '18 distinct failures and three nonfailures per panel. These counts are not unbiased failure prevalence, '
        'native detection accuracy, or numbers of distinct defects. Failed reproduction and unresolved composite '
        'interventions retain their saved unresolved categories.', ['S4'], registry)

    symptoms = book.get('S17')
    if 'family' not in symptoms:
        symptoms = book.find('tables/S17_observed_types_summary.csv')
    symptom_keys = ['health_loss', 'food_depleted', 'drink_depleted',
                    'repeated_action_without_observed_progress', 'achievement_stagnation', 'energy_depleted']
    symptom_labels = ['Health\nloss', 'Food\ndepleted', 'Drink\ndepleted',
                      'Repeated\naction', 'Achievement\nstagnation', 'Energy\ndepleted']
    horizon_denominators = book.find('tables/S19_horizon_sensitivity.csv')
    horizon_denominators = horizon_denominators[pd.to_numeric(horizon_denominators.policy_horizon)==250]
    for fid, conditions, title in [
            ('SF1', CONDITIONS[2:], 'Observed symptoms under the two injected conditions'),
            ('SF4', ['clean'], 'Observed symptoms under the clean condition')]:
        sm = symptoms[(symptoms.family == 'symptom_episodes') & symptoms.framework.isin(COMMON)
                      & symptoms.condition.isin(conditions)]
        mat = np.full((len(COMMON), len(symptom_keys)), np.nan)
        for i, m in enumerate(COMMON):
            denom = pd.to_numeric(horizon_denominators[(horizon_denominators.framework == m) &
                                           horizon_denominators.condition.isin(conditions)].failure_labels_available).sum()
            for j, symptom in enumerate(symptom_keys):
                rows = sm[(sm.framework == m) & (sm.label == symptom)]
                if denom > 0 and len(rows):
                    mat[i, j] = 100 * pd.to_numeric(rows['count']).sum() / denom
        fig, ax = plt.subplots(figsize=(WIDTH, 3.9))
        im = ax.imshow(np.ma.masked_invalid(mat), vmin=0, vmax=100, cmap=cmap, aspect='auto')
        ax.set_yticks(range(len(COMMON)), [VARIANT.get(m, m) for m in COMMON])
        ax.set_xticks(range(len(symptom_keys)), symptom_labels, fontsize=8)
        for i in range(len(COMMON)):
            for j in range(len(symptom_keys)):
                v = mat[i, j]
                ax.text(j, i, f'{v:.1f}' if np.isfinite(v) else 'NA', ha='center', va='center', fontsize=8,
                        color='white' if v >= 84 else INK)
        ax.set_title(title, pad=12)
        fig.colorbar(im, ax=ax, shrink=.7, label='Eligible policy trajectories with symptom (%)', pad=.02)
        save_figure(fig, fid + '_observable_symptoms', out,
            title + '. Counts of common-eligible policy trajectories with each recorded symptom are divided by '
            'H250 trajectories with available policy-outcome labels in the displayed conditions. Setup observations are excluded. '
            'A zero is shown only when the saved evidence supports an observed zero. These overlapping labels '
            'are not mutually exclusive task failures, established causes of death, or distinct defects. '
            'The two injected conditions are pooled for SF1; the per-condition values remain in S17.',
            ['S17', 'S3'], registry)

    first = book.get('S13')
    first = first[truthy(first.balanced_common_cohort)].copy()
    indices = pd.to_numeric(first.first_failure_physical_execution, errors='coerce')
    counts = indices.dropna().astype(int).value_counts().sort_index()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.15), gridspec_kw={'width_ratios': [2, 1]})
    axes[0].bar(counts.index, counts.values, color=TEAL, width=.65)
    axes[0].set_xticks(range(1, max(8, int(counts.index.max())) + 1))
    axes[0].set_xlabel('Physical execution index of first common failure')
    axes[0].set_ylabel('Tester runs'); axes[0].set_title('First-event distribution')
    for x, v in counts.items():
        axes[0].text(x, v + 2, str(v), ha='center', fontsize=8)
    statuses = first.event_status.value_counts()
    axes[1].barh(range(len(statuses)), statuses.values, color=DARK)
    axes[1].set_yticks(range(len(statuses)), [str(x).replace('_', '\n') for x in statuses.index], fontsize=8)
    axes[1].set_xlabel('Tester runs'); axes[1].set_title('Endpoint status')
    save_figure(fig, 'SF2_first_failure_and_censoring', out,
        'The balanced common cohort uses physical execution order within each run. All runs have an observed '
        'common failure; a run with no event would be right-censored at its observed budget. Unavailable native '
        'endpoints are not assigned zero event time. Native first alarms and other units remain separate in S13. '
        'Elapsed times, where available, are execution-call prefixes and do not reconstruct missing wall-time tails.', ['S13'], registry)

    cost = book.find('tables/S14_cost_totals.csv', 'S14_cost_totals.csv')
    fig, ax = plt.subplots(figsize=(WIDTH, 3.5))
    y = np.arange(len(cost)); width = .33
    a = numeric(cost, 'execution_call_resource_hours')
    b = numeric(cost, 'invocation_resource_hours_lower_bound')
    ax.barh(y-width/2, a, width, label='Recorded execution-call hours', color=TEAL)
    ax.barh(y+width/2, b, width, label='Invocation hours: lower bound', color=DARK)
    ax.set_yticks(y, [str(x).replace('_', ' ').capitalize() for x in cost.scope]); ax.invert_yaxis()
    for yy, x in zip(y-width/2, a):
        ax.text(x + 1.5, yy, f'{x:.2f}', va='center', fontsize=8)
    for yy, x in zip(y+width/2, b):
        ax.text(x + 1.5, yy, f'{x:.2f}', va='center', fontsize=8)
    ax.set_xlim(0, max(a.max(), b.max()) * 1.18)
    ax.set_xlabel('Sum of recorded resource-hours'); ax.set_title('Recorded timing coverage')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.2), frameon=False, fontsize=8)
    resource_scope = ('The separately sampled resource windows are described in S26 and SF8; '
                      'they do not complete invocation accounting. ' if resources is not None else
                      'Resource-observation coverage is separate from these timing totals. ')
    save_figure(fig, 'SF3_computational_cost_scopes', out,
        'The accounting scopes overlap and must not be added. Execution-call time is nested inside broader '
        'invocation accounting. Invocation values are lower bounds; no reconstructed campaign makespan is supplied. '
        'All-recorded and production totals also overlap. '+resource_scope+
        'Hardware identities remain in S14, S15 and S21; a single GPU label is not assigned to the whole campaign.',
        ['S14', 'S15', 'S21'] + (['S26'] if resources is not None else []), registry)

    runs = book.find('tables/common_by_run.csv', 'common_by_run.csv')
    rcol = col(runs, 'reported_fr_percent', 'fr_percent', 'common_failure_rate_percent',
               'common_fr_percent', 'reported_common_fr_percent', required=False)
    if rcol is None:
        raise ValueError('common_by_run needs a per-run rate column for SF5')
    runs = condition_frame(runs)
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.5), sharex=True, sharey=True)
    for ax, condition in zip(axes.flat, CONDITIONS):
        for j, method in enumerate(COMMON):
            vals = numeric(runs[(runs.framework == method) & (runs.condition == condition)], rcol).dropna().to_numpy()
            offsets = np.linspace(-.13, .13, len(vals))
            ax.scatter(j + offsets, vals, s=15, color=TEAL, alpha=.8, zorder=3)
            if len(vals):
                ax.plot([j-.25, j+.25], [vals.mean(), vals.mean()], color=DARK, lw=1.5)
        ax.set_title(CLABEL[condition]); ax.set_ylim(45, 101)
        ax.set_xticks(range(len(COMMON)), [m.replace('-Testing','') for m in COMMON], rotation=45, ha='right', fontsize=7)
        ax.grid(axis='y', alpha=.15)
    fig.supylabel('Common failure rate per tester run (%)', fontsize=9)
    save_figure(fig, 'SF5_tester_run_stability', out,
        'Each dot is one completed tester repetition. Horizontal ticks are arithmetic means. These repetitions '
        'vary tester/search randomness around one fixed subject checkpoint; they are not independently trained '
        'agents and are not paired merely because their repetition labels agree. The y-axis starts at 45%.', ['S3', 'S2'], registry)

    contrasts = book.get('S11')
    combos = [(CONDITIONS[2], 'clean'), (CONDITIONS[2], 'sham'),
              (CONDITIONS[3], 'clean'), (CONDITIONS[3], 'sham'), ('sham', 'clean')]
    fig, axes = plt.subplots(3, 2, figsize=(WIDTH, 7.7), sharex=True)
    for ax, (condition, control) in zip(axes.flat, combos):
        part = contrasts[(contrasts.condition == condition) & (contrasts.control_condition == control)].set_index('framework').reindex(COMMON)
        x = pd.to_numeric(part.reported_mean_difference_pp, errors='coerce').to_numpy()
        lo = pd.to_numeric(part.bootstrap_95_low_pp, errors='coerce').to_numpy()
        hi = pd.to_numeric(part.bootstrap_95_high_pp, errors='coerce').to_numpy()
        ax.errorbar(x, range(len(COMMON)), xerr=np.vstack([x-lo, hi-x]), fmt='o', ms=3.2,
                    capsize=2.3, color=DARK, ecolor=TEAL, lw=1.2)
        ax.axvline(0, color='#7B8791', ls=':', lw=.9)
        ax.set_yticks(range(len(COMMON)), COMMON, fontsize=7.5); ax.invert_yaxis()
        ax.set_title(f'{CLABEL[condition]} minus {CLABEL[control].lower()}', fontsize=9)
        ax.set_xlim(-6, 31); ax.grid(axis='x', alpha=.12)
    axes.flat[-1].axis('off')
    fig.supxlabel('Difference in mean common failure rate (percentage points)', fontsize=9)
    save_figure(fig, 'SF6_independent_run_contrasts', out,
        'Pointwise 95% percentile intervals from 2,000 independent-arm whole-run bootstrap resamples, as specified '
        'by the saved statistical configuration. No matching is inferred from repetition labels. The intervals are '
        'conditional on the fixed checkpoint and selected search procedures; they are not simultaneous intervals, '
        'native accuracy, or case-level causal effects. No new p-value family is introduced. Control intervals '
        'containing zero do not establish equivalence.', ['S11'], registry)

    horizon = book.find('tables/S19_horizon_sensitivity.csv')
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.2), sharex=True, sharey=True)
    colors = [DARK, TEAL, '#78AAA4', '#315662', '#A3C6B7', '#647D7D']
    markers = ['o','s','^','D','v','P']
    for ax, condition in zip(axes.flat, CONDITIONS):
        for m, color, marker in zip(COMMON, colors, markers):
            h = horizon[(horizon.framework == m) & (horizon.condition == condition)].sort_values('policy_horizon')
            ax.plot(pd.to_numeric(h.policy_horizon), pd.to_numeric(h.mean_run_fr_percent),
                    label=m, color=color, marker=marker, ms=3, lw=1.2)
        ax.set_title(CLABEL[condition]); ax.set_xticks([100,150,200,250]); ax.set_ylim(0,100)
        ax.grid(alpha=.15)
    fig.supxlabel('Recorded policy horizon within the same trajectories', fontsize=9)
    fig.supylabel('Mean per-run failure label (%)', fontsize=9)
    handles, legend_labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc='lower center', bbox_to_anchor=(.53, -0.12), ncol=3, frameon=False, fontsize=8)
    save_figure(fig, 'SF7_saved_horizon_sensitivity', out,
        'The saved run summaries score prefixes at 100, 150, 200 and 250 policy steps from the already executed '
        'H250 trajectories. These curves describe within-trajectory horizon sensitivity. They do not reproduce '
        'a new adaptive campaign, justify changing the primary H250 endpoint after viewing results, or establish '
        'a literature-standard deadline. The native saved labels and their denominators are retained.', ['S19'], registry)
    if resources is not None:
        resource_figure(resources, out, registry)
    return registry

def publication_display(book, key):
    frame = book.get(key); note = ''
    if key=='T2':
        d=frame[['setting','value','interpretation']].copy()
        for idx,row in d.iterrows():
            try:value=json.loads(str(row['value']))
            except (ValueError,TypeError):continue
            setting=row['setting']
            if setting=='repetitions':
                d.at[idx,'value']=', '.join(map(str,value))
            elif setting=='conditions':
                d.at[idx,'value']='; '.join(CLABEL.get(c,c) for c in value)
            elif setting=='primary_oracle':
                d.at[idx,'value']=('Death or no new achievement; minimum '+str(value.get('minimum_distinct_achievements'))+
                    ' new distinct achievement. Achievement origin: '+str(value.get('achievement_origin')).replace('_',' ')+
                    '. Stagnation early stop: '+str(value.get('early_stop_on_stagnation'))+'.')
            elif setting=='faults':
                parts=[]
                for condition,recipe in value.items():
                    parts.append(CLABEL.get(condition,condition)+': '+str(recipe.get('operator') or recipe.get('kind'))+
                                 ', magnitude '+str(recipe.get('magnitude'))+
                                 (', target '+str(recipe.get('target')) if recipe.get('target') else ''))
                d.at[idx,'value']='; '.join(parts)
            elif setting=='bootstrap':
                d.at[idx,'value']=(str(value.get('bootstrap_resamples'))+' resamples; whole independent tester runs; '
                    'unpaired unless explicit matched blocks exist. Frozen multiplicity setting: '+
                    str(value.get('multiplicity')).replace('_',' ')+'. The displayed percentile intervals are pointwise.')
            elif setting=='discovery_selection':
                d.at[idx,'value']=str(value.get('failures'))+' failed cases and '+str(value.get('nonfailures'))+' nonfailed cases per selected panel (maximum).'
            elif setting=='native_learning':
                d.at[idx,'value']=('New learning allowed: '+str(value.get('allow_new_learning'))+
                    '; allowed job families: '+str(value.get('allowed_job_families'))+
                    '; declared origin: '+str(value.get('origin_policy',value.get('origin','unavailable'))).replace('_',' ')+
                    '. Exact receipts and prerequisites remain separate from executed tests.')
        return d, 'Readable settings are shown here; the CSV preserves exact frozen JSON fields and source references.'
    picks = {
        'T1': ['reporting_id', 'agent', 'task', 'evidence_status'],
        'T2': ['setting', 'value', 'interpretation'],
        'T3': ['framework', 'actual_status_counts', 'cohort', 'cohort_reason'],
        'T4': ['condition', 'pairs', 'injection_applied', 'numerically_effective', 'action_sequence_changed', 'induced_failures'],
        'T5': ['measurement', 'definition', 'limitation'],
        'S1': ['framework', 'native_mechanism', 'declared_adaptation', 'runtime_scope'],
        'S8': ['relation', 'evaluated', 'claim', 'threshold', 'rationale_limit'],
        'S9': ['condition', 'repeatability_pairs', 'alarms', 'negative', 'max_recorded_distance', 'threshold'],
        'S10': ['condition', 'decision_records', 'crash_alarms', 'fit_versions_observed', 'guidance_activity_claim'],
        'S12': ['framework', 'common_inference_status', 'paired_test', 'native_scope'],
        'S19': ['item', 'value', 'status', 'limit'],
        'S20': ['identity_type', 'value'],
        'S21': ['environment', 'gpu', 'python', 'scope'],
        'S22': ['file', 'rows', 'columns', 'bytes'],
        'S23': ['field', 'value', 'scope'],
    }
    if key in picks:
        return frame[[c for c in picks[key] if c in frame]], 'Complete identifiers, exact parameters, source references and auxiliary fields are retained in the CSV.'
    if key == 'S2':
        f = frame.copy()
        for c in ['charged_physical_executions','committed_episodes','common_eligible_episodes']:
            f[c] = pd.to_numeric(f[c], errors='coerce')
        rows = []
        for (stage, method), group in f.groupby(['stage','framework'], sort=False):
            rows.append({'stage':stage, 'framework':method, 'runs':len(group),
                         'physical executions':int(group.charged_physical_executions.sum()),
                         'status counts':json.dumps(group.status.value_counts().to_dict(), separators=(',',':')),
                         'episode CSVs':int(truthy(group.episode_csv_available).sum())})
        return pd.DataFrame(rows), 'Run-level counts, IDs, conditions and native index coverage remain in S2_run_coverage.csv. Non-executing prerequisite slots are retained.'
    if key == 'S3':
        rows=[]
        for method in METHODS:
            row={'evaluated method':VARIANT.get(method,method)}
            f=frame[(frame.framework==method)&truthy(frame.balanced_common_cohort)]
            for condition in CONDITIONS:
                g=f[f.condition==condition]
                row[CLABEL[condition]]=f'{float(g.iloc[0].common_failure_rate_mean_percent):.2f} ± {float(g.iloc[0].common_failure_rate_sd_pp):.2f}' if len(g)==1 else 'NA'
            rows.append(row)
        return pd.DataFrame(rows), 'Mean ± sample SD (%) over ten independent tester runs per condition. NA is outside the balanced common cohort, not zero. DLBT conditional results and explicit reasons remain in the full S3 CSV and native tables.'
    if key == 'S4':
        f=book.find('tables/S4_discovery_selected_summary.csv')
        countcols=['selected_pairs','inherited','induced','changed_without_task_failure','unresolved_composite','unresolved_replay']
        for c in countcols:f[c]=pd.to_numeric(f[c],errors='coerce')
        d=f.groupby('framework',sort=False)[countcols].sum(min_count=1).reindex(METHODS).reset_index()
        d['unresolved']=d[['unresolved_composite','unresolved_replay']].sum(axis=1,min_count=1)
        return d[['framework','selected_pairs','inherited','induced','changed_without_task_failure','unresolved']], 'Selected failure-focused sample. Unresolved composite and replay counts remain separate in the CSV; neither is reassigned to an induced or inherited class.'
    if key in {'S5','S7'}:
        if key=='S5':
            groups=['framework','claim','unit']; sums=['positive','negative','unavailable','explicit_reference_records']
        else:
            groups=['framework','claim','native_unit'];sums=['decision_records','available_alarm_records','explicit_truth_records']
        for c in sums:frame[c]=pd.to_numeric(frame[c],errors='coerce')
        d=frame.groupby(groups,dropna=False,sort=False)[sums].sum(min_count=1).reset_index()
        return d, 'Counts are pooled over conditions only within the same named claim and unit. The full CSV preserves condition, variant, native reasons and reference scope. Nonbinary diagnostics are not negative alarms.'
    if key=='S6':
        cols=['framework','condition','recorded_reference_records','TP','FN','FP','TN']
        d=frame[pd.to_numeric(frame.recorded_reference_records,errors='coerce')>0][cols]
        return d, 'Only rows with an explicit saved operational reference are shown. The full table retains NA cells and reasons for every unsupported reference/claim. These AdaStop controls do not establish injected-fault sensitivity, general fault accuracy, or a validated fault FPR.'
    if key=='S11':
        d=frame[['framework','condition','control_condition']].copy()
        d['mean difference (pp)']=pd.to_numeric(frame.reported_mean_difference_pp).round(3)
        d['pointwise 95% interval']=[f'[{float(a):.3f}, {float(b):.3f}]' for a,b in zip(frame.bootstrap_95_low_pp,frame.bootstrap_95_high_pp)]
        return d, '2,000 independent-arm whole-tester-run bootstrap draws. These pointwise intervals are not simultaneous or multiplicity-adjusted tests. Equal repetition numbers are not matched experimental blocks.'
    if key=='S13':
        f=frame[(frame.stage=='production')].copy();rows=[]
        for (method,condition),g in f.groupby(['framework','condition'],sort=False):
            x=pd.to_numeric(g.first_failure_physical_execution,errors='coerce')
            t=pd.to_numeric(g.first_failure_execution_call_seconds,errors='coerce')
            rows.append({'framework':method,'condition':condition,'runs':len(g),
                         'event status':json.dumps(g.event_status.value_counts().to_dict(),separators=(',',':')),
                         'median first execution':x.median() if x.notna().any() else None,
                         'call-time prefixes available':int(t.notna().sum())})
        return pd.DataFrame(rows), 'All common-cohort runs have observed events. A missing event endpoint is unavailable, not censored at zero. Per-run step/time prefixes are retained where the supplied episode rows support them.'
    if key=='S14':
        d=book.find('tables/S14_cost_totals.csv')
        return d[['scope','physical_executions','physical_steps','execution_call_resource_hours','invocation_resource_hours_lower_bound']], 'Overlapping scopes and nested clocks; do not add columns or rows. All invocation clocks are incomplete. Per-run and per-framework/condition tables retain hardware IDs and recorded costs.'
    if key=='S15':
        rows=[]
        for stage,g in frame.groupby('stage',sort=False):
            rows.append({'stage':stage,'runs':len(g),'complete invocation timers':int(truthy(g.invocation_timing_complete).sum()),
                         'unrecorded reporting tails':int(truthy(g.reporting_tail_unrecorded).sum()),
                         'missing execution timer records':pd.to_numeric(g.missing_execution_timer_records,errors='coerce').sum(min_count=1),
                         'missing step records':pd.to_numeric(g.missing_physical_step_records,errors='coerce').sum(min_count=1)})
        return pd.DataFrame(rows), 'Missing wall-time tails cannot be reconstructed from recovered outcomes. Resource observations, if available, are not complete energy or billing measurements.'
    if key=='S16':
        rows=[]
        for (m,c,b),g in frame.groupby(['framework','condition','physical_budget'],sort=False):
            a=g[truthy(g.available)]
            rows.append({'framework':m,'condition':c,'physical budget':b,'runs with prefix':len(a),'runs requested':len(g),
                         'mean available prefix FR (%)':pd.to_numeric(a.failure_rate_percent,errors='coerce').mean() if len(a) else None})
        available=int(truthy(frame.available).sum())
        note=(f'Ordered episode evidence supports {fmt(available)}/{fmt(len(frame))} requested run–budget prefixes. ')
        if available==len(frame):
            note+='Coverage is complete for the requested balanced-cohort prefixes. '
        else:
            note+='Coverage is partial; available rows do not establish a complete-cohort budget comparison. '
        note+=('These are observed prefixes of the executed searches, not independently rerun shorter-budget campaigns. '
               'Availability and per-run denominators remain explicit in the CSV.')
        return pd.DataFrame(rows), note
    if key=='S17':
        f=book.find('tables/S17_observed_types_summary.csv'); rows=[]
        for m in METHODS:
            row={'framework':m}
            for label in ['health_loss','food_depleted','drink_depleted','repeated_action_without_observed_progress','achievement_stagnation']:
                g=f[(f.framework==m)&(f.family=='symptom_episodes')&(f.label==label)]
                row[label]=pd.to_numeric(g['count'],errors='coerce').sum(min_count=1) if len(g) else None
            rows.append(row)
        return pd.DataFrame(rows), 'Overlapping symptoms within common-eligible policy phases, pooled across each framework’s recorded production conditions. Setup is excluded. Native roles and budgets differ; these raw counts must not rank frameworks. A zero requires saved evidence supporting zero; unavailable common symptom endpoints remain NA. Terminal labels, precursor-event counts, achievements and all condition-specific values remain separate in S17.'
    if key=='S18':
        r=frame.iloc[0]
        return pd.DataFrame([{'field':c,'value':r[c]} for c in frame if c not in {'source_ref'}]), 'The native mutation population was not supplied as a completed evaluated artifact. Missing mutation outcomes remain NA, not zero killed mutants. No inference-time surrogate is introduced.'
    return compact_display(key,frame,book.by_id[key])

def readable_display(frame):
    """Text presentation only; values in the full CSV are never rewritten."""
    f=frame.copy()
    for c in f:
        if 'condition' in c:
            f[c]=f[c].map(lambda x:CLABEL.get(str(x),str(x).replace('_',' ')))
        elif 'status' in c and 'counts' in c:
            def statuses(x):
                try:
                    v=json.loads(str(x))
                    if isinstance(v,dict):return '; '.join(str(n)+' '+str(k).replace('_',' ') for k,n in v.items())
                except (ValueError,TypeError):pass
                return str(x).replace('_',' ')
            f[c]=f[c].map(statuses)
        elif c in {'setting','measurement','mechanism_family','cohort','claim','unit','native_unit','field','item','environment'}:
            f[c]=f[c].map(lambda x:str(x).replace('_',' '))
    renames={'actual_status_counts':'saved dispositions','common_eligible_episodes':'common eligible endpoints',
             'recorded_reference_records':'reference records','explicit_reference_records':'reference records',
             'available_alarm_records':'binary alarm records','explicit_truth_records':'truth records',
             'action_sequence_changed':'actions differ','numerically_effective':'component effect',
             'injection_applied':'injection applied','charged_physical_executions':'physical executions',
             'changed_without_task_failure':'actions differ without failure',
             'execution_call_resource_hours':'execution-call hours',
             'invocation_resource_hours_lower_bound':'invocation hours (lower bound)',
             'declared_adaptation':'adaptation','runtime_scope':'scope and limits',
             'native_mechanism':'implemented mechanism','guidance_activity_claim':'guidance evidence',
             'common_inference_status':'common inference','cohort_reason':'comparison limit',
             'repeated_action_without_observed_progress':'repeated action without progress',
             'max_recorded_distance':'maximum distance',
             'fit_versions_observed':'fit versions','decision_records':'decision records'}
    return f.rename(columns=renames)

def common_rate_table(book):
    full,_=publication_display(book,'S3')
    keep=[VARIANT.get(m,m) for m in COMMON]
    return full.set_index('evaluated method').reindex(keep).reset_index()

def find_audit(root, name):
    if root is None:
        return None
    paths=sorted(Path(root).rglob(name))
    return paths[0] if paths else None

def optional_audit_inputs(root, names):
    root=Path(root)
    missing=[name for name in names if not (root/name).is_file()]
    return {'status':'available' if not missing else 'unavailable_optional_inputs',
            'expected_files':names, 'missing_files':missing,
            'input_sha256':{name:sha(root/name) for name in names if (root/name).is_file()}}

def load_resource_audit(root):
    """Read optional saved observation summaries; never derive campaign costs."""
    root=Path(root)
    names=['resource_audit_summary.json','S26_resource_windows.csv']
    state=optional_audit_inputs(root,names)
    if state['missing_files']:
        return None
    summary=read_json(root/names[0]);frame=read_frame(root/names[1])
    if frame.empty:return None
    required=['window_id','observations','start_utc','span_hours','gpu_name',
              'gpu_utilization_percent_median','gpu_utilization_percent_p95',
              'gpu_memory_used_MiB_max','process_tree_rss_GiB_max']
    for name in required:
        if name not in frame:raise ValueError('Resource table lacks '+name)
    if frame.window_id.duplicated().any():raise ValueError('Repeated resource window')
    if len(frame)!=int(summary['verified_resource_files']):
        raise ValueError('Resource summary/table file-count disagreement')
    if int(pd.to_numeric(frame.observations).sum())!=int(summary['observations']):
        raise ValueError('Resource summary/table observation-count disagreement')
    frame=frame.sort_values('start_utc',kind='stable').reset_index(drop=True)
    return {'root':root,'summary':summary,'frame':frame,'inputs':state}

def load_episode_audit(root):
    """Read optional recorded-activation results without treating NA as zero."""
    root=Path(root)
    names=['summary.json','S27_full_row_activation.csv']
    state=optional_audit_inputs(root,names)
    if state['missing_files']:
        return None
    summary=read_json(root/names[0]);frame=read_frame(root/names[1])
    if frame.empty:return None
    required=['framework','condition','committed_rows','injected_rows','active_true',
              'effective_true','positive_policy_fully_instrumented_rows',
              'ineffective_zero_policy_rows','activation_endpoint_status','no_record_reason']
    for name in required:
        if name not in frame:raise ValueError('Activation table lacks '+name)
    if frame[['framework','condition']].duplicated().any():
        raise ValueError('Repeated framework/assigned-condition activation group')
    order={name:i for i,name in enumerate(METHODS)}
    frame=frame.assign(_order=frame.framework.map(order)).sort_values(
        ['_order','condition'],kind='stable').drop(columns='_order').reset_index(drop=True)
    return {'root':root,'summary':summary,'frame':frame,'inputs':state}

def resource_figure(data, out, registry):
    f=data['frame']
    if f.empty:return
    median=numeric(f,'gpu_utilization_percent_median').to_numpy()
    p95=numeric(f,'gpu_utilization_percent_p95').to_numpy()
    memory=numeric(f,'gpu_memory_used_MiB_max').to_numpy()/1024
    if np.any(np.isfinite(median)&np.isfinite(p95)&(p95<median)):
        raise ValueError('Resource utilization p95 is below its median')
    labels=[]
    for r in f.to_dict('records'):
        start=pd.Timestamp(r['start_utc']).strftime('%m-%d %H:%M')
        device=str(r['gpu_name']).replace('NVIDIA ','').replace('Tesla ','')
        labels.append(start+' · '+device)
    y=np.arange(len(f))
    fig,axes=plt.subplots(1,2,figsize=(WIDTH,max(3.7,.26*len(f)+1.25)),sharey=True,
                          gridspec_kw={'width_ratios':[1.08,1]})
    axes[0].hlines(y,median,p95,color=TEAL,lw=2,alpha=.85)
    axes[0].scatter(median,y,s=23,color=DARK,label='Median',zorder=3)
    axes[0].scatter(p95,y,s=24,marker='s',facecolors='white',edgecolors=TEAL,
                    label='95th percentile',zorder=3)
    axes[0].set_yticks(y,labels,fontsize=7.4);axes[0].invert_yaxis()
    axes[0].set_xlim(-2,102);axes[0].set_xlabel('GPU utilization (%)')
    axes[0].set_title('Recorded utilization',fontsize=10)
    axes[0].legend(loc='upper center',bbox_to_anchor=(.5,-.14),ncol=1,frameon=False,fontsize=7.5)
    axes[1].barh(y,memory,height=.57,color=TEAL)
    known=memory[np.isfinite(memory)]
    upper=float(known.max())*1.25 if len(known) else 1
    axes[1].set_xlim(0,max(upper,.1))
    for index,value in enumerate(memory):
        if np.isfinite(value):
            axes[1].text(value+upper*.018,index,f'{value:.2f}',va='center',fontsize=7.6)
        else:axes[1].text(upper*.02,index,'NA',va='center',fontsize=7.6)
    axes[1].set_xlabel('Sampled GPU memory peak (GiB)')
    axes[1].set_title('Maximum recorded memory',fontsize=10)
    for ax in axes:
        ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    save_figure(fig,'SF8_recorded_resource_windows',out,
        f'Each row is one of {fmt(len(f))} recorded worker observation windows, ordered by UTC start; '
        'labels show month-day, time and reported GPU. Median and 95th-percentile utilization are '
        'quantiles of recorded samples. Memory is the maximum sampled GPU memory use, converted '
        'from MiB to GiB; peaks between samples are not observed. These device observations have no '
        'run, framework or phase attribution. They are not a framework cost ranking, total campaign '
        'duration, energy integral or billing estimate. Complete values and window bounds are in S26.',
        ['S26'],registry)

def additional_evidence_tables(resources=None, episodes=None):
    entries=[]
    if resources is not None:
        f=resources['frame'];s=resources['summary'];rows=[]
        for r in f.to_dict('records'):
            rows.append({'window start (UTC)':pd.Timestamp(r['start_utc']).strftime('%m-%d %H:%M'),
                         'GPU':str(r['gpu_name']).replace('NVIDIA ','').replace('Tesla ',''),
                         'samples':int(r['observations']), 'span (h)':float(r['span_hours']),
                         'GPU median / p95 (%)':fmt(float(r['gpu_utilization_percent_median']))+' / '+fmt(float(r['gpu_utilization_percent_p95'])),
                         'sampled GPU peak (GiB)':float(r['gpu_memory_used_MiB_max'])/1024,
                         'sampled process RSS peak (GiB)':float(r['process_tree_rss_GiB_max'])})
        note=(f'{fmt(s["observations"])} observations in {fmt(s["verified_resource_files"])} recorded worker windows. '
              'UTC dates and times identify windows; the complete start/end timestamps and hashes remain in the CSV. '
              'Spans run from the first to last observation in each window. Quantiles use recorded samples, '
              'not a time integral; peaks are sampled maxima. GPU memory is device-reported use and process RSS '
              'covers the observed process tree. No framework or phase attribution is available. '
              f'The process CPU counter decreases {fmt(s["cpu_counter_decrease_count"])} times; these counters are not summed as total CPU work. '
              'The windows do not establish full historical coverage, complete invocation time, energy or billing cost.')
        entries.append({'id':'S26','title':'Recorded resource observation windows',
                        'file':'resource_audit/S26_resource_windows.csv',
                        'display':pd.DataFrame(rows),'note':note,
                        'input_sha256':resources['inputs']['input_sha256']})
    if episodes is not None:
        f=episodes['frame'];rows=[]
        for r in f.to_dict('records'):
            active=pd.to_numeric(r['active_true'],errors='coerce')
            effective=pd.to_numeric(r['effective_true'],errors='coerce')
            status=str(r['activation_endpoint_status'])
            status_label={'injection_instrumentation_available':'Injected records',
                          'clean_or_sham_control_records_only':'Control records',
                          'no_episode_records':'No episode records'}.get(status,status.replace('_',' '))
            rows.append({'framework':r['framework'],'assigned condition':CLABEL.get(str(r['condition']),str(r['condition']).replace('_',' ')),
                         'episode rows':int(r['committed_rows']), 'injected rows':int(r['injected_rows']),
                         'active / effective':(fmt(active)+' / '+fmt(effective)) if pd.notna(active) and pd.notna(effective) else 'NA',
                         'policy effect + reads':pd.to_numeric(r['positive_policy_fully_instrumented_rows'],errors='coerce'),
                         'setup-only ineffective':pd.to_numeric(r['ineffective_zero_policy_rows'],errors='coerce'),
                         'record scope':status_label})
        note=('Production physical-episode instrumentation, grouped by framework and assigned condition. '
              'The complete CSV separates actual clean/control executions from injected executions. '
              'Active/effective counts refer only to injected rows. Policy effect + reads counts injected rows '
              'with positive policy length, a positive target-component delta and all recorded activation/effect/read flags. '
              'Setup-only ineffective counts have zero policy length. NA means the injected endpoint has no applicable records; '
              'zero episode rows do not mean zero native alarms or valid native completion. '
              'These flags and norms are recorded instrumentation, not independent full-tensor proof or native fault-detection truth. '
              'The CSV retains unavailable counts, native dispositions and exact no-record reasons.')
        unavailable=f[f.activation_endpoint_status=='no_episode_records']
        reasons=[]
        for (method,reason),group in unavailable.groupby(['framework','no_record_reason'],sort=False):
            reasons.append({'framework':method,
                            'assigned conditions':'; '.join(CLABEL.get(str(c),str(c).replace('_',' ')) for c in group.condition),
                            'reason no episode record is available':reason})
        entries.append({'id':'S27','title':'Recorded activation and component effects in episode rows',
                        'file':'episode_audit/S27_full_row_activation.csv',
                        'display':pd.DataFrame(rows),'note':note,
                        'availability_display':pd.DataFrame(reasons),
                        'input_sha256':episodes['inputs']['input_sha256']})
    return entries

def achievement_threshold_display(book):
    frame=book.find('tables/S19_achievement_threshold_sensitivity.csv')
    if frame.empty:return None
    required=['run_id','framework','condition','minimum_new_achievements','available','fr_percent']
    if any(name not in frame for name in required):return None
    if frame[['run_id','minimum_new_achievements']].duplicated().any():
        raise ValueError('Repeated run/achievement-threshold sensitivity row')
    thresholds=[1,2,3]
    frame=frame.copy();frame['_threshold']=pd.to_numeric(frame.minimum_new_achievements,errors='coerce')
    rows=[];deltas=[];availability=[];requested=[]
    for (method,condition),group in frame.groupby(['framework','condition'],sort=False):
        row={'framework':method,'condition':CLABEL.get(condition,condition)}
        counts=[];means={}
        for threshold in thresholds:
            g=group[group._threshold==threshold]
            a=g[truthy(g.available)]
            values=pd.to_numeric(a.fr_percent,errors='coerce')
            if values.isna().any():raise ValueError('Available threshold row lacks a numeric failure rate')
            counts.append(len(a));availability.append(len(a));requested.append(len(g))
            means[threshold]=float(values.mean()) if len(a) else np.nan
        row['runs available (k=1 / 2 / 3)']=' / '.join(fmt(n) for n in counts)
        for threshold in thresholds:row[f'k={threshold} mean FR (%)']=means[threshold]
        rows.append(row)
        if math.isfinite(means[1]) and math.isfinite(means[3]):deltas.append(means[3]-means[1])
    display=pd.DataFrame(rows)
    order={name:i for i,name in enumerate(METHODS)}
    display=display.assign(_order=display.framework.map(order)).sort_values(
        ['_order','condition'],kind='stable').drop(columns='_order').reset_index(drop=True)
    note=('k is the minimum number of new achievements. Values are mean available per-run failure rates '
          'from the same saved episodes, using original common eligibility and physical execution charges. '
          'The separate known-exclusion sensitivity is not applied. Available run counts are shown for k=1, 2 and 3. '
          'This post-execution relabelling is descriptive: the primary oracle and adaptive search are unchanged. '
          'It does not establish oracle validity or a retuned testing result.')
    return {'title':'S19. Achievement-threshold sensitivity','display':display,'note':note,
            'file':'tables/S19_achievement_threshold_sensitivity.csv',
            'complete':bool(availability) and availability==requested and all(n>0 for n in requested),
            'available_run_counts':sorted(set(availability)), 'groups':len(display),
            'delta_3_minus_1_min_pp':min(deltas) if deltas else None,
            'delta_3_minus_1_max_pp':max(deltas) if deltas else None}

def detail_sensitivity_scope(book):
    texts=[]
    for frame,label in [(book.get('S16'),'budget-prefix'),
                        (book.find('tables/S19_achievement_threshold_sensitivity.csv'),'achievement-threshold')]:
        if frame.empty or 'available' not in frame:
            texts.append('No '+label+' detail inventory was supplied.')
            continue
        available=int(truthy(frame.available).sum())
        status='complete' if available==len(frame) else 'partial'
        texts.append(f'The {label} sensitivity has {fmt(available)}/{fmt(len(frame))} requested per-run settings available; its detail coverage is {status}.')
    return ' '.join(texts)+' These are post-execution descriptions of the saved trajectories, not new adaptive searches or a changed primary oracle. [S16, S19]'

def narrative(book, audits=None, statistics=None, resources=None, episodes=None):
    """All empirical numbers in prose are derived from the input tables."""
    s=book.summary
    if not s:
        raise ValueError('report_summary.json is required for evidence-based narrative generation')
    coverage=s['coverage'];common=s['common'];validation=s['validation'];native=s['native']
    stages=book.get('S2')
    allcost={x['scope']:x for x in s['timing']}
    prod=allcost['production'];allc=allcost['all_recorded']
    dispositions='; '.join(f'{fmt(v)} {k.replace("_"," ")}' for k,v in s['production_status_counts'].items())
    primary=common['primary_failure_counts'];outcomes=common['outcome_counts']
    death=int(primary.get('death',0)); failures=int(common['reported_failures'])
    first=book.get('S13');first=first[truthy(first.balanced_common_cohort)]
    event=pd.to_numeric(first.first_failure_physical_execution,errors='coerce')
    contrasts=book.get('S11');inj=contrasts[contrasts.contrast_kind=='injection_minus_control']
    ctl=contrasts[(contrasts.framework=='GMBT')&(contrasts.condition=='sham')&(contrasts.control_condition=='clean')].iloc[0]
    discovery=validation['selected_classifications']
    detail_complete=(int(coverage['episode_csvs_available'])==int(coverage['summary_runs'])
                     and int(coverage['balanced_common_episode_csvs'])==int(coverage['balanced_common_runs']))
    detail_scope=('Detailed CSV coverage is complete for the exported run summaries. '
                  if detail_complete else 'Detailed CSV coverage remains partial; per-run gaps remain explicit. ')
    if episodes is not None and episodes['summary'].get('all_summary_counts_and_endpoint_fields_match') is True:
        detail_scope+=(f'The separate full-row audit reconciles {fmt(episodes["summary"]["counts"]["rows"])} supplied episode rows with saved endpoint fields. ')
    detail_scope+=('Detailed-row coverage does not establish that every campaign raw trace or native prerequisite artifact is supplied. ')
    exclusion_verified=(episodes is not None and episodes['summary'].get('all_summary_counts_and_endpoint_fields_match') is True
                        and episodes['summary'].get('known_exclusions_requested')==episodes['summary'].get('known_exclusions_found')
                        ==episodes['summary'].get('known_exclusions_zero_policy_verified'))
    exclusion_scope=('The full-row audit verifies the known zero-policy exclusions and retains the original primary endpoints. '
                     if exclusion_verified else
                     'Detailed-row verification has its own supplied-evidence coverage. ')
    sections=[]
    sections.append(('Scope and reporting decision',[
        f'The saved schedule for {s["identity"]["study_id"]} contains {fmt(coverage["production_runs"])} production slots and '
        f'{fmt(coverage["summary_runs"])} run summaries across all stages. The reporting ID is {ID}. '
        'This contribution covers one DreamerV3 checkpoint on Crafter. Other configurations are registered for compatibility but are not analysed here. [T1, S2, S20]',
        'Every production slot has a saved disposition. Scientific outcomes still differ: a completed procedure, an exhausted test budget, '
        'an unmet prerequisite, an unsupported interface, and an inconclusive native comparison are not the same result. '
        f'The production dispositions are {dispositions}. [T3, S2]',
        f'The supplied evidence has detailed episode CSVs for {fmt(coverage["episode_csvs_available"])}/{fmt(coverage["summary_runs"])} runs, '
        f'including {fmt(coverage["balanced_common_episode_csvs"])}/{fmt(coverage["balanced_common_runs"])} balanced common-outcome runs. '
        +detail_scope+'The package is an evidence-based reporting contribution; '
        'final scientific sign-off remains open. This reporting work reads saved files and source text only. It does not run a model, reset an environment, '
        'train an agent, alter a framework, or continue a campaign. [S19, S20]']))
    sections.append(('Design, endpoint and comparison unit',[
        'The declared horizon is 250 subject-policy actions after handover. Setup actions are separately charged. '
        'The primary common failure is death or no new achievement in an eligible policy episode. Administrative truncation alone is not a failure. '
        'H250 is the frozen resource-bounded study profile; it is not a general literature deadline or the native environment limit. '
        'Its prospective selection from historical capped clean episodes is recorded in the study manifest. [T2, T5, S23]',
        f'The balanced comparison contains {fmt(common["runs"])} runs and {fmt(common["charged_physical_executions"])} physical executions: '
        'six methods, four conditions and ten tester repetitions. Each scheduled run has 500 charged physical executions. '
        'Ten repetitions vary testing/search randomness around the same trained checkpoint; they do not represent ten independently trained agents. '
        'The remaining frameworks retain their native units and explicit availability reasons. [T3, S2, S3]',
        'The four conditions are clean, sham, recurrent-memory scaling and posterior categorical rotation. '
        'The saved posterior operator is a fixed one-category rotation, not a newly sampled random permutation. '
        'Searches are condition-specific and adaptive. Equal repetition labels do not establish matched seeds, generated cases or search histories. [T2, S23]']))
    sections.append(('RQ1: common-task failure exposure',[
        f'The saved primary common table contains {fmt(common["reported_failures"])} failures among {fmt(common["reported_eligible"])} eligible endpoints. '
        'Table S3 reports the arithmetic mean and sample standard deviation of ten per-run rates. '
        'A wider range than the earlier near-saturated H540 results provides more descriptive separation, but does not by itself validate an oracle or native framework. '
        'The H250 and historical H540 campaigns have different profiles and must not be pooled as repeated measurements. [S3]',
        f'Two previously identified setup-only outcomes had no subject-policy action but entered the primary common denominator. '
        f'The labelled known-exclusion sensitivity has {fmt(common["derived_failures"])} failures among {fmt(common["derived_eligible"])} eligible endpoints. '
        'All physical execution charges are preserved. The displayed two-decimal method means are unchanged. '
        'This reporting sensitivity does not reconstruct how adaptive search would have proceeded with different feedback. '+exclusion_scope+'[S3, S19]',
        'Native alarms remain separate. An observed common failure is an outcome of the tested agent in this task profile; '
        'it is not automatically a correctly detected implementation fault. [T5, S5–S7]']))
    sections.append(('Native outcomes and framework fidelity',[
        'All 18 frameworks remain in the applicability, implementation and endpoint inventories. '
        'The independent source review records the actual mechanism, interface additions, omissions, history or training requirements, '
        'observed execution support and primary-source provenance for each method. Metadata written before execution is retained as historical specification; '
        'it is not substituted for the saved outcomes. [T3, S1, Fidelity Review]',
        'Crafter evaluated a connected score-function GMBT objective variant. Saved fit-version progression supports repeated fitting; '
        'it does not supply missing live gradient-norm or weight-change diagnostics. The variant is not an unqualified reproduction of every author implementation detail. '
        'MDPMorph evaluated MR4 trajectory repeatability only. MR5 and other procedures are not inferred from another configuration or added during reporting. '
        'NR-RL retains its observation-subset label. [S8–S10, Fidelity Review]',
        'STARLA lacks the all-action Q vector required by the evaluated contract. pi-Fuzz has no established nontrivial success-preserving Crafter relaxation. '
        'Indago lacks linked genuine learning history. F-Oracle, RLMutation and μPRL lack the exact linked native receipts required by this invocation, '
        'and new learning was disabled. CUSUM-RL also has an implementation gap in its native time-axis contract. '
        'These are profile, artifact or implementation limits; they do not prove that the original frameworks cannot apply to all MBRL agents. [T3, S1, S18]',
        'AlphaTest stopped at its baseline-plasticity precondition. Four SBF jobs remain inconclusive within their bounded search. '
        'AdaStop compares score streams conditional on fixed checkpoints, not independent training populations. '
        'The DLBT setup and testing procedure is a declared finite-horizon bounded variant, with a target-gated subject denominator. '
        'Unsupported, unavailable, inconclusive and observed zero alarms remain distinct. [S5, S7, Fidelity Review]',
        f'The native decision inventory contains {fmt(native["decision_records"])} records, using claim-specific units. '
        f'Only {fmt(native["recorded_reference_records"])} records carry an explicit saved operational reference. '
        'The AdaStop clean/sham control references permit their own negative-reference cross-tab. They do not establish general injected-fault sensitivity, '
        'a validated fault false-positive rate, or universal accuracy. Every production summary leaves generic native fault-detection accuracy unavailable. [S5–S7]']))
    dlbt=native.get('dlbt_by_run',[])
    if dlbt:
        def total(field):return sum(float(r.get(field) or 0) for r in dlbt)
        final=[r for r in dlbt if r.get('final_available_fisher_alarm') is not None]
        positives=sum(bool(r['final_available_fisher_alarm']) for r in final)
        sections[-1][1].append(
            f'DLBT has {fmt(int(total("subject_failures")))}/{fmt(int(total("subject_eligible")))} failures among eligible subject suffixes, '
            f'and {fmt(int(total("comparator_failures")))}/{fmt(int(total("comparator_eligible")))} comparator failures. '
            f'Its {fmt(len(final))} available final run-level comparisons contain {fmt(positives)} positive alarms. '
            f'The {fmt(int(total("fisher_look_records")))} repeated Fisher looks are not independent experiments. '
            'Eligible subject suffixes occur only in the memory condition after the target is reached. '
            'The other subject rates are undefined, not zero. No positive final comparison does not establish safety equivalence. [S5, S7]')
    sections.append(('RQ7: activation, effects and matched evidence',[
        f'The saved fixed component panel contains {fmt(validation["fixed_pairs"])} matched pairs. '
        'Activation, numerical component change, actor consumption, action changes and common failures are recorded as distinct stages. '
        'A component effect is not itself an observable task failure, and a cached validation panel is not fresh cross-session reproduction evidence. [T4, F2]',
        f'The {fmt(validation["discovery_panels"])} discovery panels contain {fmt(validation["selected_pairs"])} selected pairs. '
        'Their saved classifications are '+ '; '.join(f'{fmt(v)} {k.replace("_"," ")}' for k,v in discovery.items())+'. '
        'Selection prioritizes up to 18 distinct failed cases and three nonfailed cases per panel. These counts do not estimate unbiased campaign prevalence '
        'or numbers of unique defects. [S4, F3]',
        'The GMBT posterior repetition-8 and QD-Testing posterior repetition-10 panels contain failed original-search reproduction checks. '
        'Completed validation executions do not make those checks pass. Retain unresolved labels and exclude those cases from validated induced/inherited '
        'or fault-accuracy categories. The cause of the reproduction difference remains unassigned. [S4, saved replay audit]']))
    panel=find_audit(audits,'panel_summary.csv')
    if panel:
        p=pd.read_csv(panel)
        n=int(p.fully_raw_covered_cases.sum())
        hashes=int(p.source_faulty_csv_actions_unequal.sum())
        exact=int(p.clean_repeat_all_arrays_exactly_equal.sum())
        traces=int(pd.to_numeric(p.trace_files_present).sum()) if 'trace_files_present' in p else None
        sections[-1][1].append(
            f'The additional saved trace audit checks {fmt(n)} complete original/clean/clean-repeat/faulty quartets'
            +(f', using {fmt(traces)} saved numeric traces. ' if traces is not None else '. ')+
            f'All {fmt(hashes)} recorded original-versus-faulty action hashes in the two panels are present and unequal. '
            f'For {fmt(exact)} fully covered quartets, the clean-repeat arrays are exactly equal. '
            'The inspected original/faulty traces share setup actions and the physical observation/state prefix through handover, '
            'but their executed policy sequences diverge. Initial action-probability vectors already differ slightly. '
            'This establishes a saved numerical/trajectory reproduction discrepancy within the supplied trace coverage; it does not identify its cause. '
            'Matching seeds or initial physical fingerprints cannot replace the failed action-sequence check. [replay_audit/panel_summary.csv]')
    else:
        sections[-1][1].append('No raw-array audit report was supplied to this rendering invocation. Raw trace comparison is therefore not claimed by this report; the saved unresolved manifest classifications are preserved.')
    if episodes is not None:
        es=episodes['summary']
        balanced=es.get('activation_by_executed_condition',{}).get('balanced_production',{})
        injected=[balanced[c] for c in CONDITIONS[2:] if c in balanced]
        if injected:
            total=sum(int(g['rows']) for g in injected)
            active=sum(int(g.get('active_true',0)) for g in injected)
            effective=sum(int(g.get('effective_true',0)) for g in injected)
            component=sum(int(g.get('component_read_true',0)) for g in injected)
            actor=sum(int(g.get('actor_read_true',0)) for g in injected)
            positive=sum(int(g.get('positive_policy_rows',0)) for g in injected)
            positive_checked=sum(int(g.get('positive_policy_fully_instrumented_rows',0)) for g in injected)
            if active==effective==component==actor==total:
                sentence=(f'All {fmt(total)} injected physical-episode records in the balanced production cohort record '
                          'activation, a numerical component effect, component consumption and actor consumption. ')
            else:
                sentence=(f'Among {fmt(total)} injected physical-episode records in the balanced production cohort, '
                          f'{fmt(active)} record activation, {fmt(effective)} a numerical effect, '
                          f'{fmt(component)} a component read and {fmt(actor)} an actor read. ')
            sentence+=(f'{fmt(positive_checked)}/{fmt(positive)} injected records with positive policy length also '
                       'have a positive target-component delta and all recorded activation/effect/read flags. '
                       'These are instrumentation observations, not independent full-tensor verification or correctly detected native faults. [S27]')
            sections[-1][1].append(sentence)
        ineffective=es.get('ineffective_injected_rows')
        scope=es.get('ineffective_injected_scope',{})
        if ineffective is not None:
            owners='; '.join(f'{name}: {fmt(count)}' for name,count in scope.get('framework_counts',{}).items())
            message=f'Across all saved stages, {fmt(ineffective)} injected episode records report no numerical effect'
            if owners:message+=' ('+owners+')'
            message+='. '
            if scope.get('all_zero_policy') and scope.get('all_common_ineligible') and scope.get('all_oracle_ineligible'):
                message+='All of these records are setup-only, with zero policy actions, and lie outside the common and oracle-eligible denominators. '
            message+='The separate scope remains visible; the absence of a behavioral alarm is not interpreted before activation and effect evidence. [S27]'
            sections[-1][1].append(message)
    sections.append(('RQ2: failure-discovery efficiency',[
        f'The first common failure occurs at physical execution 1 in {fmt(int((event==1).sum()))}/{fmt(len(first))} balanced runs. '
        f'All observed first failures occur by execution {fmt(int(event.max()))}. '
        'This endpoint is strongly saturated and offers limited discrimination between methods. It does not show equally fast discovery of a new defect, '
        'failure category or native alarm. [S13, SF2]',
        'Physical test counts and cumulative physical steps are the primary effort units. Where complete relevant episode prefixes are supplied, '
        'S13 also reports execution-call seconds to the first common event. Missing elapsed-time tails remain missing. '
        'Unavailable native endpoints are not assigned zero event time; a defined endpoint without an event is censored at its observed budget. '
        'APFD is not reported because this evidence does not define a known fixed defect universe with complete test-to-defect coverage. [T5, S13, S16]']))
    sections.append(('RQ4: computational cost',[
        f'Production accounts for {fmt(prod["physical_executions"])} physical executions and {fmt(int(prod["physical_steps"]))} physical steps. '
        f'Across all saved stages, the counts are {fmt(allc["physical_executions"])} and {fmt(int(allc["physical_steps"]))}. '
        'Setup, reference and validation work are retained with their own stages and are not silently discarded. [S2, S14]',
        f'Recorded execution-call work sums to {allc["execution_call_resource_hours"]:.3f} hours across all stages '
        f'({prod["execution_call_resource_hours"]:.3f} production hours). The broader recorded invocation lower bounds are '
        f'{allc["invocation_resource_hours_lower_bound"]:.3f} and {prod["invocation_resource_hours_lower_bound"]:.3f} hours. '
        'These are nested accounting scopes and must not be added. All invocation-completeness flags are false; '
        'neither total is reconstructed campaign makespan. [S14, S15, SF3]',
        'The saved effective-configuration and profile records identify different GPUs. Hardware IDs are retained rather than assigning the whole study '
        'a single L4 or T4 label. The available metadata does not prove every historical session used its nominal device. '
        'Resource-observation coverage and timing completeness are separate checks. '
        'The cost of this offline reporting pass is separate from experimental work. [S15, S21]']))
    if resources is not None:
        rs=resources['summary']
        devices='; '.join(f'{name}: {fmt(count)} windows' for name,count in rs.get('gpu_window_counts',{}).items())
        sections[-1][1].append(
            f'The resource audit verifies {fmt(rs["verified_resource_files"])}/{fmt(rs["expected_resource_files"])} requested sample files '
            f'with {fmt(rs["observations"])} observations. Recorded devices are {devices}. '
            'S26 and SF8 report per-window GPU utilization quantiles and sampled memory maxima. '
            f'The median interval between observations within a window is {float(rs["interval_seconds_median"]):.3f} seconds. '
            f'The process CPU counter decreases {fmt(rs["cpu_counter_decrease_count"])} times, so these counters are not summed into CPU cost. '
            'The samples lack framework and phase attribution. They do not establish total campaign duration, complete historical coverage, '
            'energy, billing cost or a framework cost ranking. [S26, SF8]')
    else:
        sections[-1][1].append('No resource-observation audit bundle was supplied to this rendering invocation. '
                              'Utilization and sampled-memory results are therefore unavailable here. '
                              'Their absence does not change the saved timing scopes or justify an energy or billing estimate. [S15, S21]')
    sections.append(('RQ5: stability and statistical interpretation',[
        'The original S11 uncertainty analysis resamples whole tester runs independently within each arm, using the frozen 2,000-resample specification. '
        'It reports pointwise 95% percentile intervals for mean percentage-point differences. S11 itself introduces no hypothesis-test family '
        'and contains no raw or Holm-adjusted p-values. Its intervals are not multiplicity-adjusted. '
        'No pairing is inferred from repetition labels. These are fixed-checkpoint, configuration-specific results. [S11, S12, SF5, SF6]',
        f'All {fmt(len(inj))} injection-versus-control intervals have positive lower endpoints; the smallest is '
        f'{pd.to_numeric(inj.bootstrap_95_low_pp).min():.3f} percentage points. This describes the outcome distributions generated by the tested searches. '
        'It does not turn unmatched adaptive tests into case-level causal evidence or validate native detection. [S11]',
        f'GMBT sham minus clean is {float(ctl.reported_mean_difference_pp):.3f} percentage points, with pointwise interval '
        f'[{float(ctl.bootstrap_95_low_pp):.3f}, {float(ctl.bootstrap_95_high_pp):.3f}]. '
        'The control difference must remain visible. Independently seeded searches prevent attributing it solely to sham instrumentation. '
        'Intervals containing zero for other controls do not establish equivalence. [S11]']))
    if statistics is not None:
        sections.extend(statistical_sections(statistics, concise=True))
    else:
        sections.append(('Separate statistical reconstruction: availability',[
            'No separate statistical reconstruction was supplied to this rendering invocation. '
            'The original S11 intervals and S12 inference-scope record are retained. '
            'This rendering makes no additional between-framework hypothesis-test claim. [S11, S12]']))
    sections.append(('RQ6: observable failure types and supported sensitivity',[
        f'Death is recorded in {fmt(death)}/{fmt(failures)} primary common failures ({100*death/failures:.4f}%). '
        f'The other {fmt(failures-death)} common failures do not include death. '
        'The supplementary tables distinguish terminal outcomes, lack of new achievements, episode-level symptoms and precursor events. '
        'Their counts overlap and cannot be added as mutually exclusive causes. [S17]',
        'Health loss while food or drink is already depleted is a recorded temporal association. It is not proof that resource depletion caused the eventual death. '
        'Repeated actions, stagnation and depletion describe observable behaviour; they do not count distinct underlying defects. '
        'Any further causal diagnosis needs evidence beyond these saved symptom counters. [S17, T5]',
        'The same H250 trajectories contain saved prefix summaries at 100, 150, 200 and 250 policy steps. '
        'SF7 displays these supported horizon sensitivities without rerunning search or changing the primary endpoint. '
        'They cannot establish what another adaptive campaign would generate at a shorter horizon, and they do not justify selecting a deadline to improve separation after seeing outcomes. [S19, SF7]',
        f'The saved horizon summaries have {fmt(common["derived_eligible"])} available labels, because the two setup-only records have no policy-horizon outcome. '
        'Their H250 totals therefore follow the known-exclusion sensitivity rather than silently replacing the original primary denominator. '
        +detail_sensitivity_scope(book)]))
    threshold=achievement_threshold_display(book)
    if threshold is not None and threshold['complete'] and len(threshold['available_run_counts'])==1:
        sections[-1][1].append(
            f'All {fmt(threshold["groups"])} framework–condition cells have {fmt(threshold["available_run_counts"][0])} runs '
            'at each of the recorded minimum-new-achievement thresholds 1, 2 and 3. '
            f'The mean failure-rate change from threshold 1 to threshold 3 ranges from '
            f'{threshold["delta_3_minus_1_min_pp"]:.3f} to {threshold["delta_3_minus_1_max_pp"]:.3f} percentage points across those cells. '
            'This is a descriptive relabelling of the same episodes under the original eligibility rule; '
            'the primary oracle and search feedback are unchanged. [S19]')
    sections.append(('RQ3 and replication boundaries',[
        'This package is one configuration contribution. A later comparison must join separately audited agent–task configurations and preserve their own '
        'oracle, units, restrictions, applicability reasons, independent units and uncertainty rules. Differences must not be attributed solely to the MBRL algorithm. '
        'The combined seven-configuration Results and Discussion are deferred. [T1, T5]',
        'The validation notebook checks the frozen study identity and supplied saved-evidence coverage. The assembly notebook copies existing Drive evidence '
        'into a new replication folder with checksums. The reporting notebook regenerates tables, figures, PDFs and LaTeX from that folder or from Drive. '
        'The small notebooks carry code, protocol and historical development-test provenance, not empirical campaign results, histories, traces or model weights. '
        'A strict incomplete-evidence gate is the default; an explicit partial mode produces a visibly qualified report.',
        'This is an analysis-replication package. Missing native learning histories, learner states, population artifacts or raw execution evidence are documented '
        'rather than synthesized. It does not claim complete experimental reproduction or full native-framework certification. '
        'Further missing evidence should be recovered from existing saved files. No new experiment is required merely to generate the supported tables and figures. [S19–S23]']))
    return sections

def pdf_document(path, title, blocks, subtitle='Saved-evidence analysis • final scientific sign-off open'):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                    TableStyle, PageBreak, Image, KeepTogether)
    from PIL import Image as PILImage
    fontdir=Path(matplotlib.get_data_path())/'fonts'/'ttf'
    for name,file in [('DVS','DejaVuSans.ttf'),('DVSB','DejaVuSans-Bold.ttf')]:
        if name not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont(name,str(fontdir/file)))
    pdfmetrics.registerFontFamily('DVS',normal='DVS',bold='DVSB',italic='DVS',boldItalic='DVSB')
    styles={
        'title':ParagraphStyle('ReportTitle',fontName='DVS',fontSize=18,leading=23,textColor=colors.HexColor(DARK),spaceAfter=12),
        'h1':ParagraphStyle('ReportHead',fontName='DVS',fontSize=12,leading=16,textColor=colors.HexColor(DARK),spaceBefore=13,spaceAfter=7,keepWithNext=True),
        'p':ParagraphStyle('ReportBody',fontName='DVS',fontSize=9.5,leading=13.6,textColor=colors.HexColor(INK),spaceAfter=8),
        'note':ParagraphStyle('ReportNote',fontName='DVS',fontSize=8.1,leading=11,textColor=colors.HexColor(INK),spaceAfter=8),
        'cell':ParagraphStyle('ReportCell',fontName='DVS',fontSize=7.6,leading=10,textColor=colors.HexColor(INK),wordWrap='LTR',splitLongWords=True),
        'th':ParagraphStyle('ReportTH',fontName='DVSB',fontSize=7.6,leading=10,textColor=colors.HexColor(DARK),splitLongWords=True),
    }
    width=A4[0]-36*mm
    story=[Paragraph(escaped(title),styles['title']),Paragraph(escaped(subtitle),styles['note']),Spacer(1,5*mm)]
    for kind,value in blocks:
        if kind in ('h1','p','note'):
            story.append(Paragraph(escaped(value),styles[kind]))
        elif kind=='page':
            story.append(PageBreak())
        elif kind=='table':
            frame=value
            if frame.empty:
                story.append(Paragraph('No applicable numeric rows. Availability and reasons remain in the full CSV.',styles['note']))
                continue
            cells=[[Paragraph(escaped(str(c).replace('_',' ')),styles['th']) for c in frame.columns]]
            for row in frame.itertuples(index=False,name=None):
                cells.append([Paragraph(escaped(v),styles['cell']) for v in row])
            weights=[]
            for c in frame:
                lengths=[len(fmt(v)) for v in frame[c]]
                med=float(np.percentile(lengths,65)) if lengths else 5
                weight=min(3.6,max(.85,med/35))
                if len(str(c))>25:weight=max(weight,1.3)
                if str(c) in {'framework','evaluated method','reporting_id'}:weight=max(weight,1.65)
                if str(c)=='framework pair':weight=max(weight,2.4)
                weights.append(weight)
            total=sum(weights)
            table=Table(cells,colWidths=[width*w/total for w in weights],repeatRows=1,hAlign='LEFT')
            table.setStyle(TableStyle([
                ('VALIGN',(0,0),(-1,-1),'TOP'),('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E0F0EB')),
                ('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor(TEAL)),
                ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F6FAF9')]),
                ('LEFTPADDING',(0,0),(-1,-1),4),('RIGHTPADDING',(0,0),(-1,-1),4),
                ('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),
                ('LINEBELOW',(0,-1),(-1,-1),.4,colors.HexColor('#CBDDD9'))]))
            story.extend([table,Spacer(1,3*mm)])
        elif kind=='figure':
            file,caption=value
            with PILImage.open(file) as im:w,h=im.size
            displayw=width;displayh=displayw*h/w
            if displayh>190*mm:
                displayw*=190*mm/displayh;displayh=190*mm
            story.append(Image(str(file),width=displayw,height=displayh,hAlign='CENTER'))
            story.append(Spacer(1,2*mm));story.append(Paragraph(escaped(caption),styles['note']))
        else:raise ValueError(kind)
    def footer(canvas,doc):
        canvas.saveState();canvas.setStrokeColor(colors.HexColor('#B9DDD5'))
        canvas.line(18*mm,15*mm,A4[0]-18*mm,15*mm)
        canvas.setFont('DVS',7.3);canvas.setFillColor(colors.HexColor(INK))
        canvas.drawString(18*mm,11*mm,ID+' | saved evidence')
        canvas.drawRightString(A4[0]-18*mm,11*mm,str(doc.page));canvas.restoreState()
    doc=SimpleDocTemplate(str(path),pagesize=A4,leftMargin=18*mm,rightMargin=18*mm,
                          topMargin=17*mm,bottomMargin=22*mm,title=title,author='Study reporting package')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)

def latex_document(title, paragraphs, tables, figures_, target):
    lines=[r'\documentclass[10pt,a4paper]{article}',r'\usepackage[margin=18mm]{geometry}',
           r'\usepackage{fontspec}',r'\setmainfont{DejaVu Sans}',
           r'\usepackage{graphicx,longtable,booktabs,array,xcolor,hyperref}',
           r'\definecolor{softteal}{HTML}{286A7D}',
           r'\hypersetup{colorlinks=true,urlcolor=softteal,linkcolor=softteal}',
           r'\setlength{\parindent}{0pt}',r'\setlength{\parskip}{5pt}',
           r'\begin{document}',r'\title{'+latex_escape(title)+'}',
           r'\author{'+latex_escape(ID)+'}',r'\date{}',r'\maketitle',
           r'\noindent Saved-evidence analysis. Final scientific sign-off remains open.']
    for heading,parts in paragraphs:
        lines.append(r'\section*{'+latex_escape(heading)+'}')
        lines.extend(latex_escape(p)+'\n' for p in parts)
    for name in tables:
        lines.extend([r'\clearpage',r'\input{tables/'+name+'.tex}'])
    for figure in figures_:
        lines.extend([r'\clearpage',r'\begin{figure}[p]\centering',
                      r'\includegraphics[width=\linewidth,height=.76\textheight,keepaspectratio]{../figures/'+figure['name']+'.pdf}',
                      r'\caption{'+latex_escape(figure['caption'])+'}',r'\end{figure}'])
    lines.append(r'\end{document}')
    target.write_text('\n'.join(lines)+'\n',encoding='utf-8')

def render_fidelity(fidelity, out):
    if fidelity is None:return None
    p=Path(fidelity)
    rows=read_json(p/'all18_fidelity_applicability.json')
    if rows is None:raise FileNotFoundError(p/'all18_fidelity_applicability.json')
    blocks=[('p','This review concerns the actually evaluated Crafter implementations. Authenticated code, saved execution evidence, '
                  'primary-paper checks and historical author-source receipts have separate verification scopes. '
                  'No row establishes full native equivalence, and no experiment was run for this audit.')]
    overview=[]
    for r in rows:
        overview.append({'framework':r['framework'],'disposition':r['disposition_class'],
                         'physical executions':r['charged_physical_executions'],
                         'common comparison':'balanced' if r['balanced_common_comparison_eligible'] else 'conditional' if r['framework']=='DLBT' else 'unavailable / other native unit'})
    blocks.append(('table',pd.DataFrame(overview)))
    for r in rows:
        blocks.extend([('page',None),('h1',r['framework']),('p',r['fidelity_assessment'])])
        for field,label in [('evaluated_mechanism','Evaluated mechanism'),('interface_additions','Interface and adaptation'),
                            ('omissions_and_limits','Omissions and limits'),('learning_prerequisite','History or learning requirement'),
                            ('native_interpretation','Observed native evidence'),('comparison_scope','Comparison scope'),
                            ('primary_contract_verification_scope','Primary-contract verification scope')]:
            value=r.get(field)
            if value:
                if not isinstance(value,str):value=json.dumps(value,ensure_ascii=False)
                blocks.extend([('h1',label),('p',value)])
        refs=[]
        for ref in r.get('source_references',[]):
            refs.append(f'{ref.get("file")}::{ref.get("symbol")}')
        blocks.extend([('h1','Evaluated source references'),('note','; '.join(refs) + '. File hashes: source_reference_index.json.')])
        for src in r.get('primary_sources',[]):
            title=src.get('title') or src.get('repository') or 'Primary source'
            link=src.get('url') or src.get('repository') or ''
            blocks.append(('note',title+' — '+link))
    target=out/'DreamerV3_Crafter_Fidelity_Review.pdf'
    pdf_document(target,'DreamerV3–Crafter: fidelity and applicability of all 18 frameworks',blocks)
    return target

def load_statistics(root):
    """Read a complete separate reconstruction; never calculate new tests here."""
    root=Path(root)
    names={'summary':'summary.json','findings':'findings.md',
           'pairwise':'S24_retrospective_pairwise.csv',
           'omnibus':'S25_retrospective_omnibus.csv'}
    present={key:(root/name).is_file() for key,name in names.items()}
    if not any(present.values()):return None
    missing=[names[key] for key,value in present.items() if not value]
    if missing:raise FileNotFoundError('Incomplete separate statistical reconstruction: '+', '.join(missing))
    summary=read_json(root/names['summary'])
    pairs=read_frame(root/names['pairwise']);omni=read_frame(root/names['omnibus'])
    required=['condition','endpoint','family_id','left','right','p_raw','p_holm',
              'mean_difference_left_minus_right','cliffs_delta_left_minus_right',
              'holm_family_size','alpha','reject_holm_05','unavailable_reason']
    absent=[key for key in required if key not in pairs]
    if absent:raise ValueError('Incomplete statistical pairwise columns: '+', '.join(absent))
    tested=pd.to_numeric(pairs.p_raw,errors='coerce').notna()
    if len(pairs)!=int(summary['planned_pair_count']) or int(tested.sum())!=int(summary['tested_pair_count']):
        raise ValueError('Statistical summary and pairwise row counts disagree')
    if int((~tested).sum())!=int(summary['unavailable_pair_count']):
        raise ValueError('Statistical unavailable-pair count disagrees')
    families=pairs.groupby('family_id',sort=False).size()
    if len(families)!=int(summary['families']) or not (families==int(summary['holm_family_size'])).all():
        raise ValueError('Statistical planned multiplicity families disagree')
    if not (pd.to_numeric(pairs.holm_family_size)==int(summary['holm_family_size'])).all():
        raise ValueError('Statistical Holm family size disagrees')
    if int(truthy(pairs.reject_holm_05).sum())!=int(summary['holm_rejections']):
        raise ValueError('Statistical rejection count disagrees')
    for key in ('p_raw','p_holm'):
        values=pd.to_numeric(pairs.loc[tested,key],errors='coerce')
        if values.isna().any() or ((values<0)|(values>1)).any():
            raise ValueError('Invalid statistical probabilities in '+key)
    if not pairs.loc[~tested,'unavailable_reason'].astype(str).str.strip().ne('').all():
        raise ValueError('Unavailable statistical pairs require reasons')
    if len(omni)!=int(summary['families']):raise ValueError('Statistical omnibus count disagrees')
    return {'root':root,'summary':summary,'pairwise':pairs,'omnibus':omni,
            'tested':pairs[tested].copy(),'findings':(root/names['findings']).read_text(encoding='utf-8'),
            'input_hashes':{name:sha(root/name) for name in names.values()}}

def statistical_sections(data, concise=False):
    """Use generated results for every new numerical statement."""
    s=data['summary'];omni=data['omnibus']
    alphas=sorted(set(pd.to_numeric(data['pairwise'].alpha)))
    if len(alphas)!=1:raise ValueError('Mixed statistical decision thresholds')
    omnibus_family=sorted(set(pd.to_numeric(omni.holm_family_size).astype(int)))
    if len(omnibus_family)!=1:raise ValueError('Mixed omnibus multiplicity families')
    sections=[('Separate reconstruction of within-condition comparisons',[
        'The statistical supplement reconstructs the evaluated source’s exact independent label-permutation procedure '
        'for the absolute difference of run means. The common-endpoint restriction is documented retrospectively. '
        'The original CSV tables, S11 intervals and S12 historical inference-scope record are retained. '
        'This addition does not make the original pointwise intervals Holm-adjusted. [Statistical Supplement, S24–S25]',
        f'The supplement retains {fmt(s["planned_pair_count"])} planned pair slots across {fmt(s["families"])} condition–endpoint families. '
        f'{fmt(s["tested_pair_count"])} pairs are testable and {fmt(s["unavailable_pair_count"])} remain unavailable with reasons. '
        f'Holm uses all {fmt(s["holm_family_size"])} planned slots in each family. '
        f'{fmt(s["holm_rejections"])} testable comparisons meet p_Holm < {statistical_p(alphas[0])}. '
        'This adjustment applies within each condition and endpoint; it does not jointly correct all pairwise families. [S24]',
        f'The {fmt(len(omni))} omnibus results use tie-corrected Kruskal–Wallis statistics and Holm across '
        f'{fmt(omnibus_family[0])} primary condition–endpoint slots. The chi-square p-values are approximate, '
        'with limited run counts and many ties. Pairwise permutation p-values retain ties and enumerate all label allocations. '
        'No pairing is inferred from repetition labels. The independent units are tester runs conditional on the fixed checkpoint. [S24–S25]',
        'The endpoints are common failure rate, distinct failing case IDs and observed primary failure-type count. '
        'Case IDs and failure labels do not count distinct underlying defects. MDPMorph’s repeated MR4 pairs change unique-case exposure '
        'at the same physical budget. A case-count difference does not establish a defect-diversity ranking. '
        'Native-alarm accuracy and cross-configuration ranking remain separate questions. [S24, S17, T3]',
        'The additional unavailable inventories retain the timing contrast slots and exploratory rate–semantic-group association slots from the saved source. '
        'The required semantic-group endpoint is absent from the available summaries. Primary failure-type count is not substituted. '
        'The potential correlation slots are not treated as a fixed hypothesis family. Their estimates, p-values and correction-family sizes remain unavailable.',
        s['omitted_timing_endpoint']+' The combined seven-configuration synthesis remains deferred. [S15, S25]'])]
    if not concise:
        sections += [('Method, provenance and interpretation',[
            'The method follows evaluated crafter_revision/analysis.py:203–230 and 246–323. '
            'The planned search-framework list follows config.py:9–10. The whole-run endpoints follow '
            'analysis.py:67–75 and 116–122, and online_analysis_v2.py:173–180 and 300–303. '
            'The summary and endpoint input files retain source hashes. The renderer reads these calculated results; '
            'it does not execute a model or recalculate the tests.',
            'The null requires exchangeable framework labels under equal run-outcome distributions. '
            'Independent run-specific tester streams support the design conditional on fixed subject assets. '
            'This is not a sample of independently trained agents. A non-rejected hypothesis does not establish equivalence.',
            'The reconstruction marks a fully tied omnibus cell as degenerate and unavailable. '
            'The evaluated source used H = 0 and p = 1 for that branch. '
            f'This reporting guard affects {fmt(s["all_tied_omnibus"])} observed cells.',
            'The original zero-policy catalogue sensitivity remains separate. Its row-level verification limits remain in '
            'statistical_reconciliation.json and the original sensitivity table. The reconstructed comparison tests use the original saved endpoints. '
            'Physical costs and adaptive search histories are retained.',
            'Reviewer coverage: MBRL Testing_Responses(4).pdf, E.C5 page 2; R1.C2 page 5; R4.C6 page 15; '
            'R5.C1 page 17; R5.C8 page 20. The earlier S11-only report did not provide a between-framework test family. '
            'This separate addition supplies every supported comparable pair under the retained family definition. '
            'Unavailable native units and deferred cross-configuration synthesis remain explicit.'])]
    return sections

def statistical_p(value):
    try:value=float(value)
    except (ValueError,TypeError):return 'Unavailable'
    return f'{value:.3g}' if math.isfinite(value) else 'Unavailable'

def render_statistics(data, out):
    """Render S24/S25 separately, preserving the original table inventory."""
    out=Path(out);reportout=out/'reports';latexout=out/'latex';texout=latexout/'tables'
    stem='DreamerV3_Crafter_Statistical_Supplement'
    if data is None:
        # These are renderer-owned outputs. Remove stale supplement displays only.
        for p in [reportout/(stem+'.pdf'),reportout/(stem+'.md'),latexout/(stem+'.tex'),texout/'S24.tex',texout/'S25.tex']:
            if p.is_file():p.unlink()
        return {'status':'unavailable; separate statistical reconstruction not supplied',
                'numbered_table_count':0,'table_ids':[]}
    s=data['summary'];pairs=data['pairwise'];tested=data['tested'];omni=data['omnibus']
    sections=statistical_sections(data)
    endpoint={'failure_rate':'Common failure rate','distinct_failing_cases':'Distinct failing case IDs',
              'failure_type_count':'Observed failure-type count'}
    overview=[]
    for row in s['holm_rejections_by_family']:
        overview.append({'condition':CLABEL.get(row['condition'],row['condition']),
             'endpoint':endpoint.get(row['endpoint'],row['endpoint']),
             'tested / planned':f'{fmt(row["testable"])} / {fmt(row["family_size"])}',
             'adjusted rejections':int(row['rejects'])})
    overview=pd.DataFrame(overview)
    unavailable=pd.DataFrame([{'framework':f,'comparison limit':reason} for f,reason in s['incomparable_reasons'].items()])
    omdisplay=pd.DataFrame([{'condition':CLABEL.get(r['condition'],r['condition']),
        'endpoint':endpoint.get(r['endpoint'],r['endpoint']),
        'H':statistical_p(r['h_tie_corrected']),'raw p':statistical_p(r['p_asymptotic_raw']),
        'Holm p':statistical_p(r['p_holm']),
        'adjusted decision':'Reject' if str(r['reject_holm_05']).lower() in ('true','1') else
                            'Unavailable' if pd.isna(r['reject_holm_05']) or str(r['reject_holm_05']).strip()=='' else 'Do not reject'}
        for r in omni.to_dict('records')])
    blocks=[];md=['# DreamerV3–Crafter: statistical supplement','',
        '**Scope:** separate saved-data reconstruction; original S11 intervals unchanged.','']
    for heading,parts in sections:
        blocks.append(('h1',heading));blocks.extend(('p',p) for p in parts)
        md += ['## '+heading,'']+[p+'\n' for p in parts]
    note24=(f'Full source: statistics/S24_retrospective_pairwise.csv. It retains all {fmt(len(pairs))} planned rows, '
            f'including {fmt(len(pairs)-len(tested))} unavailable pairs with individual reasons. '
            f'This display includes all {fmt(len(tested))} tested pairs. Holm retains '
            f'{fmt(s["holm_family_size"])} planned slots per condition–endpoint family. '
            'The full CSV is authoritative for exact values, probability of superiority, allocation counts and provenance.')
    title24='S24. Within-condition comparisons and retained multiplicity families'
    blocks += [('page',None),('h1',title24),('table',overview),('note',note24),
               ('h1','Unavailable comparison members'),('table',unavailable),
               ('note','These methods retain their original planned pair slots. The all-18 applicability inventory remains in T3/S1. '
                       'Unavailable outcomes are not zero detection results.')]
    md += ['## '+title24,'',md_table(overview),note24,'','### Unavailable comparison members','',md_table(unavailable),'']
    fragments24=[latex_table(overview,title24,note24,'S24'),
                 latex_table(unavailable,'Unavailable comparison members',
                             'Individual reasons remain on every unavailable planned pair in the full CSV.','S24_availability')]
    for (condition,metric),group in tested.groupby(['condition','endpoint'],sort=False):
        display=[]
        for r in group.to_dict('records'):
            delta=float(r['mean_difference_left_minus_right'])
            if metric=='failure_rate':delta*=100
            display.append({'framework pair':f'{r["left"]} vs {r["right"]}',
                 'mean difference':f'{delta:+.3f}',
                 "Cliff's delta":f'{float(r["cliffs_delta_left_minus_right"]):+.3f}',
                 'raw p':statistical_p(r['p_raw']),'Holm p':statistical_p(r['p_holm']),
                 'adjusted decision':'Reject' if str(r['reject_holm_05']).lower() in ('true','1') else 'Do not reject'})
        frame=pd.DataFrame(display)
        heading=CLABEL.get(condition,condition)+' — '+endpoint.get(metric,metric)
        units='percentage points' if metric=='failure_rate' else 'case IDs' if metric=='distinct_failing_cases' else 'observed labels'
        note=(f'Mean difference is left minus right, in {units}. Cliff’s delta is dimensionless; positive values mean higher left-arm outcomes. '
              'A higher failure rate denotes more observed common-task failures. It does not establish more correctly detected faults. '
              'P-values are rounded for display; exact values remain in S24 CSV.')
        blocks += [('page',None),('h1','S24. '+heading),('table',frame),('note',note)]
        md += ['### '+heading,'',md_table(frame),note,'']
        fragments24.append(latex_table(frame,heading,note,'S24_'+condition+'_'+metric))
    title25='S25. Omnibus comparisons of eligible framework groups'
    family_sizes=sorted(set(pd.to_numeric(omni.holm_family_size).astype(int)))
    note25=('Full source: statistics/S25_retrospective_omnibus.csv. The Kruskal–Wallis statistic uses midranks '
            'and tie correction. P-values use the asymptotic chi-square distribution and remain approximate with '
            f'small samples and many ties. Holm retains {fmt(family_sizes[0])} primary condition–endpoint slots. '
            'All-tied outcomes would be explicitly unavailable. The incomplete marginal-testing-time endpoint is omitted.')
    blocks += [('page',None),('h1',title25),('table',omdisplay),('note',note25)]
    md += ['## '+title25,'',md_table(omdisplay),note25,'',
           '## Complete machine-readable results','',
           'The statistics directory includes the full pairwise and omnibus CSVs, run-level endpoint values, '
           'detailed-row checks, source hashes, test-engine validation, summary.json and the calculation-generated findings.md. '
           'The original T1–T5 and S1–S23 inventory remains separate.','']
    (reportout/(stem+'.md')).write_text('\n'.join(md)+'\n',encoding='utf-8')
    pdf_document(reportout/(stem+'.pdf'),'DreamerV3–Crafter: statistical supplement',blocks,
                 subtitle='Saved-data reconstruction • unpaired tester runs • fixed checkpoint')
    (texout/'S24.tex').write_text('\n'.join(fragments24)+'\n',encoding='utf-8')
    (texout/'S25.tex').write_text(latex_table(omdisplay,title25,note25,'S25'),encoding='utf-8')
    latex_document('DreamerV3--Crafter: statistical supplement',sections,['S24','S25'],[],latexout/(stem+'.tex'))
    return {'status':'rendered','numbered_table_count':2,'table_ids':['S24','S25'],
            'analysis_version':s['version'],'planned_pair_count':len(pairs),'tested_pair_count':len(tested),
            'unavailable_pair_count':len(pairs)-len(tested),'pairwise_holm_family_size':s['holm_family_size'],
            'pairwise_families':s['families'],'omnibus_count':len(omni),
            'omnibus_holm_family_size':family_sizes[0],'input_sha256':data['input_hashes'],
            'original_numbered_table_inventory_changed':False,'original_s11_intervals_multiplicity_adjusted':False,
            'full_pairwise_csv':'statistics/S24_retrospective_pairwise.csv',
            'full_omnibus_csv':'statistics/S25_retrospective_omnibus.csv'}

def render(book, out, fidelity=None, audits=None):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    if out==book.root or out.is_relative_to(book.root):
        raise ValueError('Publication output must not replace or be inside its input table directory')
    statistics=load_statistics(out/'statistics')
    resources=load_resource_audit(out/'resource_audit')
    episodes=load_episode_audit(out/'episode_audit')
    if episodes is not None and int(episodes['summary']['detailed_csv_count'])!=int(book.summary['coverage']['episode_csvs_available']):
        raise ValueError('Episode audit and reporting tables describe different detailed-CSV coverage')
    evidence_tables=additional_evidence_tables(resources,episodes)
    threshold_display=achievement_threshold_display(book)
    figout=out/'figures';latexout=out/'latex';latexout.mkdir(exist_ok=True)
    reportout=out/'reports';reportout.mkdir(exist_ok=True)
    (latexout/'tables').mkdir(exist_ok=True)
    fig_registry=figures(book,figout,resources)
    fig_registry.sort(key=lambda f:(f['id'].startswith('SF'),int(re.sub(r'\D','',f['id']))))
    (figout/'figure_inventory.json').write_text(json.dumps(fig_registry,indent=2,ensure_ascii=False)+'\n')
    (figout/'captions.md').write_text('\n\n'.join('## '+f['id']+'\n\n'+f['caption'] for f in fig_registry)+'\n')
    sections=narrative(book,audits,statistics,resources,episodes)
    md=['# DreamerV3–Crafter: analysis and reporting contribution','',
        '**Reporting ID:** `'+ID+'`  ',
        '**Status:** scheduled execution complete; final saved-evidence scientific sign-off open.','']
    mainblocks=[]
    for heading,parts in sections:
        md+=['## '+heading,'']
        md += [p+'\n' for p in parts]
        mainblocks.append(('h1',heading));mainblocks.extend(('p',p) for p in parts)
        if heading=='RQ1: common-task failure exposure':
            m=common_rate_table(book);md +=[md_table(m),'']
            mainblocks.append(('table',m))
    (reportout/'DreamerV3_Crafter_Analysis_Report.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
    table_md=['# DreamerV3–Crafter publication table inventory','',
              'The full machine-readable CSV is authoritative for long identifiers and per-run records. '
              'Publication displays retain units and scope; aggregation notes are explicit.','']
    suppblocks=[('p','Tables S1–S23 preserve all 18 frameworks, actual implementation scope, native units, '
                    'missingness and known limitations. These tables analyse existing saved results only. '
                    'The full CSVs and provenance accompany this document. Main tables T1–T5 use the same inventory structure as the reference configurations. '
                    +('Additional '+', '.join(e['id'] for e in evidence_tables)+' tables report the optional saved resource and episode audit inputs. ' if evidence_tables else '')+
                    'S24 and S25 remain in the separate statistical supplement.')]
    mains=[];supps=[]
    for key in [f'T{i}' for i in range(1,6)]+[f'S{i}' for i in range(1,24)]:
        e=book.by_id[key];display,note=publication_display(book,key)
        display=readable_display(display)
        fullnote='Unit: '+str(e.get('unit',''))+'. Scope: '+str(e.get('scope',''))+'. '+str(e.get('note',''))+' '+note
        sources=e.get('source_refs',[])
        fullnote+=' Evidence: '+('; '.join(sources) if isinstance(sources,list) else str(sources))+'.'
        title=key+'. '+e['title']
        table_md.extend(['## '+title,'',md_table(display),fullnote,'',
                         'Full CSV: `'+e['file']+'`.',''])
        table_tex=latex_table(display,title,fullnote,key)
        block=[('page',None),('h1',title),('table',display),('note',fullnote)]
        if key=='S19' and threshold_display is not None:
            x=threshold_display;extra_note=x['note']+' Full CSV: '+x['file']+'.'
            table_md.extend(['### Achievement-threshold sensitivity','',md_table(x['display']),extra_note,''])
            table_tex+='\n'+r'\clearpage'+'\n'+latex_table(x['display'],x['title'],extra_note,'S19_thresholds')
            block += [('page',None),('h1',x['title']),('table',x['display']),('note',extra_note)]
        (latexout/'tables'/f'{key}.tex').write_text(table_tex,encoding='utf-8')
        if key.startswith('T'):mainblocks+=block;mains.append(key)
        else:suppblocks+=block;supps.append(key)
    for e in evidence_tables:
        key=e['id'];title=key+'. '+e['title'];display=e['display']
        note=e['note']+' Full CSV: '+e['file']+'.'
        table_md.extend(['## '+title,'',md_table(display),note,''])
        table_tex=latex_table(display,title,note,key)
        suppblocks += [('page',None),('h1',title),('table',display),('note',note)]
        availability=e.get('availability_display')
        if availability is not None and not availability.empty:
            availability_title=key+'. Reasons for absent episode records'
            table_md.extend(['### Reasons for absent episode records','',md_table(availability),''])
            table_tex+='\n'+r'\clearpage'+'\n'+latex_table(availability,availability_title,
                         'Saved reasons are retained without interpreting absent records as observed negative outcomes.',key+'_availability')
            suppblocks += [('page',None),('h1',availability_title),('table',availability)]
        (latexout/'tables'/f'{key}.tex').write_text(table_tex,encoding='utf-8')
        supps.append(key)
    (reportout/'DreamerV3_Crafter_Publication_Tables.md').write_text('\n'.join(table_md)+'\n',encoding='utf-8')
    for f in fig_registry:
        block=[('page',None),('h1',f['id']),('figure',(figout/(f['name']+'.png'),f['caption']))]
        if f['id'].startswith('SF'):suppblocks+=block
        else:mainblocks+=block
    pdf_document(reportout/'DreamerV3_Crafter_Design_and_Reporting.pdf','DreamerV3–Crafter: design, analysis and reporting',mainblocks)
    pdf_document(reportout/'DreamerV3_Crafter_Supplementary.pdf','DreamerV3–Crafter: supplementary tables and figures',suppblocks)
    render_fidelity(fidelity,reportout)
    latex_document('DreamerV3--Crafter: design, analysis and reporting',sections,mains,
                   [f for f in fig_registry if not f['id'].startswith('SF')],latexout/'DreamerV3_Crafter_Main.tex')
    latex_document('DreamerV3--Crafter: supplementary tables and figures',[],supps,
                   [f for f in fig_registry if f['id'].startswith('SF')],latexout/'DreamerV3_Crafter_Supplementary.tex')
    statistics_publication=render_statistics(statistics,out)
    manifest={'schema':'crafter_publication_outputs_v1','reporting_id':ID,
              'created_at_utc':datetime.now(timezone.utc).isoformat(),
              'input_table_inventory_sha256':sha(book.root/'table_inventory.json'),
              'input_report_summary_sha256':sha(book.root/'report_summary.json'),
              'renderer_sha256':sha(__file__),
              'scientific_scope':'Saved evidence; no new experiment or framework modification',
              'final_scientific_signoff':False,'coverage':book.summary['coverage'],
              'figure_count':len(fig_registry),'numbered_table_count':28+len(evidence_tables),
              'original_numbered_table_count':28,
              'additional_numbered_evidence_tables':len(evidence_tables),
              'additional_evidence_tables':[{'id':e['id'],'file':e['file'],'display_rows':len(e['display']),
                                             'input_sha256':e['input_sha256']} for e in evidence_tables],
              'optional_audit_inputs':{
                  'resources':optional_audit_inputs(out/'resource_audit',['resource_audit_summary.json','S26_resource_windows.csv']),
                  'episodes':optional_audit_inputs(out/'episode_audit',['summary.json','S27_full_row_activation.csv'])},
              'additional_s19_threshold_display':({'groups':threshold_display['groups'],
                      'complete_detail':threshold_display['complete'],
                      'source_csv':threshold_display['file'],
                      'source_sha256':sha(book.root/threshold_display['file'])} if threshold_display is not None else None),
              'separate_statistical_supplement':statistics_publication,
              'additional_numbered_statistical_tables':statistics_publication['numbered_table_count'],
              'total_numbered_table_count_including_separate_statistics':28+len(evidence_tables)+statistics_publication['numbered_table_count'],
              'runtime':{'python':sys.version.split()[0],'numpy':np.__version__,'pandas':pd.__version__,
                         'matplotlib':matplotlib.__version__},'files':[]}
    for group in (figout,latexout,reportout):
        for p in sorted(group.rglob('*')):
            if p.is_file():
                manifest['files'].append({'path':str(p.relative_to(out)),'bytes':p.stat().st_size,'sha256':sha(p)})
    (out/'publication_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({'output':str(out),'figures':len(fig_registry),'tables':28+len(evidence_tables),
                      'additional_statistical_tables':statistics_publication['numbered_table_count'],
                      'files':len(manifest['files']),'final_scientific_signoff':False},indent=2))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--tables',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--fidelity',type=Path)
    ap.add_argument('--audits',type=Path)
    a=ap.parse_args();render(Book(a.tables),a.out,a.fidelity,a.audits)

if __name__=='__main__':main()

