"""Reproduce the saved Crafter H250 analysis from its compact CSV records."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import csv
import importlib.util
import io
import json
import math
from pathlib import Path, PurePosixPath
import re
import tempfile
from types import SimpleNamespace
import zipfile

from csv_io import Reader, digest
from source_io import Inputs, arguments, bindings, replay_tables


def module(name, path):
    specification = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(result)
    return result


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def number_word(value):
    low = ('zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine',
           'ten', 'eleven', 'twelve', 'thirteen', 'fourteen', 'fifteen', 'sixteen', 'seventeen',
           'eighteen', 'nineteen')
    tens = ('', '', 'twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy', 'eighty', 'ninety')
    if value < len(low):
        return low[value]
    if value < 100:
        return tens[value // 10] + ('-' + low[value % 10] if value % 10 else '')
    return str(value)


def table_output(original):
    class Output(original):
        def table(self, id, title, filename, rows, unit, scope, note, source_refs, **extra):
            if id == 'S6':
                negative = sum((row['FP'] or 0) + (row['TN'] or 0) for row in rows
                               if row['framework'] == 'AdaStop' and row['condition'] in ('clean', 'sham'))
                note = re.sub(r'^Twenty ', number_word(negative).capitalize() + ' ', note)
            return super().table(id, title, filename, rows, unit, scope, note, source_refs, **extra)
    return Output


def equal(left, right):
    if type(left) is bool or type(right) is bool:
        return type(left) is type(right) and left == right
    if isinstance(left, (float, int)) and isinstance(right, (float, int)):
        return math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-10)
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(equal(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(equal(a, b) for a, b in zip(left, right))
    return left == right


def value(text):
    if text in ('', 'NA', 'None'):
        return None
    if text in ('True', 'False'):
        return text == 'True'
    try:
        return json.loads(text)
    except ValueError:
        return text




RECORDED_PACKAGE_ID = '3a462fce46c94ff29367ad19d4bdeee781f232af1ca54328d30ba7f4ebf8753f'
DISTRIBUTION_PACKAGE_ID = 'a73161409437edc6d53eefb1ec7879efa994aebd45a1ed94baf5eb3b12323b9b'
SOURCE_PACKAGE_INVENTORY = 'tables/tables/source_package_file_checks.csv'


def source_package_inventory(path, package_id, count):
    """Authenticate a complete CSV file-hash map against its package ID."""
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        fields = reader.fieldnames
    expected_fields = {'file', 'expected_sha256', 'actual_sha256', 'matches'}
    if not fields or len(fields) != 4 or set(fields) != expected_fields or len(rows) != count:
        raise ValueError('Source-package inventory columns or row count differ')
    files = {}
    for row in rows:
        name = row.get('file', '')
        expected = row.get('expected_sha256', '')
        if (set(row) != expected_fields or not name or name in files
                or not isinstance(expected, str) or re.fullmatch(r'[0-9a-f]{64}', expected) is None
                or row.get('actual_sha256') != expected or value(row.get('matches', '')) is not True):
            raise ValueError('Invalid or duplicate source-package inventory entry: ' + str(name))
        files[name] = expected
    canonical = json.dumps(files, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
    if digest(canonical) != package_id:
        raise ValueError('Source-package inventory does not match its package ID')
    return files


def verified_source_package_inventories(saved, actual, support_dir=None):
    """Check the recorded inventory and the supplied source archive independently."""
    recorded = source_package_inventory(saved, RECORDED_PACKAGE_ID, 74)
    current = source_package_inventory(actual, DISTRIBUTION_PACKAGE_ID, 72)
    support = Path(support_dir) if support_dir else Path(__file__).resolve().parent
    archive = (support / 'evaluated_source.zip').read_bytes()
    identity = json.loads((support / 'identity.json').read_text())
    if digest(archive) != identity['evaluated_source.zip']:
        raise ValueError('Evaluated source archive checksum differs')
    with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
        names = [item.filename for item in zipped.infolist() if not item.is_dir()]
        manifests = [name for name in names if PurePosixPath(name).name == 'release_manifest.json']
        if len(names) != len(set(names)) or len(manifests) != 1:
            raise ValueError('Source archive has duplicate files or ambiguous manifests')
        manifest_name = manifests[0]
        manifest = json.loads(zipped.read(manifest_name))
        if (manifest.get('package_id') != DISTRIBUTION_PACKAGE_ID
                or manifest.get('recorded_package_id') != RECORDED_PACKAGE_ID
                or manifest.get('files') != current):
            raise ValueError('Source-package inventory differs from the current release manifest')
        prefix = manifest_name[:-len('release_manifest.json')]
        expected_names = {prefix + name for name in current} | {manifest_name}
        if set(names) != expected_names:
            raise ValueError('Source archive has missing or extra files')
        for name, expected in current.items():
            if digest(zipped.read(prefix + name)) != expected:
                raise ValueError('Source archive member checksum differs: ' + name)
    return {
        'saved_package_id': RECORDED_PACKAGE_ID,
        'current_package_id': DISTRIBUTION_PACKAGE_ID,
        'saved_files': len(recorded), 'current_files': len(current),
        'changed_files': [{'file': name, 'saved': recorded[name], 'calculated': current[name]}
                          for name in sorted(recorded.keys() & current.keys())
                          if recorded[name] != current[name]],
        'removed_files': sorted(recorded.keys() - current.keys()),
        'added_files': sorted(current.keys() - recorded.keys()),
        'current_archive_files_verified': len(current),
    }


def compare_source_package_inventory(saved, actual, relative, support_dir=None):
    authentication = verified_source_package_inventories(saved, actual, support_dir)
    return {
        'file': relative, 'rows': authentication['current_files'],
        'byte_equal': Path(saved).read_bytes() == Path(actual).read_bytes(),
        'mismatches': [],
        'runtime_or_inventory_differences': [
            {'field': 'package_id', 'saved': authentication['saved_package_id'],
             'calculated': authentication['current_package_id']},
            {'field': 'row_count', 'saved': authentication['saved_files'],
             'calculated': authentication['current_files']},
        ],
        'source_package_authentication': authentication,
    }


def verify_source_inventory_export(left, right, saved, actual, support_dir=None):
    """Require the export inventory to describe its authenticated CSV exactly."""
    inventory_name = 'tables/source_package_file_checks.csv'
    saved_csv = Path(saved).with_name('source_package_file_checks.csv')
    actual_csv = Path(actual).with_name('source_package_file_checks.csv')
    verified_source_package_inventories(saved_csv, actual_csv, support_dir)
    for rows, path, count in ((left, saved_csv, 74), (right, actual_csv, 72)):
        matching = [row for row in rows if row.get('file') == inventory_name]
        data = path.read_bytes()
        expected = {'file': inventory_name, 'rows': str(count), 'columns': '4',
                    'sha256': digest(data), 'bytes': str(len(data))}
        if len(matching) != 1 or matching[0] != expected:
            raise ValueError('Source-package export inventory does not match its CSV')


def distribution_lineage_change(saved, actual, field, relative):
    """Recognize the two source-package inventory values for this distribution."""
    if not relative.endswith('S20_lineage.csv') or field != 'value':
        return False
    identity = saved.get('identity_type')
    if identity != actual.get('identity_type'):
        return False
    expected = {
        'package_id': (
            '3a462fce46c94ff29367ad19d4bdeee781f232af1ca54328d30ba7f4ebf8753f',
            'a73161409437edc6d53eefb1ec7879efa994aebd45a1ed94baf5eb3b12323b9b'),
        'source_package_authentication': (
            {'listed_files': 74, 'matching_files': 74},
            {'listed_files': 72, 'matching_files': 72}),
    }
    pair = expected.get(identity)
    return pair is not None and value(saved.get(field, '')) == pair[0] and value(actual.get(field, '')) == pair[1]


def compare_csv(saved, actual, relative, support_dir=None):
    if relative == SOURCE_PACKAGE_INVENTORY:
        return compare_source_package_inventory(saved, actual, relative, support_dir)
    with Path(saved).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        left = list(reader)
        left_fields = reader.fieldnames
    with Path(actual).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        right = list(reader)
        right_fields = reader.fieldnames
    source_inventory_export = relative == 'tables/tables/S22_export_inventory.csv'
    if source_inventory_export:
        verify_source_inventory_export(left, right, saved, actual, support_dir)
    differences, metadata = [], []
    if set(left_fields or []) != set(right_fields or []):
        differences.append({'field': 'columns', 'saved': left_fields, 'calculated': right_fields})
    if len(left) != len(right):
        differences.append({'field': 'row_count', 'saved': len(left), 'calculated': len(right)})
    for index, (a, b) in enumerate(zip(left, right)):
        for key in a.keys() | b.keys():
            if equal(value(a.get(key, '')), value(b.get(key, ''))):
                continue
            item = {'row': index, 'field': key, 'saved': a.get(key), 'calculated': b.get(key)}
            runtime = relative.endswith('S21_environments.csv') and a.get('environment') == 'reporting_runtime'
            inventory = relative.endswith('S22_export_inventory.csv') and key in ('sha256', 'bytes')
            distribution = distribution_lineage_change(a, b, key, relative)
            package_rows = (source_inventory_export and key == 'rows'
                            and a.get('file') == b.get('file') == 'tables/source_package_file_checks.csv'
                            and a.get('rows') == '74' and b.get('rows') == '72')
            if runtime or inventory or distribution or package_rows:
                metadata.append(item)
            else:
                differences.append(item)
    return {'file': relative, 'rows': len(right), 'byte_equal': Path(saved).read_bytes() == Path(actual).read_bytes(),
            'mismatches': differences, 'runtime_or_inventory_differences': metadata}


def extract_source(archive, destination):
    with zipfile.ZipFile(archive) as zipped:
        for item in zipped.infolist():
            path = PurePosixPath(item.filename)
            if path.is_absolute() or '..' in path.parts:
                raise ValueError('Unsafe preserved source path')
        zipped.extractall(destination)
    manifests = list(Path(destination).rglob('release_manifest.json'))
    if len(manifests) != 1:
        raise ValueError('Expected one evaluated source manifest')
    return manifests[0].parent


def build(data_dir, output_dir, reference_dir=None, support_dir=None):
    data = Path(data_dir).resolve()
    output = Path(output_dir).resolve()
    support = Path(support_dir).resolve() if support_dir else Path(__file__).resolve().parent
    protected = [data, support] + ([Path(reference_dir).resolve()] if reference_dir else [])
    if any(output == root or output in root.parents or root in output.parents for root in protected):
        raise ValueError('Output must be separate from data, support and expected outputs')
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Use a new or empty output directory')
    for name, expected in json.loads((support / 'identity.json').read_text()).items():
        if digest((support / name).read_bytes()) != expected:
            raise ValueError('Original support source changed: ' + name)
    provenance = json.loads((data / 'provenance.json').read_text())
    if digest((data / 'schema.json').read_bytes()) != provenance['schema_sha256']:
        raise ValueError('Saved CSV schema changed')
    reader = Reader(data)
    output.mkdir(parents=True, exist_ok=True)
    tables = module('crafter_saved_tables', support / 'source/build_crafter_tables.py')
    statistics = module('crafter_saved_statistics', support / 'source/reconstruct_statistics.py')
    episodes = module('crafter_saved_episode_audit', support / 'source/audit_episode_rows.py')
    resources = module('crafter_saved_resource_audit', support / 'source/audit_resources.py')
    replay = module('crafter_saved_replay_audit', support / 'source/audit_saved_replay_traces.py')
    publication = module('crafter_saved_publication', support / 'source/publication.py')
    captured = io.StringIO()
    with tempfile.TemporaryDirectory(prefix='crafter_saved_analysis_') as temporary:
        temporary = Path(temporary)
        source = extract_source(support / 'evaluated_source.zip', temporary / 'source')
        inputs = Inputs(reader, temporary / 'study_snapshot')
        with redirect_stdout(captured), bindings(tables, Evidence=inputs.evidence(), Output=table_output(tables.Output)):
            tables.build(SimpleNamespace(source=inputs.root, evidence=[], source_package=source, out=output / 'tables'))
        with redirect_stdout(captured), bindings(statistics, read_json=inputs.json, csv_rows=inputs.rows, sha=inputs.sha):
            with arguments(['reconstruct_statistics.py', '--source', str(inputs.root), '--tables', str(output / 'tables'),
                            '--out', str(output / 'statistics'), '--package-root', str(source)]):
                statistics.main()
        with redirect_stdout(captured), bindings(episodes, jread=inputs.json, rows=inputs.rows, sha=inputs.sha):
            with arguments(['audit_episode_rows.py', '--source', str(inputs.root), '--out', str(output / 'episode_audit'),
                            '--package-root', str(source)]):
                episodes.main()
        with redirect_stdout(captured), bindings(resources, load_json=inputs.resource_json):
            with arguments(['audit_resources.py', '--source', str(inputs.root), '--out', str(output / 'resource_audit')]):
                resources.main()
        replay_check = replay_tables(replay, reader, output / 'replay_audit')

    return render_and_compare(output, reference_dir, reader, provenance, publication, replay_check, support)


def render_and_compare(output, reference_dir, reader, provenance, publication, replay_check, support_dir=None):
    book = publication.Book(output / 'tables')
    resource_data = publication.load_resource_audit(output / 'resource_audit')
    first = book.get('S13')
    first = first[publication.truthy(first.balanced_common_cohort)]
    all_events = bool(len(first) and (first.event_status == 'event').all())
    original_save = publication.save_figure

    def save_figure(fig, name, out, caption, sources, registry):
        if name == 'SF2_first_failure_and_censoring' and not all_events:
            caption = caption.replace('All runs have an observed common failure;', 'Observed event statuses are retained;')
        return original_save(fig, name, out, caption, sources, registry)

    with bindings(publication, save_figure=save_figure):
        figures = publication.figures(book, output / 'figures', resource_data)
    figures.sort(key=lambda row: (row['id'].startswith('SF'), int(re.sub(r'\D', '', row['id']))))
    write_json(output / 'figures/figure_inventory.json', figures)
    for path in output.rglob('*.md'):
        path.unlink()

    comparisons, images, figure_difference = [], [], None
    if reference_dir:
        reference = Path(reference_dir)
        for group in ('tables/tables', 'statistics', 'episode_audit', 'resource_audit', 'replay_audit'):
            for path in sorted((output / group).glob('*.csv')):
                relative = path.relative_to(output).as_posix()
                target = reference / relative
                if not target.is_file():
                    raise FileNotFoundError('Missing saved comparison target: ' + relative)
                comparisons.append(compare_csv(target, path, relative, support_dir))
        expected = json.loads((reference / 'figures/figure_inventory.json').read_text())
        figure_difference = not equal(expected, figures)
        for row in figures:
            name = next(name for name in row['files'] if name.endswith('.png'))
            images.append({'figure': row['id'], 'file': name,
                           'png_byte_equal': digest((reference / 'figures' / name).read_bytes()) == digest((output / 'figures' / name).read_bytes())})

    mismatch_count = sum(len(row['mismatches']) for row in comparisons)
    failed = bool(mismatch_count or figure_difference)
    image_difference = any(not row['png_byte_equal'] for row in images)
    status = ('mismatch' if failed else 'matched_numeric_outputs_image_bytes_differ' if image_difference
              else 'matched_saved_outputs' if reference_dir else 'generated_not_target_compared')
    episode_check = json.loads((output / 'episode_audit/summary.json').read_text())
    statistical_check = json.loads((output / 'statistics/summary.json').read_text())
    original_names = {row['path'] for row in reader.schema['original_snapshot']}
    retained_originals = sum(name in original_names for name in reader.files)
    validation = {'status': status, 'scientific_field_mismatches': mismatch_count, 'comparisons': comparisons,
                  'figure_definition_mismatch': figure_difference, 'figure_checks': images,
                  'reconstructed_original_files': retained_originals,
                  'derived_measurement_files': len(reader.files) - retained_originals,
                  'original_collection_files_verified_at_export': provenance['original_files_verified'],
                  'run_files': episode_check['detailed_csv_count'], 'episode_rows': episode_check['counts']['rows'],
                  'summary_registry_mismatches': episode_check['summary_registry_mismatches'],
                  'row_inconsistencies': episode_check['row_inconsistencies'],
                  'planned_pairwise_slots': statistical_check['planned_pair_count'],
                  'tested_pairwise_slots': statistical_check['tested_pair_count'],
                  'unavailable_pairwise_slots': statistical_check['unavailable_pair_count'],
                  'replay_measurement_reduction': replay_check,
                  'figure_caption_checks': {'SF2_all_common_runs_have_observed_events': all_events},
                  'raw_replay_scope': reader.schema['raw_trace_export_audit']['measurement_scope'],
                  'analysis_scope': 'Original table, bootstrap, permutation, Holm, episode and resource reductions. Historical snapshot presence and hashes are distinct from the smaller public CSV transport. No unavailable native result is filled with zero.',
                  'new_experiments': False, 'original_scientific_sources_modified': False,
                  'publication_scope': 'Saved analysis tables and figures for this configuration'}
    write_json(output / 'validation.json', validation)
    if failed:
        raise ValueError('Saved output comparison failed; inspect validation.json')
    return validation


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--reference-dir')
    parser.add_argument('--support-dir')
    result = build(**vars(parser.parse_args()))
    print(json.dumps({key: value for key, value in result.items() if key not in ('comparisons', 'replay_measurement_reduction')}, indent=2))
