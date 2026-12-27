"""Recalculate the final saved matched-case report from CSV records."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

from csv_transport import read


def reproduce(data, output, support=None):
    data, output = Path(data), Path(output)
    support = Path(support) if support else Path(__file__).resolve().parent
    if output.exists():
        raise FileExistsError('Use a new output directory')
    meta = json.loads((data / 'VERIFICATION_RECEIPT.json').read_text())
    original_report = json.loads((data / 'AUDIT_REPORT_RECEIPT.json').read_text())
    provenance = json.loads((data / 'provenance.json').read_text())
    for name, expected in meta['code_sha256'].items():
        if hashlib.sha256((support / 'source' / name).read_bytes()).hexdigest() != expected:
            raise ValueError('Original analysis source changed: ' + name)
    sys.path.insert(0, str(support / 'source'))
    import cartpole_matched_audit as audit
    with (data / 'run_inventory.csv').open(newline='') as stream:
        inventory = list(csv.DictReader(stream))
    for row in inventory:
        for name in ['tester_rep', 'eligible_injected_tests', 'observed_injected_failures']:
            row[name] = int(row[name])
    references = list(read(data / 'references'))
    bundle = {'schema': 'cartpole_matched_reference_bundle_v1', 'index': references, 'run_inventory': inventory}
    audit.check_bundle(bundle)
    attempts = list(read(data / 'case_dispositions'))
    indexed = {audit.index_key(row): row for row in attempts}
    if len(indexed) != len(attempts):
        raise ValueError('Duplicate attempted disposition')
    if set(indexed) != {audit.index_key(row) for row in references}:
        raise ValueError('Case dispositions differ from the pinned candidate index')
    ledger_hash = hashlib.sha256()
    for ref in references:
        row = indexed[audit.index_key(ref)]
        for key in ('framework', 'controller', 'condition', 'tester_rep'):
            if row[key] != ref[key]:
                raise ValueError('Case disposition differs from its source reference')
        ledger_hash.update(audit.canonical(row) + b'\n')
    if ledger_hash.hexdigest() != provenance['ledger_canonical_sha256']:
        raise ValueError('Reconstructed ledger differs from saved audit')
    blockers = [e for e in meta.get('errors', []) if e.get('kind') not in
                {'time_budget', 'timeout', 'os_error', 'worker_exited'}]
    blocked = bool(blockers) or meta.get('owned_readers_stopped') is not True
    if blocked != original_report['audit_blocked']:
        raise ValueError('Audit blocker differs from the original report')
    cfg = {'planned_repetitions_per_group': original_report['planned_repetitions_per_group'],
           'bootstrap_draws': original_report['bootstrap']['draws'],
           'bootstrap_seed': original_report['bootstrap']['base_seed'],
           'reporting_id': original_report['reporting_id'], 'campaign_id': original_report['campaign_id'],
           'audit_blocked': blocked}
    ordered = [indexed[key] for key in sorted(indexed)]
    result = audit.summarize(inventory, ordered, output, config=cfg)
    checks = []
    for name, expected in provenance['reference_output_sha256'].items():
        actual = hashlib.sha256((output / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError('Saved report output differs: ' + name)
        checks.append({'file': name, 'sha256': actual, 'equal': True})
    for key, expected in original_report.items():
        if key not in {'reporting_python', 'files'} and result['receipt'][key] != expected:
            raise ValueError('Saved audit receipt differs: ' + key)
    receipt = {'status': 'exact_final_matched_results_reproduced', 'checks': checks,
               'inventory_and_reference_hashes_match': True, 'full_disposition_ledger_hash_matches': True,
               'audit_status': result['receipt']['status'],
               'unresolved_candidates': result['receipt']['totals']['unresolved_or_unavailable_matches'],
               'groups_with_complete_rates': result['receipt']['groups_with_complete_rates'],
               'note': 'The QD-Testing dynamics-action-swap group retains unavailable rates and intervals. Other groups retain the original eligible-test denominators and whole-run bootstrap.',
               'new_experiments': False, 'new_counterfactual_verification': False}
    (output / 'replication_validation.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--support', type=Path)
    args = parser.parse_args()
    print(json.dumps(reproduce(args.data, args.output, args.support), indent=2))
