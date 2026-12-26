"""One approved interrupted MDPFuzz validation replacement; no general cap override.

The caller owns the study's coordinator lease and updates the primary unit's
summary afterwards. This module leaves config, the original validator, and all
original attempt/event records unchanged. It uses the pinned validator's AST
with three bounded changes: cap 501, tagged attempt, and tagged event.
"""
from __future__ import annotations

import ast
import copy
import hashlib
from pathlib import Path
import re

UNIT_ID = "612de7b6755e5b552bb4"
STUDY_FINGERPRINT = "0d08f21e541a70e8942633790ec92ee87bd4b046c513e68ccb12114d88f03358"
SOURCE_ID = "88e8e479f53a4cc19ea9cc7d75390ffbba9e9a9027632ea5c825d4cab741aa37"
CAMPAIGN_SHA256 = "1a368c0c3c52583c7151ba65840904f720ad2f1f3cfcfa822dd72f763fccfd95"
VALIDATOR_SHA256 = "a1515780e231f60ea62cd0cb58feeb94d773041ed94893e6628e1e12869e6e92"
ORIGINAL_CAP = 500
EFFECTIVE_CAP = 501


def _source(campaign):
    path = Path(campaign.__file__).resolve()
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CAMPAIGN_SHA256:
        raise RuntimeError("Validation recovery requires the exact original campaign.py; source differs.")
    source = raw.decode("utf-8")
    node = next((n for n in ast.parse(source).body
                 if isinstance(n, ast.FunctionDef) and n.name == "validate_counterfactuals"), None)
    if node is None or hashlib.sha256(ast.get_source_segment(source, node).encode()).hexdigest() != VALIDATOR_SHA256:
        raise RuntimeError("The original validator source does not match the audited version.")
    return node


class _AdaptValidator(ast.NodeTransformer):
    def __init__(self):
        self.changes = {"cap": 0, "attempt": 0, "row": 0}

    def visit_Assign(self, node):
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "physical_cap":
            expected = ast.parse('int(ctx.config["validation"]["max_extra_executions_per_unit"])', mode="eval").body
            if ast.dump(node.value) != ast.dump(expected):
                raise RuntimeError("Unexpected physical-cap expression in pinned validator.")
            self.changes["cap"] += 1
            node.value = ast.Call(func=ast.Name(id="_approved_recovery_cap", ctx=ast.Load()),
                                  args=[ast.Name(id="ctx", ctx=ast.Load())], keywords=[])
        return self.generic_visit(node)

    def visit_Expr(self, node):
        call = node.value
        if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and call.func.attr == "append" and isinstance(call.func.value, ast.Name)
                and len(call.args) == 1 and isinstance(call.args[0], ast.Name)):
            pair = (call.func.value.id, call.args[0].id)
            if pair in {("attempts", "attempt"), ("validation_store", "row")}:
                kind = "attempt" if pair[0] == "attempts" else "row"
                self.changes[kind] += 1
                tag = ast.Expr(value=ast.Call(func=ast.Name(id="_tag_recovery_" + kind, ctx=ast.Load()),
                                             args=[copy.deepcopy(call.args[0])], keywords=[]))
                return [ast.copy_location(tag, node), node]
        return self.generic_visit(node)


def recover_one_validation(ctx, amendment):
    """Finish the one approved missing pair, or report its consumed allowance.

    Required amendment keys: amendment_id, unit_id, original_fingerprint,
    original_validation_attempt_count=500, allowed_extra_attempts=1.
    A second interruption consumes attempt 501; re-entry never permits 502.
    No checkpoint restoration, primary search, or training occurs here.
    """
    from lunar_revision import campaign
    from lunar_revision.io import IntegrityError, digest, load_envelope, save_envelope
    from lunar_revision.persistence import UnitStore

    amendment = copy.deepcopy(amendment)
    aid = amendment.get("amendment_id")
    if not isinstance(aid, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", aid):
        raise ValueError("A safe, nonempty amendment_id is required.")
    required = {"unit_id": UNIT_ID, "original_fingerprint": STUDY_FINGERPRINT,
                "original_validation_attempt_count": ORIGINAL_CAP, "allowed_extra_attempts": 1}
    if any(amendment.get(k) != v for k, v in required.items()):
        raise ValueError("This helper allows only the approved MDPFuzz/sham/rep1 500-to-501 recovery.")
    target = {"framework": "MDPFuzz", "condition": "sham", "tester_rep": 1, "unit_id": UNIT_ID,
              "study_fingerprint": STUDY_FINGERPRINT, "source_id": SOURCE_ID}
    if any(ctx.store.identity.get(k) != v for k, v in target.items()):
        raise IntegrityError("Primary unit identity is not the approved recovery target.")
    if (ctx.framework, ctx.condition, ctx.tester_rep) != ("MDPFuzz", "sham", 1):
        raise IntegrityError("Recovery context differs from its approved primary identity.")
    if ctx.config["validation"]["max_extra_executions_per_unit"] != ORIGINAL_CAP:
        raise IntegrityError("Keep the original scientific validation cap at 500 in config.")
    if not (ctx.store.head.get("summary") or {}).get("primary_complete"):
        raise IntegrityError("The 500 primary executions must already be complete.")
    config_before = copy.deepcopy(ctx.config)
    node = _source(campaign)
    transform = _AdaptValidator()
    module = ast.fix_missing_locations(ast.Module(body=[transform.visit(node)], type_ignores=[]))
    if transform.changes != {"cap": 1, "attempt": 1, "row": 1}:
        raise RuntimeError("Recovery adaptation did not match exactly its three audited edits.")

    root = Path(ctx.study_root) / "validation_units" / UNIT_ID
    identity = dict(ctx.store.identity, unit_id=UNIT_ID + "_validation", role="independent_validation")
    baseline = UnitStore(root, identity, readonly=True)
    attempts_path = root / "physical_attempts.json.gz"
    attempts = load_envelope(attempts_path)
    if len(attempts) not in {ORIGINAL_CAP, EFFECTIVE_CAP}:
        raise IntegrityError("Expected exactly 500 original attempts and at most one approved replacement.")
    prefix = attempts[:ORIGINAL_CAP]
    interrupted = [a for a in prefix if a.get("status") == "interrupted_unknown_outcome"]
    finished = [a for a in prefix if a.get("status") == "finished"]
    if (len(interrupted) != 1 or len(finished) != 499
            or any(a.get("identity_hash") != digest(identity) for a in prefix)
            or [a.get("index") for a in prefix] != list(range(1, 501))):
        raise IntegrityError("Original attempts do not match the approved 499 finished plus one interrupted history.")
    refs = baseline.head["events"]
    if len(refs) not in {499, 500}:
        raise IntegrityError("Expected 499 original matched events and at most one recovered event.")
    summary = baseline.head.get("summary") or {}
    if summary.get("required") != 500:
        raise IntegrityError("Recovery requires the original 500-pair validation obligation.")
    # An interrupted case may have been retried successfully by the base
    # validator. The missing case is determined by committed evidence, never
    # by treating the interrupted request as necessarily still missing.
    eligible_ids = set()
    for i in range(len(ctx.store.head["events"])):
        event = ctx.store.read(i)
        if event.get("record_type") != "episode":
            continue
        result = event["result"]
        if result.get("counterfactual_eligible", result.get("common_eligible")):
            fault_id = result["episode_id"]
            if fault_id in eligible_ids:
                raise IntegrityError("Duplicate primary episode identity in the validation obligation.")
            eligible_ids.add(fault_id)
    original_pairs = {}
    for i in range(499):
        event = baseline.read(i)
        fault_id = event.get("fault_episode_id")
        if (event.get("record_type") != "counterfactual" or fault_id not in eligible_ids
                or fault_id in original_pairs):
            raise IntegrityError("Original counterfactual history does not join unique eligible primary episodes.")
        original_pairs[fault_id] = event
    missing_ids = eligible_ids - original_pairs.keys()
    if len(eligible_ids) != 500 or len(missing_ids) != 1:
        raise IntegrityError("Recovery requires exactly one absent pair from 500 verified eligible primary episodes.")
    missing_id = next(iter(missing_ids))
    finished_ids = {a["fault_episode_id"] for a in finished}
    if len(finished_ids) != 499 or finished_ids != original_pairs.keys():
        raise IntegrityError("Finished original attempts do not match the 499 original counterfactuals.")
    for attempt in finished:
        event = original_pairs[attempt["fault_episode_id"]]
        if (event.get("validation_attempt_id") != attempt.get("attempt_id")
                or event.get("physical_index") != attempt["index"]):
            raise IntegrityError("An original finished attempt does not join its exact committed counterfactual.")
    if interrupted[0]["fault_episode_id"] not in eligible_ids:
        raise IntegrityError("Interrupted attempt refers to an absent primary episode.")
    validated = summary.get("validated")
    if validated not in {499, 500} or validated > len(refs):
        raise IntegrityError("Validation summary is incompatible with the committed counterfactual count.")
    if "unvalidated_fault_episode_ids" in summary:
        expected_missing = [missing_id] if validated == 499 else []
        if summary["unvalidated_fault_episode_ids"] != expected_missing:
            raise IntegrityError("Saved unvalidated episode list differs from verified primary/matched evidence.")

    helper_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    tag = {"amendment_id": aid, "original_study_fingerprint": STUDY_FINGERPRINT,
           "unit_id": UNIT_ID, "original_declared_physical_cap": ORIGINAL_CAP,
           "effective_declared_physical_cap": EFFECTIVE_CAP, "allowed_extra_attempts": 1,
           "recovery_helper_sha256": helper_sha}
    receipt = {"schema": "lunar_one_validation_recovery_v1", **tag,
               "original_validator_sha256": VALIDATOR_SHA256, "original_campaign_sha256": CAMPAIGN_SHA256,
               "original_validation_identity_hash": digest(identity),
               "original_attempts_digest": digest(prefix), "original_attempt_count": ORIGINAL_CAP,
               "original_event_prefix_digest": digest(refs[:499]), "original_event_count": 499,
               "fault_episode_id": missing_id, "amendment_input_digest": digest(amendment)}
    receipt_path = root / "recovery_amendments" / (aid + ".json.gz")
    if receipt_path.exists():
        if load_envelope(receipt_path) != receipt:
            raise IntegrityError("Recovery receipt, source, amendment, or original evidence prefix changed.")
    else:
        if len(attempts) != 500 or len(refs) != 499 or summary.get("validated") != 499:
            raise IntegrityError("An unreceipted extra attempt/event cannot be adopted as this amendment.")
        save_envelope(receipt_path, receipt)

    def check_attempts(value):
        if (not isinstance(value, list) or len(value) not in {500, 501}
                or digest(value[:500]) != receipt["original_attempts_digest"]):
            raise IntegrityError("Recovery cannot modify or remove any original physical attempt.")
        if len(value) == 501:
            extra = value[500]
            if (extra.get("index") != 501 or extra.get("fault_episode_id") != missing_id
                    or extra.get("identity_hash") != digest(identity)
                    or extra.get("recovery_amendment") != tag):
                raise IntegrityError("Attempt 501 lacks the exact durable recovery authorization.")

    check_attempts(attempts)
    if len(refs) == 500:
        recovered = baseline.read(499)
        if (recovered.get("record_type") != "counterfactual"
                or recovered.get("fault_episode_id") != missing_id
                or recovered.get("physical_index") != 501
                or recovered.get("recovery_amendment") != tag
                or len(attempts) != 501
                or recovered.get("validation_attempt_id") != attempts[500].get("attempt_id")):
            raise IntegrityError("Existing recovered event does not join the approved attempt 501.")

    def tagged_attempt(value):
        if value.get("index") != 501 or value.get("fault_episode_id") != missing_id:
            raise IntegrityError("Recovery attempted a different episode or exceeded its one-attempt allowance.")
        value["recovery_amendment"] = copy.deepcopy(tag)

    def tagged_row(value):
        if value.get("physical_index") != 501 or value.get("fault_episode_id") != missing_id:
            raise IntegrityError("Recovered counterfactual does not match the approved replacement.")
        value["recovery_amendment"] = copy.deepcopy(tag)

    def audited_save(path, value):
        if Path(path) != attempts_path:
            raise IntegrityError("Adapted validator attempted an unexpected envelope write.")
        check_attempts(value)
        return save_envelope(path, value)

    class AuditedValidationStore(UnitStore):
        def __init__(self, store_root, store_identity, *args, **kwargs):
            if Path(store_root) != root or store_identity != identity:
                raise IntegrityError("Recovery attempted to open another writable unit.")
            super().__init__(store_root, store_identity, *args, **kwargs)
            if digest(self.head["events"][:499]) != receipt["original_event_prefix_digest"]:
                raise IntegrityError("Original matched-event prefix changed.")
            references = copy.deepcopy(self.head.get("recovery_amendments", []))
            entry = {**tag, "receipt_path": str(receipt_path.relative_to(root)), "receipt_digest": digest(receipt)}
            prior = next((x for x in references if x.get("amendment_id") == aid), None)
            if prior is not None and prior != entry:
                raise IntegrityError("Conflicting amendment reference in validation head.")
            if prior is None:
                references.append(entry)
                self.head["recovery_amendments"] = references
                self._save_head()

        def append(self, event):
            if (len(self.head["events"]) != 499 or event.get("record_type") != "counterfactual"
                    or event.get("fault_episode_id") != missing_id
                    or event.get("recovery_amendment") != tag):
                raise IntegrityError("Only one explicitly tagged recovered counterfactual may be appended.")
            return super().append(event)

        def finish(self, value):
            value = dict(value, recovery_amendment=copy.deepcopy(tag))
            return super().finish(value)

    def approved_cap(current_ctx):
        if current_ctx is not ctx or current_ctx.config != config_before:
            raise IntegrityError("The original context/config changed during recovery.")
        return EFFECTIVE_CAP

    namespace = dict(vars(campaign))
    namespace.update(UnitStore=AuditedValidationStore, save_envelope=audited_save,
                     _approved_recovery_cap=approved_cap, _tag_recovery_attempt=tagged_attempt,
                     _tag_recovery_row=tagged_row)
    exec(compile(module, str(Path(__file__).resolve()) + "::<audited_original_validator>", "exec"), namespace)
    try:
        result = namespace["validate_counterfactuals"](ctx)
    finally:
        if ctx.config != config_before:
            raise IntegrityError("Recovery unexpectedly changed the original scientific config.")
        check_attempts(load_envelope(attempts_path))
    return dict(result, recovery_amendment=copy.deepcopy(tag))
