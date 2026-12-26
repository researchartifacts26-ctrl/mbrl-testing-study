"""One explicitly amended F-Oracle reference retry, without native learning.

The caller must hold exclusive ownership of this finished campaign unit and
verify the original package/study before supplying its ExperimentContext. This
helper does not change that package, configuration, study fingerprint, policy,
reference selection rule, or training assets. It records an explicit resource
amendment in the original journal and every newly persisted attempt/result.

Only the known repetition-one unit is supported: two committed references,
three original attempts including one interruption, and at most one replacement
attempt. Unexpected orphan events require separate verified reconciliation.
"""
from __future__ import annotations

import ast
from copy import deepcopy
import hashlib
import inspect
from pathlib import Path
import textwrap
from types import MethodType


TARGET_UNIT_ID = "acdb32e6ee85caddf5e4"
HEAD_FIELD = "f_oracle_reference_recovery_amendment"
MARKER_FIELD = "recovery_amendment"
SCHEMA = "f_oracle_reference_retry_v1"
PINNED_SOURCE_HASHES = {
    "execute": "99a97e1ac64bba69a7a38f7bdfadcd1a33692ee414605445d1c07c25cc079b87",
    "calibration": "f3b45b756d5061ac49299364a9b211277aeb84fff20f433a22e8c26b26d4fa01",
    "reference_states": "33ee070bf759842daaa6c7262d8ceef14e314b1b6f4d46029e6f97d7992a4270",
}
_MISSING = object()


class ReferenceRecoveryError(RuntimeError):
    """Recovery requires evidence or authorization outside this narrow scope."""


def _require(condition, message):
    if not condition:
        raise ReferenceRecoveryError(message)


def _source(function):
    return textwrap.dedent(inspect.getsource(function))


def _validate_sources(ctx, context_type, native):
    functions = {"execute": context_type.execute, "calibration": context_type.calibration,
                 "reference_states": native._reference_states}
    hashes = {name: hashlib.sha256(_source(fn).encode()).hexdigest() for name, fn in functions.items()}
    _require(hashes == PINNED_SOURCE_HASHES, "Original context/reference source does not match the pinned recovery implementation")
    _require(getattr(ctx.execute, "__func__", None) is context_type.execute,
             "An already-overridden execute method is outside this recovery scope")
    _require(getattr(ctx.calibration, "__func__", None) is context_type.calibration,
             "An overridden calibration method is outside this recovery scope")
    return hashes


def _adapt_execute(original):
    """Insert exactly two metadata hooks into a pinned copy of execute."""
    tree = ast.parse(_source(original))
    _require(len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef), "Unexpected execute AST")
    function = tree.body[0]
    function.name = "_reference_recovery_execute"
    insertions = {"self.attempts.append(attempt)": "_reference_tag_attempt(self, attempt)",
                  "self.store.append(event)": "_reference_tag_event(self, event, attempt)"}
    counts = {key: 0 for key in insertions}
    body = []
    for statement in function.body:
        key = ast.unparse(statement) if isinstance(statement, ast.Expr) else None
        if key in insertions:
            body.append(ast.parse(insertions[key]).body[0])
            counts[key] += 1
        body.append(statement)
    _require(all(count == 1 for count in counts.values()), "Expected persistence hook locations were not found exactly once")
    function.body = body
    ast.fix_missing_locations(tree)
    ast_hash = hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()
    namespace = dict(original.__globals__)
    namespace.update(_reference_tag_attempt=_tag_attempt, _reference_tag_event=_tag_event)
    exec(compile(tree, "<explicit-f-oracle-reference-recovery>", "exec"), namespace)
    return namespace[function.name], ast_hash


def _tag_attempt(ctx, attempt):
    from lunar_revision.io import digest, load_envelope
    info = ctx._reference_recovery_info
    durable = load_envelope(ctx.store.head_path).get(HEAD_FIELD)
    _require(durable is not None and digest(durable) == info["receipt_digest"],
             "The recovery amendment must be durable before a new physical attempt")
    _require(len(ctx.attempts) == 3 and attempt["index"] == 4,
             "Only attempt four is authorized; no fifth attempt or replacement of history")
    _require(attempt["request_hash"] == info["expected_request_hash"], "Replacement reference request differs from the original fixed request")
    attempt[MARKER_FIELD] = deepcopy(info["marker"])
    attempt["original_declared_execution_cap"] = 3
    attempt["amended_physical_attempt_cap"] = 4
    attempt["budget_scope"] = "supplemental_f_oracle_reference_recovery"


def _tag_event(ctx, event, attempt):
    from lunar_revision.io import digest, load_envelope
    info = ctx._reference_recovery_info
    durable_attempts = load_envelope(ctx.attempt_path)
    _require(len(durable_attempts) == 4 and durable_attempts[-1].get(MARKER_FIELD) == info["marker"],
             "The amended attempt was not durably recorded before execution")
    _require(event["request_hash"] == info["expected_request_hash"] and attempt["index"] == 4,
             "Unexpected event in reference-only recovery")
    _require(digest(event["request"]) == event["request_hash"], "Replacement request hash mismatch")
    event[MARKER_FIELD] = deepcopy(info["marker"])
    event["result"][MARKER_FIELD] = deepcopy(info["marker"])
    event["result"]["original_declared_execution_cap"] = 3


def _expected_requests(ctx, native, digest):
    seed = native.seed_for(ctx.config.get("base_seed", 20261112), "fuzzy_fixed_reference",
                           ctx.subject.subject_manifest["identity"])
    requests = [{"input": {"seed": native.seed_for(seed, i), "parameters": {}},
                 "role": "calibration", "intervention": None,
                 "controller": {"policy_origin": "primary_subject"}, "condition": "native_learning",
                 "policy_seed": native.seed_for(seed, "search", i), "kwargs": {}}
                for i in range(3)]
    return requests, [digest(request) for request in requests]


def _check_events(ctx, expected_hashes, marker=None):
    from lunar_revision.io import digest
    events = [ctx.store.read(i) for i in range(len(ctx.store.head["events"]))]
    _require(len(events) in {2, 3}, "Expected exactly two original references, optionally one committed replacement")
    for index, event in enumerate(events):
        _require(event.get("record_type") == "episode" and event.get("request_hash") == expected_hashes[index],
                 "Committed reference order/request does not match the original deterministic reference procedure")
        _require(digest(event.get("request")) == expected_hashes[index], "Committed reference request digest mismatch")
        result = event["result"]
        _require(not result.get("process_error"), "A committed reference has a process error; no further physical retries are authorized")
        physical_index = result.get("physical_index")
        _require(type(physical_index) is int and 1 <= physical_index <= len(ctx.attempts), "Invalid reference attempt linkage")
        _require(result.get("request_hash") == expected_hashes[index]
                 and result.get("episode_id") == digest({"identity": ctx.store.identity,
                     "request": expected_hashes[index], "attempt": physical_index}),
                 "Reference result identity differs from its original request/attempt")
        attempt = ctx.attempts[physical_index - 1]
        _require(attempt.get("status") == "finished" and attempt.get("request_hash") == expected_hashes[index]
                 and attempt.get("episode_id") == result.get("episode_id"), "Reference does not match its committed finished attempt")
        if index == 2:
            _require(marker is not None and physical_index == 4 and event.get(MARKER_FIELD) == marker
                     and result.get(MARKER_FIELD) == marker and attempt.get(MARKER_FIELD) == marker,
                     "Third reference lacks the exact authorized amendment provenance")
    return events


def _check_orphans(store):
    committed = {str(ref["path"]) for ref in store.head["events"]}
    unexpected = [str(path.relative_to(store.root)) for path in sorted((store.root / "events").glob("*.json.gz"))
                  if str(path.relative_to(store.root)) not in committed]
    _require(not unexpected, "Uncommitted event files require separate identity/hash/predecessor verification before adoption; refusing overwrite or re-execution: " + ", ".join(unexpected[:5]))


def recover_reference(ctx, amendment):
    """Recover only F-Oracle's third reference under one immutable amendment.

    Required amendment keys: amendment_id, unit_id, study_fingerprint, source_id,
    original_physical_cap=3, amended_physical_cap=4, max_new_attempts=1,
    allow_new_reference_execution=True, and a nonempty reason. Reuse the exact
    same amendment on resume. Returned completion is always false because this
    operation neither starts nor evaluates fuzzy-policy learning.
    """
    from lunar_revision.context import ExperimentContext
    from lunar_revision import native_frameworks as native
    from lunar_revision.io import digest, file_hash

    _require(isinstance(ctx, ExperimentContext), "Expected the original ExperimentContext")
    _require(ctx.framework == "F-Oracle" and ctx.condition == "native_learning" and ctx.tester_rep == 1
             and ctx.store.identity.get("unit_id") == TARGET_UNIT_ID, "Recovery is restricted to the known F-Oracle/native_learning/repetition-one unit")
    _require(not ctx.store.readonly and ctx.budget == 3, "Expected a writable original context with its unchanged three-attempt cap")
    _require(isinstance(amendment, dict), "An explicit immutable amendment dictionary is required")
    for field in ("amendment_id", "reason"):
        _require(isinstance(amendment.get(field), str) and amendment[field].strip(), f"Missing amendment {field}")
    for field in ("unit_id", "study_fingerprint", "source_id"):
        _require(amendment.get(field) == ctx.store.identity.get(field), f"Amendment {field} differs from the original unit identity")
    for field, value in (("original_physical_cap", 3), ("amended_physical_cap", 4), ("max_new_attempts", 1)):
        _require(type(amendment.get(field)) is int and amendment[field] == value, f"Recovery requires {field}={value}")
    _require(amendment.get("allow_new_reference_execution") is True, "The one additional reference execution has not been authorized")
    source_hashes = _validate_sources(ctx, ExperimentContext, native)
    settings = native._settings(ctx, "F-Oracle")
    _require(int(settings["reference_episodes"]) == 3, "The original three-reference rule must remain unchanged")
    ctx.store.verify(deep=True)
    _check_orphans(ctx.store)
    requests, expected_hashes = _expected_requests(ctx, native, digest)
    _require(len(ctx.attempts) in {3, 4} and [a.get("index") for a in ctx.attempts] == list(range(1, len(ctx.attempts) + 1)),
             "Original attempts must be retained in order; only one additional attempt is permitted")
    original_attempts = ctx.attempts[:3]
    _require(sum(a.get("status") == "finished" for a in original_attempts) == 2
             and sum(a.get("status") == "interrupted_unknown_outcome" for a in original_attempts) == 1,
             "Expected two finished original attempts and one interrupted unknown outcome")

    config_hash = digest(ctx.config)
    receipt = ctx.store.head.get(HEAD_FIELD)
    compiled, ast_hash = _adapt_execute(ExperimentContext.execute)
    if receipt is None:
        _require(len(ctx.attempts) == 3 and len(ctx.store.head["events"]) == 2,
                 "Additional work exists without this recovery amendment; refusing to reinterpret it")
        _check_events(ctx, expected_hashes)
        _require(ctx.cursor == 0 and not (ctx.state or {}).get("reference") and not (ctx.state or {}).get("records"),
                 "Expected the original unfinished reference collection state")
        receipt = {"schema": SCHEMA, "amendment": deepcopy(amendment), "amendment_hash": digest(amendment),
                   "original_unit_identity_hash": digest(ctx.store.identity),
                   "original_head_hash": digest(ctx.store.head),
                   "original_event_hashes": [ref["hash"] for ref in ctx.store.head["events"]],
                   "original_attempts_hash": digest(original_attempts),
                   "source_function_hashes": source_hashes, "adapted_execute_ast_sha256": ast_hash,
                   "helper_sha256": file_hash(__file__), "expected_reference_request_hashes": expected_hashes,
                   "original_reference_episode_target": 3, "native_learning_authorized_by_this_helper": False,
                   "scope": "One supplemental physical retry; original configuration and source identities remain unchanged"}
        ctx.store.head[HEAD_FIELD] = receipt
        ctx.store._save_head()  # Amendment is durable before any attempt is added.
    else:
        _require(receipt.get("schema") == SCHEMA and receipt.get("amendment_hash") == digest(amendment)
                 and receipt.get("amendment") == amendment, "Use the exact recorded amendment; a second allowance cannot be granted")
        _require(receipt.get("original_unit_identity_hash") == digest(ctx.store.identity)
                 and receipt.get("original_attempts_hash") == digest(original_attempts)
                 and receipt.get("original_event_hashes") == [r["hash"] for r in ctx.store.head["events"][:2]],
                 "Original evidence changed after the amendment")
        _require(receipt.get("source_function_hashes") == source_hashes
                 and receipt.get("adapted_execute_ast_sha256") == ast_hash
                 and receipt.get("helper_sha256") == file_hash(__file__)
                 and receipt.get("expected_reference_request_hashes") == expected_hashes,
                 "Recovery implementation/reference identity changed; a separately reviewed migration is required")
    marker = {"schema": SCHEMA, "amendment_id": amendment["amendment_id"],
              "amendment_hash": digest(amendment), "receipt_hash": digest(receipt),
              "original_physical_cap": 3, "amended_physical_cap": 4,
              "scope": "supplemental_f_oracle_reference_recovery_only"}
    events = _check_events(ctx, expected_hashes, marker)
    if len(ctx.attempts) == 4:
        _require(ctx.attempts[3].get(MARKER_FIELD) == marker, "Fourth attempt is not owned by this exact amendment")
        _require(len(events) == 3, "The one permitted replacement attempt was interrupted without a committed event; no fifth attempt is authorized")

    state = deepcopy(ctx.state or {"records": [], "reference": None})
    existing_reference = state.get("reference")
    if existing_reference is not None:
        _require(len(events) == 3 and existing_reference.get("episode_ids") == [e["result"]["episode_id"] for e in events]
                 and state.get("reference_recovery", {}).get("amendment_id") == amendment["amendment_id"]
                 and state.get("reference_recovery", {}).get("reference_hash") == digest(existing_reference),
                 "Stored reference does not match the amended evidence")
        current = ctx.store.head.get("summary") or {}
        if current.get("status") == "reference_recovered_native_learning_pending" or state.get("records") or current.get("complete"):
            return {"status": "reference_already_recovered", "complete": False, "reused": True,
                    "new_physical_attempts": 0, "native_learning_executed": False,
                    "reference": existing_reference, "amendment_id": amendment["amendment_id"],
                    "current_unit_status": current.get("status")}

    before = len(ctx.attempts)
    old_execute = ctx.__dict__.get("execute", _MISSING)
    old_info = ctx.__dict__.get("_reference_recovery_info", _MISSING)
    old_budget, old_scope = ctx.budget, ctx.budget_scope
    try:
        ctx.budget = 4
        ctx.budget_scope = "supplemental_f_oracle_reference_recovery"
        ctx._reference_recovery_info = {"receipt_digest": digest(receipt), "marker": marker,
                                       "expected_request_hash": expected_hashes[2]}
        ctx.execute = MethodType(compiled, ctx)
        reference = existing_reference or native._reference_states(ctx, settings)
        events = _check_events(ctx, expected_hashes, marker)
        _require(len(events) == 3 and ctx.cursor == 3
                 and reference.get("episode_ids") == [e["result"]["episode_id"] for e in events],
                 "Reference cache/result does not correspond to the complete committed amended evidence")
        state["reference"] = reference
        state["reference_recovery"] = {"amendment_id": amendment["amendment_id"],
                                       "reference_hash": digest(reference), "native_learning_executed": False}
        ctx.checkpoint(state)
        summary = {"framework": "F-Oracle", "status": "reference_recovered_native_learning_pending",
                   "method_status": "reference_recovered_native_learning_pending", "complete": False,
                   "primary_complete": False, "native_alarm": None,
                   "reason": "Three original-rule references recovered; genuine fuzzy-policy continuation learning remains unexecuted by this recovery operation",
                   "reference_recovery": {**marker, "reference_hash": digest(reference),
                       "episode_ids": reference["episode_ids"], "physical_attempts": len(ctx.attempts),
                       "new_physical_attempts_this_call": len(ctx.attempts) - before,
                       "native_learning_executed": False}}
        ctx.store.finish(summary)
        return {**summary, "reference": reference, "new_physical_attempts": len(ctx.attempts) - before,
                "native_learning_executed": False, "reused": len(ctx.attempts) == before}
    finally:
        ctx.budget, ctx.budget_scope = old_budget, old_scope
        for name, old in (("execute", old_execute), ("_reference_recovery_info", old_info)):
            if old is _MISSING:
                ctx.__dict__.pop(name, None)
            else:
                ctx.__dict__[name] = old
        _require(digest(ctx.config) == config_hash, "Original configuration changed during reference recovery")
