"""Pure validation for one declared 1201-attempt μPRL continuation.

This module performs no file writes, imports no campaign or ML code, and never
executes an episode. The worker must check immutable source/asset file hashes,
single-writer ownership and absence of new orphan events before using it.
All six initial snapshots are pinned to the returned closeout evidence. The
original interrupted attempt remains charged. A fresh lost result is not a
reason for a second allowance.
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import io
import json
import math
import re

CAP = 1201
BASE_ATTEMPTS = 1141
BASE_EVENTS = 1159
NEW_EPISODES = 60
SOURCE_ID = "88e8e479f53a4cc19ea9cc7d75390ffbba9e9a9027632ea5c825d4cab741aa37"
STUDY_ID = "muzero_lunarlander_reconstructed_0825bd_v1"
STUDY_FINGERPRINT = "0d08f21e541a70e8942633790ec92ee87bd4b046c513e68ccb12114d88f03358"
SUBJECT_ID = "muzero_lunarlander_2a58726bd07b30d05b1d"
ORIGINAL = "f85e09ee0712fca534ba9277f339dc75a2e1784b1201500f2e5b9c1374916c9a"
MUTANT = "bfec06d1c2499b58883b6181f57fad2634f971a8448b92c920ebea0286977963"
OPERATOR = {"operator": "NEI", "fraction": 0.5}
RECORD_ID = "faa3b053999df60f33d6372bb91d90747e601031a0369ad300c8151c78115ad8"
TRAINING_CASES_SHA = "ec8476ad14db1288b5c8ce673bd4805bdb693dcd00ca4cf09460224d494afe43"
CLOSEOUT_ZIP_SHA = "8f2b2c5156182834977fcf933445516918fb1f36cd3aa3eaa445943f7727e49e"
UNKNOWN_TRUTH = "independent truth for this native claim is unavailable"
HEX = re.compile(r"[0-9a-f]{64}\Z")
MAX_COMPRESSED = 8 * 1024 * 1024
MAX_EXPANDED = 32 * 1024 * 1024

# In each tuple: tester repetition; original interrupted index; raw sizes;
# compressed hashes (head, ledger, state); canonical payload hashes in that order.
ANCHORS = {
 "125883bfb6127f196e0b": (2, 92, (127970, 134535, 58838),
  ("6d0cd2a226361bda06463674900db4ecc00b447cd8a7c06785aa897edea4b2ad", "447f4fed23819c413559240e21050d997778f307d49b436b611e4acf025da1ef", "a29451a9666cfa82a6415b8d8d4b6368d06ed171c43d1601f3ca3d234ddf9ef8"),
  ("48af12db1aa5bc116c38f818d45bb924ca7cf952d30f3f22e9deea5bafe9abc5", "7f353df87ceacc0cdda3e6e7208635e3c77f7a1cfb5a709f3b8953fd4aee6056", "9e142ce73a39cc7553775b1e0bcd43717d26480972330c8396721c403a2f560d")),
 "6cf13ab9ea01de2a290d": (4, 113, (127608, 134702, 58487),
  ("f668e29f08ce4f8cd570d3405a1be11c6fdd4299d3c6c0a6c47b787126b73eb4", "d0c8a04b58bf3cee077f6533d3f088692bcc1bff4ff7b7839c9157efa89990f1", "4a2974522403eba54d9d9ca8fb06c883133f9e6e30555b4e3d6347d04e879cfd"),
  ("8ec41c5e1e05027a140f9290788db7df98ec9511ffceefd104ad578fda99f234", "05edf8e2bb9816899e3edea5ed7c96a7d27b0ff7c8ad41eed28560d2feab2752", "0522eb2fba1c1973cc29007a1aa22e347110c3bbe53cf6effd5e514c786112e0")),
 "a58d601e948b1afcfa92": (6, 44, (126806, 134282, 57808),
  ("5d29ed5ff170879d9ec3cd3be40ba4f4e4d669da2a0fdbcd6d6ae1b490a0f803", "88139cddfc3aa70d7a1805b88697e2398bd22bb6397ae159457e78b386845718", "2bf4d540540de7aa2cfda25c90d5084b2ea49ddf7182a6c0dae794f870aea245"),
  ("7b6595c452a072a077584e99b37b5e23f742dd3793d07993610928b8657435d9", "b19034edb2ebac71586c65cae2ce56d491eb401af45237ac15066c568832af30", "2fd5dfc747484039e4ae79f8bdfdb9b57ed098b1651a43619e8f49a7a696d2b0")),
 "36d3a210d16820cbd4f1": (7, 1065, (127608, 134078, 58659),
  ("6d155a2da81ea22dbe5ca6e5ff6195aba4655ce27094715f8c8dd9c1b1f92bd3", "fbb1add71741c7b25e5a632977e5385ef2917ea2ad9d75cda009b1f15557f9e5", "fb0d67343557314fed8083967adfc81de6a62c2e11370763576216856a9d7e56"),
  ("16ef4141cced2fb0603529615759a7c37ccbeb610d02bd09416ed430f6c0aed4", "f91edf911603ee856f48cd4b35aad81495a61552b81bca8ba40dce5fc2842d34", "39f2e306d9704827fd96954c95506a8d1fb74d7cc98c2947924c31d77c0012d5")),
 "f0daab7262b7e40db4ac": (9, 255, (127242, 134699, 58476),
  ("8c4a7405de5c966a7c68649a55556c9cb8ae7212f49caad129b62f1c0f7769e9", "5fd4492bbbbd4f52c69ff4300e45a078d547399aaad1bb18cda2ceae3f83319c", "ea47755e21b4cdf40eadd6123c709b192f3c0af0b78a36532d16212468163cf6"),
  ("be9ff1229190a41e7a51790d5f34d1105af116a6a7947450b087722f69a9e959", "addf6ec6210fd292843be6c16a9fdcb4a21b8fe01affa8531cd9c86e40754f92", "a9e0a58dfca4b1578cd17ccdb5f18b5c3b01a22b3dc921feb8f0a522552702e0")),
 "09e8145d2f751e30346a": (10, 528, (127418, 134695, 58680),
  ("4c7233143dd2872c44d564f552a5fbe2b72d2ac3b984d474f0ec0589a0ada319", "5258ae99b30ff35cbb191845f0afae9ce9abfd5cb55f44140466d4e07ebe3caa", "5aa1c1cd49f6441e2e7904be7be29b1d3098c4f71b9424b4f1a704a093027dc3"),
  ("0f19422c81db7c34d045a11a1d55e960bc9b08a470818cae7c421e96926dd356", "2393862d48485783b97cb4d9a3e21065dea8dba84d9b5b47028203064df8e84a", "0d0928e68f971b928ff772ba9c3078beff9c90d2c8ffc0a18a974d0ec5f14c5e")),
}


class GuardError(ValueError):
    """Stop before further execution; no automatic repair is authorized."""


def need(condition, message):
    if not condition:
        raise GuardError(message)


def canonical(value, *, ascii=False):
    return json.dumps(value, sort_keys=True, ensure_ascii=ascii,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def native_identity(value):
    # The evaluated native-learning module uses escaped JSON; journal io does not.
    return hashlib.sha256(canonical(value, ascii=True)).hexdigest()


def seed_for(*parts):
    return int(native_identity(list(parts))[:8], 16)


def same(left, right):
    return canonical(left) == canonical(right)


def _pairs(pairs):
    out = {}
    for key, value in pairs:
        need(key not in out, "Duplicate JSON key")
        out[key] = value
    return out


def _number(value):
    value = float(value)
    need(math.isfinite(value), "Nonfinite JSON number")
    return value


def decode_envelope(raw):
    need(isinstance(raw, bytes) and len(raw) <= MAX_COMPRESSED, "Invalid or oversized gzip input")
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        expanded = stream.read(MAX_EXPANDED + 1)
    need(len(expanded) <= MAX_EXPANDED, "Expanded JSON exceeds cap")
    value = json.loads(expanded.decode("utf-8"), object_pairs_hook=_pairs,
                       parse_float=_number,
                       parse_constant=lambda _: (_ for _ in ()).throw(GuardError("Nonfinite JSON")))
    need(isinstance(value, dict) and set(value) == {"sha256", "payload"}, "Invalid checksum envelope")
    need(value["sha256"] == digest(value["payload"]), "Envelope checksum mismatch")
    return value["payload"]


def check_pin_map(expected, observed, label="source/asset"):
    """The caller hashes exact files; no missing, changed or additional pin passes."""
    need(isinstance(expected, dict) and bool(expected), "Empty expected pin map")
    need(isinstance(observed, dict) and set(expected) == set(observed), label + " inventory differs")
    for name, value in expected.items():
        need(isinstance(value, str) and HEX.fullmatch(value), "Malformed expected file hash")
        need(observed[name] == value, label + " changed: " + str(name))


def _identity(unit_id):
    need(unit_id in ANCHORS, "Unit is outside the six approved repetitions")
    return {"condition": "native_learning", "framework": "μPRL", "source_id": SOURCE_ID,
            "study_fingerprint": STUDY_FINGERPRINT, "study_id": STUDY_ID,
            "subject_id": SUBJECT_ID, "task": "muzero_lunarlander",
            "tester_rep": ANCHORS[unit_id][0], "unit_id": unit_id,
            "worker_assignment": {"worker_count": 1, "worker_index": 0}}


def _validate_state(head, state_payload):
    need(isinstance(state_payload, dict) and set(state_payload) ==
         {"identity_hash", "cursor", "prefix_hash", "state", "rng_state"}, "Unexpected state schema")
    cursor = head.get("algorithm_cursor")
    need(type(cursor) is int and 0 <= cursor <= len(head["events"]), "Invalid algorithm cursor")
    need(state_payload["identity_hash"] == digest(head["identity"]), "State identity differs")
    need(state_payload["cursor"] == cursor and state_payload["prefix_hash"] ==
         (head["events"][cursor - 1]["hash"] if cursor else None), "State prefix differs")
    need(same(head["rng_state"], state_payload["rng_state"]), "State RNG differs from head")
    need(head["algorithm_state"] == f"states/{cursor:06d}_{digest(state_payload)}.json.gz",
         "State reference differs from its content")


def _validate_head(head, unit_id):
    need(isinstance(head, dict) and same(head.get("identity"), _identity(unit_id)), "Head identity differs")
    need(type(head.get("complete")) is bool, "Head completion flag is not boolean")
    events = head.get("events")
    need(isinstance(events, list) and BASE_EVENTS <= len(events) <= BASE_EVENTS + 61, "Unexpected event count")
    previous = None
    for index, ref in enumerate(events):
        need(isinstance(ref, dict) and set(ref) == {"index", "hash", "previous_hash", "path"}, "Unexpected event reference schema")
        need(type(ref["index"]) is int and ref["index"] == index, "Event index differs")
        need(isinstance(ref["hash"], str) and HEX.fullmatch(ref["hash"]), "Invalid event hash")
        need(ref["previous_hash"] == previous, "Event chain differs")
        need(ref["path"] == f"events/{index:06d}_{ref['hash']}.json.gz", "Unsafe or conflicting event path")
        previous = ref["hash"]


def _validate_ledger(ledger):
    need(isinstance(ledger, list) and BASE_ATTEMPTS <= len(ledger) <= CAP, "Attempt ledger exceeds fixed cap or lost history")
    for index, row in enumerate(ledger, 1):
        need(isinstance(row, dict) and type(row.get("index")) is int and row["index"] == index, "Attempt indices differ")
        need(row.get("status") in {"finished", "started", "interrupted_unknown_outcome"}, "Unknown physical attempt status")
        need(isinstance(row.get("request_hash"), str) and HEX.fullmatch(row["request_hash"]), "Missing attempt request hash")


def baseline_from_raw(unit_id, head_raw, ledger_raw, state_raw):
    """Load the exact original snapshot, not a current/progress snapshot."""
    need(unit_id in ANCHORS, "Unapproved unit")
    rep, unknown_index, sizes, raw_hashes, payload_hashes = ANCHORS[unit_id]
    payloads = []
    for raw, size, expected_raw, expected_payload in zip(
            (head_raw, ledger_raw, state_raw), sizes, raw_hashes, payload_hashes):
        need(len(raw) == size and hashlib.sha256(raw).hexdigest() == expected_raw,
             "Original snapshot bytes differ from the returned closeout")
        value = decode_envelope(raw)
        need(digest(value) == expected_payload, "Original snapshot payload differs")
        payloads.append(value)
    head, ledger, state = payloads
    unit = {"condition": "native_learning", "framework": "μPRL", "tester_rep": rep, "unit_id": unit_id}
    result = {"unit_id": unit_id, "unit": unit, "head": head, "ledger": ledger,
              "state_payload": state,
              "context_seed": int(digest({"base": 20261112, "unit": unit})[:12], 16) % (2**31 - 1)}
    _baseline(result)
    need(ledger[unknown_index - 1]["status"] == "interrupted_unknown_outcome", "Original charged interruption differs")
    return result


def _baseline(baseline):
    unit_id = baseline.get("unit_id")
    need(unit_id in ANCHORS, "Unapproved baseline unit")
    for key, expected in zip(("head", "ledger", "state_payload"), ANCHORS[unit_id][4]):
        need(digest(baseline.get(key)) == expected, "Saved immutable baseline changed: " + key)
    _validate_head(baseline["head"], unit_id)
    _validate_state(baseline["head"], baseline["state_payload"])
    _validate_ledger(baseline["ledger"])
    unit = {k: _identity(unit_id)[k] for k in ("condition", "framework", "tester_rep", "unit_id")}
    need(same(unit, baseline.get("unit")), "Execution unit changed")
    need(baseline.get("context_seed") == int(digest({"base": 20261112, "unit": unit})[:12], 16) % (2**31 - 1), "Execution seed changed")
    return unit_id


def check_request(baseline, call_index, input_spec, role, intervention,
                  controller_identity, policy_seed, kwargs, *, training_cases,
                  prior_requests=()):
    """Validate one of exactly 60 ordered requests, before the worker evaluates it.

    Strong-case order is selected by the frozen predictor. This guard checks
    that each selection is a distinct member of its declared 30-case pool; it
    does not replace or refit the predictor. Tiny sine differences between
    stdlib libm and NumPy are tolerated in this check, never changed in output.
    """
    _baseline(baseline)
    need(type(call_index) is int and 0 <= call_index < NEW_EPISODES, "Only the 60 missing-pair calls are authorized")
    need(len(prior_requests) == call_index, "Request history is incomplete or duplicated")
    need(isinstance(training_cases, list) and len(training_cases) == 10 and
         digest(training_cases) == TRAINING_CASES_SHA, "Original training-replay cases changed")
    need(role == "native_evaluation" and intervention is None and kwargs == {}, "Unexpected role, intervention or execution kwargs")
    expected_controller = {"training_instance_id": ORIGINAL if call_index % 2 == 0 else MUTANT,
                           "policy_origin": "derived_trained_policy", "condition_override": "clean"}
    need(same(controller_identity, expected_controller), "Unexpected controller or controller metadata")
    pair_index = (call_index % 20) // 2
    stage = call_index // 20
    label = (f"muprl_training_replay_{RECORD_ID}", f"muprl_{RECORD_ID}_weak", f"muprl_{RECORD_ID}_strong")[stage]
    need(type(policy_seed) is int and policy_seed == seed_for(baseline["context_seed"], label, pair_index), "Matched policy seed changed")
    need(isinstance(input_spec, dict) and set(input_spec) == {"seed", "parameters"}, "Unexpected case fields")
    if stage == 0:
        need(same(input_spec, training_cases[pair_index]), "Training-replay case changed")
    elif stage == 1:
        need(same(input_spec, {"seed": seed_for(baseline["context_seed"], "muprl_weak", pair_index), "parameters": {}}), "Weak case changed")
    else:
        matches = [j for j in range(30) if type(input_spec["seed"]) is int and
                   input_spec["seed"] == seed_for(baseline["context_seed"], "muprl_candidate", j)]
        need(len(matches) == 1, "Strong case is outside the declared pool")
        j = matches[0]
        parameters = input_spec["parameters"]
        need(isinstance(parameters, dict) and set(parameters) == {"initial_force_x", "initial_force_y"}, "Strong-case parameters changed")
        for name, expected in (("initial_force_x", float(-1000 + 2000 * j / 29)),
                               ("initial_force_y", float(1000 * math.sin(j)))):
            value = parameters[name]
            need(type(value) in (int, float) and math.isfinite(value) and
                 math.isclose(value, expected, rel_tol=0, abs_tol=1e-10), "Strong-case parameter differs")
        if call_index % 2 == 0:
            need(input_spec["seed"] not in [r["input"]["seed"] for r in prior_requests[40::2]], "Strong pool member selected twice")
    if call_index % 2:
        need(same(input_spec, prior_requests[-1]["input"]), "Original/mutant case pair differs")
    return {"input": copy.deepcopy(input_spec), "role": role, "intervention": None,
            "controller": copy.deepcopy(controller_identity), "condition": "native_learning",
            "policy_seed": policy_seed, "kwargs": {}}


def _decision_check(decision, baseline, episode_results):
    need(isinstance(decision, dict), "Missing native decision")
    expected = {"framework": "μPRL", "record_id": RECORD_ID, "training_block": 10,
                "tester_rep": ANCHORS[baseline["unit_id"]][0], "operator": OPERATOR,
                "original_training_id": ORIGINAL, "mutant_training_id": MUTANT,
                "original_mutant_pair_id": native_identity([ORIGINAL, MUTANT]),
                "native_alarm": None, "claim": "test_generator_adequacy_under_native_mutations",
                "unit": "independent_training_pair", "scope": "continuation_window"}
    for key, value in expected.items():
        need(key in decision and same(decision[key], value), "Unexpected final pair decision: " + key)
    need(decision.get("truth") is None and decision.get("truth_reason") == UNKNOWN_TRUTH, "Native truth must remain unknown")
    no_id = {k: v for k, v in decision.items() if k != "decision_id"}
    need(decision.get("decision_id") == digest({"unit_identity": baseline["head"]["identity"], "decision": no_id}), "Decision ID differs")
    need(len(episode_results) == NEW_EPISODES, "Pair decision lacks all 60 evaluations")
    suites = decision.get("suites")
    need(isinstance(suites, dict) and set(suites) == {"weak", "strong"}, "Unexpected suite inventory")
    for name, start in (("weak", 20), ("strong", 40)):
        rows = episode_results[start:start + 20]
        expected_ids = [r["episode_id"] for r in rows[::2] + rows[1::2]]
        expected_inputs = [native_identity(r["input"]) for r in rows[::2]]
        need(suites[name].get("episode_ids") == expected_ids and suites[name].get("input_ids") == expected_inputs,
             "Decision suite membership differs from committed episodes")


def validate_progress(baseline, head, ledger, state_payload, appended_payloads,
                      *, training_cases, fixed_cap=CAP):
    """Admit only prefix-preserving progress on the approved missing pair.

    This does not certify statistical/native validity. Raw appended payloads
    must come from current head references; new orphan files must be rejected
    by the I/O layer. Re-entry with a new uncommitted physical attempt stops.
    """
    need(type(fixed_cap) is int and fixed_cap == CAP, "The allowance is fixed at 1201, not additive")
    unit_id = _baseline(baseline)
    _validate_head(head, unit_id)
    _validate_ledger(ledger)
    _validate_state(head, state_payload)
    original_head = baseline["head"]
    need(same(head["events"][:BASE_EVENTS], original_head["events"]), "Original committed history changed")
    need(same(ledger[:BASE_ATTEMPTS], baseline["ledger"]), "Original attempts changed; no interruption refund is allowed")
    need(isinstance(appended_payloads, list) and len(appended_payloads) == len(head["events"]) - BASE_EVENTS, "Missing appended event payloads")
    allowed = {"events", "generation", "committed_at", "algorithm_cursor", "algorithm_state",
               "rng_state", "complete", "summary", "timing_segments", "invocations", "shared_asset_costs"}
    need(set(head) == set(original_head), "Unexpected head fields or previous-head recovery")
    for key in set(original_head) - allowed:
        need(same(head[key], original_head[key]), "Immutable head field changed: " + key)
    for key in ("timing_segments", "invocations", "shared_asset_costs"):
        need(isinstance(head[key], list) and same(head[key][:len(original_head[key])], original_head[key]), "Original accounting history changed: " + key)
    need(type(head["generation"]) is int and head["generation"] >= original_head["generation"], "Head generation moved backward")
    requests, results, decisions = [], [], []
    for offset, payload in enumerate(appended_payloads):
        index = BASE_EVENTS + offset
        ref = head["events"][index]
        need(isinstance(payload, dict) and set(payload) == {"identity_hash", "index", "previous_hash", "event"}, "Unexpected appended envelope payload")
        need(payload["identity_hash"] == digest(head["identity"]) and payload["index"] == index and
             payload["previous_hash"] == ref["previous_hash"] and digest(payload) == ref["hash"], "Appended event does not match current head")
        event = payload["event"]
        if event.get("record_type") == "episode":
            need(offset < NEW_EPISODES and not decisions, "Unexpected episode order/count")
            need(set(event) == {"record_type", "request_hash", "request", "result"}, "Unexpected episode schema")
            request = event["request"]
            need(isinstance(request, dict) and set(request) == {"input", "role", "intervention", "controller", "condition", "policy_seed", "kwargs"}, "Unexpected request schema")
            validated = check_request(baseline, offset, request["input"], request["role"],
                request["intervention"], request["controller"], request["policy_seed"], request["kwargs"],
                training_cases=training_cases, prior_requests=requests)
            need(same(request, validated) and event["request_hash"] == digest(request), "Committed request changed")
            result = event["result"]
            physical_index = BASE_ATTEMPTS + offset + 1
            need(isinstance(result, dict) and type(result.get("physical_index")) is int and
                 result["physical_index"] == physical_index, "Attempt/evaluation sequence differs")
            need(physical_index <= len(ledger), "Committed result is absent from physical ledger")
            attempt = ledger[physical_index - 1]
            episode_id = digest({"identity": head["identity"], "request": digest(request), "attempt": physical_index})
            need(attempt["request_hash"] == digest(request) and result.get("request_hash") == digest(request), "Attempt request hash differs")
            need(result.get("episode_id") == episode_id and attempt.get("episode_id", episode_id) == episode_id, "Episode identity differs")
            if attempt["status"] == "finished":
                need(attempt.get("episode_id") == episode_id, "Finished attempt lacks its episode identity")
            need(attempt["policy_seed"] == request["policy_seed"] and result.get("policy_seed") == request["policy_seed"], "Policy seed differs")
            need(attempt.get("episode_seed") == request["input"]["seed"] and same(attempt.get("input"), request["input"]), "Ledger input differs")
            need(same(result.get("input"), request["input"]) and result.get("input_id") == digest(request["input"]), "Result input differs")
            need(same(result.get("controller_identity"), request["controller"]), "Result controller differs")
            need(result.get("declared_execution_cap") == CAP and result.get("budget_scope") == "native_population_or_adaptation_evaluation", "Result budget scope/cap differs")
            need(result.get("role") == "native_evaluation" and result.get("condition") == "native_learning" and
                 result.get("assigned_condition") == "native_learning" and result.get("executed_condition") == "clean", "Result execution context differs")
            need(result.get("common_eligible") is False and result.get("counterfactual_eligible") is False, "Native evaluation promoted to a common endpoint")
            need(attempt["status"] in {"finished", "started"}, "New interrupted attempt is not automatically repaired")
            need(result.get("process_error") is None and result.get("oracle_eligible") is True and type(result.get("failure")) is bool,
                 "New process error/ineligible outcome requires review before continuing")
            need(type(result.get("return")) in (int, float) and math.isfinite(result["return"]), "New return is not finite")
            requests.append(request)
            results.append(result)
        elif event.get("record_type") == "decision":
            need(offset == NEW_EPISODES and not decisions and set(event) == {"record_type", "decision"}, "Unexpected native decision order/count")
            _decision_check(event["decision"], baseline, results)
            decisions.append(event["decision"])
        else:
            raise GuardError("Unexpected appended event category")
    # A new started/unknown entry without a committed result consumes capacity.
    # Never refund it, silently drop it, restart its index or grant another +1.
    need(len(ledger) == BASE_ATTEMPTS + len(results), "New uncommitted physical attempt: stop; fixed allowance cannot be increased")
    old_state = baseline["state_payload"]["state"]
    new_state = state_payload["state"]
    need(isinstance(new_state, dict) and set(new_state) == set(old_state), "Unexpected algorithm-state fields")
    need(same({k: v for k, v in new_state.items() if k != "records"},
              {k: v for k, v in old_state.items() if k != "records"}), "Existing calibration/state changed")
    rows = new_state.get("records")
    need(isinstance(rows, list) and len(rows) in (19, 20) and same(rows[:19], old_state["records"]), "Existing native pair records changed")
    checkpoint_complete = len(rows) == 20
    if checkpoint_complete:
        need(len(decisions) == 1 and len(results) == 60 and head["algorithm_cursor"] == BASE_EVENTS + 61, "Final checkpoint is not bound to complete missing-pair evidence")
        value = copy.deepcopy(rows[-1])
        value.setdefault("native_alarm", None)
        value.setdefault("truth", None)
        value.setdefault("truth_reason", UNKNOWN_TRUTH)
        value.setdefault("decision_id", digest({"unit_identity": head["identity"], "decision": value}))
        need(same(value, decisions[0]), "Final state record differs from the saved native decision")
    else:
        need(head["algorithm_cursor"] == BASE_EVENTS and same(state_payload, baseline["state_payload"]), "Unexpected partial-pair checkpoint")
        need(head["complete"] is False, "Incomplete pair marked complete")
    if head["complete"]:
        summary = head.get("summary")
        need(checkpoint_complete and isinstance(summary, dict) and summary.get("framework") == "μPRL" and
             summary.get("complete") is True and same(summary.get("native_decisions"), rows), "Final head summary is not bound to all native records")
    return {"unit_id": unit_id, "fixed_physical_cap": CAP,
            "original_charged_attempts_preserved": BASE_ATTEMPTS,
            "original_unknown_attempt_preserved": True,
            "new_episode_count": len(results), "new_decision_count": len(decisions),
            "reconcilable_new_started_attempts": [a["index"] for a in ledger[BASE_ATTEMPTS:] if a["status"] == "started"],
            "remaining_physical": CAP - len(ledger),
            "pair_checkpoint_complete": checkpoint_complete,
            "finished": bool(head["complete"]), "can_resume": not head["complete"],
            "native_validity_certified": False,
            "source_or_asset_files_checked_by_this_pure_module": False}
