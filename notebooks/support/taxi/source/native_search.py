"""Connect the reviewed QD, MDPFuzz, CureFuzz, pi-Fuzz and MR implementations.

The shared base is an input-search state machine, not an additional benchmark.
Every probe, population walk and pair member consumes an actual execution.
"""

from copy import deepcopy
from time import perf_counter, process_time

from study_io import digest


def default_settings(name):
    settings = {
        "QD-Testing": {"budget": 1500, "init_budget": 300, "qd_bins": 50},
        "MDPFuzz": {"budget": 1500, "init_budget": 300, "mdpfuzz_components": 10,
                    "mdpfuzz_gamma": .01, "mdpfuzz_tau": .01, "mdpfuzz_covariance_floor": .001},
        "CureFuzz": {"budget": 1500, "init_budget": 300, "cure_hidden_size": 64,
                     "cure_output_size": 64, "cure_learning_rate": .0001,
                     "cure_l2_coefficient": .0001, "cure_novelty_threshold": 1.,
                     "cure_alpha": .1, "cure_beta_multiplier": 1., "cure_gamma": 1.},
        "pi-Fuzz": {"budget": 1500, "variant": "basic", "pool_walks": 300, "walk_length": 5,
                    "increase_probability": .8, "policy_probability": .2,
                    "distance_threshold": .25, "oracle_budget": 500},
        "MDPMorph": {"budget": 1500, "threshold": 0},
    }
    return {"horizon": 200, **settings[name]}


def create(ctx):
    config = {**default_settings(ctx.framework), **ctx.settings}
    if ctx.framework in {"QD-Testing", "MDPFuzz"}:
        from search_methods import make_method
        method = make_method(ctx.framework, ctx.seed, config, ctx.valid_states)
    elif ctx.framework == "CureFuzz":
        from cure_fuzz import CureFuzz
        method = CureFuzz(ctx.seed, config, ctx.valid_states)
    elif ctx.framework == "pi-Fuzz":
        from pi_fuzz import PiFuzz
        method = PiFuzz(ctx.seed, ctx.valid_states, config)
    elif ctx.framework == "MDPMorph":
        from oracle_methods import create_mdpmorph
        method = create_mdpmorph(ctx.seed, config, ctx.valid_states)
    else:
        raise ValueError(f"No source-defined search implementation: {ctx.framework}")
    return method, config


def _independent_failure(record):
    from taxi_reference import reference_step
    if record["evaluation_kind"] != "policy_episode":
        return None
    facts = [reference_step(t["state"], t["action"]) for t in record["trajectory"]]
    return not any(t["delivered"] for t in facts) or any(t["illegal_pickup"] or t["illegal_dropoff"] for t in facts)


def run(ctx):
    method, settings = create(ctx)
    saved = ctx.load("native_search_state")
    cursor = 0
    if saved:
        method.load_state(saved["state"])
        cursor = saved["cursor"]
    while cursor < settings["budget"]:
        began, cpu = perf_counter(), process_time()
        case = method.next_case()
        generation = perf_counter() - began
        if case is None:
            break
        auxiliary = case.get("evaluation_kind") == "auxiliary_walk"
        role = "auxiliary_" + case["role"] if auxiliary else case["role"]
        attack = ({"kind": "behavior_epsilon", "epsilon": 1.0}
                  if case.get("action_mode") == "random" else None)
        record = ctx.evaluate(f"search/{cursor}", case["start_state"], role=role,
                              metadata={**case.get("metadata", {}), "native_role": case["role"]},
                              attack=attack, max_steps=case.get("max_steps", 200),
                              environment_seed=case.get("environment_seed"))
        began_feedback = perf_counter()
        method.observe(record)
        feedback_time = perf_counter() - began_feedback
        feedback = record.get("method_feedback", {})
        ctx.feedback(f"search/{cursor}", {"episode_id": record["episode_id"],
                                         "method_feedback": feedback, "case": case})
        ctx.note_cost(f"search/{cursor}", "generation_and_feedback", generation + feedback_time,
                      details={"episode_id": record["episode_id"], "generation_seconds": generation,
                               "feedback_seconds": feedback_time})
        for number, decision in enumerate(getattr(method, "decisions", [])):
            decision = deepcopy(decision)
            decision.setdefault("claim", "pi_fuzz_policy_failure_with_reachable_success_witness")
            decision.setdefault("unit", "metamorphic_pair" if ctx.framework == "MDPMorph" else "native_oracle_case")
            if ctx.framework == "MDPMorph":
                # Independent trace validation has already checked every step.
                # Deterministic identical-input repeatability is a true property
                # of this execution condition, even for a consistently bad Q.
                decision["truth"] = False
                decision["truth_basis"] = "same frozen deterministic policy and deterministic environment"
            else:
                source_state = decision.get("source_state")
                census = getattr(ctx, "reference_truth", {}).get("subject_census", {})
                truth = census.get(str(source_state), {}).get("failure")
                decision["truth"] = truth
                decision["truth_basis"] = "independent exact Taxi reference census" if truth is not None else None
            ctx.decision(f"search/{cursor}/{number}", decision)
        if ctx.framework in {"MDPFuzz", "CureFuzz"} and case["role"] == "corpus_mutation":
            ctx.decision(f"mutation/{cursor}", {
                "claim": "task_failure_in_generated_mutation", "native_alarm": bool(record["failure"]),
                "unit": "generated_mutation", "evidence_episode_ids": [record["episode_id"]],
                "truth": _independent_failure(record), "truth_basis": "independent semantic trace evaluator"})
        cursor += 1
        if cursor % ctx.config.get("checkpoint_every", 25) == 0:
            ctx.save("native_search_state", {"cursor": cursor, "state": method.state_dict()})
    state = method.state_dict()
    ctx.save("native_search_state", {"cursor": cursor, "state": state})
    if ctx.framework == "QD-Testing":
        episodes = {r["episode_id"]: r for r in ctx.records if r["record_type"] == "episode"}
        for niche, elite in sorted(state["archive"].items()):
            record = episodes[elite["episode_id"]]
            from taxi_reference import reference_step
            facts = [reference_step(t["state"], t["action"]) for t in record["trajectory"]]
            truth = any(t["illegal_pickup"] or t["illegal_dropoff"] or t["blocked_movement"] for t in facts)
            ctx.decision("elite/" + str(niche), {"claim": "qd_illegal_or_blocked_action",
                "unit": "final_archive_elite", "native_alarm": bool(elite["source_qd_violation"]),
                "evidence_episode_ids": [elite["episode_id"]], "truth": bool(truth),
                "truth_basis": "independent action legality and map semantics", "niche": niche})
    if ctx.framework == "MDPMorph":
        eligibility = {
            "MR1.1": "No nonzero sub-0.02 perturbation on Taxi's declared integer/categorical input domain",
            "MR1.2": "No nonzero sub-0.02 translation on Taxi's declared integer/categorical input domain",
            "MR1.3": "Small continuous scaling is not a legal nontrivial categorical state transform",
            "MR2": "Cumulative rewards decrease on ordinary steps; positive monotone progress premise is not a Taxi requirement",
            "MR3.1": "Generic continuous-state Lipschitz/tail-closeness premise is not established for categorical grid neighbors",
            "MR3.2": "Grid boundaries/walls invalidate unrestricted translations and generic convergence premise",
            "MR3.3": "Categorical state scaling and its convergence premise have no declared Taxi semantics",
            "MR4": "Executed: exact deterministic state-sequence repeatability",
            "MR5": "Executed: exact deterministic reward-sequence repeatability",
        }
        ctx.save("mr_applicability", eligibility)
    return {"executions": cursor, "budget": settings["budget"],
            "stop_reason": getattr(method, "stop_reason", None) or "configured_execution_budget",
            "native_state_sha256": digest(state),
            "variant": getattr(method, "variant", settings.get("variant", ctx.framework))}
