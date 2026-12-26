"""Nine scripted v2 lifecycle scenarios; no physical environment or numerical fit.

Only current runner functions are extracted; models and outcomes are explicitly
scripted, so passing does not establish production effectiveness or numerics.
"""
import unittest
import ast
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import numpy as np

class ScriptedContext:

    def __init__(self, cap=10, invalid=False):
        self.cap, self.invalid, self.index, self.serial = (cap, invalid, 0, 0)
        self.rng = np.random.default_rng(77)
        self.roles, self.decisions = ([], [])

    @property
    def exhausted(self):
        return self.index >= self.cap

    def checkpoint(self, state):
        self.saved = deepcopy(state)

    def heartbeat(self, **kwargs):
        pass

class ScriptedRND:

    def __init__(self, dimension, p, seed):
        self.dimension, self.updates = (dimension, 0)

    def observe(self, values, ctx):
        self.updates += len(values)
        return 2.0

    def save(self):
        return {'dimension': self.dimension, 'updates': self.updates}

    def load(self, state):
        self.updates = state['updates']

class ScriptedMixture:

    def update(self, values):
        pass

    def state_dict(self):
        return {'weights': [1.0], 'first': [[0.0] * 8]}

def new_case(ctx, **kwargs):
    ctx.serial += 1
    return {'world_seed': ctx.serial, 'action_prefix': []}

def begin(ctx, state, case, role, metadata=None, **kwargs):
    assert not ctx.exhausted, 'Runner exceeded charged physical cap'
    case = case() if callable(case) else deepcopy(case)
    ctx.index += 1
    ctx.roles.append(role)
    row = {'episode_id': f'scripted-{ctx.index}', 'case_id': f"case-{case['world_seed']}", 'case': case, 'valid': not ctx.invalid, 'process_error': None, 'return': float(ctx.index), 'policy_return': float(ctx.index), 'oracle_eligible': True, 'failure': True, 'failure_types': ['death'], 'final_health': 0.0, 'length': 2, '_states': np.asarray([[0.0] * 8, [ctx.index / 100.0] * 8])}
    pending = {'case': case, 'metadata': metadata or {}, 'role': role}
    state['pending'] = pending
    return (row, pending)

def finish_evaluation(ctx, state, decisions=None):
    state['pending'] = None
    ctx.decisions.extend(decisions or [])

def load_runner(path, function):
    tree = ast.parse(path.read_text())
    needed = {function, 'log_energy'}
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in needed]
    env = {'np': np, 'math': math, 'state_init': lambda state, name: deepcopy(state) if state else {'pending': None, 'framework': name}, 'settings': lambda ctx, defaults: {**defaults, 'initialization_executions': 4}, 'begin_evaluation': begin, 'finish_evaluation': finish_evaluation, 'new_case': new_case, 'mutate_case': lambda ctx, case: new_case(ctx), 'usable': lambda row: row['valid'] and row['process_error'] is None, 'states': lambda ctx, row: row['_states'], 'compact': deepcopy, 'native_crash': lambda row: row['final_health'] <= 0, 'case_distance': lambda a, b: 1.0, 'policy_score': lambda row: row['policy_return'], 'decision': lambda claim, **kwargs: {'claim': claim, **kwargs}, 'finish': lambda ctx, state, status, reason=None: {'status': status, 'reason': reason, 'state': state}, 'cost_scope': lambda *args: nullcontext(), 'RND': ScriptedRND, '_mixtures': lambda *args: (ScriptedMixture(), ScriptedMixture()), 'sequence_log_density': lambda values, *args: (-10.0, values)}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), env)
    return env[function]

TARGET = Path(__file__).resolve().parents[1] / "crafter_revision/search_basic.py"
helpers = globals().copy()
Context = ScriptedContext
class ScriptedRND(helpers["ScriptedRND"]):
    def observe(self, values, ctx):
        self.updates += len(values)
        return float(ctx.script.get(ctx.index, {}).get("novelty", .1))


class InterruptedBeforeEvaluation(Exception):
    pass


def make_runner(name="run_curefuzz"):
    runner = helpers["load_runner"](TARGET, name)
    env = runner.__globals__
    env["compact"] = lambda row: {k: deepcopy(v) for k, v in row.items() if not k.startswith("_")}
    env["RND"] = ScriptedRND

    def begin(ctx, state, case, role, metadata=None, **kwargs):
        # Mirrors the real transaction boundary: case and selected parent are
        # fixed before the execution. The planned interrupt performs no call.
        if getattr(ctx, "interrupt_guidance", False) and role == "corpus_mutation":
            state["pending"] = {"case": deepcopy(case), "metadata": deepcopy(metadata or {}), "role": role}
            ctx.interrupted_state = json.loads(json.dumps(state))
            ctx.interrupted_rng = deepcopy(ctx.rng.bit_generator.state)
            ctx.interrupt_guidance = False
            raise InterruptedBeforeEvaluation()
        row, pending = helpers["begin"](ctx, state, case, role, metadata=metadata, **kwargs)
        values = ctx.script.get(ctx.index, {})
        row["return"] = row["policy_return"] = float(values.get("reward", 10.0))
        row["failure"] = bool(values.get("crash", True))
        row["failure_types"] = ["death"] if row["failure"] else []
        row["final_health"] = 0.0 if row["failure"] else 9.0
        row["valid"] = values.get("valid", True)
        return row, pending

    env["begin_evaluation"] = begin
    return runner


def context(script=None, cap=6):
    ctx = Context(cap=cap)
    ctx.script = script or {}
    return ctx



class LifecycleV2Tests(unittest.TestCase):
    def test_nine_reviewed_lifecycle_scenarios(self):
        results = []

        # Valid initial episodes that later die must seed search, with their probe costs
        # counted. Later crashing mutations are recorded but not admitted as new seeds.
        for name in ("run_mdpfuzz", "run_curefuzz"):
            ctx = context(cap=10)
            result = make_runner(name)(ctx)
            assert result["status"] == "budget_exhausted" and len(result["state"]["corpus"]) == 2
            assert ctx.roles[4:] == ["corpus_mutation"] * 6
            assert ctx.index == 10
            results.append({"runner": name, "check": "initial_deaths_admitted_and_later_crashes_not_admitted", "passed": True})

        # The paper's lower-return path must work even when novelty is below threshold.
        lower_script = {5: {"crash": False, "reward": 5.0, "novelty": .1}}
        ctx = context(lower_script)
        result = make_runner()(ctx)
        assert ctx.roles[4:] == ["corpus_mutation", "robustness_probe"]
        assert len(result["state"]["corpus"]) == 3
        assert any(d.get("lower_return") is True and d.get("parent_episode_id") for d in ctx.decisions)
        results.append({"check": "lower_return_alone_admits_noncrashing_mutant", "passed": True})

        # The independent novelty path remains effective even with a higher return.
        ctx = context({5: {"crash": False, "reward": 15.0, "novelty": 2.0}})
        result = make_runner()(ctx)
        assert ctx.roles[4:] == ["corpus_mutation", "robustness_probe"]
        assert len(result["state"]["corpus"]) == 3
        results.append({"check": "novelty_alone_admits_noncrashing_mutant", "passed": True})

        # A noncrashing but uninteresting mutant does not consume an extra probe or
        # replace/delete the selected parent under the paper's growing set semantics.
        ctx = context({5: {"crash": False, "reward": 10.0}, 6: {"crash": False, "reward": 12.0}})
        result = make_runner()(ctx)
        assert ctx.roles[4:] == ["corpus_mutation", "corpus_mutation"]
        assert len(result["state"]["corpus"]) == 2
        results.append({"check": "low_novelty_nonlower_return_discarded_without_parent_deletion", "passed": True})

        # A crash dominates either admission signal. It must not trigger a fresh probe.
        ctx = context({5: {"crash": True, "reward": 1.0, "novelty": 100.0}}, cap=5)
        result = make_runner()(ctx)
        assert result["state"]["probe"] is None and len(result["state"]["corpus"]) == 2
        results.append({"check": "crash_not_retained_despite_novelty_and_lower_return", "passed": True})

        # A pending selected-parent transaction can survive a JSON save/reload without
        # reselecting a parent or changing which lower-return comparison is applied.
        full_ctx = context(lower_script)
        full = make_runner()(full_ctx)
        interrupted_ctx = context(lower_script)
        interrupted_ctx.interrupt_guidance = True
        try:
            make_runner()(interrupted_ctx)
            raise AssertionError("Scripted interruption was not reached")
        except InterruptedBeforeEvaluation:
            pass
        assert interrupted_ctx.index == 4
        pending = interrupted_ctx.interrupted_state["pending"]
        assert pending["metadata"]["parent"]["policy_return"] == 10.0
        resumed_ctx = context(lower_script)
        resumed_ctx.index, resumed_ctx.serial = interrupted_ctx.index, interrupted_ctx.serial
        resumed_ctx.rng.bit_generator.state = interrupted_ctx.interrupted_rng
        resumed = make_runner()(resumed_ctx, interrupted_ctx.interrupted_state)
        assert resumed["state"] == full["state"]
        assert resumed_ctx.roles == ["corpus_mutation", "robustness_probe"]
        results.append({"check": "pending_parent_JSON_resume_matches_uninterrupted_result", "passed": True})

        # A new implementation may not silently accept an adaptive checkpoint from the
        # old method; this protects cohort/source identity rather than relabelling data.
        for name, framework in (("run_mdpfuzz", "MDPFuzz"), ("run_curefuzz", "CureFuzz")):
            try:
                make_runner(name)(context(), {"framework": framework, "pending": None, "corpus": {}})
                raise AssertionError("Legacy state was accepted")
            except ValueError as error:
                assert "new scientific run identity" in str(error)
            results.append({"runner": name, "check": "legacy_adaptive_state_rejected", "passed": True})

        self.assertEqual(len(results), 9)

if __name__ == "__main__":
    unittest.main()
