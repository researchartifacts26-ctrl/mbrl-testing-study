"""Export the actor distribution used for action sampling."""
from __future__ import annotations
import ast
import copy
import hashlib
import inspect
import textwrap
import types
from pathlib import Path

EXPECTED_AGENT_SHA = 'adce8e4274bc098c218bf9a20fd3327545f0ad7d850b5fe328597382e91b5269'
EXPECTED_WRAPPER_SHA = '8b89eb35f974f9d311b3b2f3de9e0b432d277bd1db814c18fc940a23746b0c0d'
EXPORT_KEYS = ('tcp/action_log_probs', 'tcp/action_probs', 'tcp/action_entropy_native')


def instrument_policy_source(source: str, action_count: int = 17) -> tuple[str, dict]:

    if action_count != 17:
        raise ValueError('This checked adapter is specifically for the 17-action Crafter policy.')
    tree = ast.parse(textwrap.dedent(source))
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError('Expected the single verified policy function.')
    func = tree.body[0]
    if func.name != 'policy' or func.decorator_list:
        raise ValueError('Unexpected policy name/decorators; no generic patch is attempted.')
    positions = [i for i, node in enumerate(func.body)
                 if isinstance(node, ast.Assign) and len(node.targets) == 1
                 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'out'
                 and isinstance(node.value, ast.Dict) and not node.value.keys]
    if len(positions) != 1:
        raise ValueError('Expected exactly one empty output mapping in the verified policy.')
    pos = positions[0]
    preceding = ast.unparse(func.body[pos-1]) if pos else ''
    if preceding != 'act = sample(policy)':
        raise ValueError('Expected action sampling immediately before the output mapping.')
    if 'self.pol(self.feat2tensor(feat), bdims=1)' not in ast.unparse(func):
        raise ValueError('Actor distribution construction differs from the checked source.')
    additions = ast.parse('''
out['tcp/action_log_probs'] = jnp.stack([
    policy['action'].logp(jnp.full((feat['deter'].shape[0],), a, jnp.int32))
    for a in range(17)
], axis=-1).astype(jnp.float32)
out['tcp/action_probs'] = jnp.exp(out['tcp/action_log_probs'])
out['tcp/action_entropy_native'] = policy['action'].entropy().astype(jnp.float32)
''').body
    original_ast = ast.dump(tree, include_attributes=False)
    func.body[pos+1:pos+1] = additions
    check = copy.deepcopy(tree)
    del check.body[0].body[pos+1:pos+1+len(additions)]
    if ast.dump(check, include_attributes=False) != original_ast:
        raise AssertionError('Non-output policy statements changed.')
    ast.fix_missing_locations(tree)
    rewritten = ast.unparse(tree) + '\n'
    return rewritten, {
        'insertion': 'Three output assignments AFTER original action sampling',
        'action_count': action_count,
        'original_ast_preserved_after_removing_inserted_assignments': True,
        'additional_random_draws': 0,
        'checkpoint_parameters_modified': False,
        'raw_logits_fabricated': False,
        'distribution_source': 'policy[action].logp(a) for each of the 17 scalar actions',
        'normalization': 'exp(original distribution log-probabilities); no added softmax or renormalization',
        'new_output_keys': list(EXPORT_KEYS),
        'original_function_sha256': hashlib.sha256(textwrap.dedent(source).encode()).hexdigest(),
        'instrumented_function_sha256': hashlib.sha256(rewritten.encode()).hexdigest(),
    }


def install_probability_export(agent, output_dir):

    import importlib
    import ninjax as nj
    from embodied.jax import transform
    module = importlib.import_module('dreamerv3.agent')
    wrapper = importlib.import_module('embodied.jax.agent')
    for mod, expected in ((module, EXPECTED_AGENT_SHA), (wrapper, EXPECTED_WRAPPER_SHA)):
        actual = hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f'Unexpected source hash for {mod.__name__}; not patched.')
    if agent.pending_sync is not None:
        raise RuntimeError('The isolated diagnostic must not have pending training synchronization.')
    space = agent.act_space.get('action')
    if space is None or not space.discrete or tuple(space.shape) != ():
        raise ValueError('Expected scalar discrete Crafter actions.')
    source = inspect.getsource(type(agent.model).policy)
    rewritten, record = instrument_policy_source(source)
    namespace = dict(type(agent.model).policy.__globals__)
    exec(compile(rewritten, '<tcp_actor_distribution_observer>', 'exec'), namespace)
    bound = types.MethodType(namespace['policy'], agent.model)
    _, activation_rules = agent.partition_rules
    pp, pm, ps = agent.policy_params_sharding, agent.policy_mirrored, agent.policy_sharded
    observed = transform.apply(
        nj.pure(bound), agent.policy_mesh, (pp, pm, ps, ps), (ps, ps, ps),
        activation_rules, static_argnums=(4,), use_shardmap=agent.jaxcfg.use_shardmap)
    out = Path(output_dir)
    (out/'original_policy_method.py').write_text(textwrap.dedent(source))
    (out/'instrumented_policy_method.py').write_text(rewritten)
    record.update(expected_agent_sha256=EXPECTED_AGENT_SHA,
                  expected_wrapper_sha256=EXPECTED_WRAPPER_SHA,
                  source_files_modified=False)
    return agent._policy, observed, record


def compare_trees(reference, observed, label, atol=1e-6, rtol=1e-6):
    import numpy as np
    import jax
    left, ls = jax.tree_util.tree_flatten(reference)
    right, rs = jax.tree_util.tree_flatten(observed)
    if ls != rs:
        raise AssertionError(f'{label}: tree structure changed.')
    exact, maximum = True, 0.0
    for a, b in zip(left, right):
        a = np.asarray(jax.device_get(a)); b = np.asarray(jax.device_get(b))
        if a.shape != b.shape or str(a.dtype) != str(b.dtype):
            raise AssertionError(f'{label}: shape or dtype changed.')
        af, bf = a.astype(np.float64), b.astype(np.float64)
        if not np.isfinite(af).all() or not np.isfinite(bf).all():
            raise AssertionError(f'{label}: nonfinite output.')
        exact = exact and np.array_equal(a, b)
        if af.size: maximum = max(maximum, float(np.abs(af-bf).max()))
        if not np.allclose(af, bf, atol=atol, rtol=rtol):
            raise AssertionError(f'{label}: output changed (maximum difference {maximum}).')
    return {'leaves':len(left),'equal_within_tolerance':True,
            'bitwise_equal':bool(exact),'maximum_absolute_difference':maximum,
            'atol':atol,'rtol':rtol}


def paired_policy_decision(agent, original_graph, observed_graph, carry, inputs):


    if agent.pending_sync is not None:
        raise RuntimeError('Concurrent training/synchronization is not permitted.')
    old_graph = agent._policy
    with agent.n_actions.lock:
        counter = int(agent.n_actions.value)
    try:
        agent._policy = original_graph
        baseline = agent.policy(carry, inputs, mode='eval')
        with agent.n_actions.lock:
            agent.n_actions.value = counter
        agent._policy = observed_graph
        captured = agent.policy(carry, inputs, mode='eval')
        rc, ra, ro = baseline
        cc, ca, co = captured
        actions = compare_trees(ra, ca, 'actions', atol=0., rtol=0.)
        recurrent = compare_trees(rc, cc, 'recurrent carry')
        if set(co)-set(ro) != set(EXPORT_KEYS) or not set(ro) <= set(co):
            raise AssertionError('Unexpected change to the output schema.')
        existing = compare_trees(ro, {k:co[k] for k in ro}, 'original outputs')
        return captured, {'policy_counter_used':counter,
                          'reference_forward_calls':1,'instrumented_forward_calls':1,
                          'actions':actions,'carry':recurrent,'existing_outputs':existing}
    finally:
        agent._policy = old_graph

        with agent.n_actions.lock:
            agent.n_actions.value = counter + 1


def summarize_probabilities(outputs):

    import numpy as np
    import jax
    arrays = {k:np.asarray(jax.device_get(outputs[k]), dtype=np.float64) for k in EXPORT_KEYS}
    p = arrays['tcp/action_probs']; lp = arrays['tcp/action_log_probs']
    h = arrays['tcp/action_entropy_native']
    if p.shape != (1,17) or lp.shape != p.shape or h.shape != (1,):
        raise ValueError(f'Unexpected distribution shapes: {p.shape}, {lp.shape}, {h.shape}.')
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1+1e-6).any():
        raise ValueError('Actor probabilities are invalid.')
    if not np.allclose(p.sum(-1), 1., atol=2e-5, rtol=2e-5):
        raise ValueError('Actor probability mass is not one; no renormalization applied.')
    if np.isnan(lp).any() or np.isposinf(lp).any() or not np.isfinite(h).all():
        raise ValueError('Invalid actor log-probability or entropy.')
    if not np.allclose(np.exp(lp), p, atol=1e-7, rtol=2e-5):
        raise AssertionError('Exported probabilities disagree with original log-probabilities.')
    terms = np.zeros_like(p)
    nz = p > 0
    terms[nz] = p[nz] * lp[nz]
    entropy = -terms.sum(-1)
    if not np.allclose(entropy, h, atol=2e-4, rtol=2e-4):
        raise AssertionError('Recomputed entropy disagrees with the original distribution entropy.')
    values = np.sort(p[0])
    return {
        'probabilities':p[0].tolist(),
        'log_probabilities':[float(x) if np.isfinite(x) else '-inf' for x in lp[0]],
        'probability_sum':float(p.sum()), 'entropy_nats':float(entropy[0]),
        'native_entropy_nats':float(h[0]), 'confidence':float(values[-1]),
        'margin':float(values[-1]-values[-2]),
        'uniform_at_1e-6':bool(np.allclose(p,1/17,atol=1e-6,rtol=0)),
        'maximum_deviation_from_uniform':float(np.abs(p-1/17).max()),
        'distribution_valid':True,
        'same_distribution_as_action_sampling':True,
    }
