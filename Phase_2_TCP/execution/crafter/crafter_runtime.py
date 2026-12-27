"""Checkpoint loading and policy checks for DreamerV3 in Crafter."""
from pathlib import Path
import gc, hashlib, importlib, inspect
import numpy as np
from dreamer_probe_support import dump_json
from dreamer_restored_probability_probe import ArrayCheckpointReader, load_exact_parameters, parameter_digest
from dreamer_probability_export import install_probability_export, paired_policy_decision, summarize_probabilities


def restore_runtime(config_path, checkpoint_path, report_dir):
    from ruamel.yaml import YAML
    import ruamel.yaml
    def safe_yaml(stream): return YAML(typ='safe', pure=True).load(stream)
    ruamel.yaml.safe_load = safe_yaml
    try: ruamel.yaml.main.safe_load = safe_yaml
    except AttributeError: pass
    if 'bool' not in np.__dict__: np.bool = bool
    import opensimplex
    if not hasattr(opensimplex.OpenSimplex, 'noise3d'):
        opensimplex.OpenSimplex.noise3d = opensimplex.OpenSimplex.noise3
    import jax
    import embodied, elements, crafter
    from embodied.envs.crafter import Crafter
    from dreamerv3.agent import Agent
    report_dir = Path(report_dir); report_dir.mkdir(parents=True, exist_ok=True)
    if not any(d.platform == 'gpu' for d in jax.devices()):
        raise RuntimeError('GPU not available to JAX. No CPU fallback for the full evaluation.')
    original = crafter.Env
    ctor = inspect.signature(original.__init__).parameters
    remove_reward = 'reward' not in ctor and not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in ctor.values())
    class CompatibleCrafter(original):
        def __init__(self, *a, **kw):
            if remove_reward: kw.pop('reward', None)
            super().__init__(*a, **kw)
        def step(self, action):
            ans = super().step(action)
            if len(ans) == 5:
                image, reward, term, trunc, info = ans; done = term or trunc
            else: image, reward, done, info = ans
            info = dict(info or {}); info.setdefault('reward', float(reward))
            return image, reward, done, info
    crafter.Env = CompatibleCrafter
    class CleanEnv(embodied.Wrapper):
        @property
        def obs_space(self): return {k:v for k,v in self.env.obs_space.items() if not k.startswith('log/')}
        @property
        def act_space(self): return {k:v for k,v in self.env.act_space.items() if k != 'reset'}
        def step(self, action):
            action = dict(action); action.setdefault('reset', False)
            obs = self.env.step(action)
            required = {'image','reward','is_first','is_last','is_terminal'}
            if not required <= obs.keys(): raise RuntimeError('Missing genuine environment outputs; no fallback permitted.')
            return {k:v for k,v in obs.items() if not k.startswith('log/')}
    def factory(seed):

        return CleanEnv(Crafter(task='reward', size=(64,64), logs=False,
                               logdir=None, seed=int(seed) % 2**32))
    env = factory(24000)
    raw = YAML(typ='safe').load(Path(config_path).read_text())
    flat = dict(raw); flat.update(raw['agent'])
    flat['logdir'] = str(report_dir/'runtime_only'); flat['jax'] = dict(flat['jax'])
    flat['jax']['prealloc'] = False
    fields = importlib.import_module('embodied.jax.agent').Options.__dataclass_fields__
    if 'precompile' in fields: flat['jax']['precompile'] = False
    try:
        agent = Agent(env.obs_space, env.act_space, elements.Config(flat))
    finally:
        env.close()
    with Path(checkpoint_path).open('rb') as f: state = ArrayCheckpointReader(f).load()
    checks = load_exact_parameters(agent, state)
    del state; gc.collect()
    before = parameter_digest(agent.params); policy_before = parameter_digest(agent.policy_params)
    updates = int(agent.n_updates)
    original_graph, observed_graph, instrument = install_probability_export(agent, report_dir)
    report = {'restore_checks': checks, 'instrumentation': instrument,
              'parameters_before': before, 'policy_parameters_before': policy_before,
              'training_updates_before': updates, 'jax_devices': [str(d) for d in jax.devices()],
              'observation_keys': sorted(agent.obs_space), 'checkpoint_path': str(checkpoint_path)}
    dump_json(report_dir/'restore.json', report)
    return agent, factory, original_graph, observed_graph, report


def batch_observation(obs, agent):
    required = set(agent.obs_space)
    if not required <= obs.keys(): raise ValueError('Observation keys differ from the restored model.')
    return {k: np.expand_dims(np.asarray(obs[k]), 0) for k in agent.obs_space}


def set_policy_counter(agent, value):
    if agent.pending_sync is not None: raise RuntimeError('Concurrent training/synchronization is not allowed.')
    with agent.n_actions.lock: agent.n_actions.value = int(value)


def controller_checks(agent, factory, original_graph, observed_graph, report_dir):

    import jax
    records=[]; env=factory(24000)
    try:
        obs=env.step({'action':0,'reset':True}); carry=agent.init_policy(batch_size=1)
        set_policy_counter(agent, 240000000)
        for i in range(8):
            (carry, acts, outs), matched = paired_policy_decision(
                agent, original_graph, observed_graph, carry, batch_observation(obs,agent))
            d=summarize_probabilities(outs)
            records.append({'decision':i,'preservation':matched,'distribution':d})
            action=int(np.asarray(acts['action']).reshape(-1)[0])
            if obs['is_last']: break
            obs=env.step({'action':action,'reset':False})
    finally: env.close()
    if not records: raise AssertionError('No actual policy check completed.')

    hashes=[]
    for _ in range(2):
        e=factory(7919); h=hashlib.sha256()
        try:
            o=e.step({'action':0,'reset':True})
            for a in (0,1,2,3,4,0,1,2):
                h.update(np.asarray(o['image']).tobytes()); h.update(np.asarray(o['reward']).tobytes())
                if o['is_last']: break
                o=e.step({'action':a,'reset':False})
        finally: e.close()
        hashes.append(h.hexdigest())
    if hashes[0]!=hashes[1]: raise AssertionError('Seeded environment replay is not deterministic.')
    report={'status':'passed_actual_runtime_checks','decisions':records,
            'seed_replay_hashes':hashes,'episode_training_called':False}
    dump_json(Path(report_dir)/'preflight.json',report)
    agent._policy=observed_graph
    return report
