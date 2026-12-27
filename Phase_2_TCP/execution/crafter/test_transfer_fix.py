"""Check recurrent action updates in the JAX runtime."""
from pathlib import Path
import argparse, json, sys
import numpy as np
import jax
import jax.numpy as jnp

parser = argparse.ArgumentParser()
parser.add_argument('--require-gpu', action='store_true')
parser.add_argument('--report')
args = parser.parse_args()
ACTION_SPACE = 17
exec(compile(Path(__file__).with_name('record_executed_action_fixed.py').read_text(),
             'record_executed_action_fixed.py', 'exec'))
devices = jax.devices()
gpus = [d for d in devices if d.platform == 'gpu']
if args.require_gpu and not gpus:
    raise RuntimeError('The isolated JAX runtime has no GPU. Do not start the campaign.')
device = gpus[0] if gpus else devices[0]
template = jax.device_put(np.array([3], dtype=np.int32), device)

old_error = None
with jax.transfer_guard('disallow'):
    try:
        jnp.full_like(template, 7).block_until_ready()
    except RuntimeError as exc:
        old_error = f'{type(exc).__name__}: {exc}'

sentinel = object()
carry = (sentinel, {'deter': sentinel}, {'decoder': sentinel},
         {'action': template, 'other': sentinel})
checks = []
for action in range(ACTION_SPACE):
    with jax.transfer_guard('disallow'):
        result = record_executed_action(carry, action)
        result[3]['action'].block_until_ready()
        observed = jax.device_get(result[3]['action'])
        assert np.array_equal(observed, np.full((1,), action, dtype=np.int32))
        assert result[3]['action'].shape == template.shape
        assert result[3]['action'].dtype == template.dtype
        assert result[3]['action'].sharding == template.sharding
        assert result[0] is carry[0] and result[1] is carry[1] and result[2] is carry[2]
        assert result[3]['other'] is sentinel
        assert carry[3]['action'] is template
        assert np.array_equal(jax.device_get(template), np.array([3], np.int32))
    checks.append(action)


extras = []
for dtype in (np.int32, np.int16):
    for shape in ((), (1,), (2, 1)):
        host = np.zeros(shape, dtype=dtype)
        device_leaf = jax.device_put(host, device)
        nested = (sentinel, sentinel, sentinel,
                  {'action': {'device': device_leaf, 'host': host}, 'other': sentinel})
        with jax.transfer_guard('disallow'):
            result = record_executed_action(nested, 16)
            got = result[3]['action']
            assert np.array_equal(jax.device_get(got['device']), np.full(shape, 16, dtype))
            assert np.array_equal(got['host'], np.full(shape, 16, dtype))
            assert got['device'].sharding == device_leaf.sharding
            assert got['device'].dtype == device_leaf.dtype
            assert got['device'].shape == device_leaf.shape
            assert got['host'].dtype == host.dtype and got['host'].shape == host.shape
            assert np.array_equal(host, np.zeros(shape, dtype))
        extras.append({'dtype': str(np.dtype(dtype)), 'shape': list(shape)})

rejected = []
for bad in (-1, 17):
    try:
        record_executed_action(carry, bad)
    except ValueError:
        rejected.append(bad)
    else:
        raise AssertionError('Out-of-range action was accepted.')

with jax.transfer_guard('disallow_explicit'):
    try:
        record_executed_action(carry, 4)
    except RuntimeError:
        stronger_guard_respected = True
    else:
        raise AssertionError('Explicit transfers unexpectedly permitted by disallow_explicit.')
report = {
    'status': 'passed', 'python': sys.version, 'jax': jax.__version__,
    'device': str(device), 'platform': device.platform,
    'original_error_reproduced': old_error is not None, 'original_error': old_error,
    'action_ids_checked': checks, 'additional_shape_dtype_cases': extras,
    'invalid_actions_rejected': rejected, 'stronger_guard_respected': stronger_guard_respected,
    'training_called': False, 'model_checkpoint_loaded': False,
    'full_campaign_tested': False,
}
if args.report:
    Path(args.report).write_text(json.dumps(report, indent=2))
print('Action carry check passed:', len(checks), 'actions;', len(extras),
      'additional shape/dtype cases; JAX', jax.__version__, '; device', device)
print('The action carry check uses array inputs.')
