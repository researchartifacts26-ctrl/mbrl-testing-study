"""Set the action recorded in the recurrent state."""
def record_executed_action(carry, action):


    if len(carry) != 4 or 'action' not in carry[3]:
        raise ValueError('Unexpected previous-action carry structure.')
    action = int(action)
    if not 0 <= action < ACTION_SPACE:
        raise ValueError(f'Action {action} is outside the Crafter action space.')

    def replace_leaf(template):

        if not hasattr(template, 'shape') or not hasattr(template, 'dtype'):
            raise TypeError('Previous-action leaves must have array shape and dtype.')
        if not np.issubdtype(template.dtype, np.integer):
            raise TypeError('Expected integer action IDs, not one-hot/probability arrays.')
        host_value = np.full(template.shape, action, dtype=template.dtype)
        if isinstance(template, jax.Array):

            return jax.device_put(host_value, device=template.sharding)

        return host_value

    prev = dict(carry[3])
    prev['action'] = jax.tree.map(replace_leaf, prev['action'])
    return (carry[0], carry[1], carry[2], prev)
