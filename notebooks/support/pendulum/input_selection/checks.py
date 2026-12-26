"""Original saved-export count checks."""

import pandas as pd

def check_counts(data, row):
    assert data.notna().all().all(), 'Missing episode fields'
    assert data.episode_id.is_unique and data['index'].is_unique, 'Repeated episode or index'
    assert pd.api.types.is_bool_dtype(data.failure), 'Nonbinary result'
    assert len(data) == int(row.n), 'Eligible count differs'
    assert data.failure.sum() == int(row.failed), 'Failure count differs'
    if row.distinct != '':
        assert data.input_id.nunique() == int(float(row.distinct)), 'Distinct count differs'
    assert data.loc[data.failure, 'input_id'].nunique() == int(float(row.distinct_failed)), 'Distinct failing count differs'
