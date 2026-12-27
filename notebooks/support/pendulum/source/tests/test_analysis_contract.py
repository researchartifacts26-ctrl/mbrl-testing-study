import numpy as np
from pets_revision.statistics import (holm,bootstrap_mean,compare_independent,paired_blocks,
                                      apfd_from_matrix,censoring_summary)


def test_holm_monotonic_and_familywise():
    assert np.allclose(holm([.04,.01,.03]),[.06,.03,.06])


def test_one_run_is_descriptive_not_bootstrap_replication():
    row=bootstrap_mean([.4]);assert row['mean']==.4 and row['ci_low'] is None
    assert row['reason']=='one_unit_descriptive_only'


def test_apfd_requires_true_catalogue_and_unfound_faults_remain_undefined():
    assert apfd_from_matrix([[True]],catalogue_validated=False)['APFD'] is None
    row=apfd_from_matrix([[True,False],[False,False]],catalogue_validated=True)
    assert row['APFD'] is None and row['detected_fault_fraction']==.5
    known=apfd_from_matrix([[True,False],[False,True]],costs=[1.,3.],catalogue_validated=True)
    assert known['APFD']==.5 and np.isclose(known['APFDc'],.625)
    assert apfd_from_matrix([[True]],costs=[0.],catalogue_validated=True)['APFDc'] is None


def test_no_failure_survival_is_censored_not_zero_or_complete_failure():
    row=censoring_summary([{'duration':500,'event':False},{'duration':300,'event':False}])
    assert row['median'] is None and all(p['survival']==1. for p in row['points'])


def test_equal_run_labels_do_not_authorize_paired_test():
    row=paired_blocks({'a':{1:.2,2:.3,3:.4},'b':{1:.1,2:.2,3:.3},'c':{1:.4,2:.5,3:.6}}, {})
    assert row['status']=='ineligible'


def test_conditional_permutation_includes_all_pairs_and_holm():
    rows=compare_independent({'a':[0.,0.,.1],'b':[.9,1.,1.],'c':[.4,.5,.6]},resamples=99)
    assert len(rows['pairs'])==3 and all(p['p_holm']>=p['p_value'] for p in rows['pairs'])
    assert all(p['paired'] is False for p in rows['pairs'])
