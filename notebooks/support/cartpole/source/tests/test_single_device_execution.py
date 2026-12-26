"""Regress the GPU-host DataParallel/CPU-model mismatch with real MuZero layers.

These are small development fixtures. CUDA dispatch metadata is deliberately
made stale on CPU so the original failure is reproducible without a GPU.
The genuine CUDA roundtrip is a separate conditional test, never simulated.
"""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cartpole_revision import subject as subject_module
from cartpole_revision.config import Config
from cartpole_revision.native_learning import MuZeroContinuation
from cartpole_revision.util import capture_rng,restore_rng
from test_learning_mechanisms import model_fixture,play_fixture,spec_fixture


@pytest.fixture(autouse=True)
def preserve_runtime_state():
    rng=capture_rng();threads=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        restore_rng(rng);torch.set_num_threads(threads)


def stale_cuda_fixture():
    model=model_fixture().cpu()
    architecture,_=subject_module.infer_architecture(model.state_dict())
    contaminate_cuda_dispatch(model)
    return model,architecture


def contaminate_cuda_dispatch(model):
    wrappers=[m for m in model.modules() if isinstance(m,torch.nn.DataParallel)]
    assert len(wrappers)==5
    for wrapper in wrappers:
        # Same persistent dispatch metadata as a GPU-created wrapper after
        # model.cpu(); no CUDA allocation or monkeypatch of forward is used.
        wrapper.device_ids=[0]
        wrapper.src_device_obj=torch.device('cuda:0')
        wrapper.output_device=0
        wrapper.dim=0


def assert_weights_equal(model,expected):
    actual=model.state_dict()
    assert list(actual)==list(expected)
    for key,value in actual.items():
        assert value.dtype==expected[key].dtype,key
        assert torch.equal(value.cpu(),expected[key].cpu()),key


def assert_rng_equal(before):
    after=capture_rng()
    assert before['python']==after['python']
    assert before['numpy_legacy'][0]==after['numpy_legacy'][0]
    assert np.array_equal(before['numpy_legacy'][1],after['numpy_legacy'][1])
    assert before['numpy_legacy'][2:]==after['numpy_legacy'][2:]
    assert torch.equal(before['torch'],after['torch'])
    if 'cuda' in before:
        assert len(before['cuda'])==len(after['cuda'])
        assert all(torch.equal(a,b) for a,b in zip(before['cuda'],after['cuda']))


def test_stale_cuda_dispatch_fails_before_cpu_subject_then_real_inference_works():
    model,architecture=stale_cuda_fixture()
    observation=torch.tensor([.01,-.02,.03,-.04]).reshape(1,4,1,1)
    with pytest.raises(RuntimeError,match='cuda:0') as error:
        model.initial_inference(observation)
    assert 'cpu' in str(error.value)
    original={key:value.clone() for key,value in model.state_dict().items()}
    subject=subject_module.Subject(model,architecture,'development_fixture_only',Config().planning_profile,'cpu')
    assert all(m.device_ids==[] for m in subject.model.modules() if isinstance(m,torch.nn.DataParallel))
    with torch.no_grad():
        value,reward,policy,latent=subject.model.initial_inference(observation)
        recurrent=subject.model.recurrent_inference(latent,torch.tensor([[1]]))
    assert policy.shape==(1,2) and value.shape==(1,11)
    assert all(torch.isfinite(t).all() for t in (value,policy,latent,*recurrent))
    for controller in ('historical_head','declared_mcts25'):
        with subject.instrument('clean') as traced:
            action,info=subject.act(observation.flatten().numpy(),controller,np.random.default_rng(19),traced)
        assert action in (0,1) and len(info['logits'])==2
        if controller=='declared_mcts25':
            assert sum(info['visits'])==pytest.approx(1.)
    assert_weights_equal(subject.model,original)


def test_single_device_helper_is_recursive_idempotent_and_preserves_checkpoint_and_rng():
    model,_=stale_cuda_fixture()
    container=torch.nn.ModuleDict({'real_muzero':model})
    expected={key:value.clone() for key,value in model.state_dict().items()}
    pointers={key:value.data_ptr() for key,value in model.state_dict().items()}
    wrappers=[m for m in model.modules() if isinstance(m,torch.nn.DataParallel)]
    wrapper_identity=[(id(m),id(m.module)) for m in wrappers]
    assert all('.module.' in key for key in expected)
    before=capture_rng()
    assert subject_module.configure_single_device(container) is container
    assert subject_module.configure_single_device(container) is container
    assert container['real_muzero'] is model
    assert all(m.device_ids==[] for m in wrappers)
    assert [(id(m),id(m.module)) for m in wrappers]==wrapper_identity
    assert_weights_equal(model,expected)
    assert {key:value.data_ptr() for key,value in model.state_dict().items()}==pointers
    assert_rng_equal(before)
    # Strict checkpoint names still load, including every .module component.
    loaded=deepcopy(model)
    incompatible=loaded.load_state_dict(expected,strict=True)
    assert not incompatible.missing_keys and not incompatible.unexpected_keys
    assert_weights_equal(loaded,expected)


def test_single_device_clone_supports_a_genuine_recurrent_optimizer_update():
    model,architecture=stale_cuda_fixture()
    subject=subject_module.Subject(model,architecture,'development_fixture_only',Config().planning_profile,'cpu')
    expected={key:value.clone() for key,value in subject.model.state_dict().items()}
    clone=subject.clone()
    assert clone is not subject.model
    assert all(m.device_ids==[] for m in clone.modules() if isinstance(m,torch.nn.DataParallel))
    assert_weights_equal(clone,expected)
    spec=replace(spec_fixture(),episodes=1,updates_per_episode=1)
    learner=MuZeroContinuation(spec,clone,play_fixture)
    result=learner.run(lambda state:None)
    assert result['completed_episodes']==1 and result['completed_updates']==1
    assert np.isfinite(learner.last_loss['total'])
    assert any(not torch.equal(value,expected[key]) for key,value in learner.model.state_dict().items())
    assert_weights_equal(subject.model,expected)


def test_cached_resident_is_repaired_without_reloading_checkpoint(monkeypatch):
    from cartpole_revision import campaign
    model,architecture=stale_cuda_fixture()
    config=Config(device='cpu',torch_threads=1)
    subject=subject_module.Subject(model,architecture,'development_fixture_only',config.planning_profile,'cpu')
    expected={key:value.clone() for key,value in model.state_dict().items()}
    heartbeat_events=[];heartbeat=SimpleNamespace(update=lambda **fields:heartbeat_events.append(fields))
    monkeypatch.setattr(campaign,'_RESIDENT',{})
    warm_calls=[]
    def warm_restore(cfg,hb):
        warm_calls.append((cfg,hb))
        return subject,{'strict_load':True,'fixture_metadata':'preserved'}
    monkeypatch.setattr(campaign,'restore_subject',warm_restore)
    first,_=campaign._source(config,heartbeat)
    assert first is subject and len(warm_calls)==1
    # Reproduce a resident object created before the fix was loaded in Colab.
    contaminate_cuda_dispatch(subject.model)
    observation=torch.tensor([.01,-.02,.03,-.04]).reshape(1,4,1,1)
    with pytest.raises(RuntimeError,match='cuda:0'):
        subject.model.initial_inference(observation)
    def forbidden_restore(*args,**kwargs):
        raise AssertionError('Cached repair must not reload the expensive historical checkpoint')
    monkeypatch.setattr(campaign,'restore_subject',forbidden_restore)
    before=capture_rng()
    reused,metadata=campaign._source(config,heartbeat)
    assert reused is subject and metadata['resident_reused'] is True
    assert metadata['fixture_metadata']=='preserved' and metadata['strict_load'] is True
    assert heartbeat_events[-1]=={'phase':'resident_model_reused','reused':True}
    assert all(m.device_ids==[] for m in reused.model.modules() if isinstance(m,torch.nn.DataParallel))
    assert_weights_equal(reused.model,expected)
    assert_rng_equal(before)
    with torch.no_grad():
        assert reused.model.initial_inference(observation)[2].shape==(1,2)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='Real CUDA device unavailable; CPU stale-dispatch regression runs separately')
def test_single_device_cpu_cuda_cpu_roundtrip_preserves_weights_and_inference():
    model,architecture=stale_cuda_fixture()
    subject=subject_module.Subject(model,architecture,'development_fixture_only',Config().planning_profile,'cpu')
    expected={key:value.clone() for key,value in subject.model.state_dict().items()}
    observation=torch.tensor([[.01,-.02,.03,-.04],[-.03,.01,.02,.01]]).reshape(2,4,1,1)
    actions=torch.tensor([[0],[1]])
    with torch.no_grad():
        cpu_initial=subject.model.initial_inference(observation)
        cpu_recurrent=subject.model.recurrent_inference(cpu_initial[-1],actions)
        subject.model.to('cuda');subject.device='cuda'
        cuda_initial=subject.model.initial_inference(observation.cuda())
        cuda_recurrent=subject.model.recurrent_inference(cuda_initial[-1],actions.cuda())
        for left,right in zip(cpu_initial+cpu_recurrent,cuda_initial+cuda_recurrent):
            torch.testing.assert_close(left,right.cpu(),rtol=1e-4,atol=1e-5)
        subject.model.to('cpu');subject.device='cpu'
        returned=subject.model.initial_inference(observation)
    assert all(m.device_ids==[] for m in subject.model.modules() if isinstance(m,torch.nn.DataParallel))
    assert_weights_equal(subject.model,expected)
    for left,right in zip(cpu_initial,returned):
        torch.testing.assert_close(left,right,rtol=0,atol=0)
