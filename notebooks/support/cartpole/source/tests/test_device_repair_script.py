"""Exercise the persistent Colab repair in an isolated runtime with no checkpoint load."""
import hashlib,inspect,json,subprocess,sys,zipfile
from pathlib import Path
from cartpole_revision import subject

def test_repair_updates_saved_package_and_reuses_live_weights(tmp_path):
    package=Path(subject.__file__).parent.parent
    script=package/'scripts/repair_single_device.py'
    namespace={'__name__':'repair_test_definitions'}
    exec(compile(script.read_text(),str(script),'exec'),namespace)
    patches=namespace['PATCHES']
    payloads={str(p.relative_to(package)):p.read_bytes() for p in (package/'cartpole_revision').rglob('*.py')}
    provenance='cartpole_revision/vendor/muzero_general/SOURCE.json'
    payloads[provenance]=(package/provenance).read_bytes()
    # Reconstruct the exact known1.0.0 source only for this development test.
    before=payloads['cartpole_revision/subject.py'].decode()
    before=before.replace(inspect.getsource(subject.configure_single_device)+'\n','',1)
    before=before.replace('self.model=configure_single_device(model).to(device).eval();','self.model=model.to(device).eval();',1)
    payloads['cartpole_revision/subject.py']=before.encode()
    before=payloads['cartpole_revision/campaign.py'].decode()
    before=before.replace('from .subject import restore_subject,FAULTS,configure_single_device','from .subject import restore_subject,FAULTS',1)
    before=before.replace('        configure_single_device(subject.model)\n','',1)
    payloads['cartpole_revision/campaign.py']=before.encode()
    payloads['cartpole_revision/__init__.py']=payloads['cartpole_revision/__init__.py'].replace(b'"1.0.1"',b'"1.0.0"')
    for name,patch in patches.items():assert hashlib.sha256(payloads[name]).hexdigest()==patch['before']
    manifest={'release':'1.0.0','files':[{'path':name,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()} for name,data in payloads.items()]}
    archive_path=tmp_path/'MuZero_CartPole_Complete_Package.zip'
    with zipfile.ZipFile(archive_path,'w') as archive:
        for name,data in payloads.items():archive.writestr(name,data)
        archive.writestr('MANIFEST.json',json.dumps(manifest))
    installed=tmp_path/'original_installed'
    with zipfile.ZipFile(archive_path) as archive:archive.extractall(installed)
    child=r'''
import importlib,json,sys,torch,zipfile
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,sys.argv[1])
from cartpole_revision.config import Config
from cartpole_revision import subject,campaign
from cartpole_revision.vendor.muzero_general import models
config=Config(project_root=sys.argv[4],study_id='repair_development_fixture')
arch={'network':'fullyconnected','observation_shape':(4,1,1),'stacked_observations':0,'action_space':[0,1],'encoding_size':8,'support_size':5,'fc_representation_layers':[12],'fc_dynamics_layers':[12],'fc_reward_layers':[12],'fc_policy_layers':[12],'fc_value_layers':[12]}
model=models.MuZeroNetwork(SimpleNamespace(**arch))
resident=subject.Subject(model,arch,'fixture_not_user_weights',Config().planning_profile,'cpu')
for layer in model.modules():
    if isinstance(layer,torch.nn.DataParallel):layer.device_ids=[0];layer.src_device_obj=torch.device('cuda:0');layer.dim=0;layer.output_device=0
original={k:v.clone() for k,v in model.state_dict().items()}
pointers={k:v.data_ptr() for k,v in model.state_dict().items()}
try:model.initial_inference(torch.zeros(1,4,1,1))
except RuntimeError as error:assert 'cuda:0' in str(error) and 'cpu' in str(error)
else:raise AssertionError('Original failure did not reproduce')
campaign._RESIDENT['fixture']=(resident,{'identity':'fixture'})
before_rng=torch.get_rng_state().clone()
def forbidden(*args,**kwargs):raise AssertionError('Repair must not reload a checkpoint')
torch.load=forbidden
namespace={'__name__':'__main__','config':config,'PACKAGE_ZIP':sys.argv[2]}
source=Path(sys.argv[3]).read_text()
exec(compile(source,sys.argv[3],'exec'),namespace)
receipt=namespace['DEVICE_REPAIR_RESULT'];assert receipt['resident_subjects_reused']==1
assert receipt['fresh_model_or_checkpoint_loads']==0 and receipt['persistent_package_updated']
assert campaign._RESIDENT['fixture'][0] is resident
assert torch.equal(before_rng,torch.get_rng_state())
assert all(torch.equal(v,original[k]) for k,v in model.state_dict().items())
assert pointers=={k:v.data_ptr() for k,v in model.state_dict().items()}
with torch.no_grad():assert torch.isfinite(model.initial_inference(torch.zeros(1,4,1,1))[2]).all()
saved=Path(sys.argv[2]).read_bytes()
exec(compile(source,sys.argv[3],'exec'),namespace)
assert Path(sys.argv[2]).read_bytes()==saved
assert not namespace['DEVICE_REPAIR_RESULT']['persistent_package_updated']
# Re-extraction from the saved package carries the repaired source for restarts.
fresh=Path(sys.argv[4])/'fresh_release'
with zipfile.ZipFile(sys.argv[2]) as archive:archive.extractall(fresh)
assert (fresh/'cartpole_revision/subject.py').read_bytes()==Path(subject.__file__).read_bytes()
manifest=json.loads((fresh/'MANIFEST.json').read_text())
assert manifest['source_code_id']==campaign._code_identity()
assert manifest['operational_repairs']['cartpole_single_device_dispatch_v1']['checkpoint_modified'] is False
'''
    result=subprocess.run([sys.executable,'-c',child,str(installed),str(archive_path),str(script),str(tmp_path/'study_output')],text=True,capture_output=True)
    assert result.returncode==0,result.stdout+'\n'+result.stderr
