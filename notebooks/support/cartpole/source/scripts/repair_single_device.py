"""MuZero CartPole 1.0.1 repair for GPU-host / CPU-model DataParallel dispatch.

Run this file inside the already configured Colab notebook. It verifies the
known source version, repairs the resident model without loading its checkpoint,
and saves the same runtime fix in the notebook's own Drive package for restarts.
It never edits the original shared checkpoint or creates production observations.
"""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,importlib,json,os,sys,zipfile

PATCH_ID='cartpole_single_device_dispatch_v1'
PATCHES={'cartpole_revision/subject.py': {'before': '6b1a98dd82c8d2aec1a11c479d18cf9819d8ba0cd4d0823970ba9e66310426cf', 'after': 'ac6375ce7ef1f8063dbf21902250b1dc853cbad09eb7ea2a83f74f893f7c6ffb', 'edits': [[10135, 10135, 'def configure_single_device(model):\n    """Retain checkpoint namespaces while using the worker\'s explicit device.\n\n    The reference constructor wraps each head in DataParallel. Moving tensors\n    to CPU does not clear CUDA IDs discovered at construction. Empty dispatch\n    IDs preserve the original .module parameters/hooks and call that module\n    directly, including after a later explicit CPU/CUDA profile transition.\n    """\n    for module in model.modules():\n        if isinstance(module,torch.nn.DataParallel):module.device_ids=[]\n    return model\n\n'], [10238, 10638, "        self.model=configure_single_device(model).to(device).eval();self.architecture=architecture;self.checkpoint_sha=checkpoint_sha;self.planning_profile=copy.deepcopy(planning_profile);self.device=str(device);self.support_size=architecture['support_size'];self.subject_id=digest({'checkpoint':checkpoint_sha,'architecture':architecture,'model_source':read_json(Path(__file__).parent/'vendor/muzero_general/SOURCE.json')})\n"]]}, 'cartpole_revision/campaign.py': {'before': 'd23b37732f4c68727d9853a0cdfa9db9f05abada9f41adf8b564455c4cf23860', 'after': 'd4cc3fc4104f7df114abe228f003583b22d5bb86d6f0330a63d8481a0c7431fe', 'edits': [[520, 564, 'from .subject import restore_subject,FAULTS,configure_single_device\n'], [1101, 1101, '        configure_single_device(subject.model)\n']]}, 'cartpole_revision/__init__.py': {'before': '98d32d3016375580b908f7ad7db7f90b77c8f7d518ace1773994ee3c24357f9d', 'after': 'ca1cae3c06583e927ef8b469121ad9d6ada2b2edaf485461718d23621fad8bde', 'edits': [[93, 115, '__version__ = "1.0.1"\n']]}}

def _sha(data):return hashlib.sha256(data).hexdigest()
def _encoded(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def _repair_bytes(relative,data):
    patch=PATCHES[relative];observed=_sha(data)
    if observed==patch['after']:return data
    if observed!=patch['before']:
        raise RuntimeError('Unexpected source version; no files changed: '+relative)
    text=data.decode()
    for first,last,replacement in reversed(patch['edits']):text=text[:first]+replacement+text[last:]
    output=text.encode()
    if _sha(output)!=patch['after']:raise RuntimeError('Repair verification failed: '+relative)
    return output

def _source_id(payloads):
    prefix='cartpole_revision/'
    hashes={name[len(prefix):]:_sha(data) for name,data in payloads.items()
            if name.startswith(prefix) and name.endswith('.py')}
    return _sha(_encoded(hashes))

def apply_repair(namespace):
    import cartpole_revision
    from cartpole_revision import subject,campaign
    from cartpole_revision.util import atomic_bytes,write_json
    if 'config' not in namespace:
        raise RuntimeError('Run the notebook configuration cell first, then this repair cell.')
    config=namespace['config'];release=Path(subject.__file__).resolve().parent.parent
    archive_path=Path(namespace.get('PACKAGE_ZIP',Path(config.project_root)/'packages/MuZero_CartPole_Complete_Package.zip'))
    if not archive_path.is_file():
        raise FileNotFoundError('Saved source package missing; set PACKAGE_ZIP to the existing notebook package: '+str(archive_path))
    # Validate every change before writing anything. A finished application must
    # not silently change its source identity underneath production evidence.
    live={name:_repair_bytes(name,(release/name).read_bytes()) for name in PATCHES}
    with zipfile.ZipFile(archive_path) as archive:
        if len(archive.namelist())!=len(set(archive.namelist())):raise RuntimeError('Duplicate package entries')
        payloads={name:archive.read(name) for name in archive.namelist()}
    old_archive_sha=_sha(archive_path.read_bytes())
    manifest=json.loads(payloads['MANIFEST.json'])
    if set(payloads)!={entry['path'] for entry in manifest['files']}|{'MANIFEST.json'}:
        raise RuntimeError('Saved package inventory differs from manifest; files preserved.')
    for entry in manifest['files']:
        data=payloads[entry['path']]
        if _sha(data)!=entry['sha256'] or len(data)!=entry['bytes']:
            raise RuntimeError('Saved package integrity failure: '+entry['path'])
    for name in PATCHES:
        payloads[name]=_repair_bytes(name,payloads[name])
        if payloads[name]!=live[name]:raise RuntimeError('Installed and saved source versions differ: '+name)
    new_code_id=_source_id(payloads)
    identity_path=config.root/'campaign_identity.json'
    if identity_path.exists():
        identity=json.loads(identity_path.read_text())
        if identity.get('source_code_id')!=new_code_id:
            raise RuntimeError('Production evidence already uses another source identity. Preserve it and choose a new STUDY_ID before applying this fix.')
    prior_record=manifest.get('operational_repairs',{}).get(PATCH_ID)
    record=prior_record or {'patch_id':PATCH_ID,'created_at':datetime.now(timezone.utc).isoformat(),
        'release':'1.0.1','source_code_id':new_code_id,
        'source_files':{name:{key:value for key,value in patch.items() if key!='edits'} for name,patch in PATCHES.items()},
        'effect':'Disable DataParallel scatter/gather while retaining .module checkpoint namespaces; explicit model/input device selects CPU or CUDA.',
        'checkpoint_modified':False,'subject_weights_modified':False,'retraining_launched':False,
        'verification_note':'This in-place repair retains original package verification artifacts; those retain their recorded tested-source identity. The separately supplied 1.0.1 package contains updated regression evidence.'}
    manifest.setdefault('operational_repairs',{})[PATCH_ID]=record
    manifest['release']='1.0.1';manifest['source_code_id']=new_code_id
    for entry in manifest['files']:
        data=payloads[entry['path']];entry.update(bytes=len(data),sha256=_sha(data))
    payloads['MANIFEST.json']=json.dumps(manifest,ensure_ascii=False,indent=2).encode()
    if not prior_record:
        backup=archive_path.with_name(archive_path.stem+'_before_device_repair.zip')
        if backup.exists() and _sha(backup.read_bytes())!=old_archive_sha:
            raise RuntimeError('An older backup already exists with different bytes; preserved all files for review.')
        if not backup.exists():atomic_bytes(backup,archive_path.read_bytes())
        temporary=archive_path.with_name(archive_path.name+'.device_repair.pending')
        with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
            for name,data in payloads.items():archive.writestr(name,data)
        with zipfile.ZipFile(temporary) as archive:
            if archive.testzip() is not None:raise RuntimeError('Repaired package ZIP validation failed')
        os.replace(temporary,archive_path)
    for name,data in live.items():
        if (release/name).read_bytes()!=data:atomic_bytes(release/name,data)
    atomic_bytes(release/'MANIFEST.json',payloads['MANIFEST.json'])
    # Keep the exact already-loaded subject objects when refreshing the adapter.
    residents=campaign._RESIDENT
    importlib.invalidate_caches();importlib.reload(subject);importlib.reload(campaign)
    campaign._RESIDENT.update(residents)
    repaired=0
    for cached,_metadata in residents.values():
        subject.configure_single_device(cached.model);repaired+=1
    if campaign._code_identity()!=new_code_id:raise RuntimeError('Installed source identity differs after repair')
    cartpole_revision.__version__='1.0.1'
    new_archive_sha=_sha(archive_path.read_bytes());namespace['package_sha']=new_archive_sha
    receipt={**record,'saved_package':str(archive_path),'package_sha256':new_archive_sha,
        'resident_subjects_reused':repaired,'installed_source_directory':str(release),
        'fresh_model_or_checkpoint_loads':0,'persistent_package_updated':not bool(prior_record)}
    receipt_path=config.root/'repairs'/f'{PATCH_ID}.json';write_json(receipt_path,receipt)
    print('Device repair complete. Resident models reused:',repaired)
    print('Saved package is ready for future runtime restarts:',archive_path)
    print('Repair receipt:',receipt_path)
    print("Keep MODE='preflight' and TRUST_VERIFIED_LEGACY_SERIALIZATION=True. Rerun only the existing execution cell now.")
    return receipt

if __name__=='__main__':
    DEVICE_REPAIR_RESULT=apply_repair(globals())
